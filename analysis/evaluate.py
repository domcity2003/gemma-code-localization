"""Score every retriever at node and file level, with bootstrap CIs and leave-one-repo-out (LORO) tuning.

Stage 1: score = minmax(bm25) + w * minmax(signal).
Stage 2: score = minmax(bm25) + w_bge * minmax(bge) + v * minmax(signal)   (graph / provided-embedding signal
         on top of a good text retriever; w_bge is the stage-1 held-out weight for the same fold and level).
For each held-out repository, w (and v) are chosen on the OTHER repositories, separately per level:
node rows use node-level MRR, file rows use file-level MRR.
Outputs: results/main_table.csv, loro.csv, per_task.csv, paired_vs_bm25.csv, paired_vs_bge.csv, summary.json
"""
import json
import pickle

import numpy as np
import pandas as pd

from common import OUT

KS = (1, 5, 10)
RNG = np.random.default_rng(0)
WGRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
STAGE2 = ("ppr_10", "ppr_bge_10", "bge_prop", "emb_prf_3", "embc_prf_3", "emb_prf_bge3", "embc_prf_bge3")


def mm(x):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    lo, hi = x[fin].min(), x[fin].max()
    y = np.where(fin, (x - lo) / (hi - lo + 1e-12), 0.0)
    return y


def rank_metrics(scores, gold_mask, ks=KS):
    """scores: float array (-inf = not retrieved); gold_mask: bool array."""
    if not gold_mask.any():
        return None
    # deterministic tie-break by index
    order = np.lexsort((np.arange(len(scores)), -np.nan_to_num(scores, neginf=-1e18)))
    valid = np.isfinite(scores[order])
    order = order[valid]
    hits = gold_mask[order]
    out = {}
    first = np.argmax(hits) if hits.any() else None
    out["mrr"] = 1.0 / (first + 1) if first is not None else 0.0
    ng = gold_mask.sum()
    for k in ks:
        out[f"hit@{k}"] = float(hits[:k].any())
        out[f"rec@{k}"] = hits[:k].sum() / ng
    return out


def file_scores_from_nodes(node_scores, mods, modlist):
    pos = {m: j for j, m in enumerate(modlist)}
    out = np.full(len(modlist), -np.inf)
    for s, m in zip(node_scores, mods):
        j = pos[m]
        if s > out[j]:
            out[j] = s
    return out


def signals_for(rec):
    s = {"bm25": rec["bm25_node"], "symbol": rec["symbol"], "emb_sym": rec["emb_sym"]}
    for k in rec:
        if k.startswith("emb_prf_") or k.startswith("ppr_") or k.startswith("embc_") or k.startswith("dense_") or k == "bge_prop":
            s[k] = rec[k]
    s["random"] = RNG.random(len(rec["bm25_node"]))
    s["degree"] = rec["degree"].astype(float)
    return s


class Task:
    """Per-task cache: gold masks and min-max normalised signals."""

    def __init__(self, iid, rec, g):
        self.iid, self.repo = iid, g["repo"]
        self.mods, self.modlist = rec["mods"], rec["modlist"]
        gn, gm = set(g["gold_nodes"]), set(g["gold_modules"])
        self.node_gold = np.array([n in gn for n in rec["names"]])
        self.file_gold = np.array([m in gm for m in self.modlist])
        self.raw = signals_for(rec)
        self.norm = {k: mm(v) for k, v in self.raw.items()}
        self.bm25_filedoc = rec["bm25_file"]

    def metrics(self, sc):
        out = {}
        nm = rank_metrics(sc, self.node_gold)
        fm = rank_metrics(file_scores_from_nodes(sc, self.mods, self.modlist), self.file_gold)
        if nm is not None:
            out["node"] = nm
        if fm is not None:
            out["file"] = fm
        return out


def rows_for(tasks, method, score_fn, levels=("node", "file")):
    rows = []
    for t in tasks:
        for level, m in t.metrics(score_fn(t)).items():
            if level in levels:
                rows.append({"iid": t.iid, "repo": t.repo, "method": method, "level": level, **m})
    return pd.DataFrame(rows)


def boot_ci(x, n=2000):
    x = np.asarray(x)
    if len(x) == 0:
        return (np.nan, np.nan)
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def paired_boot(a, b, n=5000):
    d = np.asarray(a) - np.asarray(b)
    bs = RNG.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def loro_tune(grid_df, repos, levels=("node", "file")):
    """grid_df: rows with column w. Returns held-out rows and chosen weights {(held, level): w}."""
    out, chosen = [], {}
    for level in levels:
        d = grid_df[grid_df.level == level]
        for held in repos:
            tr = d[d.repo != held].groupby("w").mrr.mean()
            # ties -> smaller weight (first in grid order)
            best_w = max(WGRID, key=lambda w: (round(tr.get(w, -1), 12), -w))
            chosen[(held, level)] = best_w
            out.append(d[(d.repo == held) & (d.w == best_w)])
    return pd.concat(out, ignore_index=True), chosen


def paired_table(df, ref):
    tests = []
    for level in ("node", "file"):
        base = df[(df.method == ref) & (df.level == level)].set_index("iid")
        for m in df.method.unique():
            if m == ref:
                continue
            o = df[(df.method == m) & (df.level == level)].set_index("iid")
            common = base.index.intersection(o.index)
            if len(common) == 0:
                continue
            for metric in ("mrr", "hit@5"):
                mean, lo, hi, p = paired_boot(o.loc[common, metric], base.loc[common, metric])
                tests.append({"method": m, "level": level, "metric": metric, "n": len(common),
                              "delta": mean, "lo": lo, "hi": hi, "p_le0": p})
    return pd.DataFrame(tests)


def main():
    sig_all = pickle.load(open(OUT / "signals.pkl", "rb"))
    gold = json.load(open(OUT / "gold.json"))
    tasks = [Task(k, v, gold[k]) for k, v in sig_all.items() if k in gold]
    have = set(tasks[0].raw)
    bases = [b for b in ["emb_sym", "emb_prf_3", "emb_prf_5", "emb_prf_10", "ppr_3", "ppr_5", "ppr_10", "ppr_sym", "symbol",
                         "degree", "dense_bge", "dense_minilm", "embc_prf_3", "embc_sym"] if b in have]
    repos = sorted({t.repo for t in tasks})

    # single signals
    singles = [rows_for(tasks, m, lambda t, m=m: t.raw[m]) for m in sorted(have)]
    fd = []
    for t in tasks:
        fm = rank_metrics(t.bm25_filedoc, t.file_gold)
        if fm is not None:
            fd.append({"iid": t.iid, "repo": t.repo, "method": "bm25_filedoc", "level": "file", **fm})
    singles.append(pd.DataFrame(fd))

    # stage 1: bm25 + w * signal
    loro, loro_rows, chosen = [], [], {}
    for b in bases:
        g = pd.concat([rows_for(tasks, f"bm25+{b}", lambda t, w=w: t.norm["bm25"] + w * t.norm[b]).assign(w=w)
                       for w in WGRID], ignore_index=True)
        held, ch = loro_tune(g, repos)
        loro_rows.append(held)
        chosen[b] = {f"{h}|{lv}": w for (h, lv), w in ch.items()}
        for (h, lv), w in ch.items():
            te = g[(g.repo == h) & (g.level == lv)]
            loro.append({"stage": 1, "base": b, "held_out": h, "level": lv, "w": w, "n": int((te.w == w).sum()),
                         "mrr": te[te.w == w].mrr.mean(), "bm25_mrr": te[te.w == 0].mrr.mean(),
                         "hit@5": te[te.w == w]["hit@5"].mean(), "bm25_hit@5": te[te.w == 0]["hit@5"].mean()})

    # stage 2: (bm25 + w_bge * bge) + v * signal. w_bge is the stage-1 weight of the HELD-OUT fold, applied to every
    # task in that fold's grid, so the held-out repository's labels never influence v (no leakage through w_bge).
    if "dense_bge" in have:
        wb = {(h, lv): chosen["dense_bge"][f"{h}|{lv}"] for h in repos for lv in ("node", "file")}
        for b in [s for s in STAGE2 if s in have]:
            held_rows, ch = [], {}
            fold_grids = {}
            for h in repos:
                for lv in ("node", "file"):
                    wbh = wb[(h, lv)]
                    g = pd.concat([rows_for(tasks, f"bm25+dense_bge+{b}",
                                            lambda t, w=w, wbh=wbh: t.norm["bm25"] + wbh * t.norm["dense_bge"] + w * t.norm[b],
                                            levels=(lv,)).assign(w=w) for w in WGRID], ignore_index=True)
                    tr = g[g.repo != h].groupby("w").mrr.mean()
                    best_w = max(WGRID, key=lambda w: (round(tr.get(w, -1), 12), -w))
                    ch[(h, lv)] = best_w
                    held_rows.append(g[(g.repo == h) & (g.w == best_w)])
                    fold_grids[(h, lv)] = g
            loro_rows.append(pd.concat(held_rows, ignore_index=True))
            chosen[f"dense_bge+{b}"] = {f"{h}|{lv}": w for (h, lv), w in ch.items()}
            for (h, lv), w in ch.items():
                g = fold_grids[(h, lv)]
                te = g[(g.repo == h) & (g.level == lv)]
                loro.append({"stage": 2, "base": b, "held_out": h, "level": lv, "w": w, "n": int((te.w == w).sum()),
                             "mrr": te[te.w == w].mrr.mean(), "bm25_mrr": te[te.w == 0].mrr.mean(),
                             "hit@5": te[te.w == w]["hit@5"].mean(), "bm25_hit@5": te[te.w == 0]["hit@5"].mean()})
    pd.DataFrame(loro).to_csv(OUT / "loro.csv", index=False)

    df = pd.concat(singles + loro_rows, ignore_index=True).drop(columns="w", errors="ignore")
    df.to_csv(OUT / "per_task.csv", index=False)

    rows = []
    for (m, level), d in df.groupby(["method", "level"]):
        r = {"method": m, "level": level, "n": len(d)}
        for c in ["mrr"] + [f"hit@{k}" for k in KS] + [f"rec@{k}" for k in KS]:
            r[c] = d[c].mean()
        lo, hi = boot_ci(d["hit@5"])
        r["hit@5_lo"], r["hit@5_hi"] = lo, hi
        rows.append(r)
    tab = pd.DataFrame(rows).sort_values(["level", "mrr"], ascending=[True, False])
    tab.to_csv(OUT / "main_table.csv", index=False)

    paired_table(df, "bm25").to_csv(OUT / "paired_vs_bm25.csv", index=False)
    if "dense_bge" in have:
        paired_table(df[df.method.str.startswith("bm25+dense_bge")], "bm25+dense_bge").to_csv(OUT / "paired_vs_bge.csv", index=False)
    # baseline predictions in the G4Loc scorer format (full ranking; bge weight fixed at 2), so g4loc_score.py can be checked against this table
    for tag, fn in (("bm25", lambda t: t.norm["bm25"]),
                    ("bm25_bge", lambda t: t.norm["bm25"] + 2.0 * t.norm.get("dense_bge", 0))):
        preds = {}
        for t in tasks:
            iid, rec, sc = t.iid, sig_all[t.iid], fn(t)
            order = np.argsort(-sc, kind="stable")
            fs = file_scores_from_nodes(sc, t.mods, t.modlist)
            preds[iid] = {"nodes": [rec["names"][i] for i in order],
                          "files": [t.modlist[j] for j in np.argsort(-fs, kind="stable")]}
        json.dump(preds, open(OUT / f"predictions_{tag}.json", "w"))
    json.dump({"chosen_w": chosen, "repos": repos, "n_tasks": len(tasks), "wgrid": list(WGRID)},
              open(OUT / "summary.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
