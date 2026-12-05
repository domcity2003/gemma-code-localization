"""Structural probes of the provided graphs and embeddings.

A  graph coverage + edge-recall audit (are obvious calls present as edges?)
B  locality of multi-location fixes: gold-node pairs vs random pairs (hops, cosine, same module)
C  oracle expansion: given one true location, rank the remaining ones
D  what do the embeddings encode? (lexical overlap, same module, call adjacency, cross-commit stability)
E  seed coverage: does the issue name a gold symbol?
Output: results/analysis.json
"""
import json
import pickle
import re
from collections import Counter

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from pathlib import Path

import pandas as pd

from common import DATA, OUT, issue_identifiers, load_graph, load_tasks, parse_patch, tokenize
from evaluate import rank_metrics

RNG = np.random.default_rng(0)


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def main():
    gold = json.load(open(OUT / "gold.json"))
    sig = pickle.load(open(OUT / "signals.pkl", "rb"))
    tasks = {t["instance_id"]: t for t in load_tasks()}
    res = {}

    # ---------------- A: graph stats and edge-recall audit, one graph per task (deduped)
    graphs = sorted({g["graph"] for g in gold.values()})
    per_repo = {}
    call_forms = {}
    edge_types = Counter()
    for f in sorted((DATA / "graphs").glob("*.json")):
        d = json.load(open(f, encoding="utf8"))
        edge_types.update(e.get("type", "?") for e in d.get("edges", d.get("links", [])))
    res["edge_types_all_graphs"] = dict(edge_types)
    # edge direction: is each call also stored reversed? and is the direction caller -> callee?
    n_dir = n_rev = n_und = 0
    dir_ok = dir_n = 0
    for f in sorted((DATA / "graphs").glob("*.json")):
        rg_d = load_graph(f.stem, with_emb=False)
        E = {(a, b) for a, b in rg_d.edges if a != b}
        n_dir += len(E)
        n_rev += sum((b, a) in E for a, b in E)
        n_und += len({(min(a, b), max(a, b)) for a, b in E})
        # direction check on one-way edges: does the source's body call the target's short name?
        for a, b in E:
            if (b, a) in E:
                continue
            tb = rg_d.names[b].split(".")[-1]
            ta = rg_d.names[a].split(".")[-1]
            ca = re.search(r"\b" + re.escape(tb) + r"\s*\(", rg_d.texts[a].split("\n", 1)[-1]) is not None
            cb = re.search(r"\b" + re.escape(ta) + r"\s*\(", rg_d.texts[b].split("\n", 1)[-1]) is not None
            if ca != cb:
                dir_n += 1
                dir_ok += ca
    res["edge_direction"] = {"directed_edges_no_self_loops": n_dir, "share_with_reverse_edge": n_rev / max(1, n_dir),
                             "undirected_pairs": n_und, "one_way_edges_checked": dir_n,
                             "one_way_source_calls_target": dir_ok / max(1, dir_n)}
    # self.X() calls where Class.X is a node: is there an edge? (exact resolution, independent of the audit below)
    s_tot = s_hit = 0
    for f in sorted((DATA / "graphs").glob("*.json")):
        rg_s = load_graph(f.stem, with_emb=False)
        E = set(rg_s.edges)
        for i, nm in enumerate(rg_s.names):
            par = nm.rsplit(".", 1)[0]
            for x in set(re.findall(r"\bself\.([A-Za-z_]\w*)\s*\(", rg_s.texts[i])):
                j = rg_s.idx.get(par + "." + x)
                if j is not None and j != i:
                    s_tot += 1
                    s_hit += (i, j) in E or (j, i) in E
    res["self_method_calls_exact"] = {"calls": s_tot, "with_edge_either_direction": s_hit}
    for key in graphs:
        repo = key.split("_")[0]
        rg = load_graph(key, with_emb=False)
        G = nx.Graph()
        G.add_nodes_from(range(rg.n))
        G.add_edges_from((a, b) for a, b in rg.edges if a != b)
        short = Counter(n.split(".")[-1] for n in rg.names)
        uniq = {n.split(".")[-1]: i for i, n in enumerate(rg.names) if short[n.split(".")[-1]] == 1}
        out_edges = {}
        for a, b in rg.edges:
            out_edges.setdefault(a, set()).add(b)
        exp = found = 0
        cf = call_forms.setdefault(repo, {})
        for i, txt in enumerate(rg.texts):
            body = txt.split("\n", 1)[1] if "\n" in txt else ""
            seen = set()
            for pre, c in re.findall(r"((?:\b[A-Za-z_][A-Za-z0-9_]*\.)*)\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", body):
                j = uniq.get(c)
                if j is None or j == i or len(c) <= 3 or c in seen:
                    continue
                seen.add(c)
                # call form: bare f(...), self./cls./super. method call, or other attribute call (module.f, obj.f)
                form = "bare" if not pre else ("self" if pre.split(".")[0] in ("self", "cls", "super") else "attr")
                hit = j in out_edges.get(i, ())
                exp += 1
                found += hit
                cf.setdefault(form, [0, 0])
                cf[form][0] += hit
                cf[form][1] += 1
        d = per_repo.setdefault(repo, {"graphs": 0, "nodes": [], "edges": [], "isolated": [], "edge_recall_num": 0, "edge_recall_den": 0})
        d["graphs"] += 1
        d["nodes"].append(rg.n)
        d["edges"].append(G.number_of_edges())
        d["isolated"].append(sum(1 for v in G if G.degree(v) == 0) / rg.n)
        d["edge_recall_num"] += found
        d["edge_recall_den"] += exp
    res["graph_stats"] = {
        r: {"graphs": d["graphs"], "nodes_mean": float(np.mean(d["nodes"])), "edges_mean": float(np.mean(d["edges"])),
            "avg_degree": float(2 * np.mean(d["edges"]) / np.mean(d["nodes"])), "isolated_share": float(np.mean(d["isolated"])),
            "edge_recall_unique_name_calls": d["edge_recall_num"] / max(1, d["edge_recall_den"]), "audit_calls": d["edge_recall_den"]}
        for r, d in per_repo.items()}
    res["edge_recall_by_call_form"] = {r: {f: {"recall": a / max(1, b), "calls": b} for f, (a, b) in cf.items()}
                                       for r, cf in call_forms.items()}

    # async audit: are async functions in the graphs at all? (every graph file, not only one per task)
    from retrieve import is_test_module
    n_all = n_async = 0
    comp = []
    for f in sorted((DATA / "graphs").glob("*.json")):
        rg_a = load_graph(f.stem, with_emb=False)
        n_all += rg_a.n
        n_async += sum(t.lstrip().startswith("async def") for t in rg_a.texts)
        if f.stem.startswith("fastapi_"):
            deg = Counter()
            for a, b in rg_a.edges:
                if a != b:
                    deg[a] += 1
                    deg[b] += 1
            kind = ["library" if nm.startswith("fastapi.") else "test" if is_test_module(m) else "docs/scripts"
                    for nm, m in zip(rg_a.names, rg_a.module_of)]
            iso = [k for i, k in enumerate(kind) if deg[i] == 0]
            comp.append({"library": kind.count("library"), "nodes": rg_a.n,
                         "test_docs_share": 1 - kind.count("library") / rg_a.n,
                         "library_isolated": iso.count("library"),
                         "iso_test_share": iso.count("test") / max(1, len(iso)),
                         "iso_docs_share": iso.count("docs/scripts") / max(1, len(iso))})
    fa_tasks = [i for i, g in gold.items() if g["repo"] == "fastapi"]
    hdr = sum(any("async def" in h["header"] for hs in parse_patch(tasks[i]["patch"]).values() for h in hs) for i in fa_tasks)
    hdr_or_removed = sum(any("async def" in h["header"] or any(tg == "-" and x.lstrip().startswith("async def") for tg, x in h["lines"])
                             for hs in parse_patch(tasks[i]["patch"]).values() for h in hs) for i in fa_tasks)
    res["async_audit"] = {"graphs": len(list((DATA / "graphs").glob("*.json"))), "nodes": n_all, "async_def_nodes": n_async,
                          "fastapi_tasks": len(fa_tasks), "fastapi_tasks_async_hunk_header": hdr,
                          "fastapi_tasks_async_header_or_removed_async_def": hdr_or_removed}
    med = lambda k: float(np.median([c[k] for c in comp]))
    res["fastapi_graph_composition"] = {"graphs": len(comp), "median_nodes": med("nodes"), "median_library_nodes": med("library"),
                                        "median_test_docs_share": med("test_docs_share"),
                                        "min_test_docs_share": float(min(c["test_docs_share"] for c in comp)),
                                        "max_test_docs_share": float(max(c["test_docs_share"] for c in comp)),
                                        "median_library_isolated": med("library_isolated"),
                                        "median_isolated_test_share": med("iso_test_share"),
                                        "median_isolated_docs_share": med("iso_docs_share")}

    # coverage
    n_files =sum(len(g["files"]) for g in gold.values())
    n_new = sum(len(g["new_files"]) for g in gold.values())
    n_mapped = sum(len(g["file_modules"]) for g in gold.values())
    res["coverage"] = {"tasks": len(gold), "gold_files": n_files, "new_files": n_new, "existing_files": n_files - n_new,
                       "existing_files_in_graph": n_mapped, "tasks_with_gold_nodes": sum(bool(g["gold_nodes"]) for g in gold.values()),
                       "gold_nodes_total": sum(len(g["gold_nodes"]) for g in gold.values()),
                       "tasks_multi_node": sum(len(g["gold_nodes"]) >= 2 for g in gold.values()),
                       "tasks_multi_file": sum(len(g["file_modules"]) >= 2 for g in gold.values())}

    # ---------------- B, C, E per task
    hop_gold, hop_rand, cos_gold, cos_rand, same_mod_gold, same_mod_rand = [], [], [], [], [], []
    iso_gold = []
    pair_task = []
    expand = {"bm25": [], "ppr_from_seed": [], "emb_from_seed": [], "same_module_bm25": [], "hop1_bm25": []}
    seed_cov = {"any_symbol": 0, "gold_symbol": 0, "gold_symbol_or_class": 0, "n": 0}
    cache_key, rg, G = None, None, None
    for iid, g in gold.items():
        if iid not in sig:
            continue
        rec = sig[iid]
        names = rec["names"]
        pos = {n: i for i, n in enumerate(names)}
        gn = [pos[n] for n in g["gold_nodes"] if n in pos]
        # E: seed coverage
        if gn:
            ids = issue_identifiers(tasks[iid]["problem_statement"])
            seed_cov["n"] += 1
            seed_cov["any_symbol"] += bool(rec["seeds"])
            shorts = {names[i].split(".")[-1] for i in gn}
            classes = {names[i].split(".")[-2] for i in gn if names[i].count(".") >= 2}
            seed_cov["gold_symbol"] += bool(shorts & ids)
            seed_cov["gold_symbol_or_class"] += bool((shorts | classes) & ids)
        if rec["graph"] != cache_key:
            cache_key = rec["graph"]
            rg = load_graph(cache_key)
            keep = [rg.idx[n] for n in names]
            E = rg.emb[keep]
            kpos = {o: j for j, o in enumerate(keep)}
            G = nx.Graph()
            G.add_nodes_from(range(len(keep)))
            G.add_edges_from((kpos[a], kpos[b]) for a, b in rg.edges if a in kpos and b in kpos and a != b)
        for i in gn:
            iso_gold.append(G.degree(i) == 0)
        if len(gn) < 2:
            continue
        mods = rec["mods"]
        for a in range(len(gn)):
            for b in range(a + 1, len(gn)):
                i, j = gn[a], gn[b]
                try:
                    hop_gold.append(nx.shortest_path_length(G, i, j))
                except nx.NetworkXNoPath:
                    hop_gold.append(99)
                cos_gold.append(float(E[i] @ E[j]))
                same_mod_gold.append(mods[i] == mods[j])
                r1, r2 = RNG.integers(0, len(names), 2)
                try:
                    hop_rand.append(nx.shortest_path_length(G, int(r1), int(r2)))
                except nx.NetworkXNoPath:
                    hop_rand.append(99)
                cos_rand.append(float(E[r1] @ E[r2]))
                same_mod_rand.append(mods[r1] == mods[r2])
                pair_task.append(iid)
        # C: oracle expansion — each gold node in turn is the seed; rank the others
        bm = rec["bm25_node"].astype(float)
        bmn = (bm - bm.min()) / (bm.max() - bm.min() + 1e-12)
        for s in gn:
            rest = np.zeros(len(names), bool)
            rest[[x for x in gn if x != s]] = True
            excl = lambda sc: np.where(np.arange(len(names)) == s, -np.inf, sc)
            pr = nx.pagerank(G, personalization={s: 1.0}, alpha=0.85)
            prv = np.array([pr[k] for k in range(len(names))])
            samem = np.array([mods[k] == mods[s] for k in range(len(names))], float)
            hop1 = np.zeros(len(names))
            hop1[list(G.neighbors(s))] = 1
            for name, sc in (("bm25", bmn), ("ppr_from_seed", prv), ("emb_from_seed", E @ E[s]),
                             ("same_module_bm25", samem + bmn), ("hop1_bm25", hop1 + bmn)):
                m = rank_metrics(excl(sc), rest)
                expand[name].append(dict(m, task=iid))
    hg, hr = np.array(hop_gold), np.array(hop_rand)
    pt = np.array(pair_task)

    def macro(x):
        x = np.asarray(x, dtype=float)
        return float(np.mean([x[pt == t].mean() for t in np.unique(pt)]))

    res["gold_pair_locality"] = {
        "pairs": len(hg), "tasks": int(len(np.unique(pt))), "note": "task-macro averages (each task weighs equally)",
        "gold_hop1": macro(hg == 1), "rand_hop1": macro(hr == 1),
        "gold_hop_le2": macro(hg <= 2), "rand_hop_le2": macro(hr <= 2),
        "gold_connected": macro(hg < 99), "rand_connected": macro(hr < 99),
        "gold_cos_mean": macro(cos_gold), "rand_cos_mean": macro(cos_rand),
        "gold_same_module": macro(same_mod_gold), "rand_same_module": macro(same_mod_rand),
        "gold_nodes_isolated_share": float(np.mean(iso_gold)),
    }
    def macro_exp(v, m):
        tasks_ = sorted({x["task"] for x in v})
        return float(np.mean([np.mean([x[m] for x in v if x["task"] == t]) for t in tasks_]))

    res["oracle_expansion"] = {k: {m: macro_exp(v, m) for m in ("mrr", "hit@1", "hit@5", "rec@5")}
                               | {"seeds": len(v), "tasks": len({x["task"] for x in v}), "note": "task-macro"}
                               for k, v in expand.items()}
    # bootstrap CIs over tasks (task-macro), and paired differences between expansion rules
    exp_tasks = sorted({x["task"] for x in expand["bm25"]})
    per_t = {k: np.array([np.mean([x["hit@5"] for x in v if x["task"] == t]) for t in exp_tasks]) for k, v in expand.items()}
    bs_idx = RNG.integers(0, len(exp_tasks), size=(5000, len(exp_tasks)))
    for k, v in per_t.items():
        lo, hi = np.percentile(v[bs_idx].mean(axis=1), [2.5, 97.5])
        res["oracle_expansion"][k]["hit@5_lo"], res["oracle_expansion"][k]["hit@5_hi"] = float(lo), float(hi)
    res["oracle_expansion_paired"] = {}
    for a, b in (("hop1_bm25", "bm25"), ("ppr_from_seed", "bm25"), ("same_module_bm25", "bm25"),
                 ("same_module_bm25", "hop1_bm25"), ("emb_from_seed", "bm25")):
        d = per_t[a] - per_t[b]
        bs = d[bs_idx].mean(axis=1)
        res["oracle_expansion_paired"][f"{a}-{b}"] = {"delta": float(d.mean()), "lo": float(np.percentile(bs, 2.5)),
                                                       "hi": float(np.percentile(bs, 97.5)), "p_le0": float((bs <= 0).mean())}
    res["seed_coverage"] = seed_cov
    # label rule counts
    rules = Counter(r for g in gold.values() for r in g.get("gold_node_rule", {}).values())
    res["gold_node_rules"] = dict(rules)
    res["gold_node_ambiguous"] = {"nodes": sum(len(g.get("gold_node_ambiguous", [])) for g in gold.values()),
                                  "tasks": sum(bool(g.get("gold_node_ambiguous")) for g in gold.values())}
    # hand check (manual judgement, recorded in label_handcheck.csv): 30 tasks drawn with seed 2026
    hc_path = Path(__file__).with_name("label_handcheck.csv")
    if hc_path.exists():
        hc = pd.read_csv(hc_path)
        ks = sorted(k for k in gold if gold[k]["gold_nodes"])
        sample = sorted(np.random.default_rng(2026).choice(ks, 30, replace=False))
        j = hc[hc.verdict != "not_judged"]
        ctx = sum(sum(r == "context" for r in gold[t]["gold_node_rule"].values()) for t in j.task)
        rem = sum(sum(r == "removed" for r in gold[t]["gold_node_rule"].values()) for t in j.task)
        wrong = int(j.wrong_nodes.sum())  # every wrong label in the check came from the context rule
        res["label_handcheck"] = {"sample_matches_seed": sorted(hc.task) == sample, "judged_tasks": len(j),
                                  "exact_tasks": int((j.verdict == "exact").sum()), "gold_nodes": int(j.gold_nodes.sum()),
                                  "wrong_nodes": wrong, "precision": 1 - wrong / j.gold_nodes.sum(),
                                  "removed_rule_nodes": rem, "context_rule_nodes": ctx,
                                  "context_rule_precision": 1 - wrong / max(1, ctx),
                                  "missed_sync_functions": int(j.missed_sync_functions.sum())}

    # ---------------- D: what do the embeddings encode? one graph per repo (largest task count)
    probe = {}
    rep_graph = {}
    for g in gold.values():
        rep_graph.setdefault(g["repo"], Counter())[g["graph"]] += 1
    for repo, cnt in rep_graph.items():
        key = cnt.most_common(1)[0][0]
        rg = load_graph(key)
        n = rg.n
        has = np.linalg.norm(rg.emb, axis=1) > 0
        toks = [set(tokenize(t)) for t in rg.texts]
        ntoks = [set(tokenize(x.split(".")[-1])) for x in rg.names]
        adj = set()
        for a, b in rg.edges:
            adj.add((a, b)); adj.add((b, a))
        pairs = RNG.integers(0, n, size=(6000, 2))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        cos = np.array([rg.emb[a] @ rg.emb[b] for a, b in pairs])
        tj = np.array([jacc(toks[a], toks[b]) for a, b in pairs])
        nj = np.array([jacc(ntoks[a], ntoks[b]) for a, b in pairs])
        sm = np.array([rg.module_of[a] == rg.module_of[b] for a, b in pairs])
        ln = np.array([abs(np.log1p(len(rg.texts[a])) - np.log1p(len(rg.texts[b]))) for a, b in pairs])
        edge_cos = [float(rg.emb[a] @ rg.emb[b]) for a, b in list(rg.edges)[:3000] if a != b]
        # nearest neighbour agreement
        sub = RNG.choice(np.where(has)[0], size=min(400, has.sum()), replace=False)
        S = rg.emb[sub] @ rg.emb.T
        S[np.arange(len(sub)), sub] = -9
        nn = S.argmax(axis=1)
        nn_same_mod = float(np.mean([rg.module_of[a] == rg.module_of[b] for a, b in zip(sub, nn)]))
        nn_tj = float(np.mean([jacc(toks[a], toks[b]) for a, b in zip(sub, nn)]))
        # --- controls a graph-ML reader will ask for
        # (1) centred cosine (undo the narrow cone) for random / same-module / call-edge pairs
        Ec = rg.emb - rg.emb[has].mean(axis=0, keepdims=True)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        ep = np.array([(a, b) for a, b in list(rg.edges)[:3000] if a != b and has[a] and has[b]])
        ccos_rand = np.array([Ec[a] @ Ec[b] for a, b in pairs])
        ccos_edge = np.array([Ec[a] @ Ec[b] for a, b in ep])
        # (2) text-matched control: non-edge pairs with the same source-token Jaccard as call-edge pairs
        pool = RNG.integers(0, n, size=(60000, 2))
        pool = pool[(pool[:, 0] != pool[:, 1]) & has[pool[:, 0]] & has[pool[:, 1]]]
        pool = np.array([p for p in pool if (int(p[0]), int(p[1])) not in adj])
        pj = np.array([jacc(toks[a], toks[b]) for a, b in pool])
        ej = np.array([jacc(toks[a], toks[b]) for a, b in ep])
        bins = np.quantile(ej, np.linspace(0, 1, 11))
        bins[0], bins[-1] = -1, 2
        eb, pb = np.digitize(ej, bins), np.digitize(pj, bins)
        m_edge, m_ctrl, m_edge_c, m_ctrl_c = [], [], [], []
        for k in np.unique(eb):
            ei, pi = np.where(eb == k)[0], np.where(pb == k)[0]
            if len(pi) < 5:
                continue
            m_edge.append(np.mean([rg.emb[a] @ rg.emb[b] for a, b in ep[ei]]))
            m_ctrl.append(np.mean([rg.emb[a] @ rg.emb[b] for a, b in pool[pi]]))
            m_edge_c.append(np.mean([Ec[a] @ Ec[b] for a, b in ep[ei]]))
            m_ctrl_c.append(np.mean([Ec[a] @ Ec[b] for a, b in pool[pi]]))
        # (3) rank of a node's call partner among all nodes by cosine (percentile; 100 = most similar)
        sub_e = ep[RNG.choice(len(ep), size=min(500, len(ep)), replace=False)]
        pct = []
        for a, b in sub_e:
            sims = rg.emb[has] @ rg.emb[a]
            pct.append(100.0 * (sims < rg.emb[b] @ rg.emb[a]).mean())
        # (4) do isolated nodes' embeddings track their text better than connected ones?
        G0 = np.zeros(n, int)
        for a, b in rg.edges:
            if a != b:
                G0[a] += 1
                G0[b] += 1
        iso_idx, con_idx = np.where(has & (G0 == 0))[0], np.where(has & (G0 > 0))[0]

        def text_track(idx):
            if len(idx) < 50:
                return None
            pr = RNG.choice(idx, size=(4000, 2))
            pr = pr[pr[:, 0] != pr[:, 1]]
            c = np.array([rg.emb[a] @ rg.emb[b] for a, b in pr])
            j = np.array([jacc(toks[a], toks[b]) for a, b in pr])
            s2 = RNG.choice(idx, size=min(300, len(idx)), replace=False)
            S2 = rg.emb[s2] @ rg.emb[idx].T
            S2[np.arange(len(s2)), np.searchsorted(idx, s2)] = -9
            nn2 = idx[S2.argmax(axis=1)]
            return {"n": int(len(idx)), "spearman_cos_vs_text_jaccard": float(spearmanr(c, j).correlation),
                    "nn_text_jaccard": float(np.mean([jacc(toks[a], toks[b]) for a, b in zip(s2, nn2)])),
                    "rand_text_jaccard": float(j.mean())}

        controls = {
            "centred_cos_random": float(ccos_rand.mean()), "centred_cos_call_edge": float(ccos_edge.mean()),
            "centred_cos_same_module": float(ccos_rand[sm].mean()),
            "text_matched_cos_call_edge": float(np.mean(m_edge)), "text_matched_cos_non_edge": float(np.mean(m_ctrl)),
            "text_matched_centred_cos_call_edge": float(np.mean(m_edge_c)), "text_matched_centred_cos_non_edge": float(np.mean(m_ctrl_c)),
            "text_matched_bins": len(m_edge), "edge_pairs": int(len(ep)),
            "call_partner_cos_percentile_median": float(np.median(pct)),
            "call_partner_in_top1pct": float(np.mean(np.array(pct) >= 99)),
            "isolated_nodes": text_track(iso_idx), "connected_nodes": text_track(con_idx),
        }
        probe[repo] = {
            "controls": controls,
            "graph": key, "nodes": n, "emb_coverage": float(has.mean()),
            "spearman_cos_vs_text_jaccard": float(spearmanr(cos, tj).correlation),
            "spearman_cos_vs_name_jaccard": float(spearmanr(cos, nj).correlation),
            "spearman_cos_vs_len_gap": float(spearmanr(cos, ln).correlation),
            "cos_same_module": float(cos[sm].mean()), "cos_diff_module": float(cos[~sm].mean()),
            "cos_call_edge": float(np.mean(edge_cos)), "cos_random": float(cos.mean()),
            "nn_same_module": nn_same_mod, "nn_text_jaccard": nn_tj, "rand_text_jaccard": float(tj.mean()),
        }
    # cross-commit stability: identical (name, text) in two fastapi commits -> identical vector?
    fa = sorted(rep_graph["fastapi"].keys())
    g1, g2 = load_graph(fa[0]), load_graph(fa[-1])
    same_txt, diffs = 0, []
    for nm, i in g1.idx.items():
        j = g2.idx.get(nm)
        if j is not None and g1.texts[i] == g2.texts[j] and np.linalg.norm(g1.emb[i]) > 0 and np.linalg.norm(g2.emb[j]) > 0:
            same_txt += 1
            diffs.append(float(g1.emb[i] @ g2.emb[j]))
    probe["cross_commit"] = {"pairs_identical_text": same_txt, "cos_mean": float(np.mean(diffs)),
                             "share_cos_gt_0.999": float(np.mean(np.array(diffs) > 0.999))}
    res["embedding_probe"] = probe
    json.dump(res, open(OUT / "analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
