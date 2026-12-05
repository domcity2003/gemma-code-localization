"""Paper figures (static PNG). Palette: validated default categorical slots 1-3."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

# (method key, label); None = group separator
ROWS = [
    ("random", "Random node scores"),
    ("symbol", "Symbol match (issue names a node)"),
    ("emb_sym", "Provided emb., symbol-seeded (= search_similar_code)"),
    ("emb_prf_3", "Provided emb., BM25 top-3 seeded"),
    ("ppr_10", "Call-graph PageRank from BM25 top-10"),
    None,
    ("bm25", "BM25 on issue text"),
    ("bm25+emb_prf_10", "BM25 + provided emb. (top-10)"),
    ("bm25+embc_prf_3", "BM25 + provided emb. (centred)"),
    ("bm25+ppr_sym", "BM25 + PageRank (symbol-seeded)"),
    None,
    ("dense_bge", "bge-small alone (text embedder, CPU)"),
    ("bm25+dense_bge", "BM25 + bge-small"),
    ("bm25+dense_minilm", "BM25 + MiniLM"),
    None,
    ("bm25+dense_bge+ppr_bge_10", "BM25 + bge + PageRank from bge top-10"),
    ("bm25+dense_bge+bge_prop", "BM25 + bge + bge scores propagated on graph"),
    ("bm25+dense_bge+embc_prf_3", "BM25 + bge + provided emb. (centred)"),
]


def style(ax, axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_main():
    tab = pd.read_csv(OUT / "main_table.csv")
    have = set(tab.method)
    ypos, labels, keys, seps = [], [], [], []
    y = 0.0
    for r in ROWS:
        if r is None:
            seps.append(y - 0.5 + 0.25)
            y += 0.5
            continue
        if r[0] in have:
            ypos.append(y)
            labels.append(r[1])
            keys.append(r[0])
            y += 1
    ypos = np.array(ypos)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    h = 0.36
    for level, col, off in (("file", BLUE, -h / 2 - 0.01), ("node", ORANGE, h / 2 + 0.01)):
        d = tab[tab.level == level].set_index("method").loc[keys]
        ax.barh(ypos + off, d["hit@5"], height=h, color=col, label=f"{level}-level", edgecolor="#fcfcfb", lw=0.6)
        ax.errorbar(d["hit@5"], ypos + off, xerr=[d["hit@5"] - d["hit@5_lo"], d["hit@5_hi"] - d["hit@5"]],
                    fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
        for yy, v, hi in zip(ypos + off, d["hit@5"], d["hit@5_hi"]):
            ax.text(hi + 0.012, yy, f"{v:.2f}", va="center", fontsize=7, color=INK2)
        b = tab[(tab.level == level) & (tab.method == "bm25")]["hit@5"].iloc[0]
        ax.axvline(b, color=col, lw=0.9, ls=(0, (3, 3)), alpha=0.8)
    for s in seps:
        ax.axhline(s, color=GRID, lw=1.0)
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Hit@5 with 95% bootstrap CI\n(dashed lines: BM25)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.3, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_hit5.png", dpi=220)


def fig_probe():
    a = json.load(open(OUT / "analysis.json"))["embedding_probe"]
    repos = [r for r in ("fastapi", "rich", "requests") if r in a]
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    x = np.arange(len(repos))
    w = 0.26
    series = (("centred_cos_random", "random pair", BLUE),
              ("text_matched_centred_cos_non_edge", "no call edge, same text overlap as call pairs", ORANGE),
              ("text_matched_centred_cos_call_edge", "joined by a call edge", AQUA))
    for i, (k, lab, col) in enumerate(series):
        v = [a[r]["controls"][k] for r in repos]
        ax.bar(x + (i - 1) * (w + 0.02), v, width=w, color=col, label=lab, edgecolor="#fcfcfb", lw=0.6)
        for xx, vv in zip(x + (i - 1) * (w + 0.02), v):
            ax.text(xx, vv + 0.02, f"{vv:.2f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, repos)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean centred cosine,\nprovided embeddings")
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_embedding_probe.png", dpi=220)


def fig_expand():
    a = json.load(open(OUT / "analysis.json"))["oracle_expansion"]
    lab = {"emb_from_seed": "Provided embedding nearest to the known location", "ppr_from_seed": "Call-graph PageRank from the known location",
           "hop1_bm25": "BM25, call-graph neighbours first", "bm25": "BM25 on issue text", "same_module_bm25": "BM25, same file first"}
    keys = sorted(lab, key=lambda k: a[k]["hit@5"])
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    v = np.array([a[k]["hit@5"] for k in keys])
    lo = np.array([a[k]["hit@5_lo"] for k in keys])
    hi = np.array([a[k]["hit@5_hi"] for k in keys])
    ax.barh(range(len(keys)), v, color=BLUE, height=0.55)
    ax.errorbar(v, range(len(keys)), xerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    for i, (val, h_) in enumerate(zip(v, hi)):
        ax.text(h_ + 0.012, i, f"{val:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(keys)), [lab[k] for k in keys])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Hit@5 for the other true locations (95% CI)\n"
                  f"{a['bm25']['tasks']} multi-location fixes, task-averaged")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_expansion.png", dpi=220)


if __name__ == "__main__":
    fig_main()
    fig_probe()
    fig_expand()
