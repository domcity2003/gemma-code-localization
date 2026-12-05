"""Print Table 1 of the paper as markdown, straight from results/main_table.csv (avoids hand-rounding errors)."""
import pandas as pd

from common import OUT

ROWS = [("random", "Random node scores"), ("symbol", "Symbol match"),
        ("emb_sym", "Provided emb., symbol-seeded (= tool)"), ("emb_prf_3", "Provided emb., BM25 top-3 seeded"),
        ("ppr_10", "Call-graph PageRank (BM25 top-10)"), ("bm25", "**BM25**"),
        ("bm25+emb_prf_10", "BM25 + provided emb. (top-10)"), ("bm25+embc_prf_3", "BM25 + provided emb. (centred)"),
        ("bm25+ppr_sym", "BM25 + PageRank (symbol-seeded)"), ("dense_bge", "bge-small alone"),
        ("bm25+dense_bge", "**BM25 + bge-small**"), ("bm25+dense_minilm", "BM25 + MiniLM"),
        ("bm25+dense_bge+ppr_bge_10", "BM25 + bge + PageRank (bge top-10)"),
        ("bm25+dense_bge+bge_prop", "BM25 + bge + propagated bge scores"),
        ("bm25+dense_bge+embc_prf_3", "BM25 + bge + provided emb. (centred)")]


def main():
    t = pd.read_csv(OUT / "main_table.csv").set_index(["method", "level"])
    print("| Method | File MRR | File Hit@1 | File Hit@5 | Node MRR | Node Hit@5 | Node Hit@10 |")
    print("|---|---|---|---|---|---|---|")
    for m, lab in ROWS:
        f, n = t.loc[(m, "file")], t.loc[(m, "node")]
        v = [f.mrr, f["hit@1"], f["hit@5"], n.mrr, n["hit@5"], n["hit@10"]]
        print(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in v) + " |")


if __name__ == "__main__":
    main()
