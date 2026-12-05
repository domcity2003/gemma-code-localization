"""Compute per-task candidate scores for every retrieval signal.

Signals (all from the issue text alone; hints_text is not used):
  bm25_node    BM25 over graph nodes (name tokens x2 + source text)
  bm25_file    BM25 over modules (all node text in the module + module path)
  symbol       nodes whose short name is an identifier mentioned in the issue
  emb_sym      max cosine to the symbol seeds (what search_similar_code does offline)
  emb_prf_m    cosine to the centroid of the top-m BM25 nodes (embedding pseudo-relevance feedback)
  ppr_m        personalized PageRank on the undirected call graph, restart on the top-m BM25 nodes
  ppr_sym      personalized PageRank restarting on the symbol seeds
Output: results/signals.pkl  {instance_id: {...arrays over candidate nodes...}}
"""
import json
import pickle

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

from common import OUT, issue_identifiers, load_graph, load_tasks, split_ident, tokenize

PRF_M = (3, 5, 10)
PPR_M = (3, 5, 10)


def is_test_module(mod: str):
    parts = mod.split(".")
    return any(p in ("tests", "test", "testing") or p.startswith("test_") or p.endswith("_test") for p in parts)


def node_doc(name, text):
    short = name.split(".")[-1]
    mod_toks = []
    for p in name.split("."):
        mod_toks += split_ident(p)
    return tokenize(short) * 2 + mod_toks + tokenize(text)


def ppr(G, nodes, seeds_w):
    if not seeds_w:
        return np.zeros(len(nodes))
    pers = {n: w for n, w in seeds_w.items()}
    pr = nx.pagerank(G, alpha=0.85, personalization=pers, max_iter=200, tol=1e-8)
    return np.array([pr.get(n, 0.0) for n in nodes])


def main():
    tasks = load_tasks()
    gold = json.load(open(OUT / "gold.json"))
    by_graph = {}
    for t in tasks:
        if t["instance_id"] in gold:
            by_graph.setdefault(gold[t["instance_id"]]["graph"], []).append(t)
    sig = {}
    for gi, (key, ts) in enumerate(sorted(by_graph.items())):
        rg = load_graph(key)
        keep = [i for i in range(rg.n) if not is_test_module(rg.module_of[i])]
        names = [rg.names[i] for i in keep]
        mods = [rg.module_of[i] for i in keep]
        E = rg.emb[keep]
        has_emb = np.linalg.norm(E, axis=1) > 0
        docs = [node_doc(rg.names[i], rg.texts[i]) for i in keep]
        bm_n = BM25Okapi(docs)
        modlist = sorted(set(mods))
        mpos = {m: j for j, m in enumerate(modlist)}
        mdocs = [[] for _ in modlist]
        for d, m in zip(docs, mods):
            mdocs[mpos[m]] += d
        for j, m in enumerate(modlist):
            for p in m.split("."):
                mdocs[j] += split_ident(p) * 2
        bm_f = BM25Okapi(mdocs)
        # undirected simple call graph over kept nodes
        kpos = {orig: j for j, orig in enumerate(keep)}
        G = nx.Graph()
        G.add_nodes_from(range(len(keep)))
        G.add_edges_from((kpos[a], kpos[b]) for a, b in rg.edges if a in kpos and b in kpos and a != b)
        short_index = {}
        for j, nm in enumerate(names):
            short_index.setdefault(nm.split(".")[-1], []).append(j)
        for t in ts:
            q = tokenize(t["problem_statement"])
            s_node = bm_n.get_scores(q)
            s_file = bm_f.get_scores(q)
            ids = issue_identifiers(t["problem_statement"])
            seeds = sorted({j for i in ids for j in short_index.get(i, [])})
            rec = {
                "graph": key,
                "names": names,
                "mods": mods,
                "modlist": modlist,
                "bm25_node": s_node.astype(np.float32),
                "bm25_file": s_file.astype(np.float32),
                "seeds": seeds,
                "n_ids": len(ids),
                "has_emb": has_emb,
            }
            sym = np.full(len(keep), -np.inf, dtype=np.float32)
            sym[seeds] = s_node[seeds]  # symbol hits, ordered among themselves by BM25
            rec["symbol"] = sym
            if seeds:
                rec["emb_sym"] = (E @ E[seeds].T).max(axis=1).astype(np.float32)
            else:
                rec["emb_sym"] = np.full(len(keep), -np.inf, dtype=np.float32)
            order = np.argsort(-s_node)
            for m in PRF_M:
                top = order[:m]
                c = E[top].mean(axis=0)
                c /= np.linalg.norm(c) + 1e-9
                rec[f"emb_prf_{m}"] = (E @ c).astype(np.float32)
            for m in PPR_M:
                top = order[:m]
                w = {int(j): float(max(s_node[j], 1e-6)) for j in top}
                rec[f"ppr_{m}"] = ppr(G, list(range(len(keep))), w).astype(np.float32)
            rec["ppr_sym"] = ppr(G, list(range(len(keep))), {j: 1.0 for j in seeds}).astype(np.float32)
            rec["degree"] = np.array([G.degree(j) for j in range(len(keep))], dtype=np.int32)
            sig[t["instance_id"]] = rec
        print(f"[{gi+1}/{len(by_graph)}] {key}: {len(keep)} nodes, {G.number_of_edges()} edges, {len(ts)} tasks", flush=True)
    pickle.dump(sig, open(OUT / "signals.pkl", "wb"))


if __name__ == "__main__":
    main()
