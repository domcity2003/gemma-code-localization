"""Give the graph and the provided embeddings a fair chance on top of a GOOD text signal (needs dense.py first).

Adds to results/signals.pkl:
  ppr_bge_10     personalized PageRank on the undirected call graph, restart on the bge top-10 nodes
  bge_prop       one-step feature propagation of minmax(bge) scores: mean over call-graph neighbours
                 (the propagation term of APPNP / label propagation; nodes without neighbours get 0)
  emb_prf_bge3   provided embeddings: cosine to the centroid of the bge top-3 nodes (PRF from a good seed)
  embc_prf_bge3  same with mean-centred provided embeddings
evaluate.py fuses each of these on top of BM25 + bge with a held-out weight.
"""
import pickle

import networkx as nx
import numpy as np

from common import OUT, load_graph
from retrieve import ppr


def mm(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def main():
    sig = pickle.load(open(OUT / "signals.pkl", "rb"))
    cache_key = None
    for iid, rec in sorted(sig.items(), key=lambda kv: kv[1]["graph"]):
        if rec["graph"] != cache_key:
            cache_key = rec["graph"]
            rg = load_graph(cache_key)
            keep = [rg.idx[n] for n in rec["names"]]
            kpos = {o: j for j, o in enumerate(keep)}
            G = nx.Graph()
            G.add_nodes_from(range(len(keep)))
            G.add_edges_from((kpos[a], kpos[b]) for a, b in rg.edges if a in kpos and b in kpos and a != b)
            A = nx.to_scipy_sparse_array(G, nodelist=range(len(keep)), format="csr", dtype=np.float64)
            deg = np.asarray(A.sum(axis=1)).ravel()
            E = rg.emb[keep]
            Ec = E - E.mean(axis=0, keepdims=True)
            Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        s = mm(rec["dense_bge"])
        order = np.argsort(-s)
        rec["ppr_bge_10"] = ppr(G, list(range(len(keep))), {int(j): float(max(s[j], 1e-6)) for j in order[:10]}).astype(np.float32)
        rec["bge_prop"] = np.where(deg > 0, (A @ s) / np.maximum(deg, 1), 0.0).astype(np.float32)
        for tag, M in (("emb_prf_bge3", E), ("embc_prf_bge3", Ec)):
            c = M[order[:3]].mean(axis=0)
            c /= np.linalg.norm(c) + 1e-9
            rec[tag] = (M @ c).astype(np.float32)
    pickle.dump(sig, open(OUT / "signals.pkl", "wb"))
    print("graphprop: added ppr_bge_10, bge_prop, emb_prf_bge3, embc_prf_bge3 for", len(sig), "tasks")


if __name__ == "__main__":
    main()
