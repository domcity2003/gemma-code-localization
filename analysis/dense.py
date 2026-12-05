"""Add two comparison signals to results/signals.pkl:

  dense_<model>   cosine(issue, node) with an off-the-shelf small text embedder run on CPU
                  (node text = dotted name + first 1,500 chars of source)
  embc_prf_3      provided embeddings, mean-centred per graph ("all-but-the-mean"), PRF from top-3 BM25
  embc_sym        provided embeddings, mean-centred, max cosine to symbol seeds
"""
import hashlib
import pickle
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from common import OUT, load_graph, load_tasks

MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
}


def node_str(name, text):
    return name + "\n" + text[:1500]


def main():
    sig = pickle.load(open(OUT / "signals.pkl", "rb"))
    tasks = {t["instance_id"]: t for t in load_tasks()}
    keys = sorted({r["graph"] for r in sig.values()})
    graphs = {k: load_graph(k) for k in keys}
    uniq = {}
    for rg in graphs.values():
        for n, t in zip(rg.names, rg.texts):
            s = node_str(n, t)
            uniq.setdefault(hashlib.md5(s.encode()).hexdigest(), s)
    hs = list(uniq)
    for tag, (mname, qpref) in MODELS.items():
        model = SentenceTransformer(mname, device="cpu")
        model.max_seq_length = 256
        V = model.encode([uniq[h] for h in hs], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        vec = dict(zip(hs, V))
        for iid, rec in sig.items():
            rg = graphs[rec["graph"]]
            M = np.stack([vec[hashlib.md5(node_str(n, rg.texts[rg.idx[n]]).encode()).hexdigest()] for n in rec["names"]])
            q = model.encode([qpref + tasks[iid]["problem_statement"][:4000]], normalize_embeddings=True)[0]
            rec[f"dense_{tag}"] = (M @ q).astype(np.float32)
        print("done", tag, file=sys.stderr)
    for iid, rec in sig.items():
        rg = graphs[rec["graph"]]
        E = rg.emb[[rg.idx[n] for n in rec["names"]]]
        Ec = E - E.mean(axis=0, keepdims=True)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        top = np.argsort(-rec["bm25_node"])[:3]
        c = Ec[top].mean(axis=0)
        c /= np.linalg.norm(c) + 1e-9
        rec["embc_prf_3"] = (Ec @ c).astype(np.float32)
        rec["embc_sym"] = ((Ec @ Ec[rec["seeds"]].T).max(axis=1).astype(np.float32) if rec["seeds"]
                           else np.full(len(rec["names"]), -np.inf, dtype=np.float32))
    pickle.dump(sig, open(OUT / "signals.pkl", "wb"))


if __name__ == "__main__":
    main()
