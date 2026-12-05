"""G4Loc scorer: score your own localizer against the G4Loc gold labels.

Predictions: JSON {instance_id: {"files": [path, ...], "nodes": [dotted.node.name, ...]}}, each list ranked best first.
Either key may be omitted. Files are repo paths as in the patch (e.g. "fastapi/routing.py") or dotted graph modules
("fastapi.routing"); nodes are graph node names.

    python g4loc_score.py gold.json predictions.json [--strict]

Tasks with no rankable gold (new files only / no gold node) are skipped, so n matches the paper (124 file, 114 node).
--strict keeps only gold nodes from the "removed" rule (labels from pure insertions are less precise, see README).
Prints Hit@1/5/10 and MRR per level, overall and per repository.
"""
import json
import sys
from collections import defaultdict


def metrics(ranked, gold, ks=(1, 5, 10)):
    first = next((i for i, x in enumerate(ranked) if x in gold), None)
    out = {"mrr": 0.0 if first is None else 1.0 / (first + 1)}
    for k in ks:
        out[f"hit@{k}"] = float(first is not None and first < k)
    return out


def main(gold_path, pred_path, strict=False):
    gold = json.load(open(gold_path, encoding="utf8"))
    pred = json.load(open(pred_path, encoding="utf8"))
    rows = defaultdict(list)
    for iid, g in gold.items():
        p = pred.get(iid, {})
        # existing files that map to the graph; a prediction may name the path or the dotted module
        gf = set(g["file_modules"]) | set(g["file_modules"].values())
        gn = {n for n, r in g.get("gold_node_rule", {}).items() if r == "removed"} if strict else set(g["gold_nodes"])
        if gf:
            m = metrics(p.get("files", []), gf)
            rows[("file", "all")].append(m)
            rows[("file", g["repo"])].append(m)
        if gn:
            m = metrics(p.get("nodes", []), gn)
            rows[("node", "all")].append(m)
            rows[("node", g["repo"])].append(m)
    for (level, repo), ms in sorted(rows.items()):
        avg = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}
        print(f"{level:4s} {repo:9s} n={len(ms):3d}  " + "  ".join(f"{k}={v:.3f}" for k, v in avg.items()))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], strict="--strict" in sys.argv)
