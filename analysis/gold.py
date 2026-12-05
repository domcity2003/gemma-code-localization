"""Build gold localization labels from each task's reference patch.

File level : every file the reference patch touches (non-test, since tests live in test_patch).
Node level : graph nodes (functions / methods / classes) whose source text contains a line the
             patch removes or edits; for pure insertions, the old-side context lines that bracket
             the insertion point. Among the nodes of the file's module that contain the line, keep
             the innermost ones (a method beats its enclosing class); if several unrelated nodes remain,
             take the one containing the most of the hunk's old-side lines, then the shortest.
             Each gold node records its rule ("removed" / "context"); ambiguous picks are flagged.
Output: results/gold.json
"""
import json
import sys

from common import OUT, graph_key, load_graph, load_tasks, parse_patch, path_to_modules


def norm(s):
    return " ".join(s.split())


def touched_old_lines(hunk):
    """Return (lines, rule): removed lines ("removed"), or for pure insertions the bracketing context ("context")."""
    lines = hunk["lines"]
    removed = [t for tag, t in lines if tag == "-"]
    if removed:
        return removed, "removed"
    # pure insertion: context lines adjacent to each '+' run
    out = []
    for i, (tag, t) in enumerate(lines):
        if tag == "+":
            continue
        nxt = lines[i + 1][0] if i + 1 < len(lines) else None
        prv = lines[i - 1][0] if i > 0 else None
        if nxt == "+" or prv == "+":
            out.append(t)
    return out, "context"


def main():
    tasks = load_tasks()
    gold = {}
    stats = {"tasks": 0, "files": 0, "py_files": 0, "new_files": 0, "file_in_graph": 0, "tasks_with_nodes": 0}
    cache = {}
    for t in tasks:
        key = graph_key(t)
        try:
            rg = cache.get(key) or load_graph(key, with_emb=False)
        except FileNotFoundError:
            print("missing graph", key, file=sys.stderr)
            continue
        cache = {key: rg}
        files = parse_patch(t["patch"])
        modset = set(rg.module_of)
        g_files, g_mods, g_nodes = [], {}, {}
        ambiguous = set()
        new_files = []
        for path, hunks in files.items():
            g_files.append(path)
            if all(h["old_start"] == 0 for h in hunks):
                new_files.append(path)
                continue
            mod = next((m for m in path_to_modules(path) if m in modset), None)
            if mod is None:
                continue
            g_mods[path] = mod
            cand = [i for i, m in enumerate(rg.module_of) if m == mod]
            cand_txt = {i: [norm(x) for x in rg.texts[i].splitlines()] for i in cand}
            cand_set = {i: set(v) for i, v in cand_txt.items()}
            for h in hunks:
                lines, rule = touched_old_lines(h)
                # every old-side line of the hunk (context + removed) helps decide WHICH node a line belongs to
                hunk_old = {norm(t) for tag, t in h["lines"] if tag != "+" and len(norm(t)) >= 6}
                for line in lines:
                    nl = norm(line)
                    if len(nl) < 6:
                        continue
                    hits = [i for i in cand if nl in cand_txt[i]]
                    if not hits:
                        continue
                    # innermost nodes only: drop any node whose text contains another hit's text (class > method)
                    inner = [i for i in hits if not any(j != i and len(rg.texts[j]) < len(rg.texts[i])
                                                        and rg.texts[j] in rg.texts[i] for j in hits)]
                    # several unrelated innermost nodes share the line (e.g. "def __repr__(self):"):
                    # pick the one containing most of the hunk's old-side lines, then the shortest
                    i = max(inner, key=lambda i: (sum(x in cand_set[i] for x in hunk_old), -len(rg.texts[i])))
                    if len(inner) > 1:
                        ambiguous.add(i)
                    if g_nodes.get(i) != "removed":
                        g_nodes[i] = rule
        stats["tasks"] += 1
        stats["files"] += len(g_files)
        stats["py_files"] += sum(p.endswith(".py") for p in g_files)
        stats["new_files"] += len(new_files)
        stats["file_in_graph"] += len(g_mods)
        stats["tasks_with_nodes"] += bool(g_nodes)
        gold[t["instance_id"]] = {
            "repo": key.split("_")[0],
            "graph": key,
            "files": g_files,
            "new_files": new_files,
            "file_modules": g_mods,
            "gold_modules": sorted(set(g_mods.values())),
            "gold_nodes": sorted(rg.names[i] for i in g_nodes),
            "gold_node_rule": {rg.names[i]: r for i, r in sorted(g_nodes.items())},
            "gold_node_ambiguous": sorted(rg.names[i] for i in ambiguous if i in g_nodes),
        }
    json.dump(gold, open(OUT / "gold.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
