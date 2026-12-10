# Gemma code localization

When a coding agent gets a GitHub issue, its first job is to find the files worth opening. I compared plain-text retrieval, a small CPU text embedder and the benchmark’s call graphs across 129 issues from four Python projects.

**Text retrieval delivered the largest gain.** In the held-out study, adding bge-small to BM25 raised file Hit@5 from 68.5% to 82.3% (95% CI for the gain: 6 to 22 percentage points). Adding any tested graph signal to that text baseline moved Hit@5 by −1.6 to +0.8 percentage points. The study measured localization. The patch solve-rate impact of the stronger retrieval remains untested.

**Competition result:** silver medal in the Google Gemma 4 Developer Agent Competition on Kaggle: rank 326 of 7,142 teams (top 4.6%), private leaderboard score 0.17. The competition ended 2026-12-02.

[Run the offline scorer](#try-the-scorer) · [Inspect the benchmark table](results/main_table.csv) · [Read the graph audit](#why-the-graph-tools-fall-short)

![File and function Hit@5 by retrieval method, with 95% bootstrap intervals](results/fig1_hit5.png)

## Try the scorer

From the repo root, score two sets of checked-in predictions with Python. The demo uses the standard library and needs no network, model download or benchmark inputs.

```bash
python release/g4loc_score.py release/gold.json release/predictions_bm25.json
python release/g4loc_score.py release/gold.json release/predictions_bm25_bge.json
```

In the `file all` row, the two prediction files score **0.685** and **0.815** on Hit@5 across 124 eligible tasks. The table below reports the held-out study result of **0.823** for the hybrid method.

## Benchmark results

No graph or provided-embedding signal significantly beats BM25 on the issue text. About a dozen retrieval signals were fused with BM25 and held out by repository (fusion weights tuned on the other repositories). Added on top of BM25 plus a text embedder, every graph signal moved file Hit@5 by between -1.6 and +0.8 points.

The text embedder is what mattered: BM25 plus bge-small lifts file Hit@5 from 0.685 to 0.823, +14 points (95% CI [+6, +22]), and file MRR by +0.12 [+0.06, +0.19]. The MRR gain survives a Bonferroni correction over all 190 paired tests.

| Method | File MRR | File Hit@5 | Node MRR | Node Hit@5 |
|---|---|---|---|---|
| Random node scores | 0.15 | 0.21 | 0.02 | 0.02 |
| Provided embeddings, symbol-seeded (what the tool does) | 0.28 | 0.34 | 0.13 | 0.21 |
| Call-graph PageRank from BM25 top 10 | 0.55 | 0.73 | 0.22 | 0.39 |
| **BM25** | 0.53 | 0.69 | 0.33 | 0.46 |
| BM25 + provided embeddings (centred) | 0.53 | 0.71 | 0.33 | 0.50 |
| bge-small alone | 0.64 | 0.79 | 0.39 | 0.47 |
| **BM25 + bge-small** | 0.65 | 0.82 | 0.42 | 0.52 |
| BM25 + bge + PageRank | 0.64 | 0.83 | 0.42 | 0.52 |

File level n = 124 tasks, function level n = 114. All fused rows use held-out weights. See the [full table](results/main_table.csv) and the paired comparisons against [BM25](results/paired_vs_bm25.csv) and [BM25 plus bge](results/paired_vs_bge.csv).

### Why the graph tools fall short

I read the data before blaming the model.

- **Graphs are sparse and mostly not library code.** In fastapi, 69% of nodes have no call edge, and 89 to 93% of nodes are tests, tutorial snippets and scripts.
- **Async code is missing.** None of 367,985 nodes across 127 graphs is an `async def`. In 16 of 67 fastapi tasks (24%) the fix touches one.
- **Many calls are not edges.** No `self.method()` call is an edge (0 of 10,058). Only 20 to 25% of attribute calls in fastapi and rich are, against 61 to 81% of bare calls. Every edge is stored in both directions, so caller and callee cannot be told apart.
- **The embeddings encode call adjacency, not text.** Nodes joined by a call edge have mean centred cosine 0.72 to 0.93, against 0.01 to 0.05 for random pairs. Pairs with no edge but the same token overlap score only 0.10 to 0.13. That answers "what is near this function in the call graph?", not "what code is this issue about?".
- **The tool needs a symbol the agent rarely has.** `search_similar_code` cannot embed free text, it resolves a name. Only 23% of issues name an edited function.

### Where a graph should help, and what beats it

When one edit location is already known, I ranked the other edit sites (50 tasks edit two or more functions):

| Ranking given one known location | Hit@5 [95% CI] |
|---|---|
| BM25, same file first | **0.55** [0.44, 0.67] |
| BM25, call-graph neighbours first | 0.48 [0.37, 0.60] |
| PageRank from the known location | 0.46 [0.37, 0.55] |
| BM25 alone | 0.41 [0.28, 0.53] |
| Provided-embedding nearest neighbours | 0.30 [0.22, 0.39] |

Gold edit sites are local: 52% of pairs are within two call hops (random pairs: 1.4%) and 58% share a module. But putting the same file first is the only rule that significantly beats BM25 (+15 points, paired CI [+1, +29]), and it needs no graph.

### Recommendations the data supports

For an agent: retrieve with text first (BM25 plus a small embedder), use the graph tool only after localization, and after the first edit search the same file first. For the graph resource itself, in order of measured impact: make free-text search work offline (+14 file Hit@5 points), index `async def` functions, resolve `self.method()` calls, and add file paths and `contains` edges.

## The agent

The agent is a patch-writing loop in a sandbox with a shell and, in the first versions, three graph tools, run offline with a 12-hour budget over the whole task set. I started from a published Apache-2.0 bundle and changed one thing per version:

| version | change | result |
|---|---|---|
| V2 | rebuilt copy of the baseline bundle | within noise of baseline |
| V3 | unchanged copy of a budget-aware public bundle | within noise |
| V4 | `include_thoughts: false`, `max_output_tokens: 6144` | no score: the run exceeded 12 hours, probably a tool-parser stall triggered by the array-argument graph tool |
| V5 | graph tools removed (informed by the audit) | 0.18 public, 0.17 private |
| V6 | V5 with an earlier edit deadline (first edit by call 8, cap 22 tool calls) | 20/40 vs 17/40 solved locally, 12% faster per task; 0.15 public, 0.17 private |

Two things came out of this. First, **a prompt overflowed the context**: since the harness change, `include_thoughts: true` carried every step's reasoning forward, prompts overflowed the 32k window, and the harness then recorded an empty patch for about 30% of tasks in one local run of the V3 bundle. Second, **single-run scores could not rank these versions.** Bundles of this family scored 0.15 to 0.18 on a held-out set across reruns, and one task is worth about 1.7 points, so a +2-task change needs roughly 30 runs per arm to resolve.

I therefore built a local A/B harness that runs two agent bundles on the same 40 tasks in a sandbox where gold patches pass on 127 of 129 tasks. Run 1 (`agent/run1_agent_eval.csv`): the edit-early arm solved 20 of 40 against 17, won 3 tasks and lost none, took 224 s per task against 255, and left 3 empty patches against 5. That is a 3-0 split on one seed (sign test p = 0.25), so I read the speed gain as the solid result and the solve-rate gain as suggestive. On 40 tasks, near-identical configurations differ by up to about 4 tasks. A second run, testing temperature 1.0 and an earlier edit deadline, was started but its results are not recorded here.

On the final private leaderboard V5 and V6 both scored 0.17, which placed 326th of 7,142 (silver). The public rank had been about 832nd. The jump came from the private split: the board was tightly tied (first place 0.34, then 0.22 for second to fourth, and 0.20 shared by 37 teams), so many teams with lucky public draws fell back while these steadier versions held.

## Repository

```
analysis/        retrieval study: gold labels, BM25, dense and graph signals, held-out fusion, bootstrap tests, figures
  gold.py          builds the function- and file-level labels from reference patches
  retrieve.py      BM25 and graph signals          dense.py   bge and MiniLM scoring
  evaluate.py      held-out tuning and paired bootstraps
  analysis.py      graph and embedding audit (sections 3 and 5 above)
  label_handcheck.csv   the 30-task manual label check
results/         tables, logs and figures produced by the study
release/         G4Loc: gold.json, the scorer, baseline predictions, per-task metrics
agent/           run1_agent_eval.csv from the local A/B harness
```

## G4Loc

`release/gold.json` has one record per task: the files the reference patch touches, the graph nodes the fix edits, and for each node a rule: `removed` (contains a line the patch removes or edits) or `context` (pure insertion; the node brackets the inserted lines). I hand-checked 30 tasks (29 judged): node precision is 84% (60 of 71), with every `removed` label right (50 of 50) and only 10 of 21 `context` labels right. Use `--strict` to keep only `removed` labels; conclusions hold there (97 tasks).

```bash
python release/g4loc_score.py release/gold.json release/predictions_bm25_bge.json --strict
```

## Running the study

```bash
pip install -r requirements.txt
# place the benchmark's tasks.jsonl, graphs/ and embeddings/ under data/
python analysis/gold.py && python analysis/retrieve.py && python analysis/dense.py
python analysis/evaluate.py && python analysis/analysis.py && python analysis/figures.py
```

The call graphs, embeddings and task texts belong to the benchmark's authors and are not included. On a laptop CPU the full pipeline takes about 25 minutes, mostly the two small embedders over 12,022 unique nodes.

## Limits

- **Retrieval only.** I did not run the 31B agent with the better retrieval, so the effect on solve rate is untested.
- **Labels and repositories.** `context` labels are noisy, reference patches can include incidental edits, and fastapi and rich dominate the tasks. Held-out tuning reduces that risk but cannot remove it.
- **No pre-registration.** Every signal tried is reported. The seed count m in single-signal rows was picked on all tasks; all fused rows are held out.
- **Not packaged.** The scripts are a research pipeline with no unit tests, and some paths in `analysis/` assume the layout above.
- **One CPU quirk.** Two symbol-seeded provided-embedding rows can differ on about 10 tasks across machines because near-tied cosines break differently.
- The analysis code was written with AI coding assistance.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

## References

Robertson and Zaragoza (2009), BM25; Haveliwala (2002), Topic-Sensitive PageRank; Xiao et al. (2023), bge; Wang et al. (2020), MiniLM; Mu and Viswanath (2018), all-but-the-top; Bouthillier et al. (2021), variance in benchmarks; Jimenez et al. (2024), SWE-bench; Xia et al. (2024), Agentless; Chen et al. (2025), LocAgent; Yu et al. (2025), OrcaLoca; Ouyang et al. (2025), RepoGraph.
