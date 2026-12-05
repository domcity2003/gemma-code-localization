"""Shared loaders and helpers for the localization study.

Data layout (benchmark files, not redistributed):
  data/tasks.jsonl                 129 tasks
  data/graphs/<repo>_<commit>.json  NetworkX node-link graph (nodes: name, text; edges: calls)
  data/embeddings/<repo>_<commit>.npz  one 256-d float32 vector per node name
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import os

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ["G4LOC_DATA"]) if "G4LOC_DATA" in os.environ else ROOT / "data"
OUT = Path(os.environ["G4LOC_OUT"]) if "G4LOC_OUT" in os.environ else ROOT / "paper" / "results"
OUT.mkdir(parents=True, exist_ok=True)

REPO_SHORT = {"fastapi/fastapi": "fastapi", "Textualize/rich": "rich", "psf/requests": "requests", "encode/httpx": "httpx"}


def load_tasks():
    return [json.loads(l) for l in open(DATA / "tasks.jsonl", encoding="utf8")]


def graph_key(task):
    return f"{REPO_SHORT[task['repo']]}_{task['base_commit']}"


# ---------------------------------------------------------------- tokenization
_STOP = set(
    """a an the and or of to in on for with is are was were be been it this that these those as at by from
    not no but if then else when what which who how why can could should would will do does did has have had
    i we you they he she my our your their me us them so than too very just also into out up down over
    get set use used using there here all any some more most such only own same other new one two
    issue bug error problem fix expected actual behavior behaviour python version example code following
    like would want need see run running works work way make makes thing""".split()
)


def split_ident(tok: str):
    parts = re.split(r"[_\W]+", tok)
    out = []
    for p in parts:
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
    return [o.lower() for o in out if o]


def tokenize(text: str):
    toks = []
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        sub = split_ident(raw)
        toks += [s for s in sub if len(s) > 1 and s not in _STOP]
        if len(sub) > 1:
            toks.append(raw.lower())  # keep compound identifier too
    return toks


def issue_identifiers(text: str):
    """Code-like identifiers in an issue: backticked, dotted, snake_case, CamelCase, call syntax."""
    ids = set()
    for m in re.findall(r"`([^`\n]{1,80})`", text):
        ids.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m))
    for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", text):
        ids.update(m.split("."))
    ids.update(re.findall(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b", text))
    ids.update(re.findall(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b", text))
    ids.update(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\(", text))
    return {i for i in ids if len(i) > 2 and i.lower() not in _STOP}


# ---------------------------------------------------------------- repo graph
@dataclass
class RepoGraph:
    key: str
    names: list
    texts: list
    idx: dict
    edges: list  # (src_idx, dst_idx)
    module_of: list = field(default_factory=list)
    modules: list = field(default_factory=list)
    emb: np.ndarray | None = None  # (n, 256) L2-normalized, rows aligned to names; zero rows if missing

    @property
    def n(self):
        return len(self.names)


def load_graph(key: str, with_emb=True) -> RepoGraph:
    g = json.load(open(DATA / "graphs" / f"{key}.json", encoding="utf8"))
    names = [n["name"] for n in g["nodes"]]
    texts = [n.get("text") or "" for n in g["nodes"]]
    idx = {n: i for i, n in enumerate(names)}
    edges = [(idx[e["source"]], idx[e["target"]]) for e in g["edges"] if e["source"] in idx and e["target"] in idx]
    rg = RepoGraph(key, names, texts, idx, edges)
    # module of a node: strip trailing components while the parent is itself a node (class / function)
    nameset = set(names)
    mods = []
    for nm in names:
        parts = nm.split(".")
        parent = parts[:-1]
        while parent and ".".join(parent) in nameset:
            parent = parent[:-1]
        mods.append(".".join(parent) if parent else "<root>")
    rg.module_of = mods
    rg.modules = sorted(set(mods))
    if with_emb:
        p = DATA / "embeddings" / f"{key}.npz"
        E = np.zeros((len(names), 256), dtype=np.float32)
        if p.exists():
            z = np.load(p, allow_pickle=False)
            for k in z.files:
                if k in idx:
                    E[idx[k]] = z[k]
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        rg.emb = E / nrm
    return rg


def path_to_modules(path: str):
    """Candidate dotted module names for a repo file path."""
    if not path.endswith(".py"):
        return []
    p = path[:-3].replace("/", ".")
    cands = [p]
    if p.endswith(".__init__"):
        cands.append(p[: -len(".__init__")])
    for c in list(cands):
        if c.startswith("src."):
            cands.append(c[4:])
    if p.startswith("docs_src."):
        cands.append(p[len("docs_src."):])  # fastapi graphs key docs_src/<dir>/<file>.py as <dir>.<file>
    cands.append(path[:-3].split("/")[-1])  # some graphs key docs_src files by basename only
    return cands


# ---------------------------------------------------------------- patches
def parse_patch(patch: str):
    """Return {path: [hunk,...]}; hunk = dict(old_start, lines=[(tag, text)], header)."""
    files = {}
    cur = None
    hunk = None
    for line in patch.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            p = line[4:].strip()
            if p.startswith("b/"):
                p = p[2:]
            cur = files.setdefault(p, [])
            hunk = None
            continue
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@ ?(.*)", line)
        if m and cur is not None:
            hunk = {"old_start": int(m.group(1)), "header": m.group(2), "lines": []}
            cur.append(hunk)
            continue
        if hunk is not None and line[:1] in (" ", "-", "+"):
            hunk["lines"].append((line[:1], line[1:]))
    return files


def removed_paths(patch: str):
    """Files that exist before the patch (--- a/... not /dev/null)."""
    out = set()
    for line in patch.splitlines():
        if line.startswith("--- a/"):
            out.add(line[6:].strip())
    return out
