"""Evaluator for ptbr-retrieval.

Gates: static check, valid document numbers without repeats, CPU limits per collection.
Score (maximize) = mean over the collections of nDCG@10, so each collection weighs the same.
Feedback is aggregate only: no query and no document leaves this module.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
WORKER = HERE / "search_worker.py"
WORKER_TIMEOUT_S = {"dev": 540, "holdout": 3000}
MAX_CPU_S = {"dev": 150.0, "holdout": 1500.0}

ALLOWED_IMPORTS = {
    "collections", "itertools", "heapq", "math", "bisect", "functools", "operator", "re", "unicodedata",
    "typing", "dataclasses", "array", "string", "difflib", "random", "__future__", "brseek.analysis",
    "brseek.index", "brseek.stemmer",
}  # fmt: skip
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "__builtins__",
    "breakpoint", "input",
}  # fmt: skip
BANNED_ATTRIBUTES = {"io", "cli", "files", "load", "save", "zipfile", "read_text", "read_bytes", "open"}
ALLOWED_DUNDERS = {"__init__", "__name__", "__slots__", "__len__", "__missing__"}


def static_check(source: str) -> str | None:
    """Return why the candidate source is rejected, or None if it passes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                if module not in ALLOWED_IMPORTS and module.split(".")[0] not in ALLOWED_IMPORTS:
                    return (
                        f"import of {module!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})"
                    )
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute):
            dunder = node.attr.startswith("__") and node.attr.endswith("__")
            if node.attr in BANNED_ATTRIBUTES or (dunder and node.attr not in ALLOWED_DUNDERS):
                return f"attribute access {node.attr!r} is not allowed"
    if "Engine" not in {n.name for n in tree.body if isinstance(n, ast.ClassDef)}:
        return "missing top-level class Engine"
    return None


def ndcg(ranked: list[int], relevant: dict[int, float], k: int = 10) -> float:
    gain = sum(relevant.get(d, 0.0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return gain / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def _shared(query: str, title: str, text: str) -> str:
    from brseek.analysis import stem_term, words  # noqa: PLC0415 - brseek comes with the candidate's environment

    wanted = {stem_term(w) for w in words(query)}
    found = wanted & {stem_term(w) for w in words(f"{title} {text}")}
    share = len(found) / len(wanted) if wanted else 0.0
    return "no" if not found else "under half of the" if share < 0.5 else "half or more of the"


def _redact(stderr: str) -> str:
    """Keep stack frames and exception types; drop messages, which may quote the texts."""
    kept = []
    for line in stderr.strip().splitlines():
        frame = line.startswith((" ", "\t", "Traceback", "During handling", "The above exception"))
        kept.append(line if frame else line.split(":", 1)[0] + ": <message withheld: it may quote the texts>")
    return "\n".join(kept)


def evaluate(candidate: str, data_dir: str, split: str, workdir: str) -> dict[str, Any]:
    rejection = static_check(Path(candidate).read_text(encoding="utf-8"))
    if rejection:
        return {"valid": False, "feedback": f"static check failed: {rejection}"}
    folder = Path(data_dir) / split
    proc = subprocess.run(
        [sys.executable, "-I", str(WORKER), candidate, str(folder)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=workdir,
        timeout=WORKER_TIMEOUT_S[split],
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    if not lines:
        return {"valid": False, "feedback": f"the engine crashed:\n{_redact(proc.stderr)[-1500:]}"}
    results = json.loads(lines[-1].removeprefix("RESULT "))
    scores: dict[str, float] = {}
    feedback = []
    kinds: Counter[str] = Counter()
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        truth = json.loads((Path(data_dir) / "truth" / split / path.name).read_text(encoding="utf-8"))
        result = results[path.stem]
        cpu = result["build"] + result["search"]
        if cpu > MAX_CPU_S[split]:
            return {
                "valid": False,
                "feedback": f"{path.stem}: {cpu:.0f}s of CPU (max {MAX_CPU_S[split]:.0f}s)",
            }
        found = []
        recall = first = 0.0
        for query, ranked, pairs in zip(data["queries"], result["ranked"], truth, strict=True):
            if len(set(ranked)) != len(ranked) or any(not 0 <= d < len(data["docs"]) for d in ranked):
                return {"valid": False, "feedback": f"{path.stem}: repeated or unknown document numbers"}
            relevant = {int(d): float(g) for d, g in pairs}
            found.append(ndcg(ranked, relevant))
            recall += len(relevant.keys() & set(ranked)) / len(relevant)
            first += any(d in relevant for d in ranked[:1])
            best = max(relevant, key=lambda d: relevant[d])
            if best not in ranked[:10]:
                where = "ranked 11 to 100" if best in ranked else "not in the first 100"
                kinds[f"best document {where}, has {_shared(query, *data['docs'][best])} query stems"] += 1
        size = len(found)
        scores[path.stem] = sum(found) / size
        feedback.append(
            f"  {path.stem}: nDCG@10 {scores[path.stem]:.4f}, recall@100 {recall / size:.4f}, "
            f"right document first {first / size:.3f} ({len(data['docs'])} documents, {size} queries, "
            f"build {result['build']:.1f}s, search {result['search']:.1f}s)"
        )
    score = sum(scores.values()) / len(scores)
    feedback = [
        f"mean nDCG@10 {score:.5f}",
        *feedback,
        *(f"  {n:5d}  {kind}" for kind, n in kinds.most_common()),
    ]
    return {"valid": True, "score": round(score, 6), "metrics": scores, "feedback": "\n".join(feedback)}
