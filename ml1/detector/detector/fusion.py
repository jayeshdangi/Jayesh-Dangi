"""Multi-layer code similarity fusion for pair and batch comparisons."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .preprocess import jaccard, ngrams, normalize_tokens

DEFAULT_WEIGHTS = {
    "token": 0.40,
    "ast": 0.40,
    "sequence": 0.20,
}


def _load_source(source: str | Path, fallback_name: str) -> tuple[str, str]:
    """Resolve a file path or raw code string into (label, source_code)."""
    if isinstance(source, Path):
        return source.name, source.read_text(encoding="utf-8", errors="ignore")

    if isinstance(source, str) and "\n" not in source and len(source) < 260:
        candidate = Path(source)
        if candidate.is_file():
            return candidate.name, candidate.read_text(encoding="utf-8", errors="ignore")

    return fallback_name, str(source)


def _ast_edges(code: str) -> list[str]:
    """Return a pre-order list of AST parent->child structural signatures."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    edges: list[str] = []
    for node in ast.walk(tree):
        parent_name = type(node).__name__
        for child in ast.iter_child_nodes(node):
            edges.append(f"{parent_name}->{type(child).__name__}")
    return edges


def _verdict(score: float) -> str:
    """Map fused similarity score to a qualitative risk label."""
    if score >= 0.75:
        return "High"
    if score >= 0.45:
        return "Moderate"
    return "Low"


def compare_pair(
    source_a: str | Path,
    source_b: str | Path,
    *,
    name_a: str | None = None,
    name_b: str | None = None,
    ngram_size: int = 4,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare two Python sources (file paths or code strings) across three layers."""
    label_a, code_a = _load_source(source_a, name_a or "source_a")
    label_b, code_b = _load_source(source_b, name_b or "source_b")
    if name_a:
        label_a = name_a
    if name_b:
        label_b = name_b

    tokens_a = normalize_tokens(code_a)
    tokens_b = normalize_tokens(code_b)

    token_sim = jaccard(ngrams(tokens_a, ngram_size), ngrams(tokens_b, ngram_size))
    sequence_sim = SequenceMatcher(None, tokens_a, tokens_b).ratio() if (tokens_a or tokens_b) else 0.0

    edges_a = _ast_edges(code_a)
    edges_b = _ast_edges(code_b)
    if edges_a or edges_b:
        ast_sim = jaccard(ngrams(edges_a, 3), ngrams(edges_b, 3))
    else:
        ast_sim = token_sim  # fallback when both snippets fail AST parsing

    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    total_w = sum(w.values()) or 1.0
    score = (
        w["token"] * token_sim
        + w["ast"] * ast_sim
        + w["sequence"] * sequence_sim
    ) / total_w

    return {
        "file_a": label_a,
        "file_b": label_b,
        "score": round(score, 4),
        "percent": round(score * 100, 2),
        "token_similarity": round(token_sim, 4),
        "ast_similarity": round(ast_sim, 4),
        "sequence_similarity": round(sequence_sim, 4),
        "verdict": _verdict(score),
    }


def _collect_items(sources: str | Path | Mapping[str, str] | Iterable[Any]) -> list[tuple[str, str]]:
    """Normalize a directory, mapping, or iterable of paths/tuples into (name, code) pairs."""
    if isinstance(sources, (str, Path)):
        root = Path(sources)
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")
        py_files = sorted(
            p for p in root.rglob("*.py")
            if "__pycache__" not in p.parts and ".venv" not in p.parts
        )
        return [(str(p.relative_to(root)), p.read_text(encoding="utf-8", errors="ignore")) for p in py_files]

    if isinstance(sources, Mapping):
        return [_load_source(val, str(key)) if "\n" not in str(val) and Path(str(val)).is_file() else (str(key), str(val)) for key, val in sources.items()]

    items: list[tuple[str, str]] = []
    for idx, entry in enumerate(sources):
        if isinstance(entry, tuple) and len(entry) == 2:
            items.append((str(entry[0]), str(entry[1])))
        else:
            items.append(_load_source(entry, f"item_{idx}"))
    return items


def compare_all(
    sources: str | Path | Mapping[str, str] | Iterable[Any],
    *,
    ngram_size: int = 4,
    weights: dict[str, float] | None = None,
    threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Compare every unique pair in `sources`, sorted by similarity score descending."""
    items = _collect_items(sources)
    results: list[dict[str, Any]] = []

    for i in range(len(items)):
        name_a, code_a = items[i]
        for j in range(i + 1, len(items)):
            name_b, code_b = items[j]
            res = compare_pair(
                code_a,
                code_b,
                name_a=name_a,
                name_b=name_b,
                ngram_size=ngram_size,
                weights=weights,
            )
            if res["score"] >= threshold:
                results.append(res)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
