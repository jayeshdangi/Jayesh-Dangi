"""Normalisation helpers shared by the detection layers."""

from __future__ import annotations

import io
import keyword
import tokenize

# Names we keep as-is because renaming them would hide real structure.
_KEEP = set(keyword.kwlist) | {
    "print",
    "input",
    "range",
    "len",
    "int",
    "str",
    "float",
    "list",
    "dict",
    "set",
    "tuple",
    "map",
    "sum",
    "min",
    "max",
    "sorted",
    "enumerate",
    "zip",
    "abs",
    "append",
    "split",
    "join",
    "open",
    "self",
    "main",
}


def normalize_tokens(code: str) -> list[str]:
    """Strip comments/whitespace and normalize identifiers, numbers, and strings."""
    tokens: list[str] = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(code).readline)
        for tok in gen:
            ttype, text = tok.type, tok.string
            if ttype in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
                tokenize.ENCODING,
            ):
                continue
            if ttype == tokenize.NAME:
                tokens.append(text if text in _KEEP else "ID")
            elif ttype == tokenize.NUMBER:
                tokens.append("NUM")
            elif ttype == tokenize.STRING:
                tokens.append("STR")
            else:
                tokens.append(text)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        tokens = code.split()  # broken files still get compared
    return tokens


def ngrams(seq: list, n: int) -> set[tuple]:
    """Build a set of sliding n-grams from a sequence."""
    if not seq:
        return set()
    if len(seq) < n:
        return {tuple(seq)}
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def jaccard(a: set, b: set) -> float:
    """Compute Jaccard similarity between two sets in [0.0, 1.0]."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)
