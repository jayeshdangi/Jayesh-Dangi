"""
CODE PLAGIARISM DETECTOR  (single file, no extra setup)

This is the ENGINE (the brain). The web page is app.py, which uses this file.

Quick test without the web page:
    python plagiarism_detector.py
It compares the sample programs inside the sample_submissions folder.
"""
import ast
import hashlib
import io
import keyword
import tokenize
from collections import Counter
from itertools import combinations
from pathlib import Path


# ---------------------------------------------------------------- helpers
KEEP = set(keyword.kwlist) | {
    "print", "input", "range", "len", "int", "str", "float", "list", "dict",
    "set", "tuple", "map", "sum", "min", "max", "sorted", "enumerate", "zip",
    "abs", "append", "split", "join", "open", "self", "main",
}


def normalize_tokens(code):
    """Remove comments/spaces; every variable name becomes ID, numbers NUM, text STR."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            t, s = tok.type, tok.string
            if t in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                     tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING):
                continue
            if t == tokenize.NAME:
                out.append(s if s in KEEP else "ID")
            elif t == tokenize.NUMBER:
                out.append("NUM")
            elif t == tokenize.STRING:
                out.append("STR")
            else:
                out.append(s)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = code.split()
    return out


def ngrams(seq, n):
    if len(seq) < n:
        return {tuple(seq)} if seq else set()
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------- layer 1: tokens
def token_similarity(code_a, code_b):
    return jaccard(ngrams(normalize_tokens(code_a), 4), ngrams(normalize_tokens(code_b), 4))


# ---------------------------------------------------------------- layer 2: AST structure
def _sequence(node, out):
    out.append(type(node).__name__)
    for child in ast.iter_child_nodes(node):
        _sequence(child, out)


def _subtree_hashes(node, bag):
    size, hashes = 1, []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Load, ast.Store, ast.Del)):
            continue
        h, s = _subtree_hashes(child, bag)
        hashes.append(h)
        size += s
    h = hashlib.md5((type(node).__name__ + "(" + ",".join(hashes) + ")").encode()).hexdigest()[:12]
    if size >= 3:
        bag[h] += 1
    return h, size


def ast_similarity(code_a, code_b):
    try:
        ta, tb = ast.parse(code_a), ast.parse(code_b)
    except SyntaxError:
        return 0.0
    sa, sb = [], []
    _sequence(ta, sa)
    _sequence(tb, sb)
    seq_score = jaccard(ngrams(sa, 4), ngrams(sb, 4))

    ba, bb = Counter(), Counter()
    _subtree_hashes(ta, ba)
    _subtree_hashes(tb, bb)
    union = sum((ba | bb).values())
    tree_score = sum((ba & bb).values()) / union if union else 0.0
    return 0.5 * seq_score + 0.5 * tree_score


# ---------------------------------------------------------------- final score
def verdict(score):
    if score >= 0.70:
        return "HIGH - likely copied"
    if score >= 0.50:
        return "MEDIUM - needs review"
    return "LOW"


def compare_two(code_a, code_b):
    tok = token_similarity(code_a, code_b)
    st = ast_similarity(code_a, code_b)
    final = 0.4 * tok + 0.6 * st
    return {"token": tok, "ast": st, "final": final, "verdict": verdict(final)}


def read_file(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def compare_folder(folder):
    files = sorted(Path(folder).glob("*.py"))
    if len(files) < 2:
        print("Need at least 2 .py files in that folder. Found:", len(files))
        return
    rows = []
    for fa, fb in combinations(files, 2):
        r = compare_two(read_file(fa), read_file(fb))
        rows.append((fa.name, fb.name, r))
    rows.sort(key=lambda x: x[2]["final"], reverse=True)
    for a, b, r in rows:
        print(f"{a:<26} <-> {b:<26} {r['final']*100:5.1f}%   {r['verdict']}")


# ================================================================ QUICK TEST
if __name__ == "__main__":
    base = Path(__file__).parent / "sample_submissions"
    for problem in sorted(p for p in base.iterdir() if p.is_dir()):
        print(f"\n=== {problem.name} ===")
        compare_folder(problem)
