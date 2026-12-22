"""Evaluate the detector against synthetic cheating.

For every original solution in sample_data/ we auto-generate "cheated" copies
(rename variables, add dead code, reorder functions, rename + dead code ...).
  * positives = (original, cheated copy)
  * negatives = (two DIFFERENT students' solutions to the same problem)

Run:  python evaluate.py
"""
import ast
import random
from itertools import combinations
from pathlib import Path

from plagiarism_detector import compare_two

MEDIUM = 0.50  # same threshold the app uses for "needs review"
DATA = Path(__file__).parent / "sample_submissions"


# ---------------------------------------------------------------- obfuscators
class _Renamer(ast.NodeTransformer):
    """Rename user-defined variables/args/functions to random names."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.map = {}

    def _new(self, name):
        if name not in self.map:
            self.map[name] = f"v_{self.rng.randint(100, 999)}_{len(self.map)}"
        return self.map[name]

    def visit_Name(self, node):
        builtins = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)
        if node.id in builtins:
            return node
        node.id = self._new(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._new(node.arg)
        return node

    def visit_FunctionDef(self, node):
        if node.name not in ("main",):
            node.name = self._new(node.name)
        self.generic_visit(node)
        return node


def rename_variables(code: str, seed: int = 0) -> str:
    return ast.unparse(_Renamer(seed).visit(ast.parse(code)))


def add_dead_code(code: str, seed: int = 0) -> str:
    rng = random.Random(seed)
    tree = ast.parse(code)
    junk = [
        "_tmp = 0",
        "_flag = False",
        "_pad = [i for i in range(3)]",
        "if False:\n    pass",
    ]
    for _ in range(3):
        stmt = ast.parse(rng.choice(junk)).body[0]
        tree.body.insert(rng.randint(0, len(tree.body)), stmt)
    return ast.unparse(ast.fix_missing_locations(tree))


def reorder_functions(code: str, seed: int = 0) -> str:
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    rest = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
    random.Random(seed).shuffle(funcs)
    tree.body = funcs + rest
    return ast.unparse(tree)


def strip_and_reformat(code: str, seed: int = 0) -> str:
    """Drops comments & reformats (a trivial 'cheat')."""
    return ast.unparse(ast.parse(code))


def combo(code: str, seed: int = 0) -> str:
    return add_dead_code(rename_variables(code, seed), seed)


OBFUSCATORS = {
    "rename_vars": rename_variables,
    "dead_code": add_dead_code,
    "reorder_funcs": reorder_functions,
    "reformat": strip_and_reformat,
    "rename+dead_code": combo,
}


# ----------------------------------------------------------------- evaluation
def load_originals():
    """Only the genuine solutions (skip the hand-written *_copy_of_* files)."""
    problems = {}
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
        problems[folder.name] = {
            f.name: f.read_text()
            for f in sorted(folder.glob("*.py"))
            if "_copy_of_" not in f.name
        }
    return problems


def main():
    problems = load_originals()

    positives = []  # (kind, a, b)
    negatives = []
    for sols in problems.values():
        for name, code in sols.items():
            for kind, fn in OBFUSCATORS.items():
                positives.append((kind, code, fn(code, seed=1)))
        for (_, ca), (_, cb) in combinations(sols.items(), 2):
            negatives.append(("independent", ca, cb))

    def score_all(pairs):
        return [compare_two(a, b) for _, a, b in pairs]

    pos_scores, neg_scores = score_all(positives), score_all(negatives)

    layers = ["token", "ast", "final"]
    thr = MEDIUM

    print(f"\n{len(positives)} cheated pairs, {len(negatives)} independent pairs "
          f"(flag threshold = {thr})\n")

    # per-layer summary
    print(f"{'layer':<8}{'mean(cheat)':>13}{'mean(indep)':>13}{'recall':>9}{'false-pos':>11}")
    for layer in layers:
        pm = sum(s[layer] for s in pos_scores) / len(pos_scores)
        nm = sum(s[layer] for s in neg_scores) / len(neg_scores)
        rec = sum(s[layer] >= thr for s in pos_scores) / len(pos_scores)
        fp = sum(s[layer] >= thr for s in neg_scores) / len(neg_scores)
        print(f"{layer:<8}{pm:>13.2f}{nm:>13.2f}{rec:>9.0%}{fp:>11.0%}")

    # robustness per obfuscation type
    print("\nRecall by obfuscation type (final score)")
    for kind in OBFUSCATORS:
        idx = [i for i, p in enumerate(positives) if p[0] == kind]
        tok = sum(pos_scores[i]["token"] >= thr for i in idx) / len(idx)
        ast_ = sum(pos_scores[i]["ast"] >= thr for i in idx) / len(idx)
        fin = sum(pos_scores[i]["final"] >= thr for i in idx) / len(idx)
        print(f"  {kind:<18} token={tok:>4.0%}  ast={ast_:>4.0%}  final={fin:>4.0%}")


if __name__ == "__main__":
    main()
