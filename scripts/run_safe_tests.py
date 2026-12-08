"""Run the "safe" subset of the test suite (Phase 9B).

A safe test does not
  (1) load held-out Test rows from the data files through a loader (a call with ``allow_test=True`` that is not
      inside a ``pytest.raises(...)`` / ``forbid_test_access()`` block, where the guard refuses it), and
  (2) train a model in memory (a call to a model-training helper, or ``.fit(...)`` in a function that also builds
      a model pipeline / estimator).

Reading the SAVED, frozen one-time outputs (predictions, metrics, execution records) is allowed. That is how their
integrity is verified, and it is not new Test access.

The classification is static (AST): no test is executed to decide whether it is safe. Fixtures are classified with
the same rules, and a test that uses an unsafe fixture is unsafe.

Usage:
    PYTHONDONTWRITEBYTECODE=1 python scripts/run_safe_tests.py           # list + run the safe subset
    python scripts/run_safe_tests.py --list                              # list the excluded tests only
"""
from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

TRAINING_HELPERS = {"evaluate_config", "refit_and_validate", "reconstruct_models", "run_valid", "run_experiment",
                    "run_target_leakage_experiment", "run_deliberately_invalid_global_selection"}
MODEL_BUILDERS = {"make_pipeline", "small_tree_config", "LogisticRegression", "RandomForestClassifier",
                  "RandomForestRegressor", "DecisionTreeClassifier", "DecisionTreeRegressor",
                  "GradientBoostingClassifier", "AdaBoostClassifier", "KNeighborsClassifier", "Ridge", "Lasso",
                  "LinearRegression", "GaussianNB", "CategoricalNB", "BernoulliNB", "MultinomialNB"}
FIT_METHODS = {"fit", "fit_transform", "fit_predict"}
GUARD_WORDS = ("raises", "forbid_test_access")


def _name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _reasons(fn: ast.AST) -> list[str]:
    reasons, builds, fits = [], False, False

    def visit(node: ast.AST, guarded: bool) -> None:
        nonlocal builds, fits
        if isinstance(node, ast.With):
            g = guarded or any(any(w in ast.unparse(it.context_expr) for w in GUARD_WORDS) for it in node.items)
            for child in node.body:
                visit(child, g)
            return
        if isinstance(node, ast.Call):
            n = _name(node.func)
            if any(k.arg == "allow_test" and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                   for k in node.keywords) and not guarded:
                reasons.append("loads held-out Test rows (allow_test=True)")
            if n in TRAINING_HELPERS:
                reasons.append(f"trains models in memory ({n})")
            if n in MODEL_BUILDERS:
                builds = True
            if isinstance(node.func, ast.Attribute) and node.func.attr in FIT_METHODS:
                fits = True
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    for stmt in fn.body:
        visit(stmt, False)
    if builds and fits:
        reasons.append("fits a model pipeline / estimator in memory")
    return sorted(set(reasons))


def classify() -> dict[str, list[str]]:
    """Return {pytest node id prefix: reasons} for every unsafe test function."""
    unsafe: dict[str, list[str]] = {}
    for f in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        fixtures = {n.name: _reasons(n) for n in funcs
                    if any("fixture" in ast.unparse(d) for d in n.decorator_list)}
        for n in funcs:
            if not n.name.startswith("test"):
                continue
            r = _reasons(n)
            for arg in n.args.args:
                if fixtures.get(arg.arg):
                    r += [f"uses fixture '{arg.arg}': {x}" for x in fixtures[arg.arg]]
            if r:
                unsafe[f"tests/{f.name}::{n.name}"] = sorted(set(r))
    return unsafe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="only list the excluded tests")
    args = ap.parse_args()
    unsafe = classify()
    print(f"excluded (unsafe) test functions: {len(unsafe)}")
    for k, v in unsafe.items():
        print(f"  {k}  <- {'; '.join(v)}")
    if args.list:
        return 0
    deselect = []
    for k in unsafe:  # parametrized tests: deselect every parameter id via -k is fragile; use the node id prefix
        deselect += ["--deselect", k]
    sys.stdout.flush()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *deselect]
    return subprocess.call(cmd, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
