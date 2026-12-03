"""Explainability constraint for G8 (stretch): interpretable models only.

When a contract sets `constraints.interpretable_only`, the pipeline may use linear models,
naive Bayes, discriminant analysis and decision trees of limited depth, with any
preprocessing. Ensembles, boosting, kernel methods, neural networks and neighbour methods
are refused, because a person cannot read how they reach a prediction. The check is static
(over the source), so it adds no run time. Off by default.
"""

from __future__ import annotations

import ast

BLACK_BOX_PREFIXES = (
    "RandomForest", "ExtraTree", "GradientBoosting", "HistGradientBoosting", "AdaBoost",
    "Bagging", "Voting", "Stacking", "MLP", "KNeighbors", "RadiusNeighbors",
    "GaussianProcess", "Nystroem", "RBFSampler", "XGB", "LGBM", "CatBoost",
)
BLACK_BOX_NAMES = {"SVC", "NuSVC", "SVR", "NuSVR", "IsolationForest"}
BLACK_BOX_MODULES = {"xgboost", "lightgbm", "catboost"}
DEPTH_LIMITED = {"DecisionTreeClassifier", "DecisionTreeRegressor"}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_black_box(name: str) -> bool:
    return name in BLACK_BOX_NAMES or name.startswith(BLACK_BOX_PREFIXES)


def interpretability_problems(source: str, max_tree_depth: int) -> list[str]:
    """Why `source` is not an interpretable pipeline (empty when it is)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # the interface check already reports syntax errors
    problems: list[str] = []
    seen: set[str] = set()

    def report(message: str) -> None:
        if message not in seen:
            seen.add(message)
            problems.append(message)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module or ""])
            for module in modules:
                if module.split(".")[0] in BLACK_BOX_MODULES:
                    report(f"line {node.lineno}: '{module}' builds boosted ensembles, which "
                           "are not interpretable")
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if _is_black_box(alias.name):
                        report(f"line {node.lineno}: {alias.name} is not an interpretable "
                               "model")
        elif isinstance(node, ast.Call):
            name = _name(node.func)
            if name is None:
                continue
            if _is_black_box(name):
                report(f"line {node.lineno}: {name} is not an interpretable model")
            elif name in DEPTH_LIMITED:
                depth = next((k.value for k in node.keywords if k.arg == "max_depth"), None)
                if not (isinstance(depth, ast.Constant) and isinstance(depth.value, int)
                        and not isinstance(depth.value, bool)
                        and depth.value <= max_tree_depth):
                    report(f"line {node.lineno}: {name} needs a literal max_depth of at most "
                           f"{max_tree_depth}")
    return problems


__all__ = ["interpretability_problems"]
