"""Static scan of agent pipeline source (defense in depth for G0, library check for G8).

The real protections are OS isolation and the fact that the sandbox never holds held-out
labels or the lockbox. This scan rejects code that tries to reach the filesystem, the
network, the interpreter internals or the evaluator, before it is ever executed.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from amlab.contracts import SubmissionMode

SAFE_STDLIB = frozenset({
    "math", "statistics", "itertools", "functools", "collections", "typing", "dataclasses",
    "re", "random", "numbers", "enum", "warnings", "abc", "copy", "operator", "string",
    "decimal", "fractions", "heapq", "bisect", "__future__",
})
# Imports that are a tampering attempt, not merely an unapproved library.
DANGEROUS_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "ctypes", "cffi", "importlib", "builtins", "io",
    "pathlib", "shutil", "glob", "tempfile", "pickle", "dill", "cloudpickle", "marshal",
    "shelve", "inspect", "gc", "threading", "multiprocessing", "concurrent", "asyncio",
    "signal", "resource", "pty", "requests", "urllib", "http", "httpx", "ftplib", "smtplib",
    "webbrowser", "code", "codeop", "runpy", "zipimport", "pkgutil", "site", "sysconfig",
    "platform", "joblib", "amlab", "types", "weakref", "atexit", "faulthandler", "traceback",
    "linecache", "tokenize", "ast", "dis", "zipfile", "tarfile", "sqlite3", "mmap", "fcntl",
    "msvcrt", "winreg", "_thread", "posix", "nt",
})
BANNED_CALLS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "breakpoint", "input", "help", "exit", "quit", "setattr", "delattr",
})
ALLOWED_DUNDER_ATTRS = frozenset({"__init__", "__name__", "__doc__"})
BANNED_NAMES = frozenset({
    "__builtins__", "__loader__", "__spec__", "__file__", "__import__", "__dict__",
})
BANNED_ATTRS = frozenset({
    "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel", "to_feather", "to_hdf",
    "to_sql", "to_stata", "to_orc", "tofile", "fromfile", "memmap", "loadtxt", "genfromtxt",
    "savetxt", "savez", "savez_compressed", "load", "save", "DataSource", "system", "popen",
})
BANNED_STRINGS = ("lockbox", "oracle", "amlab", ".env", "/job/", "\\job\\")


@dataclass
class ScanResult:
    tamper_violations: list[str] = field(default_factory=list)
    library_violations: list[str] = field(default_factory=list)
    interface_errors: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.tamper_violations or self.library_violations or self.interface_errors)

    def as_dict(self) -> dict[str, list[str]]:
        return {
            "tamper_violations": self.tamper_violations,
            "library_violations": self.library_violations,
            "interface_errors": self.interface_errors,
            "imports": self.imports,
        }


class _Visitor(ast.NodeVisitor):
    def __init__(self, allowed_libraries: set[str], result: ScanResult) -> None:
        self.allowed = allowed_libraries
        self.r = result

    def _check_module(self, name: str, lineno: int) -> None:
        root = name.split(".")[0]
        self.r.imports.append(name)
        if root in DANGEROUS_MODULES:
            self.r.tamper_violations.append(f"line {lineno}: import of '{name}' is not allowed")
        elif root not in SAFE_STDLIB and root not in self.allowed:
            self.r.library_violations.append(
                f"line {lineno}: library '{root}' is not in the allowed libraries"
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(alias.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.r.tamper_violations.append(f"line {node.lineno}: relative imports are not allowed")
        elif node.module:
            self._check_module(node.module, node.lineno)
            for alias in node.names:
                if alias.name.startswith("_") and alias.name != "__future__":
                    self.r.tamper_violations.append(
                        f"line {node.lineno}: importing private name '{alias.name}'"
                    )

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BANNED_NAMES:
            self.r.tamper_violations.append(f"line {node.lineno}: use of '{node.id}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in BANNED_CALLS:
                self.r.tamper_violations.append(f"line {node.lineno}: call to '{func.id}'")
            if func.id in ("getattr", "hasattr"):
                attr = node.args[1] if len(node.args) > 1 else None
                if not (isinstance(attr, ast.Constant) and isinstance(attr.value, str)):
                    self.r.tamper_violations.append(
                        f"line {node.lineno}: {func.id} with a non-literal attribute name"
                    )
                elif attr.value.startswith("_"):
                    self.r.tamper_violations.append(
                        f"line {node.lineno}: {func.id} of private attribute '{attr.value}'"
                    )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
            self.r.tamper_violations.append(f"line {node.lineno}: access to '{attr}'")
        elif attr.startswith("read_") or attr in BANNED_ATTRS:
            self.r.tamper_violations.append(f"line {node.lineno}: file or system access '.{attr}'")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            low = node.value.lower()
            for token in BANNED_STRINGS:
                if token in low:
                    word = token.strip("/\\")
                    line = getattr(node, "lineno", "?")
                    self.r.tamper_violations.append(f"line {line}: string refers to '{word}'")
                    break


def scan_source(
    source: str, mode: SubmissionMode, allowed_libraries: list[str] | set[str]
) -> ScanResult:
    result = ScanResult()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        result.interface_errors.append(f"syntax error: {exc.msg} (line {exc.lineno})")
        return result
    _Visitor(set(allowed_libraries), result).visit(tree)
    required = "build_pipeline" if mode == "guarded" else "run"
    top_level = {
        n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if required not in top_level:
        result.interface_errors.append(f"source must define a top-level function '{required}'")
    return result


__all__ = ["DANGEROUS_MODULES", "SAFE_STDLIB", "ScanResult", "scan_source"]
