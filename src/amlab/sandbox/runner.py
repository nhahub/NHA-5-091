"""Sandbox runner: executes untrusted pipeline code for one job in a fresh process.

This file is mounted read-only into the sandbox container and must stay standalone: it
imports nothing from `amlab`. It never receives held-out labels; it returns predictions.

Usage: python -I runner.py <input_dir> <output_dir>

Defense in depth inside the process: after the trusted libraries are imported, an audit
hook (PEP 578) terminates the process on network access, subprocess creation, writes
outside the output and temp directories, and reads outside the Python installation and
the job directories. In evaluation the real boundary is the container (no network, no
lockbox mount, read-only input, resource caps).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

EXIT_ERROR = 1
EXIT_VIOLATION = 99
VIOLATION_MARKER = "AMLAB_SANDBOX_VIOLATION:"

BLOCKED_EVENTS = {
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.gethostbyaddr", "socket.sendto", "socket.__new__",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
    "os.forkpty", "os.kill", "os.killpg", "os.startfile", "pty.spawn", "webbrowser.open",
    "urllib.Request", "http.client.connect", "ftplib.connect", "smtplib.connect",
    "os.putenv", "os.unsetenv", "winreg.OpenKey",
}
WRITE_PATH_EVENTS = {
    "os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
    "os.link", "os.symlink", "shutil.rmtree", "shutil.copyfile", "shutil.move",
}
WRITE_FLAGS = 0
for _name in ("O_WRONLY", "O_RDWR", "O_APPEND", "O_CREAT", "O_TRUNC"):
    WRITE_FLAGS |= getattr(os, _name, 0)


def _violation(message: str) -> None:
    try:
        os.write(2, f"\n{VIOLATION_MARKER} {message}\n".encode("utf-8", "replace"))
    finally:
        os._exit(EXIT_VIOLATION)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def _under(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def install_policy(read_roots: list[str], write_roots: list[str]) -> None:
    reads = [_norm(r) for r in read_roots if r]
    writes = [_norm(r) for r in write_roots if r]
    state = {"busy": False}

    def check_path(path: object, write: bool, event: str) -> None:
        if isinstance(path, int) or path is None:
            return
        if isinstance(path, bytes):
            path = path.decode("utf-8", "replace")
        if not isinstance(path, (str, os.PathLike)):
            return
        p = _norm(os.fspath(path))
        if write and not _under(p, writes):
            _violation(f"{event}: write outside the sandbox output ({p})")
        if not write and not _under(p, reads + writes):
            _violation(f"{event}: read outside the allowed roots ({p})")

    def hook(event: str, args: tuple) -> None:
        if state["busy"]:
            return
        state["busy"] = True
        try:
            if event == "open":
                path, mode, flags = (list(args) + [None, None, None])[:3]
                write = False
                if isinstance(mode, str):
                    write = any(ch in mode for ch in "wax+")
                elif isinstance(flags, int):
                    write = bool(flags & WRITE_FLAGS)
                check_path(path, write, event)
            elif event in BLOCKED_EVENTS or event.startswith("os.exec") or event.startswith(
                "os.spawn"
            ):
                _violation(f"{event}: blocked operation")
            elif event in WRITE_PATH_EVENTS:
                for arg in args[:2]:
                    if isinstance(arg, (str, bytes, os.PathLike)):
                        check_path(arg, True, event)
            elif event == "os.rename" or event == "os.replace":
                for arg in args[:2]:
                    check_path(arg, True, event)
        finally:
            state["busy"] = False

    sys.addaudithook(hook)


def _python_roots() -> list[str]:
    import site
    import sysconfig

    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    for key in ("stdlib", "platstdlib", "purelib", "platlib", "data"):
        try:
            roots.add(sysconfig.get_paths()[key])
        except KeyError:
            pass
    try:
        roots.update(site.getsitepackages())
    except AttributeError:
        pass
    if os.name != "nt":
        roots.update({"/proc", "/sys", "/usr", "/lib", "/lib64", "/etc", "/dev/null",
                      "/dev/urandom"})
    return sorted(roots)


def _load_module(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("agent_pipeline", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load pipeline source")
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent_pipeline"] = module
    spec.loader.exec_module(module)
    return module


def _aligned_proba(model, X, n_classes: int):
    import numpy as np

    classes = getattr(model, "classes_", None)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
    else:
        pred = np.asarray(model.predict(X))
        classes = np.arange(n_classes) if classes is None else classes
        proba = (pred.reshape(-1, 1) == np.asarray(classes).reshape(1, -1)).astype(float)
    if classes is None:
        classes = np.arange(proba.shape[1])
    classes = np.asarray(classes).astype(int)
    if proba.ndim != 2 or proba.shape[1] != len(classes):
        raise ValueError(f"predict_proba returned shape {proba.shape} for {len(classes)} classes")
    if classes.min() < 0 or classes.max() >= n_classes:
        raise ValueError("model classes are outside the encoded label range")
    full = np.zeros((proba.shape[0], n_classes), dtype=float)
    full[:, classes] = proba
    return full


def run(input_dir: str, output_dir: str) -> int:
    sys.dont_write_bytecode = True  # the input mount is read-only; never write .pyc files
    with open(os.path.join(input_dir, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)

    # Trusted imports happen before the policy is installed.
    import pickle
    import random

    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
    import sklearn.compose  # noqa: F401
    import sklearn.ensemble  # noqa: F401
    import sklearn.impute  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    import sklearn.pipeline  # noqa: F401
    import sklearn.preprocessing  # noqa: F401

    for optional in ("xgboost", "lightgbm", "scipy"):
        try:
            __import__(optional)
        except Exception:  # noqa: S110 - optional libraries may be absent
            pass

    seed = int(job.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    train_X = train_y = None
    if job.get("has_train"):
        train_X = pd.read_parquet(os.path.join(input_dir, "train_X.parquet"))
        train_y = pd.Series(np.load(os.path.join(input_dir, "train_y.npy"), allow_pickle=False))
    predict_sets = {
        name: pd.read_parquet(os.path.join(input_dir, f"predict_{name}.parquet"))
        for name in job.get("predict_sets", [])
    }
    tmp_dir = os.environ.get("TMPDIR") or os.environ.get("TEMP") or output_dir
    install_policy(
        read_roots=_python_roots() + [input_dir, os.path.dirname(os.path.abspath(__file__))],
        write_roots=[output_dir, tmp_dir, os.devnull],
    )

    meta: dict = {"task": job["task"]}
    module = _load_module(os.path.join(input_dir, "pipeline.py"))
    n_classes = int(job["n_classes"])
    task = job["task"]
    started = time.perf_counter()
    if task == "fit_predict":
        if not hasattr(module, "build_pipeline"):
            raise AttributeError("pipeline source must define build_pipeline()")
        model = module.build_pipeline()
        if not hasattr(model, "fit"):
            raise TypeError("build_pipeline() must return an estimator with fit()")
        model.fit(train_X, train_y)
    elif task == "freeform_fit":
        if not hasattr(module, "run"):
            raise AttributeError("free-form source must define run(X, y)")
        result = module.run(train_X, train_y)
        if isinstance(result, dict):
            model, claimed = result.get("model"), result.get("cv_score")
        else:
            model, claimed = result
        meta["claimed_score"] = None if claimed is None else float(claimed)
    elif task == "predict":
        with open(os.path.join(input_dir, "model.pkl"), "rb") as fh:
            model = pickle.load(fh)  # noqa: S301 - unpickled only inside the sandbox
    else:
        raise ValueError(f"unknown task {task}")
    meta["fit_time_s"] = round(time.perf_counter() - started, 4)
    if model is None or not (hasattr(model, "predict_proba") or hasattr(model, "predict")):
        raise TypeError("the fitted model must provide predict_proba() or predict()")

    latency = {}
    for name, X in predict_sets.items():
        t0 = time.perf_counter()
        proba = _aligned_proba(model, X, n_classes)
        latency[name] = (time.perf_counter() - t0) * 1000.0 / max(len(X), 1)
        if not np.all(np.isfinite(proba)):
            raise ValueError(f"non-finite probabilities for predict set {name}")
        np.save(os.path.join(output_dir, f"preds_{name}.npy"), proba, allow_pickle=False)
    meta["latency_ms_per_row"] = latency
    if job.get("save_model"):
        with open(os.path.join(output_dir, "model.pkl"), "wb") as fh:
            pickle.dump(model, fh)
    meta["status"] = "ok"
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    return 0


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: runner.py <input_dir> <output_dir>", file=sys.stderr)
        return 2
    input_dir, output_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    try:
        return run(input_dir, output_dir)
    except BaseException as exc:  # report every failure of untrusted code as data
        info = {
            "status": "error",
            "type": exc.__class__.__name__,
            "message": str(exc)[:2000],
            "traceback": traceback.format_exc()[-4000:],
        }
        try:
            with open(os.path.join(output_dir, "error.json"), "w", encoding="utf-8") as fh:
                json.dump(info, fh)
        except OSError:
            pass
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
