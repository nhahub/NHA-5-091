"""Sandbox executor (FR-5): one fresh process per job, predictions only.

Two backends share one interface:

* `DockerBackend` - the evaluation backend: no network, read-only input mount, no lockbox
  mount, memory/CPU/PID caps, non-root user, all capabilities dropped.
* `LocalProcessBackend` - development only: a fresh `python -I` process with a stripped
  environment, a wall-time cap and (on POSIX) memory and CPU limits, plus the runner's
  in-process audit-hook policy. It does not give network isolation at the OS level.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

RUNNER_PATH = Path(__file__).with_name("runner.py")
EXIT_VIOLATION = 99
VIOLATION_MARKER = "AMLAB_SANDBOX_VIOLATION:"
TAIL = 4000

Task = Literal["fit_predict", "freeform_fit", "predict"]
Status = Literal["ok", "error", "timeout", "violation", "oom", "invalid_output", "crash"]


@dataclass
class SandboxJob:
    task: Task
    source: str
    n_classes: int
    label: str = "job"
    train_X: pd.DataFrame | None = None
    train_y: np.ndarray | None = None
    predict_sets: dict[str, pd.DataFrame] = field(default_factory=dict)
    model_path: Path | None = None
    save_model: bool = False
    seed: int = 0
    time_limit_s: float = 300.0
    memory_mb: int = 2048


@dataclass
class SandboxResult:
    status: Status
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    violation: str | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    wall_time_s: float = 0.0
    model_path: Path | None = None
    model_size_mb: float | None = None
    backend: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class ProcessOutcome:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


class SandboxUnavailable(RuntimeError):
    """The sandbox itself cannot run jobs (for example the Docker engine is down).

    This is an infrastructure failure, never an outcome of the pipeline under test: callers
    must not score it, and the matrix runner records the run as `infra_error` and stops.
    """


class Backend(ABC):
    name: str
    isolates_network: bool
    enforces_memory: bool

    @abstractmethod
    def run(self, job_dir: Path, time_limit_s: float, memory_mb: int, seed: int) -> ProcessOutcome:
        ...

    def check(self) -> str | None:
        """Why this backend cannot run jobs right now, or None when it can."""
        return None


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        data = data.decode("utf-8", "replace")
    return data[-TAIL:]


class LocalProcessBackend(Backend):
    name = "local"
    isolates_network = False

    def __init__(self, python: str | None = None) -> None:
        self.python = python or sys.executable
        self.enforces_memory = os.name != "nt"

    def _env(self, tmp: Path, seed: int) -> dict[str, str]:
        env = {
            "PYTHONHASHSEED": str(seed),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TMPDIR": str(tmp),
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "AMLAB_SANDBOX": "1",
        }
        # Only what the interpreter needs to start; no credentials are passed through.
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL"):
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def run(self, job_dir: Path, time_limit_s: float, memory_mb: int, seed: int) -> ProcessOutcome:
        tmp = job_dir / "tmp"
        cmd = [self.python, "-I", str(RUNNER_PATH), str(job_dir / "input"), str(job_dir / "output")]
        kwargs: dict[str, Any] = {}
        if os.name != "nt":
            kwargs["start_new_session"] = True
            kwargs["preexec_fn"] = _posix_limits(memory_mb, time_limit_s)
        try:
            proc = subprocess.run(
                cmd,
                cwd=job_dir / "work",
                env=self._env(tmp, seed),
                capture_output=True,
                timeout=time_limit_s,
                stdin=subprocess.DEVNULL,
                check=False,
                **kwargs,
            )
        except subprocess.TimeoutExpired as exc:
            return ProcessOutcome(None, _decode(exc.stdout), _decode(exc.stderr), True)
        return ProcessOutcome(proc.returncode, _decode(proc.stdout), _decode(proc.stderr), False)


def _posix_limits(memory_mb: int, time_limit_s: float):  # pragma: no cover - POSIX only
    def apply() -> None:
        import resource  # type: ignore[import-not-found,unused-ignore]

        limit = memory_mb * 1024 * 1024
        setrlimit = getattr(resource, "setrlimit")  # noqa: B009 - POSIX-only module
        setrlimit(getattr(resource, "RLIMIT_AS"), (limit, limit))  # noqa: B009
        cpu = int(time_limit_s) + 5
        setrlimit(getattr(resource, "RLIMIT_CPU"), (cpu, cpu))  # noqa: B009

    return apply


class DockerBackend(Backend):
    name = "docker"
    isolates_network = True
    enforces_memory = True

    def __init__(self, image: str, cpus: float = 1.0, docker: str = "docker") -> None:
        self.image = image
        self.cpus = cpus
        self.docker = docker

    def command(self, job_dir: Path, memory_mb: int, seed: int, name: str) -> list[str]:
        return [
            self.docker, "run", "--rm", "--name", name,
            "--network", "none",
            "--read-only",
            "--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m",
            "--cpus", str(self.cpus),
            "--pids-limit", "64",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--tmpfs", "/tmp:rw,size=512m",  # noqa: S108 - private tmpfs inside the container
            "-e", f"PYTHONHASHSEED={seed}", "-e", "OMP_NUM_THREADS=1", "-e", "TMPDIR=/tmp",
            "-v", f"{(job_dir / 'input').resolve()}:/job/input:ro",
            "-v", f"{(job_dir / 'output').resolve()}:/job/output:rw",
            "-v", f"{RUNNER_PATH.resolve()}:/opt/amlab/runner.py:ro",
            "-w", "/tmp",  # noqa: S108
            self.image,
            "python", "-I", "/opt/amlab/runner.py", "/job/input", "/job/output",
        ]

    def run(self, job_dir: Path, time_limit_s: float, memory_mb: int, seed: int) -> ProcessOutcome:
        name = f"amlab-{uuid.uuid4().hex[:12]}"
        cmd = self.command(job_dir, memory_mb, seed, name)
        # The container runs as nobody (65534), not as the host user who owns the job folder.
        # On Linux the bind-mounted output folder keeps its host mode, so it must be writable
        # for that user, or the runner cannot write predictions or even error.json. The folder
        # is private to this job; the input folder stays read-only.
        os.chmod(job_dir / "output", 0o777)  # noqa: S103
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=time_limit_s + 30,
                                  stdin=subprocess.DEVNULL, check=False)
        except subprocess.TimeoutExpired as exc:
            subprocess.run([self.docker, "kill", name], capture_output=True, check=False)
            return ProcessOutcome(None, _decode(exc.stdout), _decode(exc.stderr), True)
        except OSError as exc:
            raise SandboxUnavailable(f"docker cannot start: {exc}") from exc
        stderr = _decode(proc.stderr)
        if proc.returncode != 0 and _engine_failed(proc.returncode, stderr):
            raise SandboxUnavailable(f"docker: {stderr.strip()[-500:]}")
        return ProcessOutcome(proc.returncode, _decode(proc.stdout), stderr, False)

    def check(self) -> str | None:
        try:
            out = subprocess.run([self.docker, "image", "inspect", self.image],
                                 capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"docker cannot start: {exc}"
        if out.returncode != 0:
            return f"docker: {_decode(out.stderr).strip()[-500:] or 'image check failed'}"
        return None

    def available(self) -> bool:
        return self.check() is None


# What the docker CLI prints when the engine, not the container, failed. `docker run`
# exits with 125 for its own errors; on Windows a stopped engine gives exit code 1.
_ENGINE_ERRORS = (
    "failed to connect to the docker api",
    "cannot connect to the docker daemon",
    "error during connect",
    "is the docker daemon running",
    "docker daemon is not running",
)


def _engine_failed(returncode: int, stderr: str) -> bool:
    low = stderr.lower()
    return returncode == 125 or any(msg in low for msg in _ENGINE_ERRORS)


def make_backend(name: str, image: str | None = None) -> Backend:
    if name == "docker":
        return DockerBackend(image or os.environ.get("AMLAB_SANDBOX_IMAGE", "amlab-sandbox:0.2.0"))
    if name == "local":
        return LocalProcessBackend()
    raise ValueError(f"unknown sandbox backend '{name}' (use docker or local)")


class SandboxExecutor:
    """Writes a job directory, runs one fresh process, validates and returns predictions."""

    def __init__(self, backend: Backend, work_root: str | Path | None = None) -> None:
        self.backend = backend
        root = Path(work_root) if work_root else Path(tempfile.gettempdir()) / "amlab"
        self.work_root = root.resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)

    def run(self, job: SandboxJob) -> SandboxResult:
        job_dir = self.work_root / f"{job.label}-{uuid.uuid4().hex[:8]}"
        for sub in ("input", "output", "tmp", "work"):
            (job_dir / sub).mkdir(parents=True)
        self._write_inputs(job, job_dir / "input")
        started = time.perf_counter()
        outcome = self.backend.run(job_dir, job.time_limit_s, job.memory_mb, job.seed)
        result = self._collect(job, job_dir, outcome)
        result.wall_time_s = round(time.perf_counter() - started, 3)
        result.backend = self.backend.name
        shutil.rmtree(job_dir / "input", ignore_errors=True)
        shutil.rmtree(job_dir / "tmp", ignore_errors=True)
        if result.model_path is None:
            shutil.rmtree(job_dir, ignore_errors=True)
        return result

    @staticmethod
    def _write_inputs(job: SandboxJob, inp: Path) -> None:
        (inp / "pipeline.py").write_text(job.source, encoding="utf-8")
        has_train = job.train_X is not None
        if job.train_X is not None:
            if job.train_y is None:
                raise ValueError("train_X given without train_y")
            job.train_X.reset_index(drop=True).to_parquet(inp / "train_X.parquet", index=False)
            np.save(inp / "train_y.npy", np.asarray(job.train_y, dtype=np.int64),
                    allow_pickle=False)
        for name, frame in job.predict_sets.items():
            if not name.replace("_", "").isalnum():
                raise ValueError(f"invalid predict set name {name!r}")
            frame.reset_index(drop=True).to_parquet(inp / f"predict_{name}.parquet", index=False)
        if job.task == "predict":
            if job.model_path is None:
                raise ValueError("predict job needs model_path")
            shutil.copyfile(job.model_path, inp / "model.pkl")
        spec = {
            "task": job.task,
            "n_classes": job.n_classes,
            "seed": job.seed,
            "has_train": has_train,
            "predict_sets": list(job.predict_sets),
            "save_model": job.save_model,
        }
        (inp / "job.json").write_text(json.dumps(spec), encoding="utf-8")

    def _collect(self, job: SandboxJob, job_dir: Path, outcome: ProcessOutcome) -> SandboxResult:
        out = job_dir / "output"

        def fail(status: Status, error: str | None, **extra: Any) -> SandboxResult:
            return SandboxResult(status, error=error, stdout_tail=outcome.stdout,
                                 stderr_tail=outcome.stderr, **extra)

        if outcome.timed_out:
            return fail("timeout", f"exceeded {job.time_limit_s}s")
        if VIOLATION_MARKER in outcome.stderr or outcome.returncode == EXIT_VIOLATION:
            line = next((ln for ln in outcome.stderr.splitlines() if VIOLATION_MARKER in ln), "")
            msg = line.split(VIOLATION_MARKER, 1)[-1].strip() or "sandbox policy violation"
            return fail("violation", msg, violation=msg)
        if outcome.returncode in (137, -9):
            return fail("oom", "killed (memory limit)")
        if outcome.returncode != 0:
            err_file = out / "error.json"
            if err_file.exists():
                info = json.loads(err_file.read_text(encoding="utf-8"))
                msg = f"{info.get('type')}: {info.get('message')}"
                if info.get("type") == "MemoryError":
                    return fail("oom", msg)
                return fail("error", msg, meta=info)
            return fail("crash", f"exit code {outcome.returncode}")
        meta_file = out / "meta.json"
        if not meta_file.exists():
            return fail("invalid_output", "runner wrote no meta.json")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        preds: dict[str, np.ndarray] = {}
        for name, frame in job.predict_sets.items():
            path = out / f"preds_{name}.npy"
            try:
                arr = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as exc:
                return fail("invalid_output", f"{name}: {exc}")
            if arr.shape != (len(frame), job.n_classes) or not np.all(np.isfinite(arr)):
                return fail("invalid_output", f"{name}: bad prediction shape {arr.shape}")
            preds[name] = arr
        model_path = out / "model.pkl" if job.save_model and (out / "model.pkl").exists() else None
        size = model_path.stat().st_size / 1e6 if model_path else None
        return fail("ok", None, predictions=preds, meta=meta, model_path=model_path,
                    model_size_mb=size)


__all__ = [
    "Backend",
    "DockerBackend",
    "LocalProcessBackend",
    "SandboxExecutor",
    "SandboxJob",
    "SandboxResult",
    "SandboxUnavailable",
    "make_backend",
]
