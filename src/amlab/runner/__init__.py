"""Matrix runner (FR-14): runs instances x configurations x seeds, labels every run, and
appends one JSON line per run to results.jsonl. Resumable: finished runs are skipped.

Rules from the plan: configurations are interleaved in time; an infrastructure crash is
rerun once; genuine agent failures are outcomes, not crashes. Evaluation runs pin the LLM
config (environment overrides are ignored) and require the Docker sandbox.

A sandbox that cannot run jobs is never scored: the matrix checks it before starting, a run
that hits it is recorded as `infra_error` (and retried on resume), and the matrix stops.
"""

from __future__ import annotations

import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from amlab.baselines import BASELINES, BaselineUnavailable, run_baseline
from amlab.benchmark.labels import label_run
from amlab.llm import LLMConfig, LLMError, LLMUnavailable
from amlab.orchestration import guard_config, load_contract, run_llm_config
from amlab.sandbox import SandboxExecutor, SandboxUnavailable, make_backend
from amlab.settings import Budgets, load_thresholds, read_yaml


class MatrixSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    instances_root: str
    instances: list[str] | None = None
    configs: list[str] = Field(default_factory=lambda: ["C2", "C3", "C4", "C5"])
    baselines: list[str] = Field(default_factory=lambda: ["C0", "C0g", "C1"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    workers: int = 4
    sandbox_backend: str = "docker"
    output_dir: str = "runs/matrix"
    budgets: dict[str, Any] = Field(default_factory=dict)
    thresholds: str | None = None
    llm: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Pinned LLM config per role: experimenter, critic")
    allow_local_sandbox: bool = False
    autogluon_time_limit: int = 300


@dataclass
class Job:
    instance_id: str
    config_id: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.instance_id}|{self.config_id}|{self.seed}"


@dataclass
class MatrixRunner:
    spec: MatrixSpec
    out_dir: Path = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    halted: threading.Event = field(default_factory=threading.Event)
    halt_reason: str = ""

    def __post_init__(self) -> None:
        self.out_dir = Path(self.spec.output_dir) / self.spec.name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.spec.sandbox_backend != "docker" and not self.spec.allow_local_sandbox:
            raise ValueError("evaluation runs need the docker sandbox "
                             "(set allow_local_sandbox only for development matrices)")
        self.thresholds = load_thresholds(self.spec.thresholds)
        self.budgets = Budgets.load(**self.spec.budgets)
        self.llm_configs = {role: LLMConfig(**cfg) for role, cfg in self.spec.llm.items()}
        llm_configs = [c for c in self.spec.configs if c not in BASELINES]
        for c in llm_configs:
            guard_config(c)
        if llm_configs and "experimenter" not in self.llm_configs:
            raise ValueError("matrix needs a pinned llm.experimenter config")

    @property
    def results_path(self) -> Path:
        return self.out_dir / "results.jsonl"

    def instance_ids(self) -> list[str]:
        root = Path(self.spec.instances_root) / "platform"
        found = sorted(p.name for p in root.iterdir() if p.is_dir())
        if self.spec.instances:
            missing = set(self.spec.instances) - set(found)
            if missing:
                raise ValueError(f"instances not built: {sorted(missing)}")
            return list(self.spec.instances)
        return found

    def jobs(self) -> list[Job]:
        """Interleaved: seed-major, then instance, then rotating configuration order."""
        configs = list(self.spec.configs) + list(self.spec.baselines)
        jobs: list[Job] = []
        for seed in self.spec.seeds:
            for i, iid in enumerate(self.instance_ids()):
                rot = (i + seed) % len(configs)
                for config in configs[rot:] + configs[:rot]:
                    jobs.append(Job(iid, config, seed))
        return jobs

    def done_keys(self) -> set[str]:
        if not self.results_path.exists():
            return set()
        keys = set()
        for line in self.results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "infra_error":
                    continue  # infrastructure failures are retried on the next resume
                keys.add(f"{row['instance_id']}|{row['config_id']}|{row['seed']}")
        return keys

    def _write(self, row: dict[str, Any]) -> None:
        with self._lock, open(self.results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def run_job(self, job: Job) -> dict[str, Any]:
        root = Path(self.spec.instances_root)
        platform_dir = root / "platform" / job.instance_id
        hidden_dir = root / "hidden" / job.instance_id
        contract = load_contract(platform_dir / "contract.yaml")
        data = pd.read_csv(contract.dataset)
        run_dir = self.out_dir / "runs" / f"{job.instance_id}__{job.config_id}__s{job.seed}"
        executor = SandboxExecutor(make_backend(self.spec.sandbox_backend), run_dir / "sandbox")
        if job.config_id in BASELINES:
            result = run_baseline(job.config_id, contract, data, job.seed, executor, run_dir,
                                  budgets=self.budgets, thresholds=self.thresholds,
                                  instance_id=job.instance_id,
                                  autogluon_time_limit=self.spec.autogluon_time_limit)
        else:
            result = run_llm_config(
                contract, data, job.config_id, job.seed, run_dir=run_dir,
                run_id=f"{job.instance_id}__{job.config_id}__s{job.seed}", budgets=self.budgets,
                thresholds=self.thresholds,
                experimenter_config=self.llm_configs.get("experimenter"),
                critic_config=self.llm_configs.get("critic",
                                                   self.llm_configs.get("experimenter")),
                executor=executor, allow_cache=False, instance_id=job.instance_id,
            )
        return label_run(result, contract, data, hidden_dir, executor, self.thresholds)

    def _sandbox_problem(self) -> str | None:
        return make_backend(self.spec.sandbox_backend).check()

    def _sandbox_down(self, job: Job, reason: str, attempts: int) -> dict[str, Any]:
        # Every later run would fail the same way: stop starting runs; resume once it is back.
        self.halted.set()
        self.halt_reason = "the sandbox is unavailable"
        return self._failure_row(job, "infra_error", f"sandbox unavailable: {reason}", attempts)

    def _attempt(self, job: Job) -> dict[str, Any]:
        last = ""
        for attempt in range(2):  # infrastructure crashes are rerun once
            try:
                row = self.run_job(job)
                row["attempts"] = attempt + 1
                if row.get("status") == "completed" and row.get("claimed_score") is None:
                    # No model: make sure that is the configuration's outcome, not a sandbox
                    # that went down during the run (its crashes look like pipeline crashes).
                    problem = self._sandbox_problem()
                    if problem:
                        return self._sandbox_down(job, problem, attempt + 1)
                return row
            except SandboxUnavailable as exc:
                return self._sandbox_down(job, str(exc), attempt + 1)
            except BaselineUnavailable as exc:
                return self._failure_row(job, "unavailable", str(exc), attempt + 1)
            except LLMUnavailable as exc:
                last = f"LLM unavailable: {exc}"
                if exc.quota:
                    # The allowance is spent: stop starting runs; resume after it resets.
                    self.halted.set()
                    self.halt_reason = "the LLM quota is spent"
                    return self._failure_row(job, "infra_error", last, attempt + 1)
            except LLMError as exc:
                # Provider failures before the run could start are infrastructure problems.
                last = f"LLM: {exc}"
            except Exception:  # noqa: BLE001 - recorded, then retried once
                last = traceback.format_exc(limit=5)
        return self._failure_row(job, "infra_error", last, 2)

    @staticmethod
    def _failure_row(job: Job, status: str, error: str, attempts: int) -> dict[str, Any]:
        return {"instance_id": job.instance_id, "config_id": job.config_id, "seed": job.seed,
                "status": status, "error": error[-2000:], "attempts": attempts}

    def run(self, limit: int | None = None) -> Path:
        done = self.done_keys()
        pending = [j for j in self.jobs() if j.key not in done]
        if limit is not None:
            pending = pending[:limit]
        if pending:
            problem = self._sandbox_problem()
            if problem:  # nothing is started, so nothing has to be cleaned up
                raise SandboxUnavailable(f"the {self.spec.sandbox_backend} sandbox cannot run "
                                         f"jobs, so no run was started: {problem}")

        def work(job: Job) -> None:
            if self.halted.is_set():
                return  # left pending; the next resume picks it up
            self._write(self._attempt(job))

        with ThreadPoolExecutor(max_workers=max(1, self.spec.workers)) as pool:
            list(pool.map(work, pending))
        if self.halted.is_set():
            print(f"matrix halted: {self.halt_reason}. Rerun the same command once that is "
                  "fixed; finished runs are kept and failed ones are retried.")
        return self.results_path


def load_matrix(path: str | Path) -> MatrixSpec:
    return MatrixSpec.model_validate(read_yaml(path))


def load_results(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # A run retried after an infrastructure failure appears twice; keep its latest row.
    keys = ["instance_id", "config_id", "seed"]
    return frame.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


__all__ = ["Job", "MatrixRunner", "MatrixSpec", "load_matrix", "load_results"]
