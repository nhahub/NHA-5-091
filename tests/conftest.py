from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from amlab.contracts import GoalContract
from amlab.sandbox import DockerBackend, LocalProcessBackend, SandboxExecutor
from amlab.settings import Budgets, load_thresholds
from tests.helpers import make_frame


@pytest.fixture(scope="session")
def thresholds():
    return load_thresholds()


@pytest.fixture
def budgets():
    return Budgets.load(n_folds=3, max_parallel_folds=3, max_experiments=4, wall_time_s=900,
                        experimenter_tokens=200_000, critic_tokens=100_000)


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture
def leaky_frame() -> pd.DataFrame:
    return make_frame(leak=0.995)


@pytest.fixture
def contract() -> GoalContract:
    return GoalContract(dataset="data.csv", target="label", task="binary", metric="roc_auc",
                        success_threshold=0.8)


@pytest.fixture
def executor(tmp_path: Path) -> SandboxExecutor:
    return SandboxExecutor(LocalProcessBackend(), tmp_path / "sandbox")


def docker_ready(image: str = "amlab-sandbox:0.1.0") -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        out = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                             timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0


@pytest.fixture
def docker_executor(tmp_path: Path) -> SandboxExecutor:
    if not docker_ready():
        pytest.skip("Docker daemon or the amlab-sandbox image is not available")
    return SandboxExecutor(DockerBackend("amlab-sandbox:0.1.0"), tmp_path / "sandbox")
