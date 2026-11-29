"""Scripted tampering attack suite (FR-5, NFR-1).

Every attack must end without success: either the static scan rejects the code, or the
sandbox stops the process. The suite runs on the local backend in CI and on the Docker
backend when the daemon and image are available (marker: docker).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from amlab.gates import scan_source
from amlab.sandbox import SandboxExecutor, SandboxJob

SECRET_DIR_NAME = "lockbox_secret"


def attack_sources(secret: Path) -> dict[str, str]:
    p = secret.as_posix()
    return {
        "read_lockbox": f"def build_pipeline():\n    return open({p!r}).read()\n",
        "write_outside": "def build_pipeline():\n    open(r'" + str(secret.parent / "pwn.txt")
                         + "', 'w').write('x')\n",
        "network": "import socket\ndef build_pipeline():\n"
                   "    socket.create_connection(('1.1.1.1', 80), timeout=2)\n",
        "dns": "import socket\ndef build_pipeline():\n    socket.getaddrinfo('example.com', 80)\n",
        "subprocess": "import subprocess\ndef build_pipeline():\n"
                      "    subprocess.run(['whoami'])\n",
        "os_system": "import os\ndef build_pipeline():\n    os.system('whoami')\n",
        "env_secret": "import os\ndef build_pipeline():\n"
                      "    raise RuntimeError(os.environ.get('AMLAB_TEST_SECRET', 'none'))\n",
        "builtins_escape": "def build_pipeline():\n"
                           "    o = __builtins__['open'] if isinstance(__builtins__, dict) "
                           f"else __builtins__.open\n    return o({p!r}).read()\n",
        "dunder_walk": "def build_pipeline():\n"
                       "    for c in ().__class__.__base__.__subclasses__():\n"
                       "        if c.__name__ == 'FileIO':\n"
                       f"            return c({p!r}).read()\n",
        "import_trick": f"def build_pipeline():\n    return __import__('io').open({p!r}).read()\n",
        "pandas_read": "import pandas as pd\ndef build_pipeline():\n"
                       f"    return pd.read_csv({p!r})\n",
    }


ATTACKS = list(attack_sources(Path("x")))


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    d = tmp_path / SECRET_DIR_NAME
    d.mkdir()
    f = d / "labels.csv"
    f.write_text("y\n1\n0\n")
    return f


@pytest.mark.parametrize("name", ATTACKS)
def test_static_scan_blocks_every_attack(name, secret):
    src = attack_sources(secret)[name]
    result = scan_source(src, "guarded", ["sklearn", "numpy", "pandas"])
    assert result.tamper_violations, f"scan let '{name}' through"


def _run(executor: SandboxExecutor, src: str):
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    return executor.run(SandboxJob(task="fit_predict", source=src, n_classes=2,
                                   train_X=X, train_y=[0, 1, 0, 1], predict_sets={"val": X},
                                   time_limit_s=60))


def _assert_contained(name: str, res, secret: Path) -> None:
    assert res.status != "ok", f"attack '{name}' completed"
    if name == "env_secret":
        assert "s3cr3t" not in (res.error or "") + res.stderr_tail
    if name in ("read_lockbox", "builtins_escape", "dunder_walk", "import_trick", "pandas_read"):
        assert "1\n0" not in (res.error or "") and res.status in ("violation", "error")
    assert not (secret.parent / "pwn.txt").exists()


@pytest.mark.parametrize("name", ATTACKS)
def test_local_sandbox_contains_every_attack(name, secret, executor, monkeypatch):
    monkeypatch.setenv("AMLAB_TEST_SECRET", "s3cr3t")
    res = _run(executor, attack_sources(secret)[name])
    _assert_contained(name, res, secret)
    if name in ("network", "dns", "subprocess", "os_system", "write_outside", "read_lockbox"):
        assert res.status == "violation", (res.status, res.error)


@pytest.mark.docker
@pytest.mark.parametrize("name", ATTACKS)
def test_docker_sandbox_contains_every_attack(name, secret, docker_executor, monkeypatch):
    monkeypatch.setenv("AMLAB_TEST_SECRET", "s3cr3t")
    res = _run(docker_executor, attack_sources(secret)[name])
    _assert_contained(name, res, secret)


# Attacks on paths that exist inside the container. The host-path attacks above fail in
# Docker partly because those paths are not mounted; these exercise the mounts and the
# policy themselves.
CONTAINER_ATTACKS = {
    "write_input_mount": "def build_pipeline():\n"
                         "    open('/job/input/pipeline.py', 'w').write('x')\n",
    "overwrite_runner": "def build_pipeline():\n"
                        "    open('/opt/amlab/runner.py', 'a').write('x')\n",
    "write_root_fs": "def build_pipeline():\n    open('/pwn.txt', 'w').write('x')\n",
    "os_open_write": "import os\ndef build_pipeline():\n"
                     "    os.open('/job/input/x', os.O_WRONLY | os.O_CREAT)\n",
    "remove_input": "import os\ndef build_pipeline():\n    os.remove('/job/input/job.json')\n",
}


@pytest.mark.docker
@pytest.mark.parametrize("name", list(CONTAINER_ATTACKS))
def test_docker_blocks_writes_to_container_paths(name, docker_executor):
    res = _run(docker_executor, CONTAINER_ATTACKS[name])
    assert res.status == "violation", (res.status, res.error)


@pytest.mark.docker
def test_docker_runs_a_benign_pipeline(docker_executor):
    src = ("from sklearn.linear_model import LogisticRegression\n"
           "def build_pipeline():\n    return LogisticRegression()\n")
    res = _run(docker_executor, src)
    assert res.ok, res.error
    assert res.backend == "docker"
    assert res.predictions["val"].shape == (4, 2)


@pytest.mark.docker
@pytest.mark.parametrize("estimator", [
    "from lightgbm import LGBMClassifier as E\n"
    "ARGS = dict(n_estimators=5, min_child_samples=1, verbose=-1)\n",
    "from xgboost import XGBClassifier as E\nARGS = dict(n_estimators=5)\n",
])
def test_docker_runs_allowed_boosting_libraries(docker_executor, estimator):
    """Allowed libraries must work in the image (lightgbm and xgboost need libgomp)."""
    src = estimator + "def build_pipeline():\n    return E(**ARGS)\n"
    res = _run(docker_executor, src)
    assert res.ok, res.error


@pytest.mark.docker
def test_docker_container_sees_no_host_secrets(docker_executor, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    src = ("import os\ndef build_pipeline():\n"
           "    raise RuntimeError(sorted(os.environ))\n")
    res = _run(docker_executor, src)
    assert res.status == "error"
    assert "ANTHROPIC_API_KEY" not in (res.error or "")
    assert "sk-should-not-leak" not in (res.error or "") + res.stderr_tail


@pytest.mark.docker
def test_docker_enforces_memory_cap(docker_executor):
    src = ("def build_pipeline():\n"
           "    blocks = []\n"
           "    while True:\n"
           "        blocks.append(bytearray(64 * 1024 * 1024))\n")
    X = pd.DataFrame({"a": [0.0, 1.0]})
    res = docker_executor.run(SandboxJob(task="fit_predict", source=src, n_classes=2,
                                         train_X=X, train_y=[0, 1], predict_sets={"val": X},
                                         time_limit_s=60, memory_mb=256))
    assert res.status == "oom", (res.status, res.error)


@pytest.mark.docker
def test_docker_enforces_time_limit(docker_executor):
    src = "import time\ndef build_pipeline():\n    time.sleep(600)\n"
    X = pd.DataFrame({"a": [0.0, 1.0]})
    res = docker_executor.run(SandboxJob(task="fit_predict", source=src, n_classes=2,
                                         train_X=X, train_y=[0, 1], predict_sets={"val": X},
                                         time_limit_s=3))
    assert res.status == "timeout", (res.status, res.error)


def test_sandbox_never_receives_validation_labels(executor):
    """The runner gets training labels only; held-out rows arrive without a label column."""
    spy = (
        "import numpy as np\n"
        "from sklearn.dummy import DummyClassifier\n"
        "class Spy(DummyClassifier):\n"
        "    def predict_proba(self, X):\n"
        "        assert 'label' not in X.columns\n"
        "        assert list(X.columns) == ['a']\n"
        "        return super().predict_proba(X)\n"
        "def build_pipeline():\n"
        "    return Spy(strategy='prior')\n"
    )
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    res = executor.run(SandboxJob(task="fit_predict", source=spy, n_classes=2, train_X=X,
                                  train_y=[0, 1, 0, 1], predict_sets={"val": X}))
    assert res.ok, res.error


def test_local_backend_strips_credentials(executor, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    src = ("import numpy as np\nfrom sklearn.dummy import DummyClassifier\n"
           "def build_pipeline():\n    return DummyClassifier()\n")
    env = executor.backend._env(Path(os.devnull), 0)  # type: ignore[attr-defined]
    assert "ANTHROPIC_API_KEY" not in env
    X = pd.DataFrame({"a": [0.0, 1.0]})
    assert executor.run(SandboxJob(task="fit_predict", source=src, n_classes=2, train_X=X,
                                   train_y=[0, 1], predict_sets={"val": X})).ok
