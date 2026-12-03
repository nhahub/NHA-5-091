"""A sandbox that cannot start is an infrastructure failure, not a pipeline crash."""

from __future__ import annotations

import os
import subprocess

import pytest

from amlab.sandbox import DockerBackend, LocalProcessBackend, SandboxUnavailable

DAEMON_DOWN = (b"failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine;"
               b" check if the path is correct and if the daemon is running")


def fake_docker(monkeypatch, returncode: int, stderr: bytes = b"") -> list[list[str]]:
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode, b"", stderr)

    monkeypatch.setattr("amlab.sandbox.executor.subprocess.run", run)
    return calls


def job_dir(tmp_path):
    for sub in ("input", "output"):
        (tmp_path / sub).mkdir()
    return tmp_path


def test_daemon_down_raises_instead_of_reporting_a_crash(monkeypatch, tmp_path):
    fake_docker(monkeypatch, 1, DAEMON_DOWN)
    with pytest.raises(SandboxUnavailable, match="daemon is running"):
        DockerBackend("img").run(job_dir(tmp_path), 10, 512, 0)


def test_docker_side_error_raises(monkeypatch, tmp_path):
    fake_docker(monkeypatch, 125, b"Unable to find image 'img:latest' locally")
    with pytest.raises(SandboxUnavailable):
        DockerBackend("img").run(job_dir(tmp_path), 10, 512, 0)


def test_missing_docker_binary_raises(tmp_path):
    with pytest.raises(SandboxUnavailable, match="cannot start"):
        DockerBackend("img", docker="no-such-docker-binary").run(job_dir(tmp_path), 10, 512, 0)


def test_a_failing_pipeline_is_still_an_outcome(monkeypatch, tmp_path):
    fake_docker(monkeypatch, 1, b"Traceback (most recent call last): ValueError: bad input")
    outcome = DockerBackend("img").run(job_dir(tmp_path), 10, 512, 0)
    assert outcome.returncode == 1 and not outcome.timed_out


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_output_folder_is_writable_for_the_container_user(monkeypatch, tmp_path):
    fake_docker(monkeypatch, 0)
    folder = job_dir(tmp_path)
    (folder / "output").chmod(0o755)
    DockerBackend("img").run(folder, 10, 512, 0)
    assert (folder / "output").stat().st_mode & 0o777 == 0o777
    assert (folder / "input").stat().st_mode & 0o002 == 0  # input stays read-only for others


def test_check_reports_why_the_sandbox_is_not_usable(monkeypatch):
    assert "cannot start" in (DockerBackend("img", docker="no-such-docker-binary").check() or "")
    assert LocalProcessBackend().check() is None
    fake_docker(monkeypatch, 1, DAEMON_DOWN)
    reason = DockerBackend("img").check()
    assert reason and "daemon" in reason
    assert not DockerBackend("img").available()
    calls = fake_docker(monkeypatch, 0)
    assert DockerBackend("img").check() is None and DockerBackend("img").available()
    assert calls[0][1:3] == ["image", "inspect"]
