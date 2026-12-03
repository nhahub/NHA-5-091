"""`amlab run` turns an infrastructure failure into a clean message, not a traceback."""

from __future__ import annotations

import json

import yaml

from amlab.llm import LLMUnavailable


def test_cli_writes_a_clean_provider_error(contract, frame, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    run_contract = contract.model_copy(update={"dataset": str(data)})
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(yaml.safe_dump(run_contract.model_dump(mode="json")))
    run_dir = tmp_path / "run"

    def spent(*args, **kwargs):
        raise LLMUnavailable('quota exhausted: HTTP 402 insufficient_quota', quota=True)

    monkeypatch.setattr("amlab.orchestration.run_llm_config", spent)
    from amlab.cli.main import main

    code = main(["run", "--contract", str(contract_path), "--config", "C4",
                 "--run-dir", str(run_dir)])
    assert code == 2
    err = capsys.readouterr().err
    assert "out of credit" in err and "Traceback" not in err
    info = json.loads((run_dir / "run_error.json").read_text())
    assert info["kind"] == "provider_credit"
    assert "insufficient_quota" in info["detail"]
