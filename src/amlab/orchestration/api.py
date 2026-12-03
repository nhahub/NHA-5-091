"""Entry point for one LLM run: builds clients, sandbox and session, then runs the graph."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from amlab.contracts import GoalContract
from amlab.llm import LLMClient, LLMConfig, build_client, load_llm_config
from amlab.orchestration.configs import guard_config
from amlab.orchestration.graph import execute
from amlab.orchestration.session import RunResult, RunSession, RunSettings
from amlab.sandbox import SandboxExecutor, make_backend
from amlab.settings import Budgets, Thresholds, load_thresholds, runs_dir, sandbox_backend_name

if TYPE_CHECKING:
    from amlab.assist import Assist


def load_contract(path: str | Path) -> GoalContract:
    from amlab.settings import read_yaml

    data = read_yaml(path)
    contract = GoalContract.model_validate(data)
    dataset = Path(contract.dataset)
    if not dataset.is_absolute():
        contract = contract.model_copy(update={"dataset": str(Path(path).parent / dataset)})
    return contract


def load_dataset(contract: GoalContract) -> pd.DataFrame:
    data = pd.read_csv(contract.dataset)
    contract.validate_against_columns(list(data.columns))
    return data


def run_llm_config(
    contract: GoalContract,
    data: pd.DataFrame,
    config_id: str,
    seed: int,
    *,
    run_dir: Path | None = None,
    run_id: str | None = None,
    budgets: Budgets | None = None,
    thresholds: Thresholds | None = None,
    experimenter_config: LLMConfig | None = None,
    critic_config: LLMConfig | None = None,
    experimenter_llm: LLMClient | None = None,
    critic_llm: LLMClient | None = None,
    executor: SandboxExecutor | None = None,
    llm_config_path: str | Path = "configs/llm.yaml",
    allow_cache: bool = False,
    instance_id: str | None = None,
    assist: Assist | None = None,
    cheap_config: LLMConfig | None = None,
) -> RunResult:
    """Run one LLM configuration. `assist` and `cheap_config` are stretch features for
    interactive runs (`amlab run`); the matrix runner never passes them."""
    cfg = guard_config(config_id)
    budgets = budgets or Budgets.load()
    thresholds = thresholds or load_thresholds()
    llm_record: dict[str, Any] = {}
    if experimenter_llm is None:
        experimenter_config = experimenter_config or load_llm_config(
            "experimenter", llm_config_path)
        experimenter_llm = build_client(experimenter_config, role="experimenter",
                                        allow_cache=allow_cache)
    if cfg.has_critic and critic_llm is None:
        if cfg.critic == "self":
            # Self-review (C6) is the same agent: always the Experimenter's backbone.
            critic_config = experimenter_config or load_llm_config(
                "experimenter", llm_config_path)
        else:
            critic_config = critic_config or load_llm_config("critic", llm_config_path)
        critic_llm = build_client(critic_config, role="critic", allow_cache=allow_cache)
    cheap_llm: LLMClient | None = None
    if assist is not None and cheap_config is not None:
        from amlab.assist import RoutedClient

        cheap_llm = build_client(cheap_config, role="experimenter-cheap",
                                 allow_cache=allow_cache)
        assist.router = RoutedClient(cheap=cheap_llm, strong=experimenter_llm)
        experimenter_llm = assist.router
    for role, conf, client in (("experimenter", experimenter_config, experimenter_llm),
                               ("experimenter_cheap", cheap_config, cheap_llm),
                               ("critic", critic_config, critic_llm)):
        if client is not None:
            llm_record[role] = conf.public_dict() if conf else {
                "provider": client.provider, "model": client.model}
            if conf:
                llm_record[role]["fingerprint"] = conf.fingerprint()
    run_id = run_id or f"{cfg.config_id}-s{seed}-{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%S%f}"
    run_dir = run_dir or runs_dir() / run_id
    if executor is None:
        executor = SandboxExecutor(make_backend(sandbox_backend_name()), run_dir / "sandbox")
    settings = RunSettings(
        config=cfg, seed=seed, budgets=budgets, thresholds=thresholds,
        experimenter_llm=experimenter_llm, critic_llm=critic_llm, executor=executor,
        run_dir=run_dir, run_id=run_id, llm_configs=llm_record, instance_id=instance_id,
        assist=assist,
    )
    session = RunSession(contract, data, settings)
    result = execute(session)
    from amlab.reporting import write_cost_report, write_scorecard

    write_scorecard(result, session)
    write_cost_report(Path(result.run_dir))
    return result
