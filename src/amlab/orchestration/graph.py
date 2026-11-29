"""LangGraph orchestration of one run: decide -> run / submit -> ... -> finish.

The graph only routes. Every node delegates to `RunSession`, which holds the services.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from amlab.contracts import ExperimentSpec
from amlab.llm import LLMError, LLMUnavailable, TokenBudgetExceeded
from amlab.orchestration.session import RunResult, RunSession


class RunState(TypedDict, total=False):
    next: str
    decision: dict[str, Any]
    end_reason: str


def build_graph(session: RunSession):
    def decide(state: RunState) -> RunState:
        reason = session.budget_reason()
        if reason:
            return {"next": "finish", "end_reason": reason}
        try:
            decision = session.decide()
        except TokenBudgetExceeded:
            return {"next": "finish", "end_reason": "experimenter token cap reached"}
        except LLMUnavailable:
            raise  # provider outage or quota: an infrastructure failure, not a run outcome
        except LLMError as exc:
            session.ledger.append("agent_error", {"role": "experimenter", "error": str(exc)})
            return {"next": "finish", "end_reason": f"experimenter LLM error: {exc}"}
        if decision.action == "run" and session.experiments_left <= 0:
            return {"next": "finish", "end_reason": "experiment cap reached"}
        if decision.action == "stop":
            return {"next": "finish", "end_reason": f"experimenter stopped: {decision.rationale}"}
        return {"next": decision.action, "decision": decision.model_dump()}

    def run_experiment(state: RunState) -> RunState:
        decision = state["decision"]
        session.run_experiment(ExperimentSpec.model_validate(decision["spec"]),
                               decision.get("rationale", ""))
        return {"next": "decide"}

    def submit(state: RunState) -> RunState:
        decision = state["decision"]
        try:
            outcome = session.submit(decision.get("experiment_id"), decision.get("rationale", ""))
        except LLMUnavailable:
            raise
        except LLMError as exc:
            session.ledger.append("agent_error", {"role": "critic", "error": str(exc)})
            return {"next": "finish", "end_reason": f"critic LLM error: {exc}"}
        if outcome == "finish":
            return {"next": "finish", "end_reason": "candidate accepted"}
        return {"next": "decide"}

    def route(state: RunState) -> str:
        return state["next"]

    graph = StateGraph(RunState)
    graph.add_node("decide", decide)
    graph.add_node("run", run_experiment)
    graph.add_node("submit", submit)
    graph.set_entry_point("decide")
    graph.add_conditional_edges("decide", route, {"run": "run", "submit": "submit",
                                                  "finish": END})
    graph.add_edge("run", "decide")
    graph.add_conditional_edges("submit", route, {"decide": "decide", "finish": END})
    return graph.compile()


def execute(session: RunSession) -> RunResult:
    graph = build_graph(session)
    limit = session.s.budgets.max_experiments * 6 + 20
    final_state = graph.invoke({"next": "decide"}, config={"recursion_limit": limit})
    session.end_reason = final_state.get("end_reason", "graph ended")
    return session.finish()
