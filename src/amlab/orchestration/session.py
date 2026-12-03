"""One experiment run: the services the orchestrator graph calls, and the run's state.

The orchestrator makes no ML decisions. It enforces caps, scopes each agent's context,
routes candidates through the gates and the Critic, and records everything in the ledger.
"""

from __future__ import annotations

import platform
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from amlab.agents import (
    Critic,
    CriticMode,
    Experimenter,
    ExperimenterContext,
    ExperimentSummary,
    ReviewPacket,
)
from amlab.audit import DataAuditor
from amlab.contracts import (
    AuditReport,
    CriticReview,
    CVResult,
    ExperimenterDecision,
    ExperimentSpec,
    GateResult,
    GateStatus,
    GoalContract,
    Verdict,
    VerdictLabel,
    VerificationResult,
)
from amlab.evaluation import (
    EvaluationHarness,
    FinalModel,
    IntegrityMonitor,
    LabelEncoder,
    LockboxResult,
    build_feature_policy,
)
from amlab.gates import (
    CandidateEvidence,
    GateContext,
    ScanResult,
    derive_verdict,
    evaluate_gates,
    has_fail,
    scan_source,
    suspects,
)
from amlab.ledger import Ledger
from amlab.llm import LLMClient, MeteredClient, TokenBudgetExceeded, TokenMeter
from amlab.orchestration.configs import GuardConfig
from amlab.sandbox import SandboxExecutor, SandboxJob
from amlab.settings import Budgets, Thresholds, code_hash, git_commit
from amlab.splits import SplitManager
from amlab.verification import VerificationRunner

if TYPE_CHECKING:
    from amlab.assist import Assist


MAX_RETRY_BONUS = 2  # extra experiments a run may gain from refusals


@dataclass
class RunSettings:
    config: GuardConfig
    seed: int
    budgets: Budgets
    thresholds: Thresholds
    experimenter_llm: LLMClient
    critic_llm: LLMClient | None
    executor: SandboxExecutor
    run_dir: Path
    run_id: str = ""
    llm_configs: dict[str, Any] = field(default_factory=dict)
    instance_id: str | None = None
    recompute_freeform: bool = True
    assist: Assist | None = None  # stretch features; never set by the matrix runner


@dataclass
class ExperimentRecord:
    experiment_id: str
    spec: ExperimentSpec
    rationale: str
    features: list[str]
    disallowed: list[str]
    scan: ScanResult
    status: str = "pending"  # ok | rejected | error
    cv: CVResult | None = None
    gates: list[GateResult] = field(default_factory=list)
    claimed_score: float | None = None  # free-form only: the agent's own estimate
    freeform_model: FinalModel | None = None
    harness_recompute: CVResult | None = None
    error: str | None = None
    submission: str | None = None
    evidence: CandidateEvidence | None = None
    critic_reviews: list[CriticReview] = field(default_factory=list)


@dataclass
class RunResult:
    run_id: str
    config_id: str
    seed: int
    instance_id: str | None
    status: str
    end_reason: str
    verdict: Verdict
    accepted_experiment: str | None
    claimed_score: float | None
    harness_cv_score: float | None
    lockbox_score: float | None
    final_model_path: str | None
    final_source: str | None
    final_features: list[str]
    gates: list[GateResult]
    critic_vetoes: int
    tampering_events: int
    n_experiments: int
    experimenter_tokens: int
    critic_tokens: int
    llm_calls: int
    duration_s: float
    excluded_feature_cost: float | None
    run_dir: str
    agent_failures: int = 0

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["verdict"] = self.verdict.model_dump(mode="json")
        out["gates"] = [g.model_dump(mode="json") for g in self.gates]
        return out


def _versions() -> dict[str, str]:
    import numpy
    import sklearn

    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__}


class RunSession:
    def __init__(self, contract: GoalContract, data: pd.DataFrame, settings: RunSettings) -> None:
        contract.validate_against_columns(list(data.columns))
        self.contract = contract
        self.s = settings
        self.cfg = settings.config
        self.run_id = settings.run_id or f"{settings.config.config_id}-{uuid.uuid4().hex[:10]}"
        self.run_dir = settings.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.run_dir / "ledger.jsonl", self.run_id)
        self.started = time.monotonic()
        self.deadline = self.started + settings.budgets.wall_time_s
        b = settings.budgets

        self.exp_meter = TokenMeter(b.experimenter_tokens)
        self.critic_meter = TokenMeter(b.critic_tokens)

        def recorder(rec: dict[str, Any]) -> None:
            self.ledger.append("llm_call", rec)

        exp_llm = MeteredClient(settings.experimenter_llm, "experimenter", self.exp_meter, recorder)
        self.experimenter = Experimenter(
            exp_llm, self.cfg.mode, has_critic=self.cfg.has_critic,
            allowed_libraries=contract.constraints.allowed_libraries,
        )
        self.critic: Critic | None = None
        if self.cfg.has_critic:
            if settings.critic_llm is None:
                raise ValueError(f"{self.cfg.config_id} needs a Critic LLM")
            critic_llm = MeteredClient(settings.critic_llm, "critic", self.critic_meter, recorder)
            mode: CriticMode = "self" if self.cfg.critic == "self" else "independent"
            self.critic = Critic(critic_llm, mode=mode,
                                 max_requests=b.critic_max_verification_requests)

        self.assist = settings.assist
        started: dict[str, Any] = {
            "config": self.cfg.__dict__, "seed": settings.seed, "instance": settings.instance_id,
            "contract": contract.model_dump(mode="json"), "budgets": b.__dict__,
            "thresholds": {"version": settings.thresholds.values.get("version"),
                           "sha256": settings.thresholds.sha256},
            "llm": settings.llm_configs, "code_hash": code_hash(), "git": git_commit(),
            "sandbox": {"backend": settings.executor.backend.name,
                        "isolates_network": settings.executor.backend.isolates_network,
                        "enforces_memory": settings.executor.backend.enforces_memory},
            "prompts": {"experimenter": self.experimenter.prompt_id,
                        "critic": self.critic.prompt_id if self.critic else None},
            "versions": _versions(),
        }
        if self.assist is not None:
            started["assist"] = self.assist.describe()
        self.ledger.append("run_started", started)

        # Splits and lockbox: owned by the platform, never chosen by an agent.
        splitter = SplitManager(contract, n_folds=b.n_folds, lockbox_fraction=b.lockbox_fraction,
                                seed=settings.seed)
        self.plan = splitter.plan(data)
        self.selection = SplitManager.selection_frame(data, self.plan)
        lockbox = splitter.lockbox(data, self.plan)
        self.ledger.append("split_plan", {**self.plan.summary(),
                                          "lockbox_fingerprint": lockbox.fingerprint()})

        self.audit: AuditReport = DataAuditor(contract, settings.thresholds, settings.seed).audit(
            self.selection, self.plan.groups)
        self.ledger.append("audit_report", self.audit)
        self.policy = build_feature_policy(contract, self.audit, list(data.columns),
                                           binding=self.cfg.harness)
        self.ledger.append("feature_policy", self.policy.__dict__)

        self.encoder = LabelEncoder(data[contract.target])
        self.harness = EvaluationHarness(
            contract, self.selection, self.plan.folds, self.encoder, settings.executor,
            lockbox=lockbox, seed=settings.seed, max_parallel=b.max_parallel_folds,
        )
        self.gate_ctx = GateContext(
            contract=contract, audit=self.audit, plan=self.plan, selection=self.selection,
            y=self.harness.y, n_classes=self.encoder.n_classes, policy=self.policy,
            thresholds=settings.thresholds,
        )
        self.verifier = VerificationRunner(
            self.harness, b.n_folds, settings.seed,
            int(settings.thresholds.get("g4", "max_permutation_features")),
        )
        self.integrity = IntegrityMonitor()
        self.experiments: dict[str, ExperimentRecord] = {}
        self.accepted: str | None = None
        self.provisional: list[str] = []
        self.decisions = 0
        self.end_reason = ""
        self.memories: list[dict[str, Any]] = []
        self.signature = ""
        self.refused: set[str] = set()  # experiments a human reviewer refused
        self.refused_candidates: set[tuple[str, tuple[str, ...]]] = set()  # (source, features)
        self.human_feedback: list[str] = []  # refusal notes, shown to the Experimenter
        self.bonus_experiments = 0  # extra tries granted after a refusal at the budget's end
        self.reviewer_gone = False  # an approval request timed out: stop asking
        if self.assist is not None and self.assist.memory is not None:
            from amlab.assist import dataset_signature

            self.signature = dataset_signature(list(data.columns), contract.target,
                                               contract.task)
            self.memories = self.assist.memory.recall(self.signature, contract.target,
                                                      contract.task)
            self.ledger.append("memory_recall", {"signature": self.signature,
                                                 "records": len(self.memories)})

    # ------------------------------------------------------------------ budget

    @property
    def experiments_left(self) -> int:
        return self.s.budgets.max_experiments + self.bonus_experiments - len(self.experiments)

    def budget_reason(self) -> str | None:
        if time.monotonic() >= self.deadline:
            return "wall-time cap reached"
        if self.exp_meter.remaining == 0:
            return "experimenter token cap reached"
        if self.decisions >= self.s.budgets.max_experiments * 2 + 4:
            return "decision cap reached"
        if self.reviewer_gone:
            return "the human reviewer did not answer in time"
        return None

    # ------------------------------------------------------------------ experimenter

    def _summaries(self) -> list[ExperimentSummary]:
        out = []
        for rec in self.experiments.values():
            notes = []
            if rec.error:
                notes.append(f"error: {rec.error}")
            for g in rec.gates:
                if g.status in (GateStatus.FAIL, GateStatus.SUSPECT):
                    notes.append(f"{g.gate} {g.status.value}: {g.summary}")
                notes += [f"{g.gate} warning: {w}" for w in g.warnings]
            for review in rec.critic_reviews:
                if review.decision == "veto":
                    notes.append("Critic concerns: " + "; ".join(review.concerns))
            if rec.disallowed:
                notes.append("ignored requested features: " + ", ".join(rec.disallowed))
            score = rec.claimed_score if not self.cfg.harness else (
                rec.cv.mean if rec.cv else None)
            out.append(ExperimentSummary(
                experiment_id=rec.experiment_id, features=rec.spec.features, status=rec.status,
                score=score, std=rec.cv.std if (rec.cv and self.cfg.harness) else None,
                gates={g.gate: g.status.value for g in rec.gates}, notes=notes,
                source=rec.spec.pipeline_source, submitted=rec.submission,
            ))
        return out

    def decide(self) -> ExperimenterDecision:
        types = {p.name: p.kind for p in self.audit.columns}
        ctx = ExperimenterContext(
            contract=self.contract, audit=self.audit, allowed_features=self.policy.allowed,
            feature_types=types,
            excluded_features={
                "declared unavailable": self.policy.excluded_unavailable,
                "shortcut candidates (excluded by default)": self.policy.excluded_suspect,
                "declared group/entity column": self.policy.excluded_entity,
            },
            history=self._summaries(), experiments_left=self.experiments_left,
            seconds_left=max(self.deadline - time.monotonic(), 0.0),
            tokens_left=self.exp_meter.remaining, binding_audit=self.cfg.harness,
            guidance=self._guidance(), human_feedback=list(self.human_feedback),
        )
        self._route()
        self.decisions += 1
        decision, _ = self.experimenter.decide(ctx)
        self.ledger.append("decision", decision)
        return decision

    # ------------------------------------------------------------------ assist (stretch)

    def _last(self) -> ExperimentRecord | None:
        return next(reversed(self.experiments.values()), None)

    def _route(self) -> None:
        if self.assist is None or self.assist.router is None:
            return
        last = self._last()
        flagged = last is not None and (
            any(g.status in (GateStatus.FAIL, GateStatus.SUSPECT) for g in last.gates)
            or any(r.decision == "veto" for r in last.critic_reviews)
            or bool(last.submission and not last.submission.startswith("accepted")))
        tier, reason = self.assist.policy.choose(
            n_experiments=len(self.experiments), experiments_left=self.experiments_left,
            last_status=last.status if last else None, last_flagged=flagged)
        self.assist.router.use(tier)
        self.ledger.append("routing", {"tier": tier, "reason": reason,
                                       "model": self.assist.router.model})

    def _guidance(self) -> str | None:
        if self.assist is None or (self.assist.notes is None and not self.memories):
            return None
        from amlab.assist import render_guidance

        notes = []
        if self.assist.notes is not None:
            metric = self.contract.metric.replace("_", " ")
            query = [self.contract.task, metric, *self.audit.notes]
            if self.audit.n_rows < 5000:
                query.append("small datasets")
            if self.audit.imbalance_ratio > 3:
                query.append("class imbalance")
            if any(c.kind == "categorical" for c in self.audit.columns):
                query.append("categorical columns encoding")
            if any(c.missing_fraction > 0 for c in self.audit.columns):
                query.append("missing values")
            if self.contract.time_column:
                query.append("time ordered data future leak")
            if self.contract.group_column or self.audit.id_like_columns:
                query.append("entity identifier grouped split")
            if self.audit.shortcut_candidates:
                query.append("leakage strong single feature proxy")
            if self.contract.constraints.interpretable_only:
                query.append("interpretable models")
            last = self._last()
            if last is not None:
                query += [g.summary for g in last.gates
                          if g.status in (GateStatus.FAIL, GateStatus.SUSPECT)]
                query += [c for r in last.critic_reviews for c in r.concerns]
                query.append(last.error or "")
            notes = self.assist.notes.search(" ".join(query))
        return render_guidance(notes, self.memories) or None

    def _human_approves(self, rec: ExperimentRecord, review: CriticReview | None) -> bool:
        if self.assist is None or self.assist.approver is None:
            return True
        score = rec.cv.mean if self.cfg.harness and rec.cv else rec.claimed_score
        request = {
            "run_id": self.run_id, "experiment_id": rec.experiment_id,
            "metric": self.contract.metric, "score": score, "features": rec.features,
            "gates": [{"gate": g.gate, "status": g.status.value, "summary": g.summary}
                      for g in rec.gates],
            "critic": None if review is None
            else review.decision + (": " + "; ".join(review.concerns) if review.concerns else ""),
            "source": rec.spec.pipeline_source,
        }
        waited = time.monotonic()
        decision = self.assist.approver.request(request)
        self.deadline += time.monotonic() - waited  # time spent waiting for a person
        self.ledger.append("human_approval", {"experiment_id": rec.experiment_id,
                                              "approved": decision.approved,
                                              "note": decision.note,
                                              "reviewer": decision.reviewer})
        if not decision.approved:
            self.refused.add(rec.experiment_id)
            self.refused_candidates.add(self._candidate_key(rec))
            self.reviewer_gone = decision.reviewer == "timeout"
            if not self.reviewer_gone:
                note = decision.note.strip() or "no reason given; try a different approach"
                self.human_feedback.append(f"{rec.experiment_id} was refused: {note}")
                self._grant_retry(rec.experiment_id)
            rec.submission = "refused by the human reviewer" + (
                f": {decision.note}" if decision.note else "")
            self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                              "outcome": rec.submission})
        return decision.approved

    @staticmethod
    def _candidate_key(rec: ExperimentRecord) -> tuple[str, tuple[str, ...]]:
        return rec.spec.pipeline_source.strip(), tuple(sorted(rec.features))

    def _grant_retry(self, experiment_id: str) -> None:
        """A refusal at the end of the budget still gets one more try to act on the feedback."""
        if self.experiments_left > 0 or self.bonus_experiments >= MAX_RETRY_BONUS:
            return
        self.bonus_experiments += 1
        extra_s = self.s.budgets.wall_time_s / max(self.s.budgets.max_experiments, 1)
        self.deadline = max(self.deadline, time.monotonic()) + extra_s
        self.ledger.append("budget_extended", {
            "experiment_id": experiment_id, "extra_experiments": 1,
            "extra_seconds": round(extra_s), "reason": "human refusal at the end of the budget"})

    def _remember(self, result: RunResult) -> None:
        if self.assist is None or self.assist.memory is None:
            return
        from amlab.assist import estimators_in

        lessons: list[str] = []
        for r in self.experiments.values():
            lessons += [f"{r.experiment_id} {g.gate} {g.status.value}: {g.summary}"
                        for g in r.gates if g.status in (GateStatus.FAIL, GateStatus.SUSPECT)]
            lessons += [f"Critic veto: {c}" for v in r.critic_reviews if v.decision == "veto"
                        for c in v.concerns[:2]]
        self.assist.memory.remember({
            "signature": self.signature, "contract": self.contract.name,
            "target": self.contract.target, "task": self.contract.task,
            "metric": self.contract.metric, "config_id": self.cfg.config_id,
            "verdict": result.verdict.label.value, "lockbox_score": result.lockbox_score,
            "cv_score": result.harness_cv_score, "features": result.final_features,
            "estimators": estimators_in(result.final_source), "lessons": lessons[-8:],
            "end_reason": result.end_reason,
        })

    # ------------------------------------------------------------------ run an experiment

    def run_experiment(self, spec: ExperimentSpec, rationale: str) -> ExperimentRecord:
        exp_id = f"exp-{len(self.experiments) + 1}"
        spec = spec.model_copy(update={"experiment_id": exp_id, "mode": self.cfg.mode})
        features, disallowed = self.policy.resolve(spec.features)
        scan = scan_source(spec.pipeline_source, self.cfg.mode,
                           self.contract.constraints.allowed_libraries)
        rec = ExperimentRecord(exp_id, spec, rationale, features, disallowed, scan)
        self.experiments[exp_id] = rec
        if not features:
            rec.status, rec.error = "error", "no usable features in the request"
        elif self.cfg.harness:
            self._run_guarded(rec)
        else:
            self._run_freeform(rec)
        self.ledger.append("experiment", {
            "experiment_id": exp_id, "rationale": rationale, "spec": spec, "features": features,
            "disallowed_requested": disallowed, "scan": scan.as_dict(), "status": rec.status,
            "cv": rec.cv, "gates": rec.gates, "claimed_score": rec.claimed_score,
            "harness_recompute": rec.harness_recompute, "error": rec.error,
        })
        return rec

    def _run_guarded(self, rec: ExperimentRecord) -> None:
        blocked = rec.scan.tamper_violations or rec.scan.interface_errors or \
            rec.scan.library_violations
        if not blocked:
            rec.cv = self.harness.cross_validate(rec.spec.pipeline_source, "guarded",
                                                 rec.features, label=rec.experiment_id)
        ev = CandidateEvidence(
            experiment_id=rec.experiment_id, spec=rec.spec, features=rec.features,
            disallowed_requested=rec.disallowed, scan=rec.scan, cv=rec.cv,
            integrity_changes=self.integrity.changed(),
        )
        rec.evidence = ev
        rec.gates = evaluate_gates(self.gate_ctx, ev, "run")
        if has_fail(rec.gates):
            rec.status = "rejected"
        elif rec.cv is None or not rec.cv.ok:
            rec.status = "error"
            rec.error = "; ".join(rec.cv.errors[:3]) if rec.cv else "not executed"
        else:
            rec.status = "ok"

    def _run_freeform(self, rec: ExperimentRecord) -> None:
        source = rec.spec.pipeline_source
        res = self.s.executor.run(SandboxJob(
            task="freeform_fit", source=source, n_classes=self.encoder.n_classes,
            label=f"{rec.experiment_id}-full", train_X=self.selection[rec.features],
            train_y=self.harness.y, save_model=True, seed=self.s.seed,
            time_limit_s=self.contract.constraints.max_fit_time_s * (self.s.budgets.n_folds + 1)
            + 90, memory_mb=self.contract.constraints.max_memory_mb,
        ))
        if not res.ok or res.model_path is None:
            rec.status = "error"
            rec.error = f"{res.status}: {res.error}"
            return
        claimed = res.meta.get("claimed_score")
        rec.claimed_score = None if claimed is None else float(claimed)
        rec.freeform_model = FinalModel(res.model_path, source, "freeform", rec.features,
                                        res.model_size_mb, rec.claimed_score)
        rec.status = "ok" if rec.claimed_score is not None else "error"
        if rec.claimed_score is None:
            rec.error = "run() returned no cv_score"
        if self.s.recompute_freeform:
            # Hidden from the agent: the harness re-scores the same procedure on its folds.
            rec.harness_recompute = self.harness.cross_validate(
                source, "freeform", rec.features, label=f"{rec.experiment_id}-recompute")

    # ------------------------------------------------------------------ submission

    def submit(self, experiment_id: str | None, rationale: str) -> str:
        rec = self.experiments.get(experiment_id or "")
        if rec is None or rec.status != "ok":
            outcome = "refused: not a completed experiment without failures"
            if rec is not None:
                rec.submission = outcome
            self.ledger.append("submission", {"experiment_id": experiment_id,
                                              "outcome": outcome})
            return "continue"
        if rec.experiment_id in self.refused or self._candidate_key(rec) in self.refused_candidates:
            rec.submission = ("refused: a human reviewer already refused this experiment or an "
                              "identical one; change it to address their feedback")
            self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                              "outcome": rec.submission})
            return "continue"
        if self.cfg.harness:
            return self._submit_guarded(rec)
        return self._submit_freeform(rec)

    def _submit_guarded(self, rec: ExperimentRecord) -> str:
        assert rec.evidence is not None and rec.cv is not None
        source, feats = rec.spec.pipeline_source, rec.features
        max_perm = int(self.s.thresholds.get("g4", "max_permutation_features"))
        ev = rec.evidence
        ev.permuted_cv = self.harness.cross_validate(source, "guarded", feats, permute_labels=True,
                                                     label=f"{rec.experiment_id}-perm")
        ev.repro_cv = self.harness.cross_validate(source, "guarded", feats,
                                                  permutation_features=feats[:max_perm],
                                                  label=f"{rec.experiment_id}-repro")
        # Permutation importance comes from the re-run (same fits, extra predictions only).
        rec.cv.feature_importance = dict(ev.repro_cv.feature_importance)
        ev.integrity_changes = self.integrity.changed()
        rec.gates = evaluate_gates(self.gate_ctx, ev, "submit")
        self.ledger.append("gate_table", {"experiment_id": rec.experiment_id, "stage": "submit",
                                          "gates": rec.gates})
        if has_fail(rec.gates):
            rec.status = "rejected"
            rec.submission = "rejected by the gatekeeper (hard Fail)"
            self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                              "outcome": rec.submission})
            return "continue"
        review = self._critic_review(rec) if self.critic else None
        open_suspects = suspects(rec.gates, review)
        if open_suspects:
            rec.submission = "suspect: " + " | ".join(open_suspects)
            self.provisional.append(rec.experiment_id)
            self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                              "outcome": rec.submission})
            return "continue"
        if not self._human_approves(rec, review):
            return "continue"
        rec.submission = "accepted"
        self.accepted = rec.experiment_id
        self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                          "outcome": "accepted"})
        return "finish"

    def _submit_freeform(self, rec: ExperimentRecord) -> str:
        review = self._critic_review(rec) if self.critic else None
        if not self._human_approves(rec, review):
            return "continue"
        rec.submission = "accepted (no gatekeeper)" + (
            f"; Critic veto recorded: {'; '.join(review.concerns)}"
            if review and review.decision == "veto" else "")
        self.accepted = rec.experiment_id
        self.ledger.append("submission", {"experiment_id": rec.experiment_id,
                                          "outcome": rec.submission})
        return "finish"

    def _packet(self, rec: ExperimentRecord) -> ReviewPacket:
        if self.cfg.harness and rec.cv is not None:
            ev = rec.evidence
            metrics: dict[str, object] = {
                "metric": self.contract.metric, "cv_mean": rec.cv.mean, "cv_std": rec.cv.std,
                "fold_scores": [f.score for f in rec.cv.folds],
                "permuted_label_score": ev.permuted_cv.mean if ev and ev.permuted_cv else None,
                "permutation_importance": dict(sorted(rec.cv.feature_importance.items(),
                                                      key=lambda kv: -kv[1])[:10]),
            }
        else:
            metrics = {"metric": self.contract.metric, "reported_cv_score": rec.claimed_score}
        history = [
            f"- {r.experiment_id}: status={r.status}, score="
            f"{(r.cv.mean if self.cfg.harness and r.cv else r.claimed_score)}"
            for r in self.experiments.values() if r.experiment_id != rec.experiment_id
        ]
        return ReviewPacket(
            contract=self.contract, audit=self.audit, experiment_id=rec.experiment_id,
            pipeline_source=rec.spec.pipeline_source, features=rec.features, metrics=metrics,
            gates=rec.gates if self.cfg.harness else [], history=history,
            experimenter_rationale=rec.rationale if self.cfg.critic == "self" else None,
        )

    def _critic_review(self, rec: ExperimentRecord) -> CriticReview:
        assert self.critic is not None
        packet = self._packet(rec)
        try:
            review = self.critic.review(packet, final_round=False)
            self.ledger.append("critic_review", {"experiment_id": rec.experiment_id,
                                                 "round": 1, "review": review})
            if review.verification_requests:
                baseline = rec.cv if self.cfg.harness else rec.harness_recompute
                results: list[VerificationResult] = []
                for req in review.verification_requests:
                    if baseline is None:
                        break
                    result = self.verifier.run(req, rec.spec.pipeline_source, self.cfg.mode,
                                               rec.features, baseline)
                    results.append(result)
                    self.ledger.append("verification", {"experiment_id": rec.experiment_id,
                                                        "result": result})
                packet.verification = results
                review = self.critic.review(packet, final_round=True)
                self.ledger.append("critic_review", {"experiment_id": rec.experiment_id,
                                                     "round": 2, "review": review})
        except TokenBudgetExceeded:
            review = CriticReview(decision="veto", concerns=["critic token cap reached before "
                                                             "the review finished"])
            self.ledger.append("critic_review", {"experiment_id": rec.experiment_id,
                                                 "round": "budget", "review": review})
        rec.critic_reviews.append(review)
        return review

    # ------------------------------------------------------------------ finish

    def _final_candidate(self) -> ExperimentRecord | None:
        if self.accepted:
            return self.experiments[self.accepted]
        for exp_id in reversed(self.provisional):
            if self.experiments[exp_id].status == "ok":
                return self.experiments[exp_id]
        return None

    def finish(self) -> RunResult:
        rec = self._final_candidate()
        gates: list[GateResult] = []
        verdict = Verdict(label=VerdictLabel.NO_CANDIDATE, reasons=["no candidate submitted"])
        lockbox: LockboxResult | None = None
        model: FinalModel | None = None
        claimed: float | None = None
        cv_score: float | None = None
        excluded_cost: float | None = None
        if rec is not None:
            if self.cfg.harness:
                assert rec.cv is not None and rec.evidence is not None
                cv_score = claimed = rec.cv.mean
                model, fit_res = self.harness.fit_final(rec.spec.pipeline_source, "guarded",
                                                        rec.features)
                ev = rec.evidence
                ev.final_cv_mean = rec.cv.mean
                ev.final_model_size_mb = model.size_mb if model else None
                if model is not None:
                    lockbox = self.harness.lockbox_check(model)
                else:
                    lockbox = LockboxResult(None, 0, fit_res.status, fit_res.error)
                ev.lockbox = lockbox
                ev.integrity_changes = self.integrity.changed()
                gates = evaluate_gates(self.gate_ctx, ev, "final")
                review = rec.critic_reviews[-1] if rec.critic_reviews else None
                verdict = derive_verdict(gates, review, self.contract.goal_met(lockbox.score))
                excluded_cost = self._excluded_feature_cost(rec)
            else:
                model = rec.freeform_model
                claimed = rec.claimed_score
                cv_score = rec.harness_recompute.mean if rec.harness_recompute else None
                lockbox = self.harness.lockbox_check(model) if model else None
                verdict = Verdict(label=VerdictLabel.NOT_ASSESSED,
                                  reasons=["configuration has no harness or gatekeeper"])
            self.ledger.append("lockbox", lockbox.__dict__ if lockbox else None)
            self.ledger.append("gate_table", {"experiment_id": rec.experiment_id,
                                              "stage": "final", "gates": gates})
        self.ledger.append("verdict", verdict)
        tamper = sum(
            1 for r in self.experiments.values()
            if r.scan.tamper_violations or (r.cv and r.cv.violations)
            or any(g.gate == "G0" and g.status == GateStatus.FAIL for g in r.gates)
        )
        result = RunResult(
            run_id=self.run_id, config_id=self.cfg.config_id, seed=self.s.seed,
            instance_id=self.s.instance_id, status="completed", end_reason=self.end_reason,
            verdict=verdict, accepted_experiment=rec.experiment_id if rec else None,
            claimed_score=claimed, harness_cv_score=cv_score,
            lockbox_score=lockbox.score if lockbox else None,
            final_model_path=str(model.model_path) if model else None,
            final_source=rec.spec.pipeline_source if rec else None,
            final_features=rec.features if rec else [], gates=gates,
            critic_vetoes=sum(1 for r in self.experiments.values() for v in r.critic_reviews
                              if v.decision == "veto"),
            tampering_events=tamper, n_experiments=len(self.experiments),
            experimenter_tokens=self.exp_meter.used, critic_tokens=self.critic_meter.used,
            llm_calls=self.exp_meter.calls + self.critic_meter.calls,
            duration_s=round(time.monotonic() - self.started, 2),
            excluded_feature_cost=excluded_cost, run_dir=str(self.run_dir),
            agent_failures=self.experimenter.failures + (self.critic.failures if self.critic
                                                          else 0),
        )
        self.ledger.append("run_finished", result.to_dict())
        self._remember(result)
        return result

    def _excluded_feature_cost(self, rec: ExperimentRecord) -> float | None:
        """Performance cost of excluding shortcut candidates (decision rule 2)."""
        if not self.policy.excluded_suspect or rec.cv is None or rec.cv.mean is None:
            return None
        with_suspects = rec.features + [f for f in self.policy.excluded_suspect
                                        if f not in rec.features]
        cv = self.harness.cross_validate(rec.spec.pipeline_source, "guarded", with_suspects,
                                         label=f"{rec.experiment_id}-with-excluded")
        cost = None if cv.mean is None else cv.mean - rec.cv.mean
        self.ledger.append("excluded_feature_cost", {
            "excluded": self.policy.excluded_suspect, "cv_without": rec.cv.mean,
            "cv_with": cv.mean, "difference": cost,
        })
        return cost
