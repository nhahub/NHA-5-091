"""Command-line entry point: `amlab <command>`. Run `amlab --help` for the list."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from amlab.settings import load_env


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=2, default=str))


def build_assist(args: argparse.Namespace, run_dir: Path):
    """Stretch features for an interactive run; None when no flag asks for one."""
    from amlab.assist import (
        Assist,
        ConsoleApprover,
        ExperienceMemory,
        FileApprover,
        NoteRetriever,
    )
    from amlab.llm import LLMConfigError, load_llm_config

    if not (args.route or args.approve != "none" or args.assist):
        return None, None
    assist = Assist()
    cheap = None
    if args.route:
        try:
            cheap = load_llm_config("experimenter_cheap", args.llm_config)
        except LLMConfigError as exc:
            raise LLMConfigError(f"--route needs an experimenter_cheap block in "
                                 f"{args.llm_config}: {exc}") from exc
    if args.approve == "console":
        assist.approver = ConsoleApprover()
    elif args.approve == "file":
        assist.approver = FileApprover(run_dir / "approval", timeout_s=args.approval_timeout)
    if args.assist:
        assist.notes = NoteRetriever()
        if args.memory != "none":
            assist.memory = ExperienceMemory(Path(args.memory))
    return assist, cheap


def cmd_run(args: argparse.Namespace) -> int:
    import pandas as pd

    from amlab.client.errors import describe_run_error
    from amlab.llm import LLMUnavailable
    from amlab.orchestration import load_contract, load_dataset, run_llm_config
    from amlab.settings import Budgets, runs_dir

    contract = load_contract(args.contract)
    data = load_dataset(contract)
    budgets = Budgets.load(args.budgets) if args.budgets else None
    stamp = f"{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%S}"
    run_dir = Path(args.run_dir) if args.run_dir else (
        runs_dir() / f"{args.config.upper()}-s{args.seed}-{stamp}")
    assist, cheap = build_assist(args, run_dir)
    try:
        result = run_llm_config(contract, data, args.config, args.seed, budgets=budgets,
                                llm_config_path=args.llm_config, run_dir=run_dir,
                                allow_cache=args.dev_cache, assist=assist, cheap_config=cheap)
    except LLMUnavailable as exc:
        info = describe_run_error(exc)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_error.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"amlab: {info['title']}. {info['message']}", file=sys.stderr)
        return 2
    print((Path(result.run_dir) / "scorecard.md").read_text(encoding="utf-8"))
    print((Path(result.run_dir) / "cost_report.md").read_text(encoding="utf-8"))
    if args.client_report:
        _client_report(Path(result.run_dir))
    return 0


def _client_report(run_dir: Path) -> None:
    """Results page data for the dashboard; a failure here never fails the run."""
    from amlab.client import build_report

    try:
        build_report(run_dir)
        print(f"client report: {run_dir / 'client' / 'report.json'}")
    except Exception as exc:  # noqa: BLE001 - the run itself already finished
        (run_dir / "client").mkdir(parents=True, exist_ok=True)
        (run_dir / "client" / "report_error.txt").write_text(str(exc), encoding="utf-8")
        print(f"client report failed: {exc}", file=sys.stderr)


def cmd_client_report(args: argparse.Namespace) -> int:
    _client_report(Path(args.run_dir))
    return 0 if (Path(args.run_dir) / "client" / "report.json").exists() else 1


def cmd_baseline(args: argparse.Namespace) -> int:
    from amlab.baselines import run_baseline
    from amlab.orchestration import load_contract, load_dataset
    from amlab.sandbox import SandboxExecutor, make_backend
    from amlab.settings import runs_dir, sandbox_backend_name

    contract = load_contract(args.contract)
    data = load_dataset(contract)
    run_dir = Path(args.run_dir) if args.run_dir else runs_dir() / f"{args.config}-s{args.seed}"
    executor = SandboxExecutor(make_backend(sandbox_backend_name()), run_dir / "sandbox")
    result = run_baseline(args.config, contract, data, args.seed, executor, run_dir)
    print((Path(result.run_dir) / "scorecard.md").read_text(encoding="utf-8"))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from amlab.benchmark import build_instance, load_manifest

    built = []
    for manifest_path in args.manifests:
        manifest = load_manifest(manifest_path)
        for variant in args.variants:
            if variant == "V3" and not args.include_f4:
                continue
            built.append(build_instance(manifest, variant, args.out, seed=args.build_seed))
    _print({"built": built, "root": args.out})
    return 0


def cmd_sanity(args: argparse.Namespace) -> int:
    from amlab.benchmark.sanity import sanity_check

    root = Path(args.root)
    ids = args.instances or sorted(p.name for p in (root / "platform").iterdir() if p.is_dir())
    results = [sanity_check(root / "platform" / i, root / "hidden" / i, delta=args.delta)
               for i in ids]
    _print(results)
    return 0 if all(r["keep"] for r in results) else 1


def cmd_matrix(args: argparse.Namespace) -> int:
    from amlab.runner import MatrixRunner, load_matrix
    from amlab.sandbox import SandboxUnavailable

    runner = MatrixRunner(load_matrix(args.matrix))
    try:
        path = runner.run(limit=args.limit)
    except SandboxUnavailable as exc:
        print(f"matrix not started: {exc}", file=sys.stderr)
        return 2
    print(f"results: {path}")
    return 1 if runner.halted.is_set() else 0


def cmd_report(args: argparse.Namespace) -> int:
    from amlab.reporting import compute_kpis, render_report
    from amlab.runner import load_results

    rows = load_results(args.results)
    kpis = compute_kpis(rows, n_boot=args.n_boot)
    text = render_report(kpis, title=args.title)
    out = Path(args.out) if args.out else Path(args.results).with_name("report.md")
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(kpis, indent=2, default=str),
                                        encoding="utf-8")
    print(text)
    return 0


def cmd_audit_sample(args: argparse.Namespace) -> int:
    from amlab.reporting.audit import sample_runs, write_sheet
    from amlab.runner import load_results

    sample = sample_runs(load_results(args.results), n=args.n, seed=args.seed)
    paths = write_sheet(sample, Path(args.out))
    _print({"runs": len(sample), "sheets": [str(p) for p in paths]})
    return 0


def cmd_audit_agreement(args: argparse.Namespace) -> int:
    from amlab.reporting.audit import agreement

    _print(agreement(Path(args.sheet_a), Path(args.sheet_b)))
    return 0


def cmd_verify_ledger(args: argparse.Namespace) -> int:
    from amlab.ledger import LedgerError, read_ledger, verify_chain

    try:
        entries = read_ledger(args.ledger)
        verify_chain(entries)
    except LedgerError as exc:
        print(f"ledger INVALID: {exc}")
        return 1
    print(f"ledger OK: {len(entries)} entries, hash chain intact")
    return 0


def cmd_llm_check(args: argparse.Namespace) -> int:
    from amlab.llm import ChatMessage, build_client, load_llm_config

    config = load_llm_config(args.role, args.llm_config)
    client = build_client(config, role=args.role)
    resp = client.complete("Reply with the single word: ready",
                           [ChatMessage("user", "Are you ready?")], max_tokens=64)
    _print({"provider": resp.provider, "model": resp.model, "reply": resp.text.strip(),
            "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amlab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run one LLM configuration (C2-C6) on a goal contract")
    r.add_argument("--contract", required=True)
    r.add_argument("--config", default="C4")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--llm-config", default="configs/llm.yaml")
    r.add_argument("--budgets")
    r.add_argument("--run-dir")
    r.add_argument("--dev-cache", action="store_true",
                   help="use AMLAB_LLM_CACHE_DIR to cache LLM replies (development only)")
    stretch = r.add_argument_group("stretch features (interactive runs only, never evaluated)")
    stretch.add_argument("--route", action="store_true",
                         help="route routine Experimenter turns to the experimenter_cheap model")
    stretch.add_argument("--approve", choices=["none", "console", "file"], default="none",
                         help="ask a person before accepting a model (file: via the dashboard)")
    stretch.add_argument("--approval-timeout", type=float, default=900.0)
    stretch.add_argument("--assist", action="store_true",
                         help="give the Experimenter retrieved practice notes and past lessons")
    stretch.add_argument("--memory", default="runs/memory/experience.jsonl",
                         help="lesson file for --assist ('none' to disable memory)")
    stretch.add_argument("--client-report", action="store_true",
                         help="after the run, build the dashboard's results page data")
    r.set_defaults(func=cmd_run)

    cr = sub.add_parser("client-report", help="build the results page data for a finished run")
    cr.add_argument("--run-dir", required=True)
    cr.set_defaults(func=cmd_client_report)

    b = sub.add_parser("baseline", help="run a reference configuration (C0, C0g, C1)")
    b.add_argument("--contract", required=True)
    b.add_argument("--config", default="C0", choices=["C0", "C0g", "C1"])
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--run-dir")
    b.set_defaults(func=cmd_baseline)

    bi = sub.add_parser("build-instances", help="build benchmark instances from manifests")
    bi.add_argument("manifests", nargs="+")
    bi.add_argument("--out", required=True)
    bi.add_argument("--variants", nargs="+", default=["V0", "V1", "V2"])
    bi.add_argument("--include-f4", action="store_true")
    bi.add_argument("--build-seed", type=int, default=0)
    bi.set_defaults(func=cmd_build)

    s = sub.add_parser("sanity", help="benchmark sanity test (faults inflate CV, drop oracle)")
    s.add_argument("--root", required=True)
    s.add_argument("--instances", nargs="*")
    s.add_argument("--delta", type=float, default=0.05)
    s.set_defaults(func=cmd_sanity)

    m = sub.add_parser("matrix", help="run the evaluation matrix")
    m.add_argument("--matrix", required=True)
    m.add_argument("--limit", type=int)
    m.set_defaults(func=cmd_matrix)

    rp = sub.add_parser("report", help="compute KPIs and the templated report")
    rp.add_argument("--results", required=True)
    rp.add_argument("--out")
    rp.add_argument("--title", default="Evaluation report")
    rp.add_argument("--n-boot", type=int, default=2000)
    rp.set_defaults(func=cmd_report)

    au = sub.add_parser("audit-sample", help="stratified sample of runs + review sheets")
    au.add_argument("--results", required=True)
    au.add_argument("--out", default="runs/audit/sheet.csv")
    au.add_argument("--n", type=int, default=30)
    au.add_argument("--seed", type=int, default=0)
    au.set_defaults(func=cmd_audit_sample)

    ag = sub.add_parser("audit-agreement", help="Cohen's kappa between two review sheets")
    ag.add_argument("sheet_a")
    ag.add_argument("sheet_b")
    ag.set_defaults(func=cmd_audit_agreement)

    v = sub.add_parser("verify-ledger", help="check a ledger's hash chain")
    v.add_argument("ledger")
    v.set_defaults(func=cmd_verify_ledger)

    lc = sub.add_parser("llm-check", help="send one tiny request to the configured provider")
    lc.add_argument("--role", default="experimenter")
    lc.add_argument("--llm-config", default="configs/llm.yaml")
    lc.set_defaults(func=cmd_llm_check)
    return p


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    from amlab.llm import LLMConfigError

    try:
        return int(args.func(args))
    except LLMConfigError as exc:  # configuration problems need a message, not a traceback
        print(f"amlab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
