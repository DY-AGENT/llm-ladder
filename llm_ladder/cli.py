"""llm-ladder command line.

    llm-ladder run tasks.jsonl --base-url http://127.0.0.1:8080/v1 --out runs/a.json
    llm-ladder report runs/a.json
    llm-ladder compare runs/a.json runs/b.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import threading

from . import __version__
from .runner import Endpoint, compare, load_run, load_tasks, run_tasks, save_run


def _print_summary(run: dict, show_failures: bool = True) -> None:
    s = run["summary"]
    meta = run.get("meta", {})
    print(f"model: {meta.get('model', '?')}  endpoint: {meta.get('base_url', '?')}  tasks: {meta.get('tasks_file', '?')}")
    print(f"passed {s['passed_attempts']}/{s['attempts']} attempts ({s['pass_rate'] * 100:.1f}%), "
          f"{s['tasks_always_passed']}/{s['tasks']} tasks passed every time")
    extras = []
    if s.get("median_seconds") is not None:
        extras.append(f"median {s['median_seconds']:.2f}s per answer")
    if s.get("tokens_per_second"):
        extras.append(f"{s['tokens_per_second']} tokens/s")
    if s.get("errors"):
        extras.append(f"{s['errors']} request errors")
    if extras:
        print("  " + ", ".join(extras))
    if s.get("by_tag"):
        print("by tag: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in s["by_tag"].items()))
    if show_failures:
        failed = [r for r in run["results"] if not r["passed"]]
        if failed:
            print("failures:")
            for r in failed:
                why = r.get("error") or r["reason"]
                preview = " ".join(r["answer"].split())[:80]
                print(f"  {r['task_id']} (try {r['attempt']}): {why}" + (f"  | {preview}" if preview else ""))


def cmd_run(args) -> int:
    try:
        tasks = load_tasks(args.tasks)
    except (OSError, ValueError) as exc:
        print(f"llm-ladder: {exc}", file=sys.stderr)
        return 2
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.id in wanted or wanted & set(t.tags)]
    extra = json.loads(args.extra) if args.extra else {}
    ep = Endpoint(args.base_url, args.model, args.api_key or os.environ.get("OPENAI_API_KEY"),
                  args.timeout, args.max_tokens, args.temperature, extra)
    lock = threading.Lock()
    done = [0]
    total = len(tasks) * args.repeat

    def progress(r) -> None:
        with lock:
            done[0] += 1
            if not args.quiet:
                mark = "PASS" if r.passed else "FAIL"
                print(f"[{done[0]}/{total}] {mark} {r.task_id} ({r.seconds:.1f}s)" +
                      ("" if r.passed else f" - {r.error or r.reason}"), file=sys.stderr, flush=True)

    results = run_tasks(tasks, ep, args.repeat, args.concurrency, args.keep_reasoning, progress)
    meta = {
        "model": args.model,
        "base_url": args.base_url,
        "tasks_file": os.path.basename(args.tasks),
        "repeat": args.repeat,
        "temperature": args.temperature,
        "label": args.label,
        "finished_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "llm_ladder": __version__,
    }
    out = args.out or os.path.join("runs", _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    run = save_run(out, results, meta)
    print()
    _print_summary(run, show_failures=not args.quiet)
    print(f"saved {out}")
    if args.min_pass is not None and run["summary"]["pass_rate"] < args.min_pass:
        return 1
    return 0


def cmd_report(args) -> int:
    run = load_run(args.run)
    if args.json:
        print(json.dumps(run["summary"], indent=2, ensure_ascii=False))
    else:
        _print_summary(run, show_failures=not args.no_failures)
    return 0


def cmd_compare(args) -> int:
    a, b = load_run(args.before), load_run(args.after)
    c = compare(a, b)
    if args.json:
        print(json.dumps(c, indent=2, ensure_ascii=False))
        return 0
    delta = (c["pass_rate_after"] - c["pass_rate_before"]) * 100
    print(f"pass rate {c['pass_rate_before'] * 100:.1f}% -> {c['pass_rate_after'] * 100:.1f}% ({delta:+.1f} points)")
    print(f"fixed  ({len(c['fixed'])}): {', '.join(c['fixed']) or '-'}")
    print(f"broken ({len(c['broken'])}): {', '.join(c['broken']) or '-'}")
    if c["only_before"] or c["only_after"]:
        print(f"tasks only in before: {len(c['only_before'])}, only in after: {len(c['only_after'])}")
    return 1 if (args.fail_on_broken and c["broken"]) else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="llm-ladder",
                                 description="Pass/fail tests for LLMs behind any OpenAI-compatible endpoint.")
    ap.add_argument("--version", action="version", version=f"llm-ladder {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a task file against an endpoint")
    run.add_argument("tasks", help="tasks .jsonl or .json")
    run.add_argument("--base-url", default=os.environ.get("LLM_LADDER_BASE_URL", "http://127.0.0.1:8080/v1"),
                     help="OpenAI-compatible base URL (default http://127.0.0.1:8080/v1, llama-server)")
    run.add_argument("--model", default="local", help="model name sent in the request")
    run.add_argument("--api-key", help="bearer token (default: env OPENAI_API_KEY, if set)")
    run.add_argument("--out", "-o", help="where to save the run (default runs/<time>.json)")
    run.add_argument("--label", help="free-text label stored with the run")
    run.add_argument("--repeat", "-n", type=int, default=1, help="attempts per task (default 1)")
    run.add_argument("--concurrency", "-j", type=int, default=1, help="parallel requests (default 1)")
    run.add_argument("--temperature", type=float, default=0.0, help="default temperature (default 0)")
    run.add_argument("--max-tokens", type=int, default=1024, help="default max_tokens (default 1024)")
    run.add_argument("--timeout", type=float, default=300.0, help="seconds per request (default 300)")
    run.add_argument("--extra", help='extra JSON merged into every request, e.g. \'{"top_k": 20}\'')
    run.add_argument("--only", help="comma-separated task ids or tags to run")
    run.add_argument("--keep-reasoning", action="store_true", help="check the raw answer including <think> blocks")
    run.add_argument("--min-pass", type=float, help="exit 1 if pass rate is below this (0-1), for CI")
    run.add_argument("--quiet", "-q", action="store_true")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="summarize a saved run")
    rep.add_argument("run")
    rep.add_argument("--json", action="store_true")
    rep.add_argument("--no-failures", action="store_true")
    rep.set_defaults(func=cmd_report)

    cmp_ = sub.add_parser("compare", help="what got fixed or broken between two runs")
    cmp_.add_argument("before")
    cmp_.add_argument("after")
    cmp_.add_argument("--json", action="store_true")
    cmp_.add_argument("--fail-on-broken", action="store_true", help="exit 1 if any task got worse")
    cmp_.set_defaults(func=cmd_compare)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
