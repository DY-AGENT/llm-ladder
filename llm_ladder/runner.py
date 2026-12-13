"""Load tasks, call an OpenAI-compatible chat endpoint, score, save, compare."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from .checks import CheckError, run_check, strip_reasoning, validate_check


@dataclass
class Task:
    id: str
    messages: list[dict]
    check: dict
    tags: list[str] = field(default_factory=list)
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


@dataclass
class Result:
    task_id: str
    attempt: int
    passed: bool
    reason: str
    answer: str
    seconds: float
    completion_tokens: Optional[int] = None
    tags: list[str] = field(default_factory=list)
    error: Optional[str] = None


def load_tasks(path: str) -> list[Task]:
    """Read tasks from a .jsonl file (one object per line) or a .json list."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith(".json"):
        raw = json.loads(text)
    else:
        raw = []
        for n, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                raw.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    tasks, seen = [], set()
    for i, item in enumerate(raw):
        tid = str(item.get("id") or f"task-{i + 1}")
        if tid in seen:
            raise ValueError(f"duplicate task id {tid!r}")
        seen.add(tid)
        if "messages" in item:
            messages = item["messages"]
        elif "prompt" in item:
            messages = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [
                {"role": "user", "content": item["prompt"]}]
        else:
            raise ValueError(f"task {tid!r} needs 'prompt' or 'messages'")
        if "check" not in item:
            raise ValueError(f"task {tid!r} has no 'check'")
        validate_check(item["check"], tid)
        tasks.append(Task(tid, messages, item["check"], list(item.get("tags", [])),
                          item.get("max_tokens"), item.get("temperature")))
    return tasks


@dataclass
class Endpoint:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "local"
    api_key: Optional[str] = None
    timeout: float = 300.0
    max_tokens: int = 1024
    temperature: float = 0.0
    extra: dict = field(default_factory=dict)

    def chat(self, messages: list[dict], max_tokens: Optional[int], temperature: Optional[float]) -> tuple[str, Optional[int]]:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
            **self.extra,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        tokens = (data.get("usage") or {}).get("completion_tokens")
        return content, tokens


def run_tasks(tasks: list[Task], endpoint: Endpoint, repeat: int = 1, concurrency: int = 1,
              keep_reasoning: bool = False, on_result: Optional[Callable[[Result], None]] = None) -> list[Result]:
    jobs = [(t, a) for a in range(1, repeat + 1) for t in tasks]

    def one(job: tuple[Task, int]) -> Result:
        task, attempt = job
        start = time.perf_counter()
        try:
            raw, tokens = endpoint.chat(task.messages, task.max_tokens, task.temperature)
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
            res = Result(task.id, attempt, False, "request failed", "", time.perf_counter() - start,
                         tags=task.tags, error=f"{type(exc).__name__}: {exc}")
        else:
            seconds = time.perf_counter() - start
            answer = raw if keep_reasoning else strip_reasoning(raw)
            try:
                ok, why = run_check(answer, task.check)
            except CheckError as exc:
                ok, why = False, f"bad check: {exc}"
            res = Result(task.id, attempt, ok, why, raw, seconds, tokens, task.tags)
        if on_result:
            on_result(res)
        return res

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(one, jobs))


# --------------------------------------------------------------------------
# reports

def summarize(results: list[Result]) -> dict[str, Any]:
    by_task: dict[str, list[Result]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)
    task_rates = {tid: sum(r.passed for r in rs) / len(rs) for tid, rs in by_task.items()}
    tags: dict[str, list[float]] = {}
    for tid, rs in by_task.items():
        for tag in rs[0].tags:
            tags.setdefault(tag, []).append(task_rates[tid])
    ok_times = [r.seconds for r in results if not r.error]
    toks = [(r.completion_tokens, r.seconds) for r in results if r.completion_tokens and r.seconds > 0]
    return {
        "tasks": len(by_task),
        "attempts": len(results),
        "passed_attempts": sum(r.passed for r in results),
        "pass_rate": round(sum(r.passed for r in results) / len(results), 4) if results else 0.0,
        "tasks_always_passed": sum(1 for v in task_rates.values() if v == 1.0),
        "errors": sum(1 for r in results if r.error),
        "median_seconds": round(sorted(ok_times)[len(ok_times) // 2], 3) if ok_times else None,
        "tokens_per_second": round(sum(t for t, _ in toks) / sum(s for _, s in toks), 1) if toks else None,
        "by_tag": {k: round(sum(v) / len(v), 4) for k, v in sorted(tags.items())},
        "by_task": {k: round(v, 4) for k, v in task_rates.items()},
    }


def save_run(path: str, results: list[Result], meta: dict) -> dict:
    run = {"meta": meta, "summary": summarize(results), "results": [asdict(r) for r in results]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=2)
    return run


def load_run(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def compare(a: dict, b: dict) -> dict[str, Any]:
    """Per-task change from run ``a`` (before) to run ``b`` (after)."""
    ra, rb = a["summary"]["by_task"], b["summary"]["by_task"]
    common = sorted(set(ra) & set(rb))
    return {
        "pass_rate_before": a["summary"]["pass_rate"],
        "pass_rate_after": b["summary"]["pass_rate"],
        "fixed": [t for t in common if rb[t] > ra[t]],
        "broken": [t for t in common if rb[t] < ra[t]],
        "only_before": sorted(set(ra) - set(rb)),
        "only_after": sorted(set(rb) - set(ra)),
        "deltas": {t: round(rb[t] - ra[t], 4) for t in common if rb[t] != ra[t]},
    }
