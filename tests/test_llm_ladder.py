import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer

from llm_ladder import Endpoint, compare, load_run, load_tasks, run_check, run_tasks, strip_reasoning, summarize
from llm_ladder.checks import CheckError
from llm_ladder.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CheckTests(unittest.TestCase):
    def ok(self, answer, spec):
        return run_check(answer, spec)[0]

    def test_exact(self):
        self.assertTrue(self.ok(" Saturday. ", {"type": "exact", "value": "saturday"}))
        self.assertFalse(self.ok("It is Saturday", {"type": "exact", "value": "saturday"}))

    def test_contains_and_not(self):
        self.assertTrue(self.ok("Red, GREEN and blue", {"type": "contains", "value": ["red", "green", "blue"]}))
        self.assertFalse(self.ok("red and blue", {"type": "contains", "value": ["red", "green"]}))
        self.assertTrue(self.ok("a dog", {"type": "not_contains", "value": "cat"}))
        self.assertFalse(self.ok("a Cat", {"type": "not_contains", "value": "cat"}))
        self.assertTrue(self.ok("light scattering", {"type": "any_of", "value": ["scatter", "rayleigh"]}))

    def test_number(self):
        self.assertTrue(self.ok("37 * 43 = 1,591", {"type": "number", "value": 1591}))
        self.assertTrue(self.ok("about 6.0004 dollars", {"type": "number", "value": 6, "tolerance": 0.001}))
        self.assertFalse(self.ok("no idea", {"type": "number", "value": 1}))
        self.assertTrue(self.ok("3 then 9", {"type": "number", "value": 3, "pick": "first"}))

    def test_json(self):
        spec = {"type": "json", "required": ["name"], "equals": {"age": 29}}
        self.assertTrue(self.ok('```json\n{"name": "Mina", "age": 29}\n```', spec))
        self.assertTrue(self.ok('Sure! {"name": "Mina", "age": 29} hope that helps', spec))
        self.assertFalse(self.ok('{"name": "Mina", "age": "29"}', spec))
        self.assertFalse(self.ok("not json", spec))
        self.assertTrue(self.ok("[2, 3, 5]", {"type": "json", "length": 3}))

    def test_regex_lines_lengths(self):
        self.assertTrue(self.ok("Mars. DONE", {"type": "regex", "value": r"DONE\W*$"}))
        self.assertTrue(self.ok("파리입니다.", {"type": "regex", "value": r"\A[^A-Za-z]*\Z"}))
        self.assertFalse(self.ok("파리\nParis", {"type": "regex", "value": r"\A[^A-Za-z]*\Z"}))
        self.assertTrue(self.ok("a\n\nb\nc\n", {"type": "lines", "value": 3}))
        self.assertTrue(self.ok("short", {"type": "max_chars", "value": 10}))
        self.assertFalse(self.ok("short", {"type": "min_chars", "value": 10}))

    def test_all_any(self):
        spec = {"type": "all", "checks": [{"type": "contains", "value": "a"}, {"type": "max_chars", "value": 3}]}
        self.assertTrue(self.ok("abc", spec))
        self.assertFalse(self.ok("abcd", spec))
        spec = {"type": "any", "checks": [{"type": "exact", "value": "yes"}, {"type": "exact", "value": "y"}]}
        self.assertTrue(self.ok("Y", spec))

    def test_bad_specs(self):
        with self.assertRaises(CheckError):
            run_check("x", {"type": "nope"})
        with self.assertRaises(CheckError):
            run_check("x", {"type": "contains"})
        with self.assertRaises(CheckError):
            run_check("x", {"type": "regex", "value": "("})

    def test_strip_reasoning(self):
        self.assertEqual(strip_reasoning("<think>hmm 12</think>\n42"), "42")
        self.assertEqual(strip_reasoning("thinking without open tag</think> 7"), "7")
        self.assertEqual(strip_reasoning("plain"), "plain")


class FakeServer:
    """OpenAI-style /v1/chat/completions that answers from a dict, keyed by the last user message."""

    def __init__(self, answers):
        self.answers = answers
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                prompt = body["messages"][-1]["content"]
                if prompt == "crash":
                    self.send_response(500)
                    self.end_headers()
                    return
                payload = {"choices": [{"message": {"role": "assistant", "content": outer.answers.get(prompt, "?")}}],
                           "usage": {"completion_tokens": 10}}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def write_tasks(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tasks = os.path.join(self.tmp.name, "t.jsonl")
        write_tasks(self.tasks, [
            {"id": "a", "tags": ["math"], "prompt": "1+1", "check": {"type": "number", "value": 2}},
            {"id": "b", "tags": ["math"], "prompt": "2+2", "check": {"type": "number", "value": 4}},
            {"id": "c", "system": "be brief", "prompt": "crash", "check": {"type": "contains", "value": "x"}},
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_tasks(self):
        tasks = load_tasks(self.tasks)
        self.assertEqual([t.id for t in tasks], ["a", "b", "c"])
        self.assertEqual(tasks[2].messages[0], {"role": "system", "content": "be brief"})

    def test_load_rejects_bad_files(self):
        write_tasks(self.tasks, [{"id": "a", "prompt": "x", "check": {"type": "wat"}}])
        with self.assertRaises(ValueError):
            load_tasks(self.tasks)
        write_tasks(self.tasks, [{"id": "a", "prompt": "x", "check": {"type": "exact", "value": 1}}] * 2)
        with self.assertRaises(ValueError):
            load_tasks(self.tasks)

    def test_run_against_server(self):
        with FakeServer({"1+1": "<think>easy</think>2", "2+2": "5"}) as srv:
            ep = Endpoint(srv.url, "m", api_key="secret", timeout=5)
            results = run_tasks(load_tasks(self.tasks), ep, repeat=2, concurrency=3)
        by = {(r.task_id, r.attempt): r for r in results}
        self.assertTrue(by[("a", 1)].passed)
        self.assertFalse(by[("b", 2)].passed)
        self.assertIsNotNone(by[("c", 1)].error)
        s = summarize(results)
        self.assertEqual(s["attempts"], 6)
        self.assertEqual(s["passed_attempts"], 2)
        self.assertEqual(s["by_tag"], {"math": 0.5})
        self.assertEqual(s["errors"], 2)
        path, headers, body = srv.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers.get("Authorization"), "Bearer secret")
        self.assertEqual(body["temperature"], 0.0)

    def test_cli_run_report_compare(self):
        out1 = os.path.join(self.tmp.name, "r1.json")
        out2 = os.path.join(self.tmp.name, "r2.json")
        with FakeServer({"1+1": "2", "2+2": "5"}) as srv, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["run", self.tasks, "--base-url", srv.url, "-o", out1, "-q"]), 0)
        with FakeServer({"1+1": "3", "2+2": "4"}) as srv, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["run", self.tasks, "--base-url", srv.url, "-o", out2, "-q", "--min-pass", "0.9"]), 1)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["compare", out1, out2, "--fail-on-broken"]), 1)
        text = buf.getvalue()
        self.assertIn("fixed  (1): b", text)
        self.assertIn("broken (1): a", text)
        c = compare(load_run(out1), load_run(out2))
        self.assertEqual(c["deltas"], {"a": -1.0, "b": 1.0})
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["report", out1])
        self.assertIn("passed 1/3", buf.getvalue())

    def test_example_tasks_load(self):
        tasks = load_tasks(os.path.join(ROOT, "examples", "starter.jsonl"))
        self.assertGreaterEqual(len(tasks), 10)


if __name__ == "__main__":
    unittest.main()
