# llm-ladder

[![tests](https://github.com/DY-AGENT/llm-ladder/actions/workflows/test.yml/badge.svg)](https://github.com/DY-AGENT/llm-ladder/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Know whether your new quant, prompt, fine-tune or llama.cpp build made your model better or worse, with tests you write yourself.**

Public benchmarks don't tell you whether a model handles *your* tasks. `llm-ladder` runs a file of your own tasks against any OpenAI-compatible chat endpoint (llama.cpp `llama-server`, Ollama, vLLM, LM Studio, a cloud API), checks every answer with a deterministic rule (no judge model), saves the run, and tells you what got fixed or broken since last time.

What a session looks like (illustrative output):

```console
$ llm-ladder run examples/starter.jsonl --base-url http://127.0.0.1:8080/v1 -o runs/q4.json
[1/12] PASS arith-mul (0.4s)
[2/12] FAIL count-letters (0.6s) - expected 3, got 2
...
passed 10/12 attempts (83.3%), 10/12 tasks passed every time
  median 0.52s per answer, 61.3 tokens/s
by tag: code 100%, format 100%, instructions 75%, math 100%, reasoning 50%

$ llm-ladder compare runs/q4.json runs/q5.json
pass rate 83.3% -> 91.7% (+8.3 points)
fixed  (1): count-letters
broken (0): -
```

- No dependencies: Python standard library only, Python 3.10+
- Deterministic checks: exact, contains, any_of, not_contains, regex, number (with tolerance), JSON (keys, values, length), line count, length limits, and `all` / `any` combinations
- `<think>…</think>` reasoning is stripped before checking (turn off with `--keep-reasoning`)
- `--repeat N` to measure consistency at non-zero temperature, `-j N` for parallel requests
- CI-friendly: `--min-pass 0.9` and `compare --fail-on-broken` set the exit code

## Install

```bash
pip install git+https://github.com/DY-AGENT/llm-ladder
```

## Write tasks

One JSON object per line (`.jsonl`), or a JSON list (`.json`):

```json
{"id": "arith-mul", "tags": ["math"], "prompt": "What is 37 * 43? Reply with the number only.", "check": {"type": "number", "value": 1591}}
{"id": "json-extract", "prompt": "Extract the person as JSON with keys name and age: 'Mina, 29, moved to Busan.'", "check": {"type": "json", "required": ["name", "age"], "equals": {"name": "Mina", "age": 29}}}
{"id": "persona", "system": "Always end with DONE.", "prompt": "Name a planet.", "check": {"type": "regex", "value": "DONE\\W*$"}}
```

Fields: `id`, `prompt` (or a full `messages` list), optional `system`, `tags`, `max_tokens`, `temperature`, and `check`.

| Check | Passes when | Options |
| --- | --- | --- |
| `exact` | answer equals `value` (ignoring case, extra spaces, trailing punctuation) | `ignore_case` |
| `contains` | every item in `value` appears | `ignore_case` |
| `any_of` | at least one item in `value` appears | |
| `not_contains` | no item in `value` appears | |
| `regex` | `value` matches somewhere | `ignore_case` |
| `number` | last number in the answer equals `value` | `tolerance`, `pick: "first"` |
| `json` | answer contains valid JSON | `required`, `equals`, `length` |
| `lines` | exactly `value` non-empty lines | |
| `max_chars` / `min_chars` | length limit | |
| `all` / `any` | all / any of `checks` pass | |

[`examples/starter.jsonl`](examples/starter.jsonl) has twelve tasks to start from.

## Commands

| Command | What it does |
| --- | --- |
| `llm-ladder run TASKS [options]` | run tasks, save a JSON run (default `runs/<time>.json`) |
| `llm-ladder report RUN` | summary and failures of a saved run (`--json` for scripts) |
| `llm-ladder compare BEFORE AFTER` | pass-rate change, tasks fixed and broken |

Useful `run` options: `--base-url` (default `http://127.0.0.1:8080/v1`), `--model`, `--api-key` (or env `OPENAI_API_KEY`), `--repeat`, `-j`, `--temperature`, `--max-tokens`, `--extra '{"top_k": 20}'`, `--only math,json-extract`, `--label`, `--min-pass`.

## Tips

- Keep tasks that your current model *fails*. A ladder where everything passes cannot show improvement.
- Use `--repeat 5 --temperature 0.7` to see which tasks pass only by luck.
- Keep `runs/` in git next to your task file to track every model and setting you tried.

## License

MIT
