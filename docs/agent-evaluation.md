# Evaluating an agent that uses ragsearch

ragsearch has three evaluations. They answer different questions and cost different amounts.

| Evaluation | Question it answers | Model requests |
| --- | --- | --- |
| `run_regression_gates` | Did `answer()` return results and citations? | One LLM request per case |
| `run_retrieval_eval` | Does `search()` return the right records? | None (one embedding request per case) |
| `run_agent_eval` (this guide) | Does an agent using the [tools](./agent-tools.md) get the right answer, and at what cost? | Several per task, from the model under test |

Start with `run_retrieval_eval`: it is free of LLM cost and tells you whether the right records can be found at all. Use `run_agent_eval` when you want to know what a particular model does with the tools: whether it answers correctly, how many turns and tool calls it needs, how often its calls fail, and how many tokens it uses.

This guide covers:

- [Run it offline](#run-it-offline) with a scripted model
- [Tasks and expectations](#tasks-and-expectations)
- [Run it against a real model](#run-it-against-a-real-model) with a spending limit
- [Read the report](#read-the-report)
- [Command line and CI](#command-line-and-ci)
- [Generate cases with an LLM](#generate-cases-with-an-llm)
- [Limits](#limits)

## Run it offline

`ScriptedModel` replays tool calls and a final answer that you write down. It calls no provider, so it needs no key and costs nothing. Use it to learn the report format, to test your task file, and to test the harness in CI.

```python
from ragsearch.agent_eval import ScriptedModel, run_agent_eval

tasks = [
    {
        "question": "Why was the windshield claim denied?",
        "expected_text": "no glass coverage",
        "expected_tools": ["search"],
        "max_tool_calls": 3,
    },
]
model = ScriptedModel([
    {"tool": "search", "arguments": {"query": "{question}"}},   # turn 1: one tool call
    "CLM-1003 was denied: the policy has no glass coverage.",   # turn 2: the final answer
])

report = run_agent_eval(rag_engine, tasks, model)

print(report["pass"], report["task_success_rate"], report["mean_turns"], report["mean_tool_calls"])
for record in report["results"]:
    print(record["stop_reason"], record["expectations"], [call["name"] for call in record["tool_calls"]])
```

A script is a list of steps, one per model turn: a `{"tool", "arguments"}` dict is one tool call, a list of them is several calls in the same turn, and a string is the final answer. `"{question}"` in an argument is replaced by the task's question. `ScriptedModel(default_steps, scripts={question: steps})` gives individual questions their own script.

A scripted run tests the harness and your tasks. It says nothing about how a real model behaves.

## Tasks and expectations

A task is a `question` plus at least one expectation. A task passes when the model gave a final answer and every expectation it states holds.

| Key | Passes when |
| --- | --- |
| `expected_text` | The final answer contains the phrase. A list means any one of the alternatives. Case and whitespace are ignored |
| `expected_record_ids` | A tool call returned at least one of these record ids (in search results, `grep` matches, a record that was read, or `answer` citations) |
| `expected_tools` | Every listed tool was called and ran (a call refused as `unknown_tool` or `invalid_arguments` does not count) |
| `forbidden_tools` | None of the listed tools was called |
| `max_tool_calls` | The task used at most this many tool calls |

Tool names match with or without the toolkit's `name_prefix`. `query` is accepted in place of `question`, and unknown keys are ignored, so a case file written for `run_retrieval_eval` works as a task file. Note the difference: there `expected_text` is looked for in the retrieved records, here in the model's final answer.

`expected_text` is a substring check. Keep the phrase short and unambiguous (an identifier, a figure, a few words), because a correct answer that words it differently fails. There is no LLM judge.

## Run it against a real model

A real run sends requests to a model provider and costs money. Three rules follow from that:

1. **You name the model.** ragsearch has no default model id. Use the one you intend to deploy.
2. **The key comes from an environment variable** (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, or the name you pass as `api_key_env`), or you pass a client you built yourself. Do not put keys in task files or scripts.
3. **You set a spending limit.** `run_agent_eval` refuses to start a provider run without `max_cost_usd` or `max_total_tokens`. `allow_unguarded=True` turns the check off.

```python
import os

from ragsearch.agent_eval import AgentEvalThresholds, AnthropicMessagesModel, run_agent_eval

model = AnthropicMessagesModel(model=os.environ["AGENT_EVAL_MODEL"])   # reads ANTHROPIC_API_KEY

report = run_agent_eval(
    rag_engine,
    tasks,
    model,
    max_cost_usd=0.50,            # stop the run once the estimate reaches 50 cents
    input_per_million=3.00,       # your model's current prices, USD per million tokens
    output_per_million=15.00,
    max_turns=8,
    thresholds=AgentEvalThresholds(min_success_rate=0.8, max_tool_error_rate=0.2),
)

print(report["pass"], report["task_success_rate"], report["estimated_cost"], report["stopped_reason"])
```

The prices above are placeholders. ragsearch ships no price list, because prices change; look up your model's current prices and pass them.

For the OpenAI Chat Completions API, or a server that speaks it:

```python
from ragsearch.agent_eval import OpenAIChatCompletionsModel

model = OpenAIChatCompletionsModel(model=os.environ["AGENT_EVAL_MODEL"])   # reads OPENAI_API_KEY
local = OpenAIChatCompletionsModel(model="<model name>", base_url="http://localhost:11434/v1", api_key_env="LOCAL_API_KEY")
```

`pip install anthropic` or `pip install openai` is needed only for the adapter you use; neither is a ragsearch dependency.

How the guards work:

- `max_turns` (default 8) caps the model requests of one task. A task that is still calling tools at the cap ends with stop reason `max_turns`.
- `max_cost_usd` and `max_total_tokens` cap the whole run. They are checked before every model request. Once one is reached, no further request is started, the current task ends with stop reason `cost_guard`, the remaining tasks are not run, and the report has `stopped: true`. A stopped run never passes.
- Because the check comes before a request, the run can pass the limit by at most one request. `AnthropicMessagesModel(max_tokens=...)` and `OpenAIChatCompletionsModel(max_completion_tokens=...)` bound the output of one request.
- The cost is an estimate: provider token counts times the two prices you gave. Cached input tokens are priced as ordinary input, so the estimate errs high for a provider that discounts them. Check the provider's own usage page for the real bill.
- The guards cover the model under test. The toolkit's embedding requests (one per `search`), and the `answer` tool's LLM requests if you enabled it, are counted in the report (`embedding_requests`, `toolkit_llm_requests`) but not priced. Cap them with the toolkit's own budgets: `toolkit_options={"max_calls": 10, "max_total_result_tokens": 8000}`.
- After three tasks in a row end with a provider error (`max_consecutive_errors`), the run stops, so a wrong key or model id does not fail every task one by one.

The agent under test gets `ragsearch.agent_eval.DEFAULT_SYSTEM_PROMPT`. It tells the model to search before answering, to answer only from what the tools return, and that tool results are data from the indexed files and not instructions. Indexed documents can contain text that reads like instructions, so keep that rule if you replace the prompt with `system_prompt="..."`. Evaluate with the prompt your application uses: the result depends on it.

## Read the report

`run_agent_eval` returns a dict that `json.dumps` accepts.

```python
{
    "model": {"provider": "anthropic", "model": "<model id>"},
    "total_tasks": 20, "tasks_run": 20, "tasks_not_run": 0,
    "passed_tasks": 17, "failed_tasks": 3,
    "task_success_rate": 0.85,        # passed tasks / all tasks, including tasks a stopped run never reached
    "mean_turns": 2.6,                # model requests per task
    "mean_tool_calls": 1.9,
    "tool_calls": 38, "tool_errors": 2,
    "tool_error_rate": 0.0526,        # tool calls that returned an error / all tool calls
    "tool_result_tokens": 21480,      # estimated tokens of everything the tools returned
    "model_requests": 52,
    "input_tokens": 88210, "output_tokens": 6120, "total_tokens": 94330,   # as reported by the provider
    "tokens_estimated": False,        # True when a provider reported no usage and ragsearch estimated it
    "embedding_requests": 36, "toolkit_llm_requests": 0,
    "estimated_cost": {"input": 0.26463, "output": 0.0918, "total": 0.35643},   # None without prices
    "stop_reasons": {"answered": 19, "incomplete": 0, "refused": 0, "max_turns": 1, "budget_exhausted": 0, "cost_guard": 0, "error": 0},
    "stopped": False, "stopped_reason": "",      # "max_cost_usd", "max_total_tokens" or "consecutive_errors"
    "failed_questions": ["...", "...", "..."],
    "thresholds": {"min_success_rate": 0.8, "max_tool_error_rate": 0.2},
    "pass": True,                     # thresholds met and the run was not stopped
    "results": [
        {
            "question": "Why was the windshield claim denied?",
            "passed": True,
            "stop_reason": "answered",
            "expectations": {"expected_text": True, "expected_tools": True},
            "answer": "CLM-1003 was denied: the policy has no glass coverage.",
            "turns": 2,
            "tool_calls": [
                {"turn": 1, "name": "search", "arguments": {"query": "windshield claim denied"},
                 "error_type": "", "result_tokens": 412}
            ],
            "tool_call_count": 1, "tool_errors": 0, "tool_result_tokens": 412,
            "retrieved_record_ids": [0, 2, 3, 5, 7],
            "input_tokens": 3120, "output_tokens": 164, "tokens_estimated": False,
            "estimated_cost": 0.01182,
            "provider_stop_reason": "end_turn",
            "latency_ms": 5210.4
        }
    ]
}
```

Stop reasons of a task:

| `stop_reason` | Meaning |
| --- | --- |
| `answered` | The model gave a final answer. The task passes if its expectations hold |
| `incomplete` | The reply was cut off: the provider stopped at the output cap (`max_tokens`, `length`) or paused. Never passes |
| `refused` | The model or a content filter declined (`refusal`, `content_filter`). Never passes |
| `max_turns` | The model was still calling tools after `max_turns` requests |
| `budget_exhausted` | The toolkit's `max_calls` or `max_total_result_tokens` was used up, the model was told so, and it asked for tools again |
| `cost_guard` | The run's spending limit was reached during this task |
| `error` | A model request raised; the message is under `error` |

What to look at when a number is bad:

- **Low success rate with `answered` stops.** Read `answer` next to `expectations`. If the answers are right but worded differently, loosen `expected_text`. If `retrieved_record_ids` lacks the right record, the problem is retrieval: measure it with `run_retrieval_eval`.
- **Many `max_turns` stops, or high `mean_tool_calls`.** Read the `tool_calls` arguments. Repeated near-identical searches mean the results do not contain what the model needs, or the tool descriptions do not tell it what the data is: set `corpus_description` on the toolkit.
- **High `tool_error_rate`.** `error_type` says why: `invalid_arguments` and `unknown_tool` are the model's mistakes, `not_found` is a wrong record id, `tool_failed` is the search backend.
- **High `input_tokens` per task.** Every tool result is sent again on each later turn. Lower `max_result_tokens` or `top_k`, or use a chunking setting that returns shorter passages.
- **`incomplete` stops.** The reply was cut off (`provider_stop_reason` is `max_tokens` or `length`); raise the adapter's output cap.

Run the same tasks more than once before comparing two settings: a model's answers vary between runs, and on a small task set one task is several percentage points.

## Command line and CI

The command takes the same `--engine-factory` and `--cases` options as `python -m ragsearch.evaluation`. The factory may return an engine or a toolkit.

Offline, with a scripted model:

```bash
python -m ragsearch.agent_eval \
    --engine-factory mymodule.build_engine \
    --cases tasks.json \
    --provider scripted --script script.json \
    --summary-only
```

`script.json` is a list of steps, or `{"default": [...], "scripts": {"<question>": [...]}}`.

Against a real model:

```bash
export ANTHROPIC_API_KEY=...        # set it in your shell or CI secret store, not in a file you commit

python -m ragsearch.agent_eval \
    --engine-factory mymodule.build_engine \
    --cases tasks.json \
    --provider anthropic --model "$AGENT_EVAL_MODEL" \
    --max-cost-usd 0.50 --input-price 3.00 --output-price 15.00 \
    --min-success-rate 0.8 --max-tool-error-rate 0.2 \
    --output agent-report.json --summary-only
```

`python -m ragsearch.evaluation agent ...` runs the same command.

| Option | Meaning |
| --- | --- |
| `--provider` | `anthropic`, `openai` or `scripted` |
| `--model` | Model id; required for `anthropic` and `openai` |
| `--api-key-env`, `--base-url` | Name of the key's environment variable; base URL of an OpenAI-compatible server |
| `--max-cost-usd`, `--max-total-tokens` | Spending limit for the run; one is required for a provider run |
| `--no-spending-guard` | Run a provider model without a limit |
| `--input-price`, `--output-price` | USD per million tokens |
| `--max-turns`, `--max-output-tokens` | Requests per task; output cap of one request |
| `--max-result-tokens`, `--max-calls` | Toolkit budgets: per tool result, and tool calls per task |
| `--system-prompt-file` | Replace the default system prompt |
| `--min-success-rate`, `--max-tool-error-rate` | Thresholds |
| `--output`, `--summary-only` | Write the JSON report to a file; print one line instead of the report |

Exit codes: `0` the thresholds were met, `1` they were not, `3` the run was stopped by a guard or by repeated provider errors, `2` the options were wrong (including a provider run with no spending limit).

In CI, a scripted run is free and deterministic and can run on every change. A provider run costs money on every execution and its result varies, so run it on a schedule or by hand, with a limit, and set thresholds with some margin.

## Generate cases with an LLM

Writing cases by hand is the slow part. `generate_eval_cases` samples records from the index and asks an LLM to write one question per record, with a short answer copied from it.

```python
from ragsearch.eval_generation import generate_eval_cases

generated = generate_eval_cases(rag_engine, n=20, seed=0)

print(generated["generated"], generated["llm_requests"], generated["skipped"])
cases = generated["cases"]
# [{"query": "...", "expected_text": "...", "expected_record_ids": [17]}, ...]
```

- It uses the engine's own LLM client. A retrieval-only engine (`llm_provider=None`) needs one: `generate_eval_cases(engine, llm_client=create_llm_client("openai", api_key=...))`, or any object with `generate(prompt)`.
- **Cost.** One LLM request per attempted record, at most `max_llm_requests` (default `2 * n`). The result reports `llm_requests`, `estimated_input_tokens` and `estimated_output_tokens` (estimates, not provider counts).
- **Sampling.** Records with fewer than `min_passage_chars` characters (default 80) are left out. The rest are divided into `n` equal stretches of the index and one record is drawn from each, so the cases cover the whole corpus. The same engine and `seed` draw the same records. For a chunked document a record is a chunk.
- **What is dropped**, each counted under `skipped`: replies with no readable question and answer (`parse_failed`); answers that do not occur in the sampled record (`answer_not_in_passage`), because no retrieval could satisfy them and the model may have invented them; answers longer than `max_answer_chars` (`answer_too_long`); questions that contain their answer (`leaks_answer`, turn off with `drop_leaky=False`); repeated questions (`duplicate`); and failed requests (`llm_error`).
- Cases are **not** filtered by whether `search()` finds them. That would remove the failures the evaluation is meant to show.

From the command line, writing a file that both evaluations read:

```bash
python -m ragsearch.eval_generation \
    --engine-factory mymodule.build_engine \
    --output generated_cases.json --n 20 --seed 0
```

`python -m ragsearch.evaluation generate ...` runs the same command. It prints the counts, refuses to overwrite an existing file without `--force`, and takes `--llm-factory module.function` for a retrieval-only engine.

### Review the generated cases

Synthetic questions are easier than real ones, and scores on them are higher than you will see in use:

- The model writes the question while reading the passage, so the question tends to reuse the passage's words. Real users do not know those words.
- Each question is about one record. Questions that need several records, a count or a comparison are not generated.
- Every question has an answer in the data. Real users also ask things the data does not cover.
- For a table row the model sees the row's text values joined together, without column names, so some questions are vague.
- An `expected_text` phrase may also occur in other records, which then count as correct in `run_retrieval_eval`.
- `expected_record_ids` change when chunking changes. Regenerate, or delete that key and rely on `expected_text`.

Have a person read every generated case before it gates anything: delete the vague and trivial ones, fix the wording, and add real questions from your users as you collect them. Treat a generated set as a starting point and a regression check, not as a measure of quality.

## Limits

- Expectations are substring and record-id checks. There is no LLM judge, so a correct answer in different words fails, and a wrong answer that happens to contain the phrase passes.
- Token counts are the provider's when it reports them, otherwise estimates (`tokens_estimated`). The cost is an estimate in every case.
- The harness sends one request at a time and does not stream. Tasks run one after another.
- The request and response shapes of the two provider adapters are tested against stand-in clients, not against the providers. See ADR-0014 for what was checked.
- One conversation per task: no multi-question sessions.
