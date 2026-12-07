# ADR-0014: Agent evaluation harness and synthetic evaluation cases

- Status: accepted (2026-12-07). Implemented in 0.3.0.
- Date: 2026-12-07
- Related issues: #151, #139, #142

## Context

The agent toolkit (ADR-0011) lets a model call `search`, `get_record` and `describe_index`. The retrieval evaluation (#142) measures whether `search()` returns the right records, with no LLM. Neither says how an agent performs with the tools:

- whether its final answer is right;
- how many turns and tool calls it takes, and how often the calls fail;
- what a run costs in tokens, which for an agent is dominated by tool results resent on every turn.

Measuring that means calling a model provider in a loop, which spends money and can run away. And both evaluations need cases, which so far had to be written by hand.

## Decision

1. **Two new modules; `evaluation.py` is not restructured.** `ragsearch.agent_eval` holds the harness and `ragsearch.eval_generation` the case generator. `evaluation.py` gains only a dispatch at the top of its CLI, so `python -m ragsearch.evaluation agent ...` and `... generate ...` reach them. Both modules reuse its matching helpers, `load_cases` and the engine-factory loader. No dependencies are added.
2. **A three-part model interface.** `AgentModel.complete(system_prompt, messages, toolkit)` returns a `ModelResponse` (text, tool calls, token counts, the assistant message to append); `AgentModel.tool_messages(response, toolkit)` runs the calls and returns the messages carrying the results. The conversation stays in the provider's own format and the harness never looks inside it, so there is no neutral message format to keep in step with two APIs.
3. **Two provider adapters and a scripted model.** `AnthropicMessagesModel` and `OpenAIChatCompletionsModel` use the toolkit's `anthropic_tools()`, `openai_tools()`, `anthropic_tool_results()` and `openai_tool_messages()`. They import their SDK only when a request is made without a client, read the key from an environment variable, and require a model id. `ScriptedModel` replays tool calls and an answer for offline tests and demos.
4. **Every tool call gets a reply.** The toolkit helpers skip calls to tools the toolkit does not own, which is right when several toolkits share a loop. In the harness the toolkit is the only source of tools and both APIs reject a tool call without a result, so the adapters answer such a call with the toolkit's `unknown_tool` error. All results of one Anthropic turn go into one user message; each OpenAI call gets its own `tool` message.
5. **Deterministic expectations.** A task states any of `expected_text` (in the final answer), `expected_record_ids` (returned by some tool call), `expected_tools`, `forbidden_tools`, `max_tool_calls`. `expected_text` and `expected_record_ids` use the retrieval evaluation's parsing and matching, so one case file serves both.
6. **A provider run needs a spending limit.** `run_agent_eval` raises unless `max_cost_usd` (with caller-supplied prices) or `max_total_tokens` is given, or `allow_unguarded=True`. The limit is checked before every model request; once reached, no request is started, the remaining tasks are skipped, and the report says `stopped`. A stopped run never passes. `max_turns` bounds one task, and three consecutive provider errors stop the run.
7. **Stop reasons are explicit.** `answered`, `max_turns`, `budget_exhausted` (the toolkit refused a call for its budget and the model asked for tools again), `cost_guard`, `error`.
8. **Provider token counts, estimated cost.** Tokens are the provider's own `usage`; when it reports none they are estimated and flagged. Cost is tokens times the two prices the caller passes. No price list and no model id ships with the library.
9. **The default system prompt treats tool results as data.** Indexed files can contain text that reads like instructions. `DEFAULT_SYSTEM_PROMPT` is public and can be replaced.
10. **Case generation.** `generate_eval_cases(engine, llm_client=None, n, seed)` draws one record from each of `n` equal stretches of the index (seeded), skips near-empty records, asks the LLM for a question and a short answer copied from the record, and returns `{"query", "expected_text", "expected_record_ids"}` cases plus counts. Requests are capped (`2 * n` by default). Replies that cannot be parsed, answers that are not in the record, questions containing their answer and duplicates are dropped and counted.

## Alternatives considered

- **A neutral message format translated by each adapter.** It would let the harness inspect the conversation, but it duplicates the translation the toolkit's helpers already do and has to track every provider feature that must round-trip (thinking blocks, tool call ids).
- **An LLM judge for answers.** It handles paraphrase, but it adds a second model's cost and its own errors to every task, and makes results non-deterministic. Substring and record checks are cheap and reproducible; a judge can be added later as another expectation.
- **Recording tool results in the toolkit's `call_log`.** `expected_record_ids` needs to know what a call returned, and `call_log` keeps only sizes. Another change is editing `tools.py` in parallel, so the harness wraps `toolkit.call` on the instance for the length of a task instead. A `record_ids` entry in `call_log` would remove the wrapper.
- **Shipping default model ids and prices.** Both go stale between releases, and a wrong price makes the spending limit wrong.
- **Filtering generated cases by whether `search()` finds their record.** It would raise the scores by deleting the cases that show a retrieval problem.
- **A single `evaluation` module.** It is already the place for two evaluations, and another change is editing it in parallel.

## Verification of the provider request and response shapes

Neither SDK is installed in the project environment and no provider was called, so:

- **Anthropic Messages.** The request (`model`, `max_tokens`, `system`, `tools`, `messages`), the response (`content` blocks of type `text` and `tool_use` with `id`, `name`, `input`; `stop_reason`), the reply (one user message of `tool_result` blocks with `tool_use_id`, `content`, `is_error`; the assistant `content` sent back unchanged) and the usage fields (`input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`) were checked on 2026-12-07 against Anthropic's Claude API reference for Python (the manual tool-use loop and the usage fields), read from documentation and not from an installed SDK.
- **OpenAI Chat Completions.** The response types (`choices[0].message.content` and `.tool_calls[].id` / `.function.name` / `.function.arguments` as a JSON string; `finish_reason`; `usage.prompt_tokens` and `usage.completion_tokens`) and the request parameter `max_completion_tokens` (with `max_tokens` marked deprecated) were checked against the type definitions in the `openai-python` repository on 2026-12-07. The assistant message with `tool_calls` and the `role: "tool"` reply follow the toolkit's existing documented loop. Whether every OpenAI-compatible server accepts `max_completion_tokens` was not checked; it is sent only when set.
- **Not verified:** a real request to either provider. The adapters are tested against stand-in clients shaped like the SDK objects.

## Consequences

- An application can measure an agent over its own data and gate CI on the result, offline with a script or against a real model with a limit.
- A run can exceed its limit by one request, because the check precedes a request. The adapters' output caps bound that request.
- The cost estimate prices cached input at the full input price, so it errs high.
- The spending limit covers the model under test. The toolkit's embedding requests and the optional `answer` tool's LLM requests are counted but not priced; the toolkit's own budgets cap them.
- `agent_eval` and `eval_generation` use private helpers of `evaluation.py` (`_normalize_for_match`, `_retrieval_expectations`, `_load_engine_factory`) and `RagSearchEngine._result_text`. They stay in the same package and are covered by tests.
- Substring matching fails correct answers in different words and passes wrong answers that contain the phrase. Task authors need short, unambiguous phrases.
- Generated questions are easier than real ones (they reuse the record's words, need one record, and always have an answer). The guide says so and asks for review by a person.
