# Orchestration design (Phase 6)

## Provider decision

- **Runtime:** OpenAI `gpt-4o-mini`, configured through `OPENAI_API_KEY`.
- **Tests:** deterministic mock LLM only; tests never call an external provider.
- **Missing key:** fail closed for orchestration, not for application startup. The
  app remains available, chat returns a structured unavailable message, and the
  orchestration health endpoint reports `unavailable`. There is no silent mock
  fallback in production.
- **Budget guard:** at most two LLM calls per request (intent + synthesis), with
  an aggregate completion cap of 500 tokens (at most 250 per call). The default
  `MAX_COST_PER_REQUEST` is `$0.05`. A UTF-8 byte-based upper bound is checked
  before each call and actual provider usage is accounted after it. Input
  context retains at most 12,000 characters of recent history and 20,000
  characters of tool results; current messages are capped at 8,000 characters.
  The cost estimate uses configurable rates of `$0.15` / million input tokens
  and `$0.60` / million output tokens. These are estimates, not an invoice; set
  `OPENAI_INPUT_COST_PER_MILLION_TOKENS` and
  `OPENAI_OUTPUT_COST_PER_MILLION_TOKENS` to the current account rates.

## Graph

```mermaid
flowchart LR
    U[User message and optional image] --> R[receive]
    R --> I[analyze_intent]
    I -->|missing values| Q[Clarification response]
    I -->|intent ready| D[route_to_agent]
    D --> E[execute_tools]
    E --> V[validate_outputs]
    V --> S[synthesize_response]
    S --> A[Response with sources and limitations]
```

The graph is compiled once per process but receives request-local state only.
Multiple agent calls run concurrently. All four adapters call the existing
versioned HTTP APIs:

| Intent | Agent route | Timeout |
|---|---|---:|
| Forecast | `POST /v1/forecast` | 10 s |
| Routing | `POST /v1/routing/optimize` | 30 s |
| Classification | `POST /v1/classification/classify` | 5 s |
| Circularity | `POST /v1/circularity/evaluate` | 5 s |

Network/timeout failures receive one retry; 4xx responses are not retried and
5xx responses become `ToolError`. The chat request has a 30-second overall cap.
The LLM extracts explicit arguments but the graph validates them against agent
Pydantic contracts before dispatch. Missing or invalid values trigger a question
instead of guessed defaults. Invalid agent outputs are excluded from validated
results and returned as structured errors.

## Accuracy and data quality contract

The LLM is not a calculator. It can only synthesize validated agent outputs;
responses containing numeric values not present in the tool results are replaced
with a deterministic, structured result summary. Tool results retain their
quality metadata, including forecast `data_quality` and `n_missing_months`,
classification `missing_classes`, routing `partial`/`unassigned_points`, and
circularity `data_quality`/`is_synthetic`. The response must disclose relevant
limitations and failed tools.

No persisted conversation memory is used in v1. The client owns the optional
`conversation_id` and resends its `history`. `POST /v1/orchestrate/clear` returns
an empty conversation identifier; there is no server-side state to delete.

## API contract

### `POST /v1/orchestrate/chat`

Request:

```json
{
  "message": "Évalue la circularité pour 2024-01",
  "conversation_id": null,
  "history": [],
  "image_base64": null
}
```

The optional `image_base64` field carries a classification image without
sending its contents to the intent LLM. Quantitative calls must still include
all other required agent parameters in the message.

Response:

```json
{
  "response": "Quels sont les tonnages recycled et landfilled pour 2024-01 ?",
  "agents_used": ["circularity"],
  "results": {},
  "conversation_id": "generated-uuid",
  "intent": "circularity",
  "needs_clarification": true,
  "errors": [],
  "tokens_used": 0
}
```

The sample is illustrative; `results` is populated only after a successful
agent call. Input/schema errors return HTTP 422. Overall timeout or an unexpected
orchestration failure returns HTTP 200 with a structured error response, so the
client can display the message and inspect `errors`.

### `GET /v1/orchestrate/health`

Returns `status`, `reason`, `llm_provider`, `model`, `llm_configured`,
`graph_compiled`, and an availability record for each of the four agent health
endpoints. `status` is `ready` only when the LLM is configured, the graph is
compiled, and all agents are ready. Missing API key or agent unavailability is
reported as `unavailable`; it does not prevent the main app from starting. A
ready result confirms configuration and local agent health; it does not probe
OpenAI billing, quota, or model-call authorization.

### `POST /v1/orchestrate/clear`

Returns `{"status":"cleared","conversation_id":""}`. Conversation history remains
client-side and is never persisted by the API.

## Real LLM validation

The real-provider E2E script is `scripts/validate_llm_e2e.py`. It requires a
running local API and configured OpenAI credentials, logs intent, agents,
latency, usage tokens, and estimated cost per scenario, stops above 10,000
tokens per conversation, and stops above `$0.50` total estimated cost.
The routing fixture and classification image are explicitly synthetic. The
forecast prompt distinguishes the historical June 2025 question from the
supported one-month forecast based on the latest available data.

Validation attempt on **2026-12-15**:

| Scenario | Result | Latency | Tokens | Estimated cost |
|---|---|---:|---:|---:|
| Forecast (Brooklyn) | Provider returned HTTP 429 `insufficient_quota` before an LLM response | Not recorded | 0 reported | $0 reported |
| Routing (20 points) | Not attempted; script stopped at the first provider error | N/A | N/A | N/A |
| Classification | Not attempted; script stopped at the first provider error | N/A | N/A | N/A |
| Circularity | Not attempted; script stopped at the first provider error | N/A | N/A | N/A |
| Multi-agent | Not attempted; script stopped at the first provider error | N/A | N/A | N/A |

The configured provider/model was OpenAI `gpt-4o-mini`, using OpenAI Python SDK
`1.109.1`. The first request reported that the account had no credits remaining.
No completion tokens or usage were returned; `$0` is the orchestrator's estimate
for this failed request, not a provider invoice. Thus **0/5 real scenarios were
validated** and the real-versus-mock behavior comparison remains unverified.
The mock E2E script remains deterministic and makes no network calls. Re-run the
real validation after restoring OpenAI credits:

```bash
./.venv311/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
./.venv311/bin/python -m scripts.validate_llm_e2e
```

The HTTP health endpoint returned `ready` with the provider and model identified,
but that check does not verify billing quota; the real call exposed the account
credit limitation.

A repeat attempt on **2026-12-25** confirmed the same account limitation. The
forecast request reached the provider after **2.159 seconds** but returned HTTP
429 `insufficient_quota` / `credit_balance_exhausted`; the orchestrator reported
no tools, zero tokens, and zero estimated cost. The remaining four scenarios
were not sent because the script fail-fast behavior stopped at the provider
error. This repeat does not change the conclusion: **0/5 real scenarios remain
validated** and real-versus-mock comparison is deferred.

## Cost control

- `OPENAI_MAX_TOKENS_PER_REQUEST=500` caps aggregate completion tokens per chat;
  the graph divides this between at most two calls.
- `MAX_COST_PER_REQUEST=0.05` is checked against an input-size upper bound
  before each call and estimated from returned usage after each call.
- The manual E2E script enforces 10,000 tokens per conversation and `$0.50`
  aggregate estimated cost across all five scenarios.
- Cost estimates use configurable input/output rates and should be refreshed
  when provider pricing changes. The provider account remains the authoritative
  source for billed cost.

## Error behavior and limitations

- Tool timeouts and agent 5xx/network errors are attached to the response; another
  successful tool in a multi-agent request can still be reported.
- A provider outage or absent key produces a safe structured message, never a
  fabricated answer or a production mock fallback.
- Health readiness does not guarantee OpenAI account credits, quota, or successful
  authorization for a generation request.
- LangGraph v1 memory/checkpoint persistence, retrieval, web search, and durable
  conversation storage are out of scope.
- Routing distances and classification confidence retain the domain agents'
  existing caveats; the orchestrator does not upgrade their accuracy.

## Tests

`tests/test_orchestration.py` and `tests/test_api_orchestrate_v1.py` use mock
LLM/tool responses. Run:

```bash
./.venv311/bin/python -m pytest tests/test_orchestration.py tests/test_api_orchestrate_v1.py -v
```

The manual five-scenario mock walkthrough is `scripts/test_orchestrator_e2e.py`:

```bash
./.venv311/bin/python -m scripts.test_orchestrator_e2e
```
