# Orchestration design (Phase 6)

## Provider decision

- **Runtime:** OpenAI `gpt-4o-mini`, configured through `OPENAI_API_KEY`.
- **Tests:** deterministic mock LLM only; tests never call an external provider.
- **Missing key:** fail closed for orchestration, not for application startup. The
  app remains available, chat returns a structured unavailable message, and the
  orchestration health endpoint reports `unavailable`. There is no silent mock
  fallback in production.
- **Budget guard:** at most two LLM calls per request (intent + synthesis), each
  capped at 400 completion tokens (800 output tokens maximum). Input context
  retains at most 8,000 characters of the current message, 12,000 characters of
  recent history, and 20,000 characters of tool results. The HTTP request itself
  accepts up to 20 history messages of 2,000 characters each. The initial
  estimate in the project brief was approximately $0.15 per million tokens;
  pricing must be rechecked against the provider before production use.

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

Returns `status`, `llm_provider`, `llm_configured`, `graph_compiled`, and an
availability record for each of the four agent health endpoints. `status` is
`ready` only when the LLM is configured, the graph is compiled, and all agents
are ready. Missing API key or agent unavailability is reported as
`unavailable`; it does not prevent the main app from starting.

### `POST /v1/orchestrate/clear`

Returns `{"status":"cleared","conversation_id":""}`. Conversation history remains
client-side and is never persisted by the API.

## Error behavior and limitations

- Tool timeouts and agent 5xx/network errors are attached to the response; another
  successful tool in a multi-agent request can still be reported.
- A provider outage or absent key produces a safe structured message, never a
  fabricated answer or a production mock fallback.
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
