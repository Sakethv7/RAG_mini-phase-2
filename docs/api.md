# API Contracts

Status: DRAFT for review. Python 3.9+ type hints. `dataclasses`, no Pydantic beyond the request model that `server.py` already uses.

## Visual Level

```mermaid
flowchart TD
    C[Client posts question] --> S[server.py ask_guarded route]
    S --> A[SimpleRAG.ask_guarded]
    A --> G[decisions.guard]
    A --> R[decisions.route]
    A --> K[decisions.rerank]
    G --> L[Decision log]
    R --> L
    K --> L
    A --> O[Return GuardedAnswer as JSON]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    class S,A,G,R,K,L,O new
    class C old
```

Blue is new. Grey exists today. The chart shows who calls whom. Every decision function writes to the log.

## HTTP

### `POST /ask/guarded`

Request body (same model as `/ask`):

```json
{"question": "string, 1 to 2000 characters"}
```

Success, HTTP 200:

```json
{
  "answer": "string",
  "refused": null,
  "found": true,
  "sources": [{"source": "file.pdf", "chunk_id": 3, "score": 0.81}],
  "trace": [
    {"step": "guard",  "backend": "llm",   "label": "SAFE",   "latency_ms": 410, "fallback": false},
    {"step": "route",  "backend": "local", "label": "LOOKUP", "latency_ms": 9,   "fallback": false},
    {"step": "rerank", "backend": "local", "label": null,     "latency_ms": 38,  "fallback": false}
  ]
}
```

Invariants:
- `refused` is `null`, `"OFF_TOPIC"` or `"INJECTION"`.
- If `refused` is not null, `sources` is empty and `found` is false.
- If route is `CHAT`, `sources` is empty and `found` is true.
- `trace` has one entry per step that ran, in order.

Errors:

| Code | Body | When |
|---|---|---|
| 400 | `{"detail": "Question is empty or too long"}` | Empty, whitespace only, or over 2000 characters |
| 502 | `{"detail": "Upstream model call failed"}` | Embedding or answer call failed |
| 503 | `{"detail": "Guardrail unavailable"}` | Guard backend error or unknown label |

`/ask`, `/ask/verified`, `/upload` and `/` do not change.

## Python

```python
# decisions.py
from dataclasses import dataclass
from typing import Callable, Optional

GUARD_LABELS = ("SAFE", "OFF_TOPIC", "INJECTION")
ROUTE_LABELS = ("LOOKUP", "SUMMARY", "CHAT")

@dataclass
class Decision:
    step: str            # "guard" | "route" | "rerank"
    backend: str         # "llm" | "local" | "off"
    label: Optional[str] # None for rerank
    latency_ms: int
    fallback: bool       # True if the default was used after an error

def guard(question: str, llm: Callable[[str], str]) -> Decision: ...
def route(question: str, llm: Callable[[str], str]) -> Decision: ...

def rerank(
    question: str,
    chunks: list[dict],      # each has "text", "source", "chunk_id", "score"
    top_n: int,
    llm: Callable[[str], str],
) -> tuple[list[dict], Decision]: ...
```

`llm` is a function that sends one prompt to Gemini and returns text. The caller passes `self.chat_model.generate_content(...).text`. This keeps `decisions.py` free of the `genai` import.

Invariants:
- `guard` returns a label in `GUARD_LABELS` or raises `GuardUnavailable`.
- `route` returns a label in `ROUTE_LABELS`. It never raises. On error it returns `LOOKUP` with `fallback=True`.
- `rerank` returns at most `top_n` chunks, sorted by new score descending, each with `score` replaced by the rerank score and `cosine` holding the old one. On error it returns the first `top_n` input chunks and `fallback=True`.
- Every call appends one line to `logs/decisions.jsonl`. A log failure never raises.

```python
class GuardUnavailable(Exception): ...
```

```python
# rag_simple.py (additions)
class SimpleRAG:
    def retrieve(self, question: str, k: int = 5) -> list[dict]: ...   # existing
    def ask_guarded(self, question: str) -> dict: ...                  # new, returns the JSON above
```

## Configuration (environment)

| Variable | Values | Default |
|---|---|---|
| `GUARD_BACKEND` | `llm`, `local` | `llm` |
| `ROUTE_BACKEND` | `llm`, `local`, `off` | `llm` |
| `RERANK_BACKEND` | `llm`, `local`, `off` | `off` |
| `SCORE_FLOOR` | float | set from the eval, `0.0` until then |
| `DECISION_LOG` | path | `logs/decisions.jsonl` |

`off` for guard is not allowed. A guardrail that is off is not a guardrail. `off` for route means always `LOOKUP`. `off` for rerank means cosine order.

## Eval script

```
python tests/eval_decisions.py --log logs/decisions.jsonl --labels tests/labels.jsonl
```

Label file line: `{"step": "guard", "question": "...", "label": "SAFE"}`.

Output: a table per step with accuracy, per-label recall, `local` versus `llm` agreement, median latency per backend, and estimated cost per 1000 calls. The script prints the sample size and says when it is below 100.

## Open Questions

1. Is a 2000 character limit right? I picked it. Chunks are 800 characters.
2. Should `trace` be returned to the client or only logged? This draft returns it so the UI can show it. It exposes backend names.

---

# Part 2: Login and ownership

Status: DRAFT for review (2026-12-24).

## Visual Level

```mermaid
flowchart TD
    C[Client calls a route] --> H{Route is the health check?}
    H -- yes --> OK[Return status]
    H -- no --> T{Valid bearer token?}
    T -- no --> X[Return 401]
    T -- yes --> L{Question over today's limit?}
    L -- yes --> Z[Return 429]
    L -- no --> F[Call the function with the user id]
    F --> R[Return only this user's data]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class OK old
    class C,H,T,L,F,R new
    class X,Z fail
```

Blue is new or changed. Grey exists today. Red is a failure path.

## HTTP

| Route | Login | Change |
|---|---|---|
| `GET /` | No | None |
| `GET /me` | Yes | New. Returns `{"user_id": "...", "email": "..."}` |
| `POST /upload` | Yes | Stores the owner |
| `GET /sources` | Yes | Lists only your files, same shape as today |
| `POST /ask` | Yes | Searches only your chunks |
| `POST /ask/guarded` | Yes | Same |
| `POST /ask/verified` | Yes | Same |

New errors on every protected route:

| Code | Body | When |
|---|---|---|
| 401 | `{"detail": "Sign in required"}` | No token, or a bad or expired token |
| 503 | `{"detail": "Login service unavailable"}` | No signing keys available |
| 503 | `{"detail": "Database unavailable"}` | Postgres cannot be reached on upload or list |

`POST /ask`, `/ask/guarded` and `/ask/verified` also return:

| Code | Body | When |
|---|---|---|
| 429 | `{"detail": "Daily question limit reached"}` | No questions left today |
| 503 | `{"detail": "Database unavailable"}` | The count cannot be taken |

`usage_events` has no HTTP route. You query it in the Supabase SQL editor.

## Python

```python
@dataclass(frozen=True)
class User:
    id: str
    email: str

def current_user(request: Request, authorization: str | None) -> User: ...

def start_document(owner_id: str, filename: str) -> None: ...
def finish_document(owner_id: str, filename: str, status: str, chunks: int) -> None: ...
def list_documents(owner_id: str) -> list[dict]: ...
def record_event(user_id: str | None, route: str, status: int, latency_ms: int) -> None: ...

def take_question(user_id: str, limit: int) -> bool: ...  # False when no question is left

# SimpleRAG: owner_id is required, with no default
def ingest_text(self, text: str, source: str, owner_id: str) -> int: ...
def retrieve(self, question: str, owner_id: str, k: int | None = None) -> list[dict]: ...
def list_sources(self, owner_id: str) -> list[dict]: ...
```

## Tables

```sql
create table documents (
  owner_id   uuid not null references auth.users(id) on delete cascade,
  filename   text not null,
  status     text not null check (status in ('indexing', 'ready', 'failed')),
  chunks     int  not null default 0,
  updated_at timestamptz not null default now(),
  primary key (owner_id, filename)
);

create table usage_events (
  id         bigint generated always as identity primary key,
  user_id    uuid references auth.users(id) on delete set null,
  route      text not null,
  status     int  not null,
  latency_ms int  not null,
  created_at timestamptz not null default now()
);

create table daily_usage (
  user_id   uuid not null references auth.users(id) on delete cascade,
  day       date not null,
  questions int  not null,
  primary key (user_id, day)
);

-- take_question: a returned row means the question is allowed (limit is 1 or more)
insert into daily_usage (user_id, day, questions)
values (%(user_id)s, (now() at time zone 'utc')::date, 1)
on conflict (user_id, day)
do update set questions = daily_usage.questions + 1
  where daily_usage.questions < %(limit)s
returning questions;

alter table daily_usage  enable row level security;
alter table documents    enable row level security;
alter table usage_events enable row level security;
```

Deleting a user removes their rows here, but not their chunks or files. That cleanup is not designed.

## Invariants

1. The user id comes only from a verified token.
2. No function reads chunks without an `owner_id`.
3. A failed event write never fails a request.
4. In `AUTH_MODE=off` the user id is `local`. That mode writes no database rows and applies no limit, because `local` is not a real account.

## Open questions

1. Should `/ask` and `/ask/verified` stay? Both skip the guard, and `/ask/verified` makes several Gemini calls but counts as one question. With open sign-up, I propose removing both.

---

# Part 3: Server wake-up

Status: built.

## Visual Level

```mermaid
flowchart TD
    B[Banner reads the status] --> W[Wake check in server.js]
    C[Chat and upload wait for it] --> W
    W --> H[Call the health route]
    H --> Q{Body says ok?}
    Q -- yes --> Y[Resolve]
    Q -- no, time left --> H
    Q -- no, 5 minutes passed --> N[Reject]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class H old
    class B,W,C,Q,Y new
    class N fail
```

Blue is new. Grey exists today. Red is the failure path.

## HTTP

No change on the server. The UI uses `GET /`, which returns `{"status": "ok", "message": "RAG server running"}`. The UI calls it with `fetch` and sends no token.

## JavaScript

```js
// rag-ui/src/server.js
export const API_BASE;                  // moved here from Chat.jsx and UploadNotes.jsx
export function waitForServer();        // Promise<void>. Rejects after 5 minutes.
export function useServerStatus();      // "checking" | "ready" | "waking" | "failed"
```

## Timings

| Name | Value | Why |
|---|---|---|
| Show the message after | 3 s | An awake server answered in 0.2 s |
| One attempt | 10 s | A hung request does not block the next one |
| Pause between attempts | 3 s | Few extra requests |
| Give up after | 5 min | The measured wait was close to 3 min |

## Invariants

1. Only one wake check runs at a time.
2. The wake check never sends the user's token.
3. A question or upload is sent at most once.

## Open questions

1. A browser may block the reply that Render sends while the server wakes. The design treats that as "not ready" and tries again. Not tested on Render.

---

# Part 4: `google-genai` interfaces

Status: DRAFT for review (2026-12-29). This part replaces the sentence in Part 1 that names `self.chat_model.generate_content`.

## Visual Level

```mermaid
flowchart TD
    A[ask functions] --> G[_generate]
    I[ingest_text and retrieve] --> E[embed]
    G --> C[One genai.Client]
    E --> C
    C --> Q{Gemini error?}
    Q -- yes --> X[errors.APIError with a code]
    Q -- no --> O[Return text or vectors]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class A,I,E,O old
    class G,C,Q new
    class X fail
```

Blue is new or changed. Grey exists today. Red is the failure path.

## HTTP

No change to routes, bodies or codes, except one case: a blocked or empty answer on `/ask/guarded` returns 502, not 400.

## Python

```python
# rag_simple.py
from google import genai
from google.genai import types

class SimpleRAG:
    client: genai.Client  # genai.Client(api_key=..., http_options=types.HttpOptions(timeout=120_000))

    def _generate(self, prompt: str, system: str | None = None) -> str: ...  # new
    def embed(self, texts: list[str]) -> np.ndarray: ...  # same signature, shape (n, 768), unit length
```

`chat_model` goes away. `decisions.py` still receives `llm: Callable[[str], str]`, which is now `self._generate`.

```python
# server.py, index_file
from google.genai import errors

except errors.APIError as e:
    if e.code == 429:
        raise HTTPException(status_code=429, detail="Gemini embedding quota exceeded. Add billing or wait and retry.")
    raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
```

## Configuration

No new variable. `GOOGLE_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL` and `GEMINI_EMBED_DIM` keep their names and defaults. The `models/` prefix works as it is.

## Invariants

1. Embedding requests send no `task_type`. A change here needs a re-embed of every chunk.
2. Every vector has 768 numbers and length 1.
3. `_generate` returns a non-empty string or raises. It never raises `ValueError`.
4. Only `rag_simple.py` creates a client.

## Open questions

See `architecture.md` Part 4.
