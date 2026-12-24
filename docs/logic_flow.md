# Logic Flow: `/ask/guarded`

Status: DRAFT for review.

## Visual Level

```mermaid
flowchart TD
    Q[Receive question] --> E{Is the question empty?}
    E -- yes --> E400[Return 400]
    E -- no --> G{Guard label is SAFE?}
    G -- no --> REF[Return refusal]
    G -- yes --> RT[Route the question]
    RT --> H{Label is CHAT?}
    H -- yes --> CH[Answer without documents]
    H -- no --> RE[Retrieve and rerank]
    RE --> F{Best score above floor?}
    F -- no --> NF[Return not found]
    F -- yes --> GEN[Generate answer]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class G,RT,H,CH,RE,F,E new
    class Q,GEN old
    class E400,REF,NF fail
```

Blue is new. Grey exists today. Red is a failure path. The chart omits upstream errors (embed or Gemini failure). The text below covers them.

## Happy path (document question)

1. `server.py` receives `POST /ask/guarded` with `{"question": str}`.
2. `SimpleRAG.ask_guarded` calls `guard(question)`. The label is `SAFE`.
3. It calls `route(question)`. The label is `LOOKUP` or `SUMMARY`.
4. It calls `retrieve(question, k=20)`. This embeds the question once, then does a cosine search.
5. It calls `rerank(question, chunks, top_n)`. `top_n` is 5 for `LOOKUP`, 12 for `SUMMARY`.
6. It checks the best reranked score against `SCORE_FLOOR`.
7. It builds the same prompt as `ask()` and calls Gemini once.
8. It returns the answer and the trace.

## Branches

| Condition | Result |
|---|---|
| Empty or whitespace question | HTTP 400 |
| Guard label `OFF_TOPIC` | HTTP 200, `answer` is a fixed refusal, `refused: "OFF_TOPIC"` |
| Guard label `INJECTION` | HTTP 200, fixed refusal, `refused: "INJECTION"` |
| Route label `CHAT` | No retrieval. Gemini answers with no context. Fixed system prompt. |
| Index empty | Same as `ask()`: "No relevant information found..." |
| Best score below floor | HTTP 200, "not found" answer, `refused: null`, `found: false` |

## Failure and retry behavior

| Failure | Behavior |
|---|---|
| Guard backend errors (Gemini timeout, model load error) | Fail closed. HTTP 503. No retry in the server. The client may retry. |
| Route backend errors | Default to `LOOKUP`. Log `fallback: true`. |
| Route returns an unknown label | Default to `LOOKUP`. Log `fallback: true`. |
| Guard returns an unknown label | Fail closed. HTTP 503. |
| Rerank backend errors | Use the cosine order, keep the top N. Log `fallback: true`. |
| Embedding call fails | HTTP 502. Same as today (the error propagates). |
| Final Gemini call fails | HTTP 502. Same as today. |
| Decision log write fails | Ignore. Print one line to stderr. The request continues. |
| Embedding size does not match the index | Raise at startup (ADR-1). The server does not start. |

Retries: the server does not retry. Today's `/ask` has none either. (README claims retries and an extractive fallback. The code in `rag_simple.py` has neither. See Open Questions.)

## State

The pipeline holds no state between requests. The only state is the index on disk, `meta.json` and the append-only decision log.

## Decision log line

One JSON object per line in `logs/decisions.jsonl`:

```json
{"ts": "2026-11-16T10:00:00Z", "step": "guard", "backend": "llm",
 "question": "...", "label": "SAFE", "latency_ms": 412, "fallback": false}
```

For `rerank`, `label` is replaced by `scores` (list of floats) and `kept` (list of chunk ids).

## Eval flow

1. Run the server with all three backends set to `llm` for a day, or run the script over a question file. This fills the log.
2. You label a sample in `tests/labels.jsonl`.
3. `tests/eval_decisions.py` re-runs each logged question through the `local` backend.
4. It prints accuracy against your labels, per-label recall, `local` versus `llm` agreement, median latency and estimated cost for each backend.
5. You decide which step moves to `local`.

## Open Questions

1. README claims "prompt budgets + retries + extractive fallback". `rag_simple.py` has none of these. Treat the README as stale. Confirm.
2. What is the score floor? Rerank now keeps the cosine score, so the floor stays on the cosine scale. The default is 0.0 (off). Pick it from the eval, not now.
3. Should `CHAT` call Gemini at all? A fixed greeting may be enough. This draft calls Gemini, so the route step has a visible effect.

---

# Part 2: Login flows

Status: DRAFT for review (2026-12-24).

## Visual Level

```mermaid
flowchart TD
    F[User uploads a file] --> A{Valid token?}
    A -- no --> X[Return 401]
    A -- yes --> R[Insert document row as indexing]
    R --> DB{Database reachable?}
    DB -- no --> E[Return 503]
    DB -- yes --> D[Delete this user's old chunks for the file]
    D --> I[Embed and store chunks with owner id]
    I --> OK{Stored?}
    OK -- no --> M[Mark row failed and return error]
    OK -- yes --> K[Mark row ready]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class F,A,R,DB,D,I,OK,K new
    class X,E,M fail
```

Blue is new or changed. Red is a failure path.

## Sign in

1. The user clicks "Sign in with Google".
2. The browser goes to Google, then to Supabase, then back to the UI.
3. The browser library receives a short-lived token and a refresh token. Our API takes no part.
4. A first sign-in creates the account. If the user cancels, the UI stays on the sign-in screen.
5. The library renews the token before it expires.
6. The UI adds `Authorization: Bearer <token>` to each API call.
7. Sign out removes both tokens. A copied token still works until it expires.

## Check a request

1. Read the bearer token. If there is none, return 401.
2. Find the public key by the token's key id. Cache the keys.
3. Check signature, issuer, audience `authenticated` and expiry. If one fails, return 401.
4. If the keys cannot be fetched and none are cached, return 503. Never let the request pass.
5. Use the token's `sub` claim as the user id. Never read a user id from the request body.

## Upload

1. Check the request.
2. Insert or update the `documents` row with status `indexing`.
3. Save the file, read its text, and copy it to S3 under `users/<user id>/` if `S3_BUCKET` is set.
4. Embed the chunks. Then delete the old chunks for this owner and file name, and upsert with `owner_id`. A failed embed keeps the old version.
5. Set status `ready` and the chunk count. On any error, set `failed`.

Qdrant and Postgres share no transaction. If step 5 fails after step 4, the row stays `indexing`. Uploading again repairs it.

## Ask

1. Check the request.
2. Take one question from today's limit. If none is left, return 429. If the database is down, return 503.
3. Run guard and route as today.
4. Search with the owner filter.
5. Answer from the results.

## State of a document

```mermaid
stateDiagram-v2
    [*] --> indexing: upload
    indexing --> ready: chunks stored
    indexing --> failed: any error
    ready --> indexing: upload again
    failed --> indexing: upload again
```

## Open questions

1. Should the event row store the question text? I propose no. The table records who, what route, status and time.
2. `logs/decisions.jsonl` already stores question text. With other users, decide how long to keep it.
