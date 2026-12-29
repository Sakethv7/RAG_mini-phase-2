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

---

# Part 3: Server wake-up

Status: built.

## Visual Level

```mermaid
flowchart TD
    U[User clicks Send or Upload] --> C[Check that the API answers]
    C --> Q{Answered within 5 minutes?}
    Q -- yes --> S[Send the request]
    S --> OK{Did it succeed?}
    OK -- yes --> A[Show the result]
    OK -- no --> E[Show the error as today]
    Q -- no --> X[Say the server did not answer]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class U,S,OK,A old
    class C,Q new
    class E,X fail
```

Blue is new. Grey exists today. Red is a failure path.

## One wake check

1. If a check already runs, join it. Do not start a second one.
2. Send `GET /`. Give up on this attempt after 10 s.
3. The attempt succeeds only if the body says `"status": "ok"`.
4. If 3 s pass with no success, set the status to `waking`. The banner appears.
5. After a failed attempt, wait 3 s and try again.
6. On success, set the status to `ready`. The banner disappears.
7. After 5 minutes with no success, set the status to `failed`. Every waiting request gets an error.

## Status

```mermaid
stateDiagram-v2
    [*] --> checking: page loads
    checking --> ready: answer within 3 s
    checking --> waking: 3 s pass
    waking --> ready: answer
    waking --> failed: 5 minutes pass
    failed --> checking: Try again, Send or Upload
    ready --> checking: Send or Upload
```

The banner shows only in `waking` and `failed`.

## Failure behavior

| Case | What the user sees |
|---|---|
| Server asleep | "The server is waking up. This can take 3 minutes." |
| No answer after 5 minutes | "The server did not answer." and a Try again button. A waiting question gets the same text in the chat. |
| Server answers the check, then the request fails | The same error texts as today |
| No internet | The waking message, then the error after 5 minutes |

## How to check it

1. Run the UI locally with the API stopped. The waking message appears after 3 s.
2. Ask a question, then start the API. The message goes away and the answer arrives.
3. Keep the API stopped for 5 minutes. The error and the button appear.

## Open questions

1. The text says 3 minutes. It comes from one run. Change it after more runs.
2. With no internet, the message wrongly blames the server. I did not design a separate check for that.

---

# Part 4: Gemini calls on `google-genai`

Status: approved and built (2026-12-29). Check 4 is open until the deploy.

## Visual Level

```mermaid
flowchart TD
    S[Server starts] --> K{Is the API key set?}
    K -- no --> X[Stop with an error]
    K -- yes --> C[Create one client]
    C --> R[Handle a request]
    R --> G[Call Gemini]
    G --> Q{Did the call fail?}
    Q -- quota on upload --> A[Return 429]
    Q -- other failure --> E[Return the route's error code]
    Q -- no --> T{Is the result empty?}
    T -- yes --> E
    T -- no --> O[Return the answer]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class S,K,R,O old
    class C,G,Q,T new
    class X,A,E fail
```

Blue is new or changed. Grey exists today. Red is a failure path.

## Startup

1. `SimpleRAG` reads `GOOGLE_API_KEY`. If it is missing, the server stops, as today.
2. It creates one client with the key and a 120 s time limit. It keeps the client on `self`.

## Embed

1. Split the texts into groups of 100.
2. Call `client.models.embed_content` with `output_dimensionality=768`.
3. Read `values` from each item, in order.
4. Normalize each vector to length 1. The raw length is about 0.58 (measured).

## Chat

1. Call `client.models.generate_content`.
2. The answer path adds the system instruction in the call config. The guard, route and chat prompts do not add it, as today.
3. If `response.text` is empty, raise `RuntimeError`.

## Failure behavior

| Failure | `/upload` | `/ask` and `/ask/verified` | `/ask/guarded` guard step | `/ask/guarded` later steps |
|---|---|---|---|---|
| Quota (429) | 429 | 500 | 503 | 502 |
| Other API error or time limit | 500 | 500 | 503 | 502 |
| Empty text | not used | 500 | 503 | 502 |

Exceptions from today's behavior:

- A route or rerank error still falls back (`LOOKUP`, cosine order). It does not fail the request.
- A `CHAT` reply uses the later-steps column.
- Empty text on an answer step was a `ValueError` in the old SDK, so `/ask/guarded` returned 400. It now returns 502.

## Check before deploy

1. Install `requirements.txt` in a clean environment. Skip `sentence-transformers`, which the tests do not use.
2. Run the tests. New tests replace the client and check: 768 numbers, no `task_type`, quota on upload gives 429, empty text raises.
3. Run the vector check against Qdrant through the new `SimpleRAG.embed`. Every cosine must be 0.9999 or more.
4. After the deploy, upload one file and ask one question. Read the Render log for the old warning.
