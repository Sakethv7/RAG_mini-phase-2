# Architecture Decision Records

Status: DRAFT for review. Each ADR lists what it gives up.

Explainer for all five ADRs: [docs/visuals/guarded-pipeline.html](visuals/guarded-pipeline.html)

---

## ADR-1: Fix the embedding dimension mismatch before anything else

### Visual Level

```mermaid
flowchart TD
    A[Embed one test string with Gemini] --> B{Is the size 384?}
    B -- yes --> C[Keep index, update README]
    B -- no --> D{Which fix do you pick?}
    D -- re-embed --> E[Re-embed all chunks, add size check]
    D -- revert --> F[Switch embed back to local MiniLM]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    class A,B,D,E,F,C new
```

Blue boxes are all new. This is a one-time check followed by one fix. Linked explainer: [guarded-pipeline.html](visuals/guarded-pipeline.html).

**Context.** The index holds 371 vectors of 384 dimensions. The code embeds queries with Gemini `embedding-001`. I expect 768 dimensions, so search would fail. This is untested.

**Options.**
- A. Re-embed all documents with Gemini. Add a dimension check when the index loads.
- B. Switch `embed()` back to local MiniLM (`all-MiniLM-L6-v2`). The index stays valid. README becomes true again.
- C. Keep both and store the model name in the index metadata.

**Choice.** A, with the size check. Recommendation, not final. You decide.

**Consequences.** One Gemini embedding call per chunk to rebuild (371 calls). The index metadata records the embed model name. A mismatch fails at load with a clear message, not deep in NumPy.

**Outcome (2026-11-16).** Done with option A. Measured facts that changed the plan: `models/embedding-001` returned 404 (retired), so the old code could not embed at all. The replacement is `models/gemini-embedding-001` at 768 dimensions. Its truncated vectors are not unit length (norm 0.57), so `embed()` now normalizes. The old index is saved in `lite_index/backup_384/`. The chat model `models/gemini-2.0-flash` is also retired and is not fixed yet. Free-tier quota is 100 embedded texts per minute.

**Given up.** Fully offline embeddings (the README claim). Gemini embeddings cost money and need the network. B keeps offline but adds PyTorch to the server, which conflicts with ADR-4's memory concern.

---

## ADR-2: Add `/ask/guarded` as a new endpoint

### Visual Level

```mermaid
flowchart TD
    A[Client calls an ask endpoint] --> B{Which path?}
    B -- /ask --> C[Old path, unchanged]
    B -- /ask/verified --> D[Verification path, unchanged]
    B -- /ask/guarded --> E[New guarded pipeline]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    class E new
    class C,D old
```

Grey is unchanged. Blue is new. Linked explainer: [guarded-pipeline.html](visuals/guarded-pipeline.html).

**Context.** The React UI calls `/ask`. A change there affects every user.

**Options.** A. Change `/ask`. B. New endpoint. C. Feature flag on `/ask`.

**Choice.** B.

**Consequences.** Old behavior stays safe. The UI needs one URL change to try the new path. We can compare the two paths on the same question.

**Given up.** Two code paths to maintain. `/ask` stays unguarded until we choose to switch.

---

## ADR-3: Three decision steps with closed label sets

### Visual Level

```mermaid
flowchart TD
    Q[Question] --> G{Guard label}
    G -- SAFE --> R{Router label}
    G -- OFF_TOPIC or INJECTION --> X[Refuse]
    R -- LOOKUP or SUMMARY --> K[Retrieve and rerank]
    R -- CHAT --> C[Reply without documents]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class Q,G,R,K,C new
    class X fail
```

Linked explainer: [guarded-pipeline.html](visuals/guarded-pipeline.html).

**Context.** The audit found the only closed-choice LLM call in the repo is a YES/NO check in `/ask/verified`. The user wants routing, reranking and a guardrail.

**Options.** Free-text decisions (hard to test). Closed labels (easy to score, easy to replace with a small model).

**Choice.** Closed labels.
- Guard: `SAFE`, `OFF_TOPIC`, `INJECTION`.
- Route: `LOOKUP` (k=5 after rerank), `SUMMARY` (k=12 after rerank), `CHAT` (no retrieval).
- Rerank: score per chunk, keep top N where N comes from the route.
- Score floor: a constant on the reranked score. Below it, return "not found".

An unparseable guard label is an error (fail closed, see architecture Open Question 4). An unparseable route label becomes `LOOKUP`.

**Consequences.** Each step can be scored against labeled data. Each step can move to a small model later.

**Outcome (2026-11-16).** Built on the `llm` backend only (`decisions.py`, `SimpleRAG.ask_guarded`, `/ask/guarded`). Rerank is not wired. Live check: lookup, summary and chat questions route correctly, and the off-topic question was refused. The free-tier Gemini chat quota returned 429 on some guard calls, so those requests failed closed with 503. The decision log now stores an `error` field to show this. Guard and route add two LLM calls per question, which makes this quota a real ceiling and is the case for a local model in ADR-4.

**Given up.** Nuance. A question can be both a lookup and a summary. The router picks one. The label sets are my guess and may need change after the first eval.

---

## ADR-4: Each step has a swappable backend (`llm`, `local`, `off`)

### Visual Level

```mermaid
flowchart TD
    S[Decision step called] --> B{Backend setting?}
    B -- llm --> L[Ask Gemini]
    B -- local --> M[Run small local model]
    B -- off --> O[Skip step, use default]
    L --> W[Write decision log line]
    M --> W
    O --> W
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    class S,B,L,M,O,W new
```

Linked explainer: [guarded-pipeline.html](visuals/guarded-pipeline.html).

**Context.** The experiment asks whether a System 1 model can replace the LLM in a decision step. The code needs to run both on the same input.

**Options.**
- A. Env var per step (`GUARD_BACKEND`, `ROUTE_BACKEND`, `RERANK_BACKEND`). A dict maps name to function.
- B. Class hierarchy with an abstract base. Rejected: one implementation per backend does not need it.
- C. Run `local` only offline in the eval script, never in the server.

**Choice.** A. Candidate System 1 models, to confirm in the eval:
- All three steps: the Qwen3-8B model you already have, run by Ollama (`qwen3:8b`) and called over HTTP. The first eval ran on a separate GGUF file under `llama-server`. That copy is deleted. No new model download and no PyTorch.
- Dropped options: a MiniLM cross-encoder for rerank and MiniLM example-sentence matching for guard and route. They need about 1.3 GB of extra packages and models. You asked for a light app.

**Consequences.** Switching backend is a config change. Memory on Render may block `local` in the server (Open Question 2). If it does, fall back to C.

**Outcome (2026-11-16).** Built with Qwen as the `local` backend. See [system1_comparison.md](system1_comparison.md). Qwen scored 100% on guard and 96.7% on route (n=30 each, labels written by me), at about 0.5 s per call. Qwen rerank was worse than cosine order (MRR 0.751 against 0.844) and took 17 s per question. Keep `RERANK_BACKEND=off`. The Gemini side did not run because of the free-tier quota, so the with-and-without comparison is open.

**Given up.** Simplicity of one backend. About 5 GB of RAM while Ollama holds the model. A hard dependency on a local Ollama server for the `local` backend. The server must run on the same machine, so `local` does not fit a small Render instance.

---

## ADR-5: Log every decision and gate `local` on an agreement eval

### Visual Level

```mermaid
flowchart TD
    D[Decision runs] --> L[Append line to decisions.jsonl]
    L --> H[You label a sample by hand]
    H --> E[Eval compares local to llm and to your labels]
    E --> G{Does local meet the bar?}
    G -- yes --> P[Switch that step to local]
    G -- no --> K[Keep llm for that step]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    class D,L,H,E,G,P,K new
```

Linked explainer: [guarded-pipeline.html](visuals/guarded-pipeline.html).

**Context.** No labels exist. Trusting LLM output as truth is a known risk (your rule: calibrate LLM judges).

**Options.** A. Log decisions and hand-label a sample. B. Treat the LLM as ground truth. C. No eval, ship on feel.

**Choice.** A. The log line holds question hash, question text, label, backend, latency ms and a timestamp. The eval script reads the log plus a hand-labeled file. It reports accuracy, per-label recall, and agreement between `local` and `llm`. The bar is proposed as: `local` matches your labels at least as well as `llm`, with INJECTION recall at 95% or higher. You confirm the bar.

**Consequences.** Labeling takes your time (about 100 questions per step). The log stores user questions on disk. Add `logs/` to `.gitignore`.

**Outcome (2026-11-16).** The eval script and 72 labels exist (`tests/eval_decisions.py`, `tests/labels.jsonl`). I wrote the labels, so you must review them before you trust the bar. The Gemini run failed on quota, so no switch decision is made.

**Given up.** Speed to ship. Privacy of question text in the log. A small eval set gives wide error bars, and the report will say so.

## ADR-6: Add `jev`, a trained System 1 model, as a guard and route backend

### Visual Level

```mermaid
flowchart TD
    Q[Question arrives] --> B{Which backend?}
    B -- jev --> J[Send question to TypeSafe Jev]
    B -- local --> L[Prompt Qwen3-8B on Ollama]
    J --> P[Get label and probabilities]
    L --> T[Parse one label from text]
    P --> D[Log label and probabilities]
    T --> D
    D --> C{Label valid?}
    C -- yes --> N[Guard refuses or route picks path]
    C -- no, guard --> F[Guard fails closed, 503]
    C -- no, route --> R[Route falls back to LOOKUP]
    J -. no key or network error .-> C
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class B,J,P new
    class F,R fail
```

Blue is new. Red is a failure path. The `local` steps are unchanged. Jev returns a label and a probability for each label, so the log keeps the confidence. Level 3 explainer: skipped, because this chart shows every step and both failure paths that the change touches.

**Context.** ADR-4 used Qwen3-8B as the System 1 model. Qwen is a generative model. We prompt it to write one label, so it is a stand-in. Jev from TypeSafe AI is not generative. It returns typed answers with probabilities.

**Options.** A. Keep Qwen only. B. Add `jev` as a third backend for guard and route. C. Train our own classifier on embeddings.

**Choice.** B. `jev_choice()` in `decisions.py` makes one HTTP call with `httpx` to `POST https://api.typesafe.ai/v1/systemone`. It sends the question as `state` and one Choice question with the same labels as the prompt. The key is `TYPESAFE_API_KEY`. The model is `jev-latest`, or `JEV_MODEL`. Failures follow ADR-3: guard fails closed, route falls back to LOOKUP. Rerank does not allow `jev`, because it is not a closed choice. We did not pick C, because we have only 72 labels, and I wrote them.

**Consequences.** Each guarded question sends its text to TypeSafe. The log now holds probabilities, so we can test a threshold later. The listed price is $0.042 per million input tokens. Rate limits are in the console and are not measured.

**Default (2026-11-18).** Guard and route default to `jev` when `TYPESAFE_API_KEY` is set, and to `llm` when it is not. An explicit `GUARD_BACKEND` or `ROUTE_BACKEND` always wins. The cost: setting a Jev key also sends every question to TypeSafe, unless you pin the backend.

**Outcome (2026-11-17).** Guard on all 96 test questions: 0 wrong, mean 177 ms. See `docs/writeup.md`.

**Given up.** Question privacy (the text leaves the machine). An outside service that can fail or change. A vendor key. The offline use that Qwen gave.

---

The ADRs below cover login. Status: DRAFT for review (2026-12-24). One level 3 explainer covers ADR-7 to ADR-12.

## ADR-7: Use Supabase with Google sign-in, open to anyone

### Visual Level

```mermaid
flowchart TD
    U[User picks a Google account] --> S[Google confirms it to Supabase]
    S --> OK{Confirmed?}
    OK -- no --> E[Show sign-in error]
    OK -- yes --> T[Return signed token]
    T --> A[API checks the signature with public keys]
    A --> V{Valid and not expired?}
    V -- no --> X[Return 401]
    V -- yes --> P[Run the request]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class U,S,OK,T,A,V,P new
    class E,X fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** We need accounts, sign-in and a database you can query. You want to give the link to people freely.

**Options.** A. Write our own password storage and sessions. B. Supabase Auth with its Postgres. C. Google sign-in only, plus a separate database.

**Choice.** B, with Google as the only sign-in method and open sign-up. Invite only was rejected, because you would add each person by hand. Google sign-in sends no confirmation email. You get accounts and SQL in one place. The API still checks each token itself, so you learn that part.

**Consequences.** The API verifies the signature, issuer, audience and expiry with `PyJWT` and the project's JWKS. It never sees a password.

**Setup, by you.** Create an OAuth client in Google Cloud. Enter its ID and secret in Supabase. Add the UI address to the allowed redirect addresses. Publish the Google consent screen, or only listed test users can sign in.

**Given up.** People without a Google account. Control over who joins. Learning how to store passwords. A vendor dependency. Sign-in stops if Supabase is down or paused.

## ADR-8: Separate users with an owner filter in one Qdrant collection

### Visual Level

```mermaid
flowchart TD
    Q[Question with user id] --> F[Add owner filter to the search]
    F --> H{Any chunks for this owner?}
    H -- no --> N[Return not found]
    H -- yes --> A[Answer from those chunks only]
    M[Code calls search without a user id] --> ERR[Raise an error]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class Q,F,H,A new
    class N,M,ERR fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** All chunks share one collection, and no chunk has an owner.

**Options.** A. One collection per user. B. One collection with `owner_id` in each chunk's payload. C. Filter the results after the search.

**Choice.** B. `owner_id` is a required argument of ingest, search and list. It has no default, so a forgotten argument fails instead of leaking. The point id hashes owner, file name and chunk number, so two users with the same file name do not overwrite each other. Add a keyword payload index on `owner_id`.

C fails because another user's chunks can fill the top results.

**Consequences.** Chunks stored before this change have no owner, so no user sees them. Upload them again.

**Given up.** Hard separation. One bug in a filter can leak data, so a two-user test is required.

## ADR-9: The API talks to Postgres with plain SQL, and browsers get no table access

### Visual Level

```mermaid
flowchart TD
    B[Browser holds publishable key] --> T{Tries to read a table directly?}
    T -- yes --> D[Row level security denies it]
    T -- no --> A[Calls the API with a token]
    A --> S[API runs SQL with the user id]
    S --> OK{Database reachable?}
    OK -- no --> X[Return 503]
    OK -- yes --> R[Return the rows]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class B,T,A,S,OK,R new
    class D,X fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** Supabase also offers a REST API on your tables. Anyone who has the publishable key can call it.

**Options.** A. The browser reads tables through that API, guarded by policies. B. Only our API reads them, with SQL. C. Our API uses the Supabase client library.

**Choice.** B, with `psycopg` and parameterized queries. **Row level security** (rules the database applies to each row) is on for every table, with no policies. That blocks the publishable key. Use the pooler connection string.

**Consequences.** The API's database role skips row level security. So the `where owner_id = ...` in each query is the real guard.

**Given up.** A second line of defense inside the database for our own API.

## ADR-10: Check identity in a FastAPI dependency, and log requests in middleware

### Visual Level

```mermaid
flowchart TD
    R[Request arrives] --> M[Middleware starts a timer]
    M --> D[Dependency checks the token]
    D --> OK{Valid?}
    OK -- no --> X[Return 401]
    OK -- yes --> H[Route runs with the user id]
    X --> L[Middleware writes one event row]
    H --> L
    L --> F{Write failed?}
    F -- yes --> P[Print the error and keep the response]
    F -- no --> Z[Done]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class R,M,D,OK,H,L,F,Z new
    class X,P fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** **Middleware** is code that wraps every request. A **dependency** is a function that a route asks for before it runs.

**Options.** A. Check tokens in middleware. B. Check them in a dependency. C. Check them in each route body.

**Choice.** B for identity, and middleware for the request log. The dependency is visible on each route and easy to replace in a test.

**Consequences.** A new route without the dependency is open. A test lists all routes and fails if one other than `/` accepts a request with no token.

**Given up.** Protection by default.

## ADR-11: Roll out with an `AUTH_MODE` switch

### Visual Level

```mermaid
flowchart TD
    A[Deploy API with auth off] --> B[Deploy UI that sends tokens]
    B --> C{Sign-in works on the live UI?}
    C -- no --> F[Keep auth off and fix]
    C -- yes --> D[Set AUTH_MODE to required]
    D --> E{Two user test passes?}
    E -- no --> R[Set AUTH_MODE back to off]
    E -- yes --> U[Upload private documents]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class A,B,C,D,E,U new
    class F,R fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** The API and the UI both deploy from `main`, one after the other.

**Options.** A. Change both at once. B. A switch on the API.

**Choice.** B. `AUTH_MODE` is `off` or `required`. In `off`, every request acts as one fixed user, `local`. Any other value stops the server at startup. The server prints the mode when it starts.

**Consequences.** Until you set `required`, the app is as open as today.

**Given up.** A simpler config. A wrong value of `off` in production opens the app. Remove the switch after the rollout.

## ADR-12: Limit questions per user per day with a counter row

### Visual Level

```mermaid
flowchart TD
    Q[Question from a signed-in user] --> C[Add one to today's counter if under the limit]
    C --> DB{Database reachable?}
    DB -- no --> E[Return 503]
    DB -- yes --> U{Was one added?}
    U -- no --> L[Return 429]
    U -- yes --> R[Run guard, search and answer]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class Q,C,DB,U,R new
    class E,L fail
```

Blue is new. Red is a failure path. Explainer: [adr-7-login.html](visuals/adr-7-login.html).

**Context.** With open sign-up, strangers spend your Gemini quota.

**Options.** A. Count in the server's memory. B. Count the rows in `usage_events`. C. One counter row per user per day.

**Choice.** C. One SQL statement adds one only if the count is under the limit. It is **atomic** (two requests at once cannot both take the last question). A loses the count at every restart. B lets two requests both pass, and the event row is written after the request.

The count happens before the guard, so refused and failed questions count too. The day is the UTC date. `DAILY_QUESTION_LIMIT` sets the number.

**Consequences.** Every question now needs the database. If it is down, questions return 503.

**Given up.** Fairness for a user whose question failed. Protection against one person with many Google accounts.

## ADR-13: The UI checks the API first and says when the server is waking

Status: approved (2026-12-27).

### Visual Level

```mermaid
flowchart TD
    S[Start a check] --> Q{Answer within 3 seconds?}
    Q -- yes --> R[Send the request]
    Q -- no --> M[Show the waking message]
    M --> A[Check again]
    A --> B{Did the server answer?}
    B -- yes --> R
    B -- no --> T{5 minutes passed?}
    T -- no --> A
    T -- yes --> X[Show an error and a Try again button]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class S,Q,M,A,B,T new
    class R old
    class X fail
```

Blue is new. Grey exists today. Red is the failure path. Explainer: [adr-13-server-wake.html](visuals/adr-13-server-wake.html).

**Context.** After a quiet period, the API can take more than 150 s to answer (one run). The UI gives no reason for the wait.

**Options.**

- A. The UI shows a message while the server wakes. Free. The wait stays.
- B. A scheduled job calls `GET /` every few minutes, so the server does not sleep. It may be free. It uses the monthly free hours, and Render's terms need a check. Not tested.
- C. Pay for an instance that does not sleep. It costs money each month.
- D. Make the app start faster. We do not know yet that the app start is slow.

**Choice.** A. It helps the user in every case, also when the server is slow for another reason. B or C can come later, and A still works with them.

**Consequences.** Send and Upload wait for the check. The typed question is already in the chat, and the UI sends it when the server answers.

**Given up.** A shorter wait. Also one extra request before each question and upload.

---

The ADRs below cover the SDK move. Status: approved and built (2026-12-29). One level 3 explainer covers ADR-14 and ADR-15.

## ADR-14: Move to `google-genai` and keep the same embedding request

### Visual Level

```mermaid
flowchart TD
    A[Install google-genai] --> B[Embed the stored chunk texts]
    B --> C{Does each match its stored vector?}
    C -- yes --> D[Keep the Qdrant collection]
    C -- no --> E[Stop and report before any deploy]
    D --> F[Remove the old package]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class A,B,C,D,F new
    class E fail
```

Blue is new. Red is the failure path. Explainer: [adr-14-genai-sdk.html](visuals/adr-14-genai-sdk.html).

**Context.** Support for `google-generativeai` ended. Qdrant holds vectors that the old SDK made.

**Options.**
- A. Stay on the old package. No work now. No fixes later.
- B. Move to `google-genai`, Google's replacement.
- C. Drop the SDK and call the REST API with `httpx`.

**Choice.** B. The request stays the same: model `gemini-embedding-001`, `output_dimensionality=768`, no `task_type`. We pin an exact version. At build time we take the newest 2.x, and we run the vector check again with that version. C would make us write the batch, error and response code ourselves.

**Consequences.** One client object replaces the global `configure` call. No re-embed. The match is measured on 2 chunks (`architecture.md` Part 4).

**Outcome (2026-12-29).** Built with `google-genai` 2.34.0. 34 tests pass in a clean environment without `sentence-transformers`. The vector check through `SimpleRAG.embed` gave a lowest cosine of 1.000000 on 2 chunks. One real chat call answered. Not deployed.

**Given up.** A smaller dependency list (C). The default `task_type` setting stays. `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` may improve search, but they need a re-embed and a test.

## ADR-15: Keep today's error codes, with a time limit and no retries

### Visual Level

```mermaid
flowchart TD
    A[Call Gemini] --> Q{Answer within 120 seconds?}
    Q -- no --> E[Return the route's error code]
    Q -- yes --> K{Is it a quota error?}
    K -- yes, upload --> R[Return 429]
    K -- yes, ask --> E
    K -- no --> T{Is there a usable result?}
    T -- no --> E
    T -- yes --> O[Continue the request]
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class Q,K,T new
    class A,O old
    class R,E fail
```

Blue is new or changed. Grey exists today. Red is a failure path. Explainer: [adr-14-genai-sdk.html](visuals/adr-14-genai-sdk.html).

**Context.** The new SDK reports a quota error as `ClientError` with `code == 429`. With default options it has no time limit and makes one attempt.

**Options.** A. Set a time limit of 120 s and no retries. B. Add SDK retries. C. Keep all defaults.

**Choice.** A. A hung call must not hold a request forever. A retry on a quota error spends more quota and makes the user wait. A chat response with no text raises `RuntimeError`, not `ValueError`, because `server.py` turns `ValueError` into 400.

**Consequences.** A blocked answer on `/ask/guarded` changes from 400 to 502. That is a failure of the model call, not of the question.

**Given up.** Automatic recovery from a short outage. I did not check what the old SDK retried by default.
