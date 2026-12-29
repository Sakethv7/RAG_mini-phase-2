# Architecture: Guarded Ask Pipeline

Status: DRAFT for review. No implementation code exists yet.

## Visual Level

```mermaid
flowchart TD
    Q[Receive question] --> G{Is the question safe?}
    G -- no --> R1[Return refusal]
    G -- yes --> RT{Does it need documents?}
    RT -- no --> C[Answer without documents]
    RT -- yes --> F[Fetch top 20 chunks]
    F --> RR[Rerank to top 5]
    RR --> S{Is the best score above the floor?}
    S -- no --> NF[Return not found]
    S -- yes --> GEN[Generate answer with Gemini]
    GEN --> OUT[Return answer and trace]
    C --> OUT

    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class G,RT,C,RR,S,OUT new
    class Q,F,GEN old
    class R1,NF fail
```

Blue boxes are new. Grey boxes exist today (`/ask` already fetches and generates). Red boxes are failure paths that stop the request. The new `/ask/guarded` endpoint adds three decisions around the existing fetch and generate steps: guardrail, router and reranker.

## Complexity tier

**Single-process tool.** One FastAPI process. One NumPy index on local disk. Calls to Gemini over HTTPS. No queue, no database, no second service.

The problem does not need more. The three new steps are plain functions in the same process. Any larger tier (for example a separate model-serving service for the small models) is more than the problem needs. See Open Questions for the Render memory limit that may force a change.

## What a "decision step" is

A decision step takes text and returns one label from a closed list. The guardrail returns `SAFE`, `OFF_TOPIC` or `INJECTION`. The router returns `LOOKUP`, `SUMMARY` or `CHAT`. The reranker is the same idea applied to a list: it scores each chunk and keeps the best ones.

Today the project makes no such decision before it answers. Every question gets the same path.

## System 1 and System 2

System 2 means slow, general reasoning. Here that is Gemini. System 1 means fast, narrow pattern matching. Here that is a small local model (tens of millions of parameters) that does one job.

Each decision step has two backends. The `llm` backend asks Gemini. The `local` backend runs the System 1 model. A third value, `off`, skips the step. The backend is set per step with an environment variable. This lets us run the experiment: same step, same inputs, two backends, then compare label, latency and cost.

## Components

| Component | File | Role | New or existing |
|---|---|---|---|
| `LiteVectorStore` | `rag_simple.py` | Cosine search over `lite_index/` | Existing |
| `SimpleRAG.retrieve` | `rag_simple.py` | Embed question, search | Existing, gains a `k` argument use |
| `guard`, `route`, `rerank` | `decisions.py` | The three decision steps with backend dispatch | New |
| `SimpleRAG.ask_guarded` | `rag_simple.py` | Runs the pipeline | New |
| `/ask/guarded` | `server.py` | HTTP entry | New |
| Decision log | `logs/decisions.jsonl` | One line per decision. Source of labels. | New |
| Eval script | `tests/eval_decisions.py` | Compare `local` against `llm` on a labeled set | New |

`/ask` and `/ask/verified` do not change.

## Data flow

1. The client posts a question.
2. `guard` labels it. Any label except `SAFE` ends the request.
3. `route` labels it. `CHAT` skips retrieval.
4. `retrieve` embeds the question and returns the top 20 chunks by cosine score.
5. `rerank` rescores the 20 chunks and keeps the top 5.
6. If the best reranked score is below the floor, the request ends with "not found". This is a cheap guard against answering from irrelevant text.
7. Gemini answers from the 5 chunks.
8. The response includes a `trace` with each label, backend and latency.

Every `guard`, `route` and `rerank` call appends one line to the decision log.

## Deployment shape

Same as today: one Render web service. The local models add weight to the image and to RAM. This is the main risk. See Open Questions.

## Tradeoffs

The pipeline adds latency before the answer starts. With the `llm` backend, it adds up to two Gemini calls (guard, route) plus one for rerank if reranking by LLM. With the `local` backend, the added time should be tens of milliseconds, but this is a claim to test, not a fact. The experiment exists to measure it.

## Open Questions

1. **Embedding dimension mismatch (blocks everything).** `lite_index/vectors.npy` has shape `(371, 384)`, which matches MiniLM. `rag_simple.py:124` embeds with Gemini `models/embedding-001`, which I expect returns 768 dimensions. If so, `np.dot` in `LiteVectorStore.search` raises a shape error on every query, and `upsert` raises on `np.vstack`. I have not run it. README says embeddings are local MiniLM, so README and code disagree. See ADR-1.
2. **Render memory limit.** The file comment says "Render-safe". A cross-encoder reranker normally needs PyTorch, which may not fit a free-tier instance. Options: ONNX runtime, a larger instance, or run System 1 only offline in the eval. You must choose. See ADR-4.
3. **No labels exist.** The eval needs about 100 labeled questions per step. ADR-5 proposes how to get them.
4. **Failure policy for the guardrail.** If the guard backend errors, should the request fail closed (503) or fail open (continue)? This draft chooses fail closed. Confirm.
5. **Dirty working tree.** `rag_simple.py` and `server.py` hold uncommitted changes (`ask_verified`). The new work builds on them. Decide whether to commit them first.
6. **Prior audit claim.** The pasted audit says RAG_mini has no routing, reranking or guardrail. The code confirms this for `/ask`.

---

# Part 2: Login and user database

Status: approved and built on `design-login` (2026-12-24). Not deployed. Not tested against Supabase.

## Visual Level

```mermaid
flowchart TD
    B[User signs in with Google] --> A[Supabase Auth issues a token]
    A --> R[Browser sends request with token]
    R --> V{Is the token valid?}
    V -- no --> X[Return 401]
    V -- yes --> O[Get the user id from the token]
    O --> D[Record the document or event in Postgres]
    O --> L{Is it a question over today's limit?}
    L -- yes --> Z[Return 429]
    L -- no --> Q[Search only this user's chunks in Qdrant]
    Q --> G[Answer with Gemini]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class G old
    class B,A,R,V,O,D,Q,L new
    class X,Z fail
```

Blue is new or changed. Grey exists today. Red is the failure path. Every request now carries an identity, and every read is limited to that identity.

## The problem

Today anyone with the URL can upload files, list them and ask about them. All users share one pile of chunks.

## Terms

- **Authentication**: proving who you are. Signing in does this.
- **Authorization**: deciding what you may see or do.
- **JWT** (JSON Web Token): a signed text that says who the user is and when it expires. The API can check the signature without calling the sign-in service.
- **JWKS**: the public keys that the sign-in service publishes for that check.
- **Tenant isolation**: one user can never read another user's data.

## Complexity tier

**One service with managed dependencies.** We keep one FastAPI process. We add one managed service, Supabase, for sign-in and Postgres. Qdrant, Gemini and Jev stay as they are.

A separate auth service or gateway is more than this needs. It would add a deploy and a network hop, for one API with one client.

## Components

| Component | Where | Role | State |
|---|---|---|---|
| Sign-in screen | `rag-ui` | Google sign-in, sign out, attach the token, say where questions go | New |
| `current_user` | `auth.py` | Check the token, return the user id | New |
| Data functions | `db.py` | SQL for users, documents, events | New |
| Daily limit | `db.py` | Count each user's questions per day | New |
| Request log | middleware in `server.py` | One event row per request | New |
| Vector search | `rag_simple.py` | Filter by owner | Changed |
| Supabase | managed | Accounts and Postgres | New |

## Data ownership

| Data | Lives in | Owner field |
|---|---|---|
| Accounts, last sign-in | `auth.users` (Supabase) | `id` |
| Documents | Postgres `documents` | `owner_id` |
| Request events | Postgres `usage_events` | `user_id` |
| Question counts | Postgres `daily_usage` | `user_id` |
| Chunks and vectors | Qdrant | payload `owner_id` |
| Original files | S3 | key prefix per user |

## Later: connectors and MCP (not designed here)

A **connector** is code that calls another system's API and brings its data in. **MCP** (Model Context Protocol) is a standard way to offer tools and data to an AI agent.

This part makes room for both and builds neither. The rule: identity checks and data access live in plain functions (`auth.py`, `db.py`, `SimpleRAG`), not inside HTTP routes. A later MCP server can call the same functions with the same owner filter.

```mermaid
flowchart TD
    H[HTTP routes] --> F[Shared functions that require a user id]
    M[Later: MCP server for agents] -.-> F
    C[Later: connectors to other systems] -.-> F
    F --> S[Postgres and Qdrant]
```

Dotted lines are not built.

## Deployment

Render runs the same two services. The API gets `SUPABASE_URL` and `DATABASE_URL`. The UI gets `VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY`. The publishable key is meant to be public.

## Decided

- **Sign-up is open.** Anyone with a Google account can use the app.
- **Each user has a daily question limit** (ADR-12).

The sign-in screen says that questions and retrieved text go to outside services (Gemini and Jev).

## Open questions

1. **What limit?** I propose 20 questions per user per day.
2. **A cap for the whole app?** A limit per user does not stop many accounts. I propose 200 questions a day in total.
3. **Upload limits?** The question limit does not cover uploads, which use embedding quota and storage. I propose 5 files a day, 5 MB each. This is not in the design yet.
4. **Free tier limits.** Supabase may pause idle free projects. Check the current rule.
5. **Delete a document?** I left it out to keep this change small.

---

# Part 3: Server wake-up message

Status: approved and built (2026-12-27). Tested locally with a fake API. Not deployed.

## Visual Level

```mermaid
flowchart TD
    P[Open the page] --> H[Check that the API answers]
    H --> Q{Answer within 3 seconds?}
    Q -- yes --> R[Send requests as today]
    Q -- no --> M[Show the waking message]
    M --> W{Answer within 5 minutes?}
    W -- yes --> R
    W -- no --> X[Show an error and a Try again button]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class P,R old
    class H,Q,M,W new
    class X fail
```

Blue is new. Grey exists today. Red is the failure path. The UI checks the API first, and tells the user when it must wait.

## The problem

The UI loads in 0.1 s. After a quiet period, the API did not answer for more than 150 s (one run, `evolution.md` E7). The user sees "Thinking…" or nothing, and may think the app is broken.

## Terms

- **Cold start**: the wait while a stopped server starts again.
- **Health route**: a small route that only says the server runs. Ours is `GET /`. It needs no sign-in and writes nothing to the database.

## Complexity tier

**No change.** One React app and one API service. This change is in the UI only. It adds no service and no server code.

## Components

| Component | File | Role | State |
|---|---|---|---|
| Wake check | `rag-ui/src/server.js` | Check the health route until it answers. Hold the current status. | New |
| Banner | `rag-ui/src/components/ServerStatus.jsx` | Show the waking message or the error | New |
| App | `rag-ui/src/App.jsx` | Place the banner above the sign-in screen | Changed |
| Chat and upload | `Chat.jsx`, `UploadNotes.jsx` | Wait for the check before each request | Changed |

## Data flow

1. The page loads and starts one wake check. This request also starts a sleeping server, so the wait begins before the user signs in.
2. The banner reads the status of that check.
3. Before a question or an upload, the UI runs the check again. A tab can stay open long enough for the server to sleep.
4. When the server answers, the UI sends the request as today.

## Tradeoffs

The message explains the wait. It does not make the server start faster. Each question and upload costs one extra small request (0.2 s measured on an awake server).

## Open questions

1. Answered by the Render logs (`evolution.md` E8): the service sleeps 15 minutes after the last request. In one wake, about 135 s passed before the start command and 34 s after it.
2. Part 2 above still says "Not deployed. Not tested against Supabase." That is out of date (`evolution.md` E6). I did not edit the old text.

---

# Part 4: Move to the `google-genai` SDK

Status: approved and built (2026-12-29) with `google-genai` 2.34.0. Not deployed. The vector check passed again on that version.

## Visual Level

```mermaid
flowchart TD
    A[App needs Gemini] --> C[Call one shared google-genai client]
    C --> Q{Did Gemini answer?}
    Q -- no, quota on upload --> R[Return 429]
    Q -- no, other error --> E[Return the same error code as today]
    Q -- yes, embedding --> N[Cut to 768 numbers and normalize]
    N --> S[Search or store in Qdrant]
    Q -- yes, chat --> T{Is there any text?}
    T -- no --> E
    T -- yes --> O[Use the text]
    classDef old fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef new fill:#cfe3ff,stroke:#1d4ed8,color:#0b1b3a
    classDef fail fill:#fecaca,stroke:#b91c1c,color:#450a0a
    class A,N,S,O old
    class C,Q,T new
    class R,E fail
```

Blue is new or changed. Grey exists today. Red is a failure path. Only the library that talks to Gemini changes. The models, the vectors and the HTTP codes stay the same.

## The problem

Google ended support for the `google-generativeai` package. The Render log warns about it at `rag_simple.py:14`. The new package is `google-genai`.

## Terms

- **SDK** (software development kit): a library that calls a service for you.
- **Client**: one object that holds the API key and the HTTP connections. The new SDK uses it for every call. The old SDK kept the key in a global setting.
- **Embedding**: a list of numbers that stands for a text. Two texts with a close meaning get close lists.
- **Cosine similarity**: a score for how close two lists point. 1.0 means the same direction.

## Complexity tier

**No change.** One FastAPI service with managed dependencies. This change swaps one library. A wrapper layer around the SDK is more than two call types need.

## Every use of the old packages

| File | Use today | Change |
|---|---|---|
| `rag_simple.py` | `configure`, `GenerativeModel`, `embed_content`, `.text` | Move to the client |
| `rag_simple.py` | imports `google.api_core.exceptions`, never uses it | Delete the import |
| `server.py` | catches `google_exceptions.ResourceExhausted` on upload | Catch the new error with code 429 |
| `requirements.txt` | `google-generativeai` | `google-genai`, exact version |
| `tests/evidence_run.py` | wraps SDK calls to count them | Wrap the client calls |
| `tests/eval_decisions.py` | `GenerativeModel`, `ResourceExhausted` | Move to the client |
| `README.md` | names the retired model `embedding-001` | Name `gemini-embedding-001` |

`decisions.py` does not import the SDK. It gets an `llm` function from the caller. `tests/time_gemini_guard.py` calls the REST API directly. `tests/test_decisions.py` and `tests/test_qdrant_store.py` use no SDK. These four files do not change.

`google-api-core` came in only with the old package. `google-genai` does not install it. So each import of it must go, or the server does not start.

## Vector compatibility

The stored vectors must stay usable. I checked this on 2026-12-29, read-only. I embedded the text of each stored chunk with `google-genai` 2.0.1 and compared it with the vector in Qdrant.

| Setting | Lowest cosine |
|---|---|
| No `task_type`, 768 numbers (the plan) | 1.000000 |
| `task_type=RETRIEVAL_DOCUMENT` (control) | 0.923165 |

The collection holds 768 numbers per vector, cosine distance, and **2 points**. The control shows that the check can see a difference. So we re-embed nothing, and we must not add a `task_type`.

## Data flow

The data flow does not change. `embed` still sends up to 100 texts per request, asks for 768 numbers and normalizes them.

## Tradeoffs

We take a new error type and a new text rule. The new SDK returns no text where the old one raised an error (see `logic_flow.md`).

## Open questions

1. "Quota errors return 429" is true today only for `/upload`. On `/ask`, a Gemini quota error gives 500. On `/ask/guarded`, it gives 503 from the guard step or 502 from a later step. I propose to keep these codes here and to change them separately.
2. The check covers 2 chunks, because the collection has only 2. Is that enough for you?
