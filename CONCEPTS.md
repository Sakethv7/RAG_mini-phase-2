# Concepts

The ideas this system runs on, tied to the code. Design choices and their reasons are in `docs/adr.md`.

## The request path

```mermaid
flowchart LR
  UI[React UI] -- "Google sign-in" --> SB[Supabase Auth]
  UI -- "Bearer JWT + question" --> API[FastAPI]
  API -- "verify with public key" --> API
  API -- "take one question" --> PG[(Postgres)]
  API --> G{guard} --> R[route] --> S[search, filtered by owner] --> L[Gemini answer]
  S <--> Q[(Qdrant)]
```

`/ask/guarded` runs the whole chain. `/ask` and `/ask/verified` skip the guard.

## Retrieval is a nearest-neighbour search

`chunk_text` cuts a document into windows of 800 characters that overlap by 200, so a sentence on a boundary is whole in at least one window. Each window becomes a vector. Vectors are normalised to length 1, so the dot product `q · d` equals the cosine of the angle between question and chunk, and "relevant" means "points the same way". The score only ranks. It is not a probability, which is why `SCORE_FLOOR` has to be tuned against real questions.

## Identity: a signature, not a lookup

Supabase signs a token with its private key. `auth.verify` checks it with the public key, then checks expiry, audience and issuer. The API never sees a password and does not call Supabase per request, because the public key is cached. The token's `sub` claim is the user id, and it becomes the `owner_id` everywhere else.

## Isolation: the filter is the wall

One Qdrant collection holds everyone's chunks. Privacy comes from filtering on `owner_id` in every search, list and delete. The point id hashes `owner:source:chunk`, so two users with the same filename do not overwrite each other. The API's Postgres role bypasses row level security, so the `where owner_id = …` in `db.py` is the only guard on that path.

## The daily limit is one atomic statement

Reading a count and then writing it would let two parallel requests both see 19 and both pass. `take_question` does `insert … on conflict do update … where questions < limit` instead. Postgres locks the row, and a returned row means the question was granted.

## Fail closed, or fail open

| Part | When it breaks | Why |
|---|---|---|
| Guard | request refused (503) | an unchecked prompt is the risk |
| Daily limit | request refused (503) | each question costs money |
| Router | falls back to `LOOKUP` | a worse answer is still safe |
| Usage log | request continues | logging is not the product |

The last row has a catch: an empty `usage_events` table can mean no traffic or a broken database. Check a list or upload request, which fails loudly.

## Errors can carry secrets

A Postgres URL holds the password, and libpq quotes pieces of a malformed one in its error text. `db._connect` replaces that text with a fixed reason and raises `from None`, so the original stays out of tracebacks too.
