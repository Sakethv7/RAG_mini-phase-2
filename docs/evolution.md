# Evolution log

## Visual Level

```mermaid
flowchart TD
    A[Test small decision steps in front of Gemini] --> B[E1: Make the app safe for several users]
    B --> C[Next: measure quality, then add OCR]
```

The main direction moved from an experiment on one open app to an app with separate users.

## Rules for this log

Append only. Never delete or reword an old entry. Change only its status line. Entries before E1 are not backfilled. The earlier findings are in `writeup.md`.

## Checkpoints

### E1 (2026-12-24): The next step is login and per-user data, before new features

- **Came from:** start. The live app has no login, and the owner asked for users and a database.
- **Evidence:** read of `server.py` (measured): no route checks identity, and chunks have no owner.
- **Against:** none found.
- **Limit:** a design only. Nothing is built or tested.
- **Status:** current.
- **ADR:** 7 to 11.

### E3 (2026-12-24): The login code passes local tests

- **Came from:** E1 and E2. The owner approved the design as written.
- **Evidence:** 37 tests pass, and the UI lint and build pass (measured). Keys, database and model are replaced in the tests.
- **Against:** none found in those tests.
- **Limit:** no run against Supabase, Google sign-in, real Postgres or the real Qdrant cluster.
- **Status:** current.
- **ADR:** 7 to 12.

### E4 (2026-12-27): Login is live, but the API cannot write to the database

- **Came from:** E3. First check of the deployed app.
- **Evidence:** `usage_events` has 0 rows after live requests that must write one (measured). The Supabase pooler log shows `password authentication failed` from 03:11 to 03:35 UTC (measured). A wrong password in `DATABASE_URL` on Render is the likely cause (inferred).
- **Against:** none found. The UI, the API, the signing keys, the Google redirect and Qdrant respond.
- **Limit:** Render logs and variables were not read. The log shows no pooler error for the requests after 16:00 UTC, so the current error text is not known.
- **Status:** replaced by E5.
- **ADR:** 9, 10.

### E5 (2026-12-27): The live API now writes to the database

- **Came from:** E4. The owner reset the database password and updated `DATABASE_URL` on Render.
- **Evidence:** one `usage_events` row for `GET /me` at 17:36 UTC, and the pooler log shows an authenticated connection (measured). This confirms the wrong password of E4.
- **Against:** none found.
- **Limit:** only a request without sign-in was tested. Upload, ask, the daily limit and the two-user check are not tested live.
- **Status:** replaced by E6.
- **ADR:** 9, 10.

### E6 (2026-12-27): Login, upload, ask and user separation work on the live app

- **Came from:** E5.
- **Evidence:** one account uploaded a one-chunk test file and got the correct answer. A second account asked the same question and got "No relevant information found" (measured, one run).
- **Against:** the second account's question waited while the API was not responding. A free-tier cold start is the likely cause (inferred).
- **Limit:** one small text file and two accounts of the same owner. The daily limit and PDF upload are not tested live.
- **Status:** current.
- **ADR:** 7 to 12.

### E7 (2026-12-28): After idle time, the live API can take more than 150 seconds to answer

- **Came from:** E6, which only inferred a slow start.
- **Evidence:** the first request to `/` got no response in 150 s. The next request (`/me`) answered in 18.6 s, and the one after in 0.19 s. The UI page answered in 0.11 s (measured, one run, time in UTC).
- **Against:** none found. An earlier first response took about 84 s on 2026-12-27.
- **Limit:** the Render logs were not read. The free-tier sleep is the likely cause (inferred). A slow app startup is not ruled out.
- **Status:** replaced by E8.
- **ADR:** none.

### E8 (2026-12-28): The slow start comes from the free-tier sleep

- **Came from:** E7. The owner shared the Render logs.
- **Evidence:** the service shut down 15 minutes after the last request, twice (measured, from the logs). In one wake, the start command ran about 135 s after my first request, and the first answer came 34 s later, about 169 s in total (measured, one run).
- **Against:** none found. The app start is part of the wait, but the smaller part.
- **Limit:** one timed wake. The log times have no time zone, and I matched them to my test as UTC-5 (inferred).
- **Status:** current.
- **ADR:** 13.

### E9 (2026-12-28): The wake-up message works against a fake API

- **Came from:** E8 and ADR-13.
- **Evidence:** UI lint and build pass. In a browser, a question asked during the sleep was sent once after the wake. After the 5-minute limit, the question and the upload showed an error and were not sent. "Try again" cleared the error (measured, one run).
- **Against:** none found.
- **Limit:** a fake API on the local machine, and the page clock moved forward to reach 5 minutes. Not tested on Render, with sign-in, or with a successful upload.
- **Status:** current.
- **ADR:** 13.

### E10 (2026-12-29): `google-genai` makes the same embeddings as the vectors already in Qdrant

- **Came from:** the end of support for `google-generativeai`, shown in the Render log.
- **Evidence:** each stored chunk text, embedded again with `google-genai` 2.0.1, 768 dimensions and no `task_type`, has cosine 1.000000 with its stored vector (measured, one run, 2 chunks). A control with `task_type=RETRIEVAL_DOCUMENT` gave a lowest cosine of 0.923.
- **Against:** none found.
- **Limit:** 2 chunks, all that the collection holds. One SDK version. The app code is not moved yet.
- **Status:** replaced by E11.
- **ADR:** 14.

### E11 (2026-12-29): The app runs on `google-genai` and keeps its vectors

- **Came from:** E10 and ADR-14, ADR-15. The owner approved the design as written.
- **Evidence:** 34 tests pass with `google-genai` 2.34.0 and a fake Gemini API. Through `SimpleRAG.embed`, the lowest cosine against the stored Qdrant vectors is 1.000000 (2 chunks). One real chat call answered (measured, one run).
- **Against:** none found.
- **Limit:** not deployed. A real quota error was not triggered. No real upload or guarded question ran on the new code. The install with `sentence-transformers` was not tried.
- **Status:** current.
- **ADR:** 14, 15.

## Open

- Does Gemini read scanned contract pages accurately enough? Not tested.

### E2 (2026-12-24): Sign-up is open to anyone with Google, with a daily question limit

- **Came from:** E1. The owner wants to give the link to people freely.
- **Evidence:** the owner's decision (stated, not tested). It replaces the invite-only proposal in the first draft.
- **Against:** open sign-up lets one person make many accounts and use more quota. Not measured.
- **Limit:** a design only.
- **Status:** current.
- **ADR:** 7, 12.
