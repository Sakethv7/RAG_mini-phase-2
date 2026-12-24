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

## Open

- Does Gemini read scanned contract pages accurately enough? Not tested.

### E2 (2026-12-24): Sign-up is open to anyone with Google, with a daily question limit

- **Came from:** E1. The owner wants to give the link to people freely.
- **Evidence:** the owner's decision (stated, not tested). It replaces the invite-only proposal in the first draft.
- **Against:** open sign-up lets one person make many accounts and use more quota. Not measured.
- **Limit:** a design only.
- **Status:** current.
- **ADR:** 7, 12.
