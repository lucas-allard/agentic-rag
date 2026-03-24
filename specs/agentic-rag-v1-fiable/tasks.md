# Tasks: Agentic RAG V1 Fiable

**Input**: Design documents from `specs/agentic-rag-v1-fiable/`
**Prerequisites**: `plan.md` (required), `spec.md` (not present), `clarifications.md`, `brainstorm.md`

## Summary
- 14 tasks organized into 4 phases.
- The work is release-blocking and centers on three closure chantiers: test isolation, metadata extraction, and sync/history stability.
- The plan assumes a non-destructive resync strategy so persisted sources and conversations remain valid across corpus updates.

## Task Graph
- `T001` and `T002` establish the test boundary and must land first.
- `T003` and `T004` validate that boundary and remove remaining dev DB coupling from API tests.
- `T005` through `T008` can proceed once the test boundary is stable; `T005` is the most isolated entry point, `T006` depends on it, and `T008` validates the whole metadata path on the real PDF.
- `T009` through `T012` depend on the metadata path being stable because they change document identity and source persistence semantics.
- `T013` and `T014` are final hardening and rollout tasks once the three closure chantiers are closed.

## Phase 1: Setup
- [x] T001 Add test DB config plumbing in `backend/app/config.py` and `backend/app/database.py` so `APP_ENV=test` or `DATABASE_URL_TEST` can select a dedicated PostgreSQL database before FastAPI imports the engine.
- [x] T002 Create `backend/tests/conftest.py` with isolated async engine/session/client fixtures and deterministic cleanup for `documents`, `chunks`, `conversations`, and `messages`.

## Phase 2: Slice 1 - Test Isolation
**Goal**: Prevent `pytest` from modifying the development database or leaving temporary documents behind.

**Independent Test**: Run `uv run pytest -q` against the dedicated test DB and confirm the dev DB `documents` / `chunks` counts do not change.

- [x] T003 Refactor `backend/tests/test_api.py` to use the shared fixtures from `backend/tests/conftest.py` and remove its inline DB override / global client coupling.
- [x] T004 Add `backend/tests/test_db_isolation.py` to assert that API tests and ingestion tests only touch the test database and leave no `/tmp/pytest-*` artefacts in the dev database.

## Phase 3: Slice 2 - Metadata Extraction
**Goal**: Make `reference`, `report_date`, `client`, `expert`, `machine`, and `sinister_type` stable enough for real filters and real corpus validation.

**Independent Test**: Reindex the real PDF and verify that the extracted fields are deterministic across repeated runs, with `report_date_raw` preserved when conversion fails.

- [x] T005 Add deterministic first-pass metadata helpers in `backend/app/ingestion/metadata.py` to inspect the first pages / title block before falling back to the LLM.
- [x] T006 Update `backend/app/ingestion/service.py` to merge deterministic metadata and LLM metadata, persist `report_date_raw`, and keep the `null` fallback explicit when a field is not found.
- [x] T007 Update `backend/app/api/documents.py` and `backend/scripts/sync_documents.py` so the real corpus flows through the same metadata path and serialized document responses expose the extracted fields consistently.
- [x] T008 Add regression tests in `backend/tests/test_ingestion.py` for `parse_report_date`, metadata merge precedence, and the real corpus PDF metadata result.

## Phase 4: Slice 3 - Sync Identity & History
**Goal**: Make resync safe for persisted sources by preserving document identity and avoiding destructive `delete + insert` behavior for unchanged documents.

**Independent Test**: Create a conversation with sources, resync the corpus, and verify the same `document_id`, `open_url`, and history entries still resolve afterward.

- [x] T009 Add document lifecycle fields in `backend/app/models/document.py` and a new Alembic migration under `backend/alembic/versions/` so resync can archive missing files instead of physically deleting stable documents.
- [x] T010 Refactor `backend/app/ingestion/service.py` and `backend/scripts/sync_documents.py` to upsert by normalized filepath / file hash, replace chunks in place when content changes, and archive missing files instead of deleting them.
- [x] T011 Update `backend/app/api/documents.py` and `backend/app/retrieval/vector_store.py` to respect the active / archived lifecycle and keep `search_documents` and `filter_by_metadata` from surfacing inactive documents by default.
- [x] T012 Add regression tests in `backend/tests/test_retrieval.py` and `backend/tests/test_api.py` proving that resync preserves `document_id`, avoids duplicate chunks, and leaves stored source links valid.

## Final Phase: Polish
- [x] T013 Update `README.md` and `specs/agentic-rag-v1-fiable/plan.md` with the canonical test DB setup, the resync command, and the expected archive / upsert behavior.
- [x] T014 Run a manual smoke pass on the real PDF corpus using the documented commands and record remaining limitations or follow-up items in `specs/agentic-rag-v1-fiable/plan.md`.

## Dependencies & Execution Order
- Start with `T001` and `T002`; nothing else should rely on the development database after they land.
- Then do `T003` and `T004` to prove the isolation boundary before touching the more subtle corpus work.
- `T005` can be worked on in parallel with `T009` once the setup is in place, because the two slices touch different surfaces first.
- `T006` depends on `T005`; `T007` depends on `T006`; `T008` depends on `T005` through `T007`.
- `T010` depends on `T009`; `T011` depends on `T010`; `T012` depends on `T010` and `T011`.
- `T013` and `T014` should only run after the previous slices are stable and verified.

## Parallel Opportunities
- `T005` and `T009` are the best candidates for parallel work after setup because they start in different subsystems.
- `T003` and `T004` can be split once the shared test fixtures exist.
- `T007` and `T011` are merge-sensitive, but the API serialization and retrieval filtering changes can still be divided if ownership is clear.

## Merge Hotspots
- `backend/app/config.py`
- `backend/app/database.py`
- `backend/tests/conftest.py`
- `backend/tests/test_api.py`
- `backend/tests/test_ingestion.py`
- `backend/tests/test_retrieval.py`
- `backend/app/ingestion/metadata.py`
- `backend/app/ingestion/service.py`
- `backend/app/api/documents.py`
- `backend/app/retrieval/vector_store.py`
- `backend/scripts/sync_documents.py`
- `backend/app/models/document.py`
- `backend/alembic/versions/`

## Ownership Split
- Slice 1: test boundary and fixtures.
- Slice 2: deterministic metadata and ingestion merge logic.
- Slice 3: document lifecycle, sync behavior, and retrieval filtering.
- Slice 4: documentation and manual smoke validation.

## Implementation Notes
- The test isolation work should be treated as a hard prerequisite; without it, later verification is ambiguous because `pytest` mutates the dev corpus.
- The metadata work should prefer deterministic extraction first, then LLM fallback, then explicit `null`; the real PDF is the acceptance anchor.
- The sync/history work assumes preserved document identity is the product decision; if that changes, `T009` through `T012` need to be re-scoped.
- After implementation, the default next step is `$verify-feature`.
