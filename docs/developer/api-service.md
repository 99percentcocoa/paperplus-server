# api-service

FastAPI app with SQLModel on Postgres. It receives WhatsApp messages, orchestrates vision-service,
grades, stores, replies, serves the admin dashboard and generates worksheets.

Run it: `uvicorn app.main:app --port 8000` from `api-service/` (see [development.md](development.md)).

## Layers

Keep to these boundaries. They are what make the code testable without a web server.

| Layer | Path | Rule |
|---|---|---|
| Routes | `app/routes/` | Parse the request, call a service, shape the response. No business rules. |
| Services | `app/services/` | Orchestrate: call vision, open transactions, send messages. May use domain code and models. |
| Domain | `app/domain/` | Rules and calculations (grading, mastery, merging, state machine, import, deletion). No HTTP. |
| Models | `app/models/` | Table definitions only. |
| Generation | `app/generation/` | Worksheet content and PDFs. Pure composition, plus `service.py` for DB writes. |

External collaborators sit behind small interfaces so tests can swap them:
`VisionClient` (`services/vision_client.py`) and `CommunicationClient`
(`services/communication.py`). Routes get them through FastAPI `Depends()`, so
`app.dependency_overrides` replaces them in tests (`tests/fakes.py`).

## Configuration

`app/core/config.py`, a pydantic `Settings` read from environment variables or `api-service/.env`.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | local `paperplus_v2` | SQLAlchemy URL (`postgresql+psycopg://...`) |
| `VISION_SERVICE_URL` | `http://localhost:8100` | Where vision-service is |
| `VISION_SERVICE_SHARED_SECRET` | `change-me` | Must equal vision-service's `SHARED_SECRET` |
| `STORAGE_ROOT` | `./files` | `uploads/`, `dewarped/`, `checked/`, `worksheets/` live under it |
| `PUBLIC_BASE_URL` | `http://localhost:8000` | Used to build the checked-image URL sent over WhatsApp. Must be internet-reachable in production. |
| `LOCAL_MODE` | `false` | When true, WhatsApp sends are logged instead of sent |
| `EXOTEL_*`, `WHATSAPP_FROM` | empty | WhatsApp credentials |
| `SHEETS_LOGGING_URL` | empty | Google Apps Script webhook; empty disables |
| `ALERT_*` | see file | Dashboard alert thresholds |

## HTTP surface

| Route | File | Purpose |
|---|---|---|
| `GET /health` | `main.py` | Liveness |
| `POST /webhook` | `routes/webhook.py` | Exotel incoming WhatsApp messages |
| `GET /files/{uploads,checked}/<name>` | `routes/files.py` | Serves stored photos and checked images. The dewarped page is stored but deliberately not served. |
| `GET /admin/<project>/` | `main.py` | The dashboard page (404 for an unknown project). `/admin` and `/admin/` redirect to `paperplus`. |
| `GET /admin/assets/*` | `main.py` | Dashboard JS/CSS |
| `/api/admin/projects/<code>/...` | `routes/admin.py` | Dashboard JSON API (below) |
| `GET /api/admin/monitoring` | `routes/admin.py` | System status (global, not per project) |
| `/api/dashboard/*` | `routes/dashboard.py` | Older health/latency/metrics JSON |

Admin API under `/api/admin/projects/<code>`:

| Method and path | Purpose |
|---|---|
| `GET ""`, `GET /summary` | Project info; headline counts |
| `GET /metrics/weekly?weeks=N` | Weekly series for the Metrics page |
| `GET /submissions`, `GET /submissions/{id}` | List and detail |
| `PATCH /submissions/{id}/answers` | Correct individual answers |
| `POST /scans` | Upload a photo and grade it (raw body) |
| `GET /reviews`, `GET /reviews/{id}` | Failed/needs-review scans |
| `POST /reviews/{id}/retry`, `/resolve`, `/status` | Retry vision, resolve to a student, dismiss |
| `GET /students`, `GET /schools`, `GET /schools/{code}` | Lookup |

A scan whose project could not be determined is "unassigned" and appears on every project's
failed-scan list until it is resolved.

## Module guide

**`services/submission_service.py`**: the scan pipeline (`handle_incoming_image`) and
`persist_graded_scan`. Start here for anything about grading flow. Reply texts are in `MESSAGES`.

**`services/scan_vision.py`**: `process_with_template` (identify, then process with the DB's
template) and `worksheet_student_id`.

**`services/vision_client.py`**: `HTTPVisionClient.identify/process`. Encodes the photo, calls with
the shared secret and a 60 s timeout, raises `VisionClientError` for any failure, and stores the
returned dewarped page.

**`services/corrections.py`**: dashboard actions (resolve, retry, correct, dismiss).

**`services/reprocess.py`**: re-running scans lost to a vision outage.

**`services/monitoring.py`, `services/metrics.py`**: dashboard status and weekly metrics.

**`services/communication.py`**: `ExotelCommunicationClient`, `CapturingCommunicationClient` (collects
replies, used by upload and reprocess), and `is_valid_image_message`.

**`domain/grading.py`**: `resolve_answer_key`, `grade_marks`.

**`domain/mastery.py`**: mastery and level calculation. Thresholds are constants at the top.

**`domain/submission_merge.py`**: page-aware merging of answers.

**`domain/submission_state.py`**: the only place `Submission.state` changes. Never assign
`submission.state` anywhere else; use the `transition_to_*` functions, which validate the move and
write a `processing_events` row.

**`domain/annotation.py`**: draws the checked image with PIL.

**`domain/worksheet_import.py`**: inserting worksheets, questions and options; seeding skills;
upserting projects, schools and students; setting answer keys.

**`domain/worksheet_delete.py`**, **`domain/legacy_migration.py`**: safe deletion, and the one-off
import from the pre-v2 database.

**`generation/`**: `composition.py` (which skills and how many per level), `questions.py` (one
generator per skill code, registered in the `GENERATORS` dict), `distractors.py`, `localization.py`,
`render.py` (HTML and PDF), `service.py` (generate, reprint, batches).

## Scripts

Run from `api-service/`. Admin-facing usage is in [../ADMIN_HOWTO.md](../ADMIN_HOWTO.md).

| Script | Purpose |
|---|---|
| `seed_skills.py` | Load the skill catalog. Run once before inserting any worksheet. |
| `generate_worksheets.py` | Compose, insert and print worksheets, standard or `--personalize` |
| `render_worksheet_pdf.py` | Reprint from the database |
| `set_batch_answer_key.py` | Set a personalized OMR batch's key |
| `delete_worksheets.py` | Delete unused worksheets (preview unless `--yes`) |
| `insert_omr_worksheet.py`, `insert_code_answer_key.py`, `insert_question_paper_variant.py` | OMR worksheet and answer keys |
| `insert_single_worksheet.py`, `bulk_insert_worksheets.py` | Insert already-generated worksheet JSON |
| `import_students_from_csv.py`, `upsert_project.py` | Students, projects |
| `reprocess_failed_scans.py` | Re-run scans lost to a vision outage |
| `test_local_image.py` | Run one image through the full pipeline without WhatsApp |
| `migrate_legacy_data.py` | One-off import from the old database |

## Tests

`api-service/tests/` (about 270 tests). They run against the real dev Postgres, not an isolated
one, so see [development.md](development.md#testing) before running them. `conftest.py` provides a
`scan_env` fixture (a worksheet, student and school with a helper that runs a fake scan end to end)
and cleans up test scans after each test.
