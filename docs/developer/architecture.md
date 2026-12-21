# Architecture

## Components

```
 WhatsApp (Exotel) ──▶ nginx ──▶ api-service ──── HTTP ────▶ vision-service
                                 FastAPI + SQLModel          FastAPI, stateless
                                       │                       AprilTag, OCR, bubble model
                                    Postgres
                                       │
                                  files volume (uploads, dewarped, checked images)
```

| Component | Owns | Does not do |
|---|---|---|
| **api-service** | The database, the webhook, grading, mastery and levels, the admin dashboard, worksheet generation and PDFs, file storage, WhatsApp replies | Any image processing |
| **vision-service** | Turning a photo into a page ID, handwritten fields and per-question marks | Knowing students, answer keys or grades. No database, no disk. |
| **shared/** | The request/response contract, the row-tag encoder/decoder, per-template page sizes, logging setup | Anything service-specific |
| **nginx** | The public front door (port 8080 locally). Passes everything to api-service. | vision-service is *not* exposed. |
| **Postgres** | All state | |

## Design decisions you should know

1. **Two services, one direction of calls.** api-service calls vision-service, never the reverse.
   vision-service can move to another machine or a cloud GPU without code changes, because it needs
   only the photo (base64 in the request) and returns everything, including the straightened page
   (base64 in the response). There is no shared filesystem.
2. **Synchronous, no task queue.** The webhook handler waits for vision-service and finishes the
   grading before returning. Simple to reason about; the cost is that one slow scan holds a request
   (nginx allows 120 s, the vision call times out at 60 s). A failed call leaves a failed-scan row,
   so nothing is lost.
3. **Every photo is stored with its full vision result.** A `scans` row keeps the file paths and
   the whole `ProcessingResult` (marks, ROI boxes, decoded IDs). That is what lets an admin
   correct or re-grade from the dashboard without re-running vision.
4. **The worksheet ID is the primary key of a printed sheet.** It is encoded as AprilTags down the
   sheet's edge, so a scan identifies its sheet without reading any text. Student identification is
   separate: handwritten roll number (OCR) for standard sheets, or a database link
   (`worksheets.student_id`) for personalized ones.
5. **The database is the source of truth for answer keys.** vision-service never sees them.
   Resolution order is in `app/domain/grading.py` (see [flows.md](flows.md#grading-and-answer-keys)).
6. **Projects partition the data.** `projects` (`paperplus`, `navodaya`) own schools, students and
   scans, and each gets its own dashboard at `/admin/<code>/`. Student IDs are globally unique, so
   a scan is routed to a project through its student.
7. **The admin UI is unauthenticated by decision.** The URL is not shared and is marked `noindex`.
   Don't add anything to it that you would not want a person with the link to do.

## Data model

All tables are in `api-service/app/models/`. The ones you will meet most:

```
projects ─┬─< schools ─< students ─┬─< submissions ─< attempts >─ questions
          │                        │        │
          │                        │        └─< processing_events   (state-machine audit trail)
          │                        └─< student_skill_mastery >─ skills
          └─< scans ─< scan_reviews          (failed scans, and the audit of corrections)

worksheets ─┬─< worksheet_pages               (page → question range, for multi-page OMR)
            ├─< questions ─< question_options (is_correct = the canonical answer key)
            ├─< question_paper_variants       (per-worksheet answer key for a code)
            ├─ template_id → worksheet_templates
            └─ student_id, batch_id → students, worksheet_batches   (personalized sheets only)
omr_answer_sets                               (answer key per question-paper code, all worksheets)
```

- **`scans`**: one row per received photo, success or failure. No foreign key to worksheets or
  students, because an unrecognised worksheet or student is one of the failures it records.
- **`scan_reviews`**: one row per failed scan *and* per later admin correction (the audit trail).
  Status is `failed`, `needs_review`, `corrected` or `approved`.
- **`submissions`**: one per (student, worksheet). A later scan of the same worksheet overwrites
  and merges into it (see [flows.md](flows.md#multi-page-sheets-and-rescans)).
- **`attempts`**: one per question per submission, rewritten on each (re)grade. Mastery is computed
  from these.
- **`worksheets.worksheet_json`** keeps the questions as generated, so a sheet can be reprinted
  from the database alone.
- **`worksheet_batches`**: a named personalized print run. See [flows.md](flows.md#generating-worksheets).

Migrations are Alembic, in `api-service/alembic/versions/`. See [development.md](development.md#database-migrations).

## Cross-cutting behaviour

- **Correlation IDs.** Every received photo gets a UUID, held in a contextvar
  (`shared/logging_config.py`), and stamped on every log line from both services plus the `scans`,
  `scan_reviews` and `processing_events` rows. To follow one scan, grep both services' logs for its
  ID.
- **Logging.** `configure_logging(service_name)` must run at import time in each `main.py`, before
  the app modules that log. Without it, uvicorn drops every `INFO` line from `app.*` loggers.
- **Time.** Timestamps are timezone-aware UTC in Python. The dev Postgres session timezone is not
  UTC but docker's is, so SQL that buckets by time casts explicitly (see `_instant()` in
  `services/monitoring.py` and `services/metrics.py`).
- **Errors.** Domain errors are plain exceptions in `app/domain/errors.py`. Services turn them
  into a failed-scan row and a WhatsApp reply. Routes turn them into HTTP errors.
- **Secrets.** The two services share a secret sent as the `x-service-secret` header. Set both
  `VISION_SERVICE_SHARED_SECRET` (api-service) and `SHARED_SECRET` (vision-service) to the same
  value.
