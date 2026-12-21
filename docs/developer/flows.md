# Flows

Each section is one task, with the functions involved so you can follow it in the code. File names
are under `api-service/app/` unless stated.

- [A scan arrives over WhatsApp](#a-scan-arrives-over-whatsapp)
- [Personalized sheets: identifying the student](#personalized-sheets-identifying-the-student)
- [When a scan fails](#when-a-scan-fails)
- [Grading and answer keys](#grading-and-answer-keys)
- [Multi-page sheets and rescans](#multi-page-sheets-and-rescans)
- [Mastery and levels](#mastery-and-levels)
- [Fixing scans from the dashboard](#fixing-scans-from-the-dashboard)
- [Sending a scan without WhatsApp](#sending-a-scan-without-whatsapp)
- [Re-running scans lost to an outage](#re-running-scans-lost-to-an-outage)
- [Generating worksheets](#generating-worksheets)
- [Reprinting and deleting worksheets](#reprinting-and-deleting-worksheets)
- [Students, schools and projects](#students-schools-and-projects)
- [Monitoring and metrics](#monitoring-and-metrics)

---

## A scan arrives over WhatsApp

```
Exotel ──POST /webhook──▶ routes/webhook.py
   for each message in the payload:
     not a photo?  → reply "please send an image" (only for real incoming messages), next message
     download photo → storage/uploads/<correlation_id>.<ext>
     services/submission_service.handle_incoming_image(...)
```

`handle_incoming_image` is the heart of the system. In order:

1. **Set the correlation ID** contextvar, so all later logs and rows carry it.
2. **Vision.** `services/scan_vision.process_with_template` asks vision-service `/identify` which
   worksheet this is, looks that worksheet's template up in the DB, then calls `/process` with it
   as `template_hint`. If `/identify` fails it is ignored and `/process` runs without a hint.
   `HTTPVisionClient` (`services/vision_client.py`) encodes the photo as base64 and stores the
   returned dewarped page under `storage/dewarped/`.
3. **Record the scan.** `_record_scan` writes a `scans` row with the paths and the whole vision
   result. Its `project_code` starts as a guess from the sender's earlier scans.
4. **Identify and validate.** `_resolve_student` (roll number, or the worksheet's linked student),
   `_validate_worksheet`, `_validate_answer_key`. Any failure here is a [failed scan](#when-a-scan-fails).
5. **Grade.** `domain/grading.grade_marks` compares each mark to the answer key.
6. **Persist.** `persist_graded_scan` merges this page into the student's submission for the
   worksheet, walks the state machine (`domain/submission_state.py`, audited in
   `processing_events`), rewrites `attempts`, recalculates mastery for the affected skills, and
   re-evaluates the student's level. It is shared with the dashboard's correction flow, so both
   persist identically.
7. **Close stale failures.** `close_superseded_reviews` marks earlier open failed scans for the same
   student, worksheet and page as corrected by this one.
8. **Reply.** "Your marks: x/y", then the checked image (`domain/annotation.py` draws ✔/✘ and a
   score badge on the dewarped page using the ROI boxes vision returned). Drawing is best-effort:
   if it fails the grading stands. Finally a fire-and-forget row to the Google Sheets log
   (`services/sheets_logging.py`, a no-op if `SHEETS_LOGGING_URL` is unset).

The webhook wraps each message in a broad `try/except`, so one crashing message cannot stop the
rest of a batch from being processed.

## Personalized sheets: identifying the student

A personalized sheet has the student's name printed and no roll-number box. Its worksheet ID is
linked to the student in the database (`worksheets.student_id`).

- vision-service decodes the worksheet ID from the row tags exactly as for any sheet. A
  personalized template (`regular_personalized`, `basic_omr_personalized`) has no roll-number
  region, so it skips OCR and returns `roll_number = None`.
- `_resolve_student` takes `worksheets.student_id` for the decoded worksheet. The result's roll
  number is then filled in with that student, so everything downstream (submission, logging,
  review matching) works unchanged.
- A roll number typed by an admin (upload endpoint) wins over the link.
- The template reaches vision-service through step 2 above. That is the only reason for the extra
  `/identify` call: several templates share a row-tag count, so the DB has to decide.

## When a scan fails

Every failure is saved, so nothing is lost and an admin can fix it later.

| Failure | Where | Saved as | Reply to student |
|---|---|---|---|
| vision-service error or unreachable (bad photo, corner tags not found, timeout) | `handle_incoming_image` | `scans` row without a result + `scan_reviews` `failed` | `vision_failed` |
| Roll number unreadable, or no such student (or wrong project) | `_validate_student` | `scan_reviews` `failed`, keeps the decoded marks on the scan | `invalid_student` |
| Worksheet ID missing or not in the database | `_validate_worksheet` | `scan_reviews` `failed` | `invalid_worksheet` |
| No answer key can be resolved | `_validate_answer_key` | `scan_reviews` `needs_review` (a content gap, not a bad photo) | `invalid_answer_key` |

The reply texts are in `MESSAGES` in `submission_service.py`. A failed scan with no result is not
retried automatically, except through [the reprocess script](#re-running-scans-lost-to-an-outage).

## Grading and answer keys

`domain/grading.resolve_answer_key(session, worksheet_id, question_paper_code)` returns
`{question_index: correct_label}`. For each question the first match wins:

1. `question_paper_variants`: a per-worksheet key for a code.
2. `omr_answer_sets` with `worksheet_id IS NULL`: a key for a code, shared by every worksheet that
   prints it. This is the normal route for `basic_omr` sheets (seed with
   `scripts/insert_code_answer_key.py`).
3. `question_options.is_correct`: the worksheet's own canonical key. Homework and practice sheets,
   and personalized OMR sheets, use this.

`grade_marks` then scores each mark. Details that matter:

- A question with no key entry counts as wrong, **inside** the key's range.
- Marks **past the last keyed question** are ignored. This is what allows an OMR answer key shorter
  than the printed sheet. The worksheet's `max_score` is the key's length.
- An empty key is refused up front (`InvalidAnswerKeyError`) rather than scoring everything 0.

## Multi-page sheets and rescans

OMR sheets print two pages (questions 1-39 and 40-78). Page 1 carries a 10-tag packet; later pages
carry 13 (page number and first question index in the extra three), see [shared.md](shared.md).

`domain/submission_merge.merge_page_answers` merges a scanned page into the student's existing
submission for that worksheet:

- The scanned page's **whole range** is replaced, with explicit "unanswered" entries for questions
  the scan found nothing for, so a partial rescan can never resurrect stale answers on *that* page.
- Other pages' answers are left alone. The range comes from `worksheet_pages`.
- A short answer key shortens the range (`min(page_end, last keyed question)`) so the submission
  isn't padded with blanks.

A rescan of the same worksheet overwrites: old attempts are deleted, `submitted_at` is bumped and
the state is reset. There is no warning when a dashboard resolution overwrites an existing
submission (a known gap).

## Mastery and levels

After each grade (`domain/mastery.py`):

- `recalculate_skill_mastery`: mastery for a skill = correct attempts / all attempts, per student.
  Writes `student_skill_mastery` and a `mastery_history` row.
- `evaluate_and_update_level`: levels are `A`-`G`, matching skill tiers `1`-`7`. A student goes up
  a level when the average mastery of their current tier's skills is above 0.75 **and** every
  skill in the tier has been attempted. They go down when it is below 0.35. Otherwise they stay.

`Student.current_level` is also what personalized homework generation reads.

## Fixing scans from the dashboard

`services/corrections.py`, exposed through `routes/admin.py` under
`/api/admin/projects/<code>/...`:

| Action | Function | What it does |
|---|---|---|
| Resolve a failed scan | `resolve_review` | An admin picks the student (and worksheet if the tags failed) and optionally corrects marks. It re-grades from the stored vision result, or from scratch if there was none, calls `persist_graded_scan`, regenerates the checked image, and records the before/after answers on the review. |
| Retry vision | `retry_scan` | Re-runs vision with the admin-supplied worksheet's template and `skip_corner_tags=True` (treats the photo as already straight), for scans whose tags were unreadable. It only recovers marks; it does not grade. |
| Correct a submission | `correct_submission` | Changes individual answers on a graded submission; score, attempts and mastery are recomputed server side and an audit review is written. |
| Dismiss | `set_review_status` | Moves a review to `approved`/`needs_review`/`failed` without grading. |

The dashboard is `app/static/admin/` (`index.html`, `app.js`, `styles.css`), a single-page app
with hash routes, served for `/admin/<project>/`. It reads the project from the URL path and calls
the JSON API. There is no build step and no framework.

## Sending a scan without WhatsApp

`POST /api/admin/projects/<code>/scans` (`routes/admin.py`, `upload_scan`) takes the raw image as
the request body, optionally with `roll_number`, `question_paper_code` and `from_number` query
parameters, and runs the same `handle_incoming_image`. A `CapturingCommunicationClient` collects
the replies and returns them in the JSON instead of sending them. A supplied roll number must
belong to that project. The dashboard's Upload page uses this endpoint. See
[../ADMIN_HOWTO.md](../ADMIN_HOWTO.md#send-a-scan-without-whatsapp-optionally-giving-the-handwritten-fields).

For local testing there is also `scripts/test_local_image.py <image>`, which needs
`LOCAL_MODE=true`.

## Re-running scans lost to an outage

`services/reprocess.py` and `scripts/reprocess_failed_scans.py`. `find_infra_failed_reviews` picks
open failed reviews whose error is a vision-service timeout, connection error or 5xx (not a 422,
which is a bad photo and would fail again) and that have no result and a stored photo. Each photo
is sent through the normal `handle_incoming_image`, using a capturing communication client so
nobody is messaged. Reviews for students who already have a submission for that worksheet are
skipped, because re-grading would overwrite it.

## Generating worksheets

Code is in `app/generation/`, entry points in `generation/service.py`, CLI in
`scripts/generate_worksheets.py`. The design history is in
[../PHASE9_GENERATION.md](../PHASE9_GENERATION.md).

Pipeline for every sheet: **compose** (`composition.py` picks skills for the level, `questions.py`
has one generator per skill code, `distractors.py` makes wrong answers, `localization.py` handles
Marathi numerals) → **insert** (`domain/worksheet_import.insert_worksheet`, so the row exists
before it is printed) → **render** (`render.py` builds HTML from the template with corner and row
tags, WeasyPrint makes the PDF) → **write files** → **commit**. If any step fails, the DB is rolled
back and written files are deleted.

Two entry points:

- `generate_worksheets`: standard sheets. `--count N` makes N independent sheets, each with its own
  seed (batch seed + position), stored in `worksheet_metadata.generator` so one can be regenerated.
- `generate_personalized_worksheets`: one sheet per student, with their name and school printed,
  linked to them through `worksheets.student_id`.
  - **Homework** is composed per student at `Student.current_level`. Students with no level make
    the run refuse. Practice cannot be personalized.
  - **OMR** sheets are identical; the answer key is stored on each worksheet's own options.
  - A **batch** (`worksheet_batches`) is a named print run. Re-running the same name only adds
    sheets for students who lack one, and the unique `(student_id, batch_id)` constraint backs
    that up. For OMR the batch also stores the shared question count and key
    (`set_batch_answer_key` updates both the sheets and the batch).
  - Name and school are read from the DB at render time and not stored in `worksheet_json`.

## Reprinting and deleting worksheets

- `render_existing` / `scripts/render_worksheet_pdf.py`: reprints from the stored
  `worksheet_json`, with the **same** worksheet ID, so a reprint scans exactly like the original. A
  personalized sheet shows the student's current name.
- `domain/worksheet_delete.py` / `scripts/delete_worksheets.py`: deletes unused worksheets. It
  previews unless given `--yes`, and refuses all-or-nothing if any sheet has submissions, attempts,
  scans or reviews, or wasn't made by the generator. `--delete-submissions` removes test scans and
  recalculates mastery (it does not restore a student's level).

## Students, schools and projects

All helpers are in `domain/worksheet_import.py` and used by scripts:

- `upsert_project`, `upsert_school`, `upsert_student` (and `next_student_id`).
- `scripts/import_students_from_csv.py` imports a CSV, using an ID column if present. It refuses
  to cross projects, since student IDs are global.
- `seed_skills` loads `app/data/skills.json` into `skills`. Questions reference skills by foreign
  key, so run `scripts/seed_skills.py` once before inserting any worksheet.

## Monitoring and metrics

- `services/monitoring.py` builds the System status panel and the topbar dot (database and
  vision-service reachability, disk use, scan activity and failure rate, review backlog) and
  evaluates alert rules against the `ALERT_*` thresholds in `core/config.py`. It only shows
  banners; nothing pages anyone.
- `services/metrics.py` builds the weekly engagement series (ISO weeks, UTC) for the Metrics page.
- `routes/dashboard.py` has older DB-derived JSON endpoints (`/api/dashboard/health`, `/latency`,
  `/metrics`).
