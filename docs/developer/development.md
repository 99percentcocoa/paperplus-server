# Working on the code

## Setup

Python 3.10+ (the images use 3.11), a local Postgres, and a separate virtualenv per service. The
README has the exact commands. Summary:

```bash
cd api-service    && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd vision-service && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

- api-service needs `.env` with at least `DATABASE_URL`. Then `alembic upgrade head` and
  `python scripts/seed_skills.py`.
- vision-service needs `.env` with `SHARED_SECRET` matching api-service's
  `VISION_SERVICE_SHARED_SECRET`. PaddleOCR models download on first start.
- WeasyPrint (PDF generation) needs Pango on the host: `libpango-1.0-0 libpangoft2-1.0-0`.
- Set `LOCAL_MODE=true` in `api-service/.env` so no real WhatsApp message is sent.
- `STORAGE_ROOT` is an api-service setting only. vision-service stores nothing.

Run them (vision first, since api-service calls it):

```bash
cd vision-service && .venv/bin/uvicorn app.main:app --port 8100
cd api-service    && .venv/bin/uvicorn app.main:app --port 8000 --reload
```

Then open `http://localhost:8000/admin/paperplus/`. To exercise the pipeline without WhatsApp, use
the dashboard's **Upload** page, `curl --data-binary @photo.jpg .../api/admin/projects/<code>/scans`, or
`scripts/test_local_image.py`.

To work against realistic data, `infra/sync-prod-to-dev.sh` copies the production database into dev
(read-only on prod; refuses unless the dev DB is local and `LOCAL_MODE=true`). It is git-ignored
because it embeds server details. Dumps in `db_snapshots/` contain real student data.

## Testing

```bash
cd api-service    && .venv/bin/python -m pytest -q      # ~3 minutes, ~270 tests
cd vision-service && .venv/bin/python -m pytest -q      # ~2 minutes, ~76 tests
```

**api-service tests run against your real dev database**, not an isolated one. They create their
own rows (and clean them up) in the same tables the dashboard uses. Consequences:

- Point `DATABASE_URL` at a dev database, never production.
- Don't hardcode foreign-key IDs in fixtures. Create the rows and use the returned IDs.
- Put fixture setup behind one `commit()` at the end, so a failed insert halfway doesn't leave
  orphaned rows. If a test dies, leftovers need manual cleanup with `psql`.
- Anything that seeds real reference data (the skill catalog) can break tests that assumed an empty
  table. Check for hardcoded skill or table assumptions first. Tests that need a skill get or create
  it and delete it only if they created it.
- Tests use worksheet IDs in a reserved 52-million range and a session fixture restores the ID
  sequence afterwards. Use that range for test worksheets.
- `tests/conftest.py` deletes `scans` after each test, but only those from the known test phone
  numbers (`TEST_FROM_NUMBERS`) or with a correlation ID starting `corr-` or `crt-`, and reviews
  with those prefixes. Use them, or your scan rows will leak (scans have no foreign key to
  worksheets or students, so fixture teardown never removes them).

Fakes: `tests/fakes.py` has `FakeVisionClient` (returns a canned `ProcessingResult`),
`FailingFakeVisionClient`, and `FakeCommunicationClient`. They implement the same interfaces as the
real clients, so when you add a method to `VisionClient` or `CommunicationClient`, add it to the fakes
too, or the tests fail with `AttributeError`.

Route tests use FastAPI's `TestClient` with `app.dependency_overrides` to swap the clients.

vision-service tests need no database. `test_accuracy.py` is the one to run after any change to the
image pipeline. To add a case, add the photo to `tests/fixtures/` and its verified answers to
`ground_truth.json`; verify against the paper, not against the code's own output.

Things that cannot be tested here: the browser UI (`app.js` is only syntax-checked) and
Docker builds. Click through the dashboard after changing it.

## Database migrations

Alembic, in `api-service/alembic/versions/`. `env.py` takes the URL from `Settings.database_url`.

```bash
cd api-service
.venv/bin/alembic upgrade head                       # apply
.venv/bin/alembic revision --autogenerate -m "add x" # then READ and edit the result
.venv/bin/alembic downgrade -1
```

Rules of thumb:

1. Change the model in `app/models/`, generate, then review the file. Autogenerate misses
   constraints and server defaults and sometimes invents changes.
2. `alembic check` reports `TIMESTAMP` vs `UTCDateTime` type differences on every table. That is
   known noise. Ignore it, but investigate anything else.
3. Always provide a working `downgrade()`, and try upgrade → downgrade → upgrade on a throwaway
   database before committing:
   ```bash
   psql postgres -c "create database scratch"
   DATABASE_URL=postgresql+psycopg://.../scratch .venv/bin/alembic upgrade head
   ```
4. Never edit a migration that has been applied anywhere you can't reset. If you must, apply the
   equivalent change by hand to databases that already ran it.
5. Existing rows must survive: new columns are nullable or have a server default.

## Conventions

- **Match the surrounding code.** Comments explain *why* (a decision, a bug that was found), not
  what. Several docstrings here are the only record of why something is odd, so keep them current.
- **`Submission.state` changes only through `domain/submission_state.py`.**
- **Persistence after grading goes through `persist_graded_scan`.** The WhatsApp flow and the
  dashboard share it, so don't write a second copy.
- **Failures become rows, not exceptions escaping to the webhook.** A new failure mode in the scan
  path should create a `ScanReview` and a reply, like the existing ones.
- **No new state in vision-service.** If you need data there, pass it in the request.
- **Keep external clients behind their interfaces** and inject them with `Depends()`.
- **Record decisions and bugs in `docs/PROGRESS.md`**: date, what and why, what was not verified.

## Recipes

### Add or change a database column

Edit the model → generate a migration → upgrade → update the code and tests → note it in PROGRESS.md.
If the column is part of a scan result or contract, see "Change the vision API" below.

### Add an admin API endpoint

1. Logic in a service or domain function (testable without HTTP).
2. A route in `routes/admin.py` on `project_router`, taking `project: Project = Depends(get_project)`
   and scoping every query to that project.
3. A test in `tests/test_admin_routes.py` (or `test_projects.py` if it is about project scoping).
4. The UI in `app/static/admin/app.js`, then click through it.

### Change the vision API

1. Edit `shared/contracts.py`, with new fields optional.
2. vision-service: return it. api-service: use it. Update `tests/fakes.py` and the vision tests.
3. Deploy vision-service first. See [shared.md](shared.md).

### Add a new skill / question type

1. Add the skill to `app/data/skills.json` (`code`, `difficulty_level`, `skill` name, an example, and its misconceptions and dependencies).
2. Write its generator in `generation/questions.py` and register it in `GENERATORS`.
3. Add distractors in `generation/distractors.py` if it needs custom wrong answers.
4. Put it in a level or practice theme in `generation/composition.py`.
5. Run `scripts/seed_skills.py`. The generator refuses skills missing from the database.
6. Add a test that the answer recomputed from the question text matches the correct option.

Catalog order matters: it fixes the order of random draws, which is what keeps a seed reproducing
the same worksheet. Append, don't reorder, and bump `GENERATOR_VERSION` in `generation/service.py`
if you change what a seed produces.

### Add a worksheet template (a new printed layout)

A template spans both services, and the printed positions must match the scanner's boxes.

1. Assets in `api-service/assets/worksheets/templates/<name>/` (HTML and CSS).
2. `generation/render.py`: add to `TEMPLATE_NAMES` and, if it needs its own question markup, a
   builder.
3. `shared/worksheet_templates.py`: questions per page.
4. `vision-service/app/vision/templates.py`: a `TemplateLayout` (question columns, handwritten
   field boxes) in `TEMPLATE_LAYOUTS`.
5. If several templates share a row-tag count, api-service must pass `template_hint`. This already
   happens for every scan through `services/scan_vision.py` using `worksheets.template_id`.
6. Generate a sheet, render it to an image, and add it as a fixture to
   `vision-service/tests/fixtures/generated/` and `test_generated_sheets.py`, so scanning it is
   tested. Then print one and scan it for real. A screen render can hide alignment problems.

### Add or change a WhatsApp reply

Texts are in `MESSAGES` in `services/submission_service.py`, English then Marathi. Have a Marathi
speaker review any new Marathi text before it goes to facilitators.

## Deployment

`infra/docker-compose.yml` runs `postgres`, `api-service`, `vision-service` and `nginx`; a prod
compose file exists on the server only (git-ignored). Config is `infra/.env` (copy
`.env.example`). Notable settings: set the two shared-secret variables to the same value, set
`LOCAL_MODE=false` and Exotel credentials for real WhatsApp, and set `PUBLIC_BASE_URL` to the
public address, since Exotel fetches checked images from it.

```bash
cd infra
docker compose up -d --build
docker compose run --rm api-service alembic upgrade head
docker compose run --rm api-service python scripts/seed_skills.py   # first time only
```

Checklist for a release:

1. Deploy **vision-service before api-service** if the contract changed (and always when api-service
   calls an endpoint the old vision-service lacks).
2. Run `alembic upgrade head` before the new api-service serves traffic.
3. The proxy must allow bodies of 20 MB (`client_max_body_size 20m`) for photo uploads.
4. Rebuild both images together. Only the first build downloads PaddleOCR models.
5. Smoke-test with one real photo through nginx and look at the logs: the same correlation ID should
   appear in both services.

The `files_data` volume holds uploads and checked images, so back it up with the database.

## Known gotchas

- **Postgres hangs on WSL2 dev machines.** Connections occasionally hang. `sudo pg_ctlcluster 16 main restart` fixes it, and any running uvicorn process should be restarted too.
- **JSONB and `None`.** Assigning Python `None` to a JSONB column stores JSON `null`, not SQL
  `NULL`. Filter on both, as `services/reprocess.py` does.
- **Naive timestamps in the admin API.** `_iso()` in `routes/admin.py` can emit timestamps without a
  timezone, which browsers read as local time. Times may look hours off against a UTC database.
- **Grading ignores marks past the last keyed question** for every worksheet. A legacy OMR sheet whose
  second page was never keyed will not record that page's marks.
- **Every scan makes two vision calls** (`/identify`, then `/process`).
- **PaddleOCR**: keep `enable_mkldnn=False` and three-channel images (see
  [vision-service.md](vision-service.md#roll-number-and-ocr)).
- **Dashboard resolving a scan overwrites** a student's existing submission for that worksheet,
  without warning.
- **Admin UI is unauthenticated.** Don't expose `/admin` or `/api/admin` beyond people you trust.
- **`CLAUDE.md` is git-ignored**; it is local working context, not documentation.
