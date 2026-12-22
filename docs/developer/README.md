# Developer documentation

For anyone changing PaperPlus code: you, coming back after a break, or a new contributor. For
day-to-day *operation* (adding students, generating sheets, uploading scans) read
[../ADMIN_HOWTO.md](../ADMIN_HOWTO.md) instead. For why things are the way they are, see
[../PROGRESS.md](../PROGRESS.md) (dated decisions and bugs found) and
[../PHASE9_GENERATION.md](../PHASE9_GENERATION.md) (worksheet generation design).

## Reading order

| If you want to... | Read |
|---|---|
| Understand the whole system in ten minutes | [architecture.md](architecture.md) |
| Trace what happens for a particular task (a scan, a failed scan, generating sheets...) | [flows.md](flows.md) |
| Work inside api-service | [api-service.md](api-service.md) |
| Work inside vision-service | [vision-service.md](vision-service.md) |
| Change the contract between them, or the row tags | [shared.md](shared.md) |
| Set up, test, migrate, or add a feature | [development.md](development.md) |
| Run or deploy with Docker, back up, troubleshoot | [docker.md](docker.md) |

## The system in one paragraph

A student photographs a printed multiple-choice worksheet and sends it over WhatsApp. Exotel calls
api-service's `/webhook`. api-service downloads the photo and sends it to vision-service, which
finds the page (AprilTags), reads the worksheet ID, the handwritten fields and which bubbles are
filled, and returns raw marks. api-service looks up the student and the answer key, grades,
stores everything in Postgres, updates the student's skill mastery and level, draws a checked
image and replies on WhatsApp. Anything that fails is saved as a *failed scan* that an admin can
fix from the web dashboard.

## Where things live

```
api-service/
  app/main.py            FastAPI app, router wiring, /admin page routes
  app/routes/            HTTP layer only: webhook, admin API, dashboard metrics, file serving
  app/services/          Orchestration: submission_service, corrections, reprocess, monitoring...
  app/domain/            Business rules, no HTTP: grading, mastery, merge, state machine...
  app/generation/        Worksheet question composition and PDF rendering
  app/models/            SQLModel tables (one file per area)
  app/static/admin/      The dashboard: plain HTML/JS/CSS, no build step
  alembic/versions/      Database migrations
  scripts/               Command-line tools for admins and one-off jobs
  assets/                Fonts, print templates and tag images for worksheet PDFs
  tests/                 pytest; runs against the real dev Postgres
vision-service/
  app/main.py            /health, /identify, /process
  app/vision/            The image pipeline, one module per stage
  models/                TFLite bubble classifiers
  tests/                 Unit tests + an accuracy suite over real scans
shared/                  Imported by both services (see shared.md)
infra/                   docker-compose, nginx, env example, prod-to-dev sync script
docs/                    These docs, the admin how-to, history
```
