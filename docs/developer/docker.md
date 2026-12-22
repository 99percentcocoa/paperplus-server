# Docker: running and deploying

Everything runs in four containers. The compose files are in `infra/`. Run every `docker compose`
command from `infra/`.

> **Verification status.** The full stack was brought up and tested end to end in September 2026
> (see Phase 7 in [../PROGRESS.md](../PROGRESS.md)). The images have **not been rebuilt or run
> since** vision-service became stateless and personalized worksheets were added, and the commands
> below were written from the compose files and Dockerfiles, not re-run. Rebuild both images and
> push one real photo through nginx before relying on a release.

| Service | Image source | Reachable from | Notes |
|---|---|---|---|
| `postgres` | `postgres:16-alpine` | host port `5433` (`POSTGRES_HOST_PORT`) | user, password and database all `paperplus` / `paperplus` / `paperplus_v2` in the dev file |
| `api-service` | built from `api-service/Dockerfile` | host port `8000`, and through nginx | volume `files_data` mounted at `/app/files` |
| `vision-service` | built from `vision-service/Dockerfile` | other containers only (`vision-service:8100`) | no volume and not published: it is stateless |
| `nginx` | `nginx:alpine` | host port `8080` (`NGINX_HOST_PORT`) | proxies everything to api-service; 20 MB body limit, 120 s read timeout |

Two named volumes: `postgres_data` (the database) and `files_data` (uploads, dewarped pages,
checked images, generated worksheet PDFs). Compose prefixes their names with the project name,
which is `infra` when run from that folder.

## The images

- **Build context is the repository root**, not each service's folder (`context: ..` in compose,
  with `dockerfile: api-service/Dockerfile` or `vision-service/Dockerfile`). That is how each image
  can copy the sibling `shared/` package. The root `.dockerignore` is an allowlist (only
  `api-service/`, `vision-service/`, `shared/`) so the large local data folders at the root are never
  sent to the Docker daemon. Per-service `.dockerignore` files are not read.
- **api-service** (`python:3.11-slim`): installs Pango and fonts for WeasyPrint, copies the bundled
  Noto Devanagari font into the system font directory (Marathi sheets render as boxes without it),
  then the requirements, then the code. It runs `uvicorn` on 8000.
- **vision-service** (`python:3.11-slim`): installs `libgomp1`, `libglib2.0-0`, `libgl1`, then
  **pinned** `paddlepaddle` and `paddleocr`, and **downloads the OCR models at build time**, so
  nothing is fetched when the container starts. The pins matter; see
  [vision-service.md](vision-service.md#roll-number-and-ocr). The first build is long and large.
  It runs `uvicorn` on 8100.
- There is no health check or startup ordering beyond `depends_on`, which only waits for
  containers to *start*. vision-service loads its models on startup, so the first requests after
  `up` can fail until it is ready. Check its log for `Application startup complete`.

## Configuration

Copy `infra/.env.example` to `infra/.env` (git-ignored). Compose reads it twice: to substitute
`${...}` values in the compose file (`NGINX_HOST_PORT`, `POSTGRES_HOST_PORT`) and, through
`env_file: .env`, to pass every variable into **both** api-service and vision-service. So one file
configures both.

| Variable | Set to |
|---|---|
| `VISION_SERVICE_SHARED_SECRET` and `SHARED_SECRET` | The **same** random value. Both names are needed because each service names its setting differently. A mismatch gives `401` from vision-service on every scan. |
| `LOCAL_MODE` | `true` to log WhatsApp replies instead of sending them. `false` for production, with the `EXOTEL_*` values filled in. |
| `PUBLIC_BASE_URL` | The address people (and Exotel) reach this deployment at, for example `http://localhost:8080` locally. Checked-image links sent over WhatsApp are built from it, so it must be internet-reachable in production. |
| `EXOTEL_SID`, `EXOTEL_KEY`, `EXOTEL_TOKEN`, `EXOTEL_SUBDOMAIN` | WhatsApp credentials |
| `SHEETS_LOGGING_URL` | Optional audit-log webhook |
| `NGINX_HOST_PORT`, `POSTGRES_HOST_PORT` | Host ports (defaults 8080 and 5433, chosen to avoid a local web server and a local Postgres). Use `80` on a VM where it is free. |
| `ALERT_*` | Optional dashboard alert thresholds |

Compose sets `DATABASE_URL` and `VISION_SERVICE_URL` for api-service itself, so don't put those in
`.env`.

## First run

```bash
cd infra
cp .env.example .env            # edit: secrets (same value twice), LOCAL_MODE, PUBLIC_BASE_URL
docker compose up -d --build
docker compose run --rm api-service alembic upgrade head          # create the tables
docker compose run --rm api-service python scripts/seed_skills.py # the skill catalog, once
```

Then check it:

```bash
docker compose ps
curl http://localhost:8080/health                  # api-service, through nginx
docker compose logs -f vision-service              # wait for "Application startup complete"
docker compose exec api-service python -c \
  "import httpx; print(httpx.get('http://vision-service:8100/health').text)"
```

Open the dashboard at `http://localhost:8080/admin/paperplus/`. The WhatsApp webhook is
`http://<host>:8080/webhook`.

You then need data: a project exists after the migration, but not schools, students or worksheets.
See [../ADMIN_HOWTO.md](../ADMIN_HOWTO.md).

## Everyday commands

```bash
docker compose up -d                       # start (builds nothing)
docker compose up -d --build               # rebuild changed images and restart
docker compose up -d --build api-service   # rebuild just one
docker compose logs -f api-service         # follow logs; add vision-service to see both
docker compose restart api-service
docker compose down                        # stop and remove containers; volumes (data) are kept
```

> **`docker compose down -v` deletes the volumes, so it deletes the database and every stored
> photo.** Use it only to reset a throwaway dev stack.

**Tracing one scan.** Both services log the correlation ID, so
`docker compose logs api-service vision-service | grep <correlation-id>` shows the scan end to end.
The ID is on the `scans` row and in the JSON returned by the upload endpoint.

**Running a script** (any of `api-service/scripts/`; arguments are the same as on the host):

```bash
docker compose run --rm api-service python scripts/import_students_from_csv.py students.csv --school-code KGP
docker compose run --rm api-service python scripts/generate_worksheets.py --type homework --level A --count 5
```

Scripts write inside the container. Generated PDFs default to `/app/files/worksheets` in the
`files_data` volume. To get them onto the host, either mount a folder and point `--out-dir` at it,

```bash
mkdir -p print
docker compose run --rm -v "$PWD/print:/print" api-service \
  python scripts/generate_worksheets.py --type homework --level A --count 50 --merge --out-dir /print
```

or copy from the running container: `docker compose cp api-service:/app/files/worksheets ./print`.
To feed a file *in*, such as a student CSV, mount it the same way with `-v`.

**Sending a scan** without WhatsApp, through nginx:

```bash
curl --data-binary @scan.jpg "http://localhost:8080/api/admin/projects/paperplus/scans"
```

**Database access** from the host, using the published port:

```bash
psql postgresql://paperplus:paperplus@localhost:5433/paperplus_v2
# or without a local psql:
docker compose exec postgres psql -U paperplus paperplus_v2
```

**Backups.** Back up the database and the files volume together, since rows point at files:

```bash
docker compose exec -T postgres pg_dump -U paperplus paperplus_v2 | gzip > backup_$(date +%F).sql.gz
docker run --rm -v infra_files_data:/data -v "$PWD":/out alpine tar czf /out/files_$(date +%F).tar.gz -C /data .
```

(Check the real volume name with `docker volume ls`.) To restore the database, pipe the dump into
`psql` on a fresh `postgres` container.

**Tests run on the host**, not in the containers. See [development.md](development.md#testing).

## Updating a running deployment

1. Pull or merge the new code.
2. `docker compose up -d --build`. Rebuild **both** images when `shared/` changed, since both copy it.
3. `docker compose run --rm api-service alembic upgrade head` if there are new migrations. Do this
   promptly: the new api-service may expect the new columns.
4. If the vision API changed, vision-service must be running the new version before api-service
   serves scans. When in doubt, bring vision-service up first:
   `docker compose up -d --build vision-service`, then api-service.
5. Smoke-test with one photo and check the logs.

Postgres and the volumes survive rebuilds. A bad migration is undone with
`docker compose run --rm api-service alembic downgrade -1`, which is why every migration has a
working `downgrade()`.

## Production

`infra/docker-compose.prod.yml` is kept **on the server and is git-ignored**. The notes here come
from reading the copy on this machine, and I haven't run it. Differences from the dev file:

- **Images are pulled from a registry**, `ghcr.io/${GHCR_OWNER}/paperplus-api-service` and
  `.../paperplus-vision-service`, tagged `${IMAGE_TAG:-latest}`, instead of being built on the
  server. The repository has no CI workflow, so build and push them yourself:
  ```bash
  docker build -f api-service/Dockerfile    -t ghcr.io/<owner>/paperplus-api-service:<tag>    .
  docker build -f vision-service/Dockerfile -t ghcr.io/<owner>/paperplus-vision-service:<tag> .
  docker push ghcr.io/<owner>/paperplus-api-service:<tag>
  docker push ghcr.io/<owner>/paperplus-vision-service:<tag>
  ```
  (from the repo root, which is the build context). Pin a real tag rather than `latest` so you can
  roll back by changing `IMAGE_TAG`.
- **No nginx container.** The server's existing nginx terminates TLS and proxies to
  `127.0.0.1:8000`, where api-service is published on loopback only.
- That nginx must allow photo uploads and slow scans: `client_max_body_size 20m;` and
  `proxy_read_timeout 120s;`. Without the first, phone photos fail with HTTP 413.
- **Postgres** takes its password from `POSTGRES_PASSWORD` in `.env` and is published on
  `127.0.0.1:5433` only (loopback, for one-off migration work).
- `.env` on the server needs `POSTGRES_PASSWORD`, `GHCR_OWNER` and optionally `IMAGE_TAG`, in addition
  to the settings above, with `LOCAL_MODE=false` and real Exotel credentials.

Release procedure on the server:

```bash
cd <deploy dir>
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d vision-service     # new vision first
docker compose -f docker-compose.prod.yml run --rm api-service alembic upgrade head
docker compose -f docker-compose.prod.yml up -d                    # then everything else
docker compose -f docker-compose.prod.yml logs --tail=50 api-service vision-service
```

Rollback: set `IMAGE_TAG` back to the previous tag and `up -d`. If the release ran a migration,
`alembic downgrade -1` first, using the *new* image (the old one doesn't contain the migration).

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Every scan fails, vision log shows `401` | The two secrets differ. Set `VISION_SERVICE_SHARED_SECRET` and `SHARED_SECRET` to the same value and restart both. |
| First scans after `up` fail, later ones work | vision-service was still loading its models. Wait for its startup log line. |
| `nginx` won't start, "port is already allocated" | Something else uses 8080 (or 80). Change `NGINX_HOST_PORT`. Same for Postgres and `POSTGRES_HOST_PORT`. |
| `ModuleNotFoundError: No module named 'shared'` | An image was built with the wrong context. Build from the repo root, as compose does. |
| `psql` on 5433 answers with the wrong credentials or database | Another Postgres is on that port. Check `docker compose ps` and your local services. |
| Marathi sheets print as boxes | The Devanagari font didn't reach the image. Rebuild api-service and check `fc-list` in the container. |
| Replies say the checked image can't be fetched, or links point to `localhost` | `PUBLIC_BASE_URL` is wrong for this deployment. |
| Photo uploads fail with 413 | A proxy in front is still on the 1 MB default. See the production notes above. |
| Pages are missing after `docker compose down -v` | That command deleted the volumes. Restore from a backup. |
| Requests fail with database errors such as "relation does not exist" | The migration hasn't run. `docker compose run --rm api-service alembic upgrade head`. (api-service doesn't check the database at startup, so it looks healthy until the first request.) |
| Scans are slow | Expect a few seconds: about 7 s when the roll number is read by OCR, about 3 s when it is supplied, measured on the dev machine. OCR runs on the CPU with oneDNN off. If it is far worse, check CPU and memory (and Docker Desktop's memory limit on Windows or macOS). |
