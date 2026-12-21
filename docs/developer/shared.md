# shared/

Code imported by **both** services. It sits at the repo root and is copied into both Docker images
(the compose build context is the repo root for this reason). Keep it small and dependency-light:
`pydantic` and the standard library.

## `contracts.py`: the vision API

The only interface between the services. Changing it changes both, so deploy them together.

| Type | Direction | Notes |
|---|---|---|
| `ProcessRequest` | api → vision | `correlation_id`, `image_b64`, optional `template_hint`, `skip_corner_tags`, `roll_number`, `question_paper_code` |
| `ProcessingResult` | vision → api | `worksheet_id`, `page_no`, `first_question_index`, `template_name`, `roll_number` (+confidence), `question_paper_code`, `question_marks`, `dewarped_image_b64` |
| `QuestionMark` | in the result | `question_index`, `marked_option` (A-D or `None`), `confidence`, and the pixel box `roi_x1..roi_y2` on the dewarped page |
| `IdentifyRequest` / `IdentifyResult` | api ↔ vision | Worksheet ID, page, first question and vision's own template guess. No marks. |

Two fields are worth understanding:

- `dewarped_image_b64` is the wire field. api-service decodes it to a file, sets
  `dewarped_image_path`, and clears the base64 so the blob never lands in `scans.vision_result`.
  `dewarped_image_path` is never sent by vision-service.
- The ROI boxes are what let api-service draw the checked image without knowing anything about
  template geometry.

Rules for changing it: add new fields as optional with a default, so a service on the old version
keeps working during a rolling deploy. If a change is not backwards compatible, deploy vision-service
first (api-service is the caller), and note it in `docs/PROGRESS.md`.

## `row_tags.py`: how a worksheet ID is printed and read

One implementation used by the PDF generator (to print) and the scanner (to read), so a test can
prove they agree.

- A worksheet ID becomes **5 base-35 digits**, one AprilTag each (the 25h9 family only has IDs 0-34),
  followed by **5 checksum digits** (SHA-256 based). 10 tags in all. The largest ID is
  `35**5 - 1` = 52,521,874 (`MAX_WORKSHEET_ID`).
- Multi-page OMR sheets use a **13-tag** packet (`omr_v2`): the 10 above plus the page number and
  the first question index as a base-35 pair.
- `decode_row_tag_metadata(tags)` returns `worksheet_id`, `page_no`, `first_question_index` and the
  format. A bad checksum returns `None` for the ID instead of a wrong one.
- The format is frozen: changing it would break every sheet already printed. Treat this file as
  append-only.

Corner tags are a different family (36h11, IDs 0-3) and only locate the page's corners.

## `worksheet_templates.py`

`QUESTIONS_PER_PAGE` per template (`regular` 20, `basic_omr` 39, and the personalized variants
the same as their base), and `PERSONALIZED_TEMPLATE`, the base → personalized name map. api-service
uses it to work out pages when inserting and printing a worksheet. Geometry is deliberately **not**
here. It lives in vision-service's `templates.py`, because it is tied to the printed layout.

## `logging_config.py`

`configure_logging(service_name)` installs one handler on the root logger, with a format that
includes the service name and the correlation ID. `correlation_id_var` is the contextvar that
holds the ID. Call `configure_logging` at import time in each service's `main.py`, before importing
modules that log. Set `correlation_id_var` once per request at the entry point, and every log line
below it carries the ID without passing it around.
