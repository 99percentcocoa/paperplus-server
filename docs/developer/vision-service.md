# vision-service

A stateless FastAPI service that turns a photo of a worksheet into structured marks. It has no
database, writes nothing to disk, and knows nothing about students, answer keys or grades.

Run it: `uvicorn app.main:app --port 8100` from `vision-service/`. On startup it loads the bubble
model and PaddleOCR once (`lifespan` in `app/main.py`), so the first start is slow and the first
request is not.

## Endpoints

All except `/health` require the header `x-service-secret: <SHARED_SECRET>` (401 otherwise).

| Endpoint | Purpose | Errors |
|---|---|---|
| `GET /health` | Liveness | |
| `POST /identify` | Cheap pass: dewarp and read the row tags only. Returns worksheet ID, page number, first question and its own guess at the template. No OCR, no bubbles. | 400 undecodable image; 422 tags not found / undecodable |
| `POST /process` | Full pass. Returns the page's marks, handwritten fields and the dewarped page. | 400 undecodable image; 422 corner or row tags not found |

Request and response types are in `shared/contracts.py` ([shared.md](shared.md)). Image bytes are
base64 in the JSON body. The response carries `dewarped_image_b64`, because the ROI boxes it returns
are in that image's coordinates, and api-service needs the page to draw the checked image.

Optional `/process` inputs:

- `template_hint`: the template name to use instead of guessing. api-service sets this from its DB.
- `skip_corner_tags`: treat the photo as an already-straight page and just scale it. Used when a
  human has looked at a photo whose corner tags can't be read.
- `roll_number`, `question_paper_code`: supplied by an admin; replace OCR of that field.

## Pipeline

`app/vision/pipeline.py`: `process_scan` (and `identify_scan`, which stops after step 3).

```
photo
 1. detect 4 corner tags (AprilTag family 36h11)        apriltag_detector.py
 2. perspective-warp to a canonical 1240x1754 page       dewarp.py   (crop_image)
 3. detect row tags (family 25h9), decode them           shared/row_tags.py
      → worksheet_id, page_no, first_question_index
 4. choose the template                                  templates.py
 5. read the roll number (OCR of a fixed box), unless the template has none or one was supplied
 6. read the question-paper code (OCR), unless none is printed on this template
 7. for each row tag: derive the question ROIs, run the bubble model on each
      → marked option A-D, or None, with a confidence
 8. return everything plus the dewarped image
```

Module map:

| Module | Responsibility |
|---|---|
| `apriltag_detector.py` | Detect tags with `pupil_apriltags`. Corner family needs 4 detections; the row family needs the count the format defines. Raises `CornerTagDetectionError` / `RowTagDetectionError`. |
| `dewarp.py` | Orientation from the corner tags, the perspective transform, median blur |
| `geometry.py` | Small ROI/box helpers |
| `tags.py` | Re-exports the row-tag codec from `shared/`, plus `validate_question_paper_code` (one letter A-F or empty) |
| `templates.py` | The template layouts (below) and ROI computation |
| `ocr.py` | `OCRProvider` protocol, `PaddleOCRProvider`, and `predict_ocr`, which retries several image variants (RGB, gray, binary, inverted) |
| `bubble_inference.py` | `BubbleClassifier`: a TFLite model deciding whether each bubble is marked. Exactly one marked option in a question gives an answer; zero or several give `None`. |
| `errors.py` | The exception types |

### Templates

A template is a **code-defined layout**, not a database row: `TEMPLATE_LAYOUTS` in `templates.py`.
It records the number of questions per page, the number of row tags, the column boxes for question
regions relative to each row tag, and the pixel boxes of the handwritten fields on the 1240x1754
page.

| Template | Used for | Roll number | Paper code |
|---|---|---|---|
| `regular` | homework and practice | OCR box at the bottom | none |
| `basic_omr` | OMR (39 questions per page, three columns) | OCR box | OCR box |
| `regular_personalized`, `basic_omr_personalized` | sheets printed for one student | none | none |

The personalized variants are copies of the base layout with the handwritten fields removed, so
their bubble and row-tag geometry is identical.

How the template is chosen (`infer_template_name_from_row_metadata`): `template_hint` if given;
otherwise a 13-tag (`omr_v2`) packet means `basic_omr`; otherwise `regular`. vision-service cannot
distinguish a personalized sheet from its base on its own, which is why api-service passes a hint.

### Roll number and OCR

- If a template has no roll-number region and none was supplied, `roll_number` is `None` and OCR
  is skipped.
- A roll number must be exactly four digits. A bad read is not an error: `roll_number` comes back
  `None` and the marks are still returned, so api-service can route the scan to the failed-scan
  list with the marks intact.
- PaddleOCR is constructed with `enable_mkldnn=False`, because the default oneDNN backend crashes
  on the first prediction with the Paddle version pinned in the Dockerfile. This is slower on
  CPU but works.
- Every OCR image variant is converted back to three channels. PaddleOCR 3.x assumes a 3-D array
  and raises on a 2-D one. If you add a variant, keep that.

### Models

`vision-service/models/` holds two TFLite files. Despite the names, the **blur model**
(`blur_model_optimized.tflite`) is the one in use. This matches a quirk of the pre-v2 code, where
the other model was loaded but never called. Paths are in `app/core/config.py`.

## Configuration

`app/core/config.py` (`.env` or environment):

| Variable | Default | Meaning |
|---|---|---|
| `SHARED_SECRET` | `change-me` | Must equal api-service's `VISION_SERVICE_SHARED_SECRET` |
| `TARGET_WIDTH`, `TARGET_HEIGHT` | 1240, 1754 | Size of the dewarped page. Template boxes are in these pixels, so changing them means redefining every layout. |
| `BUBBLE_MODEL_PATH`, `BLUR_MODEL_PATH` | `./models/...` | Model files |

## Tests

`vision-service/tests/`; they need no database or other service.

- `test_accuracy.py`: runs real scans from `tests/fixtures/` through the pipeline and compares every
  question and decoded field to `ground_truth.json` (314 questions across 10 images matched when
  this was built). **If you change anything in the pipeline, templates or models, this is your
  regression guard.**
- `test_generated_sheets.py`: scans PDFs produced by api-service's generator (PNG fixtures in
  `tests/fixtures/generated/`), so a change to the printed layout that breaks scanning is caught.
  An api-service test keeps those fixtures identical to the generator's real output.
- `test_main.py`, `test_pipeline.py`, `test_templates.py`, `test_ocr.py`, `test_tags.py`, ...:
  unit tests with fakes.

Heavy imports (`cv2`, `pupil_apriltags`, TFLite, Paddle) are wrapped in guarded imports in the
vision modules so pure-logic tests do not need them all installed.
