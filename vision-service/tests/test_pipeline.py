import numpy as np
import pytest

from app.vision import pipeline as pipeline_module
from app.vision.tags import worksheet_id_to_rows


class FakeDetection:
    def __init__(self, tag_id, center):
        self.tag_id = tag_id
        self.center = center


class FakeDetectionResult:
    def __init__(self, tag_ids, sorted_row_detections=None, sorted_corner_detections=None):
        self.tag_ids = tag_ids
        self.sorted_row_detections = sorted_row_detections or []
        self.sorted_corner_detections = sorted_corner_detections or []


class FakeBubbleClassifier:
    def predict_bubble(self, bubble_image_array):
        return ("Unmarked", 0.9)


class FakeOCRProvider:
    def __init__(self, roll_number="1234", paper_code=""):
        self._roll_number = roll_number
        self._paper_code = paper_code

    def recognize(self, image_array) -> str:
        # First ROI extracted is roll_number in the "regular" template.
        return self._roll_number


@pytest.fixture
def cropped_image():
    # Big enough to contain both handwritten-field ROIs and question ROIs used by "regular".
    return np.zeros((1754, 1240, 3), dtype=np.uint8)


def _patch_detection(monkeypatch, cropped_image, row_tag_ids, row_centers):
    def fake_detect_apriltags(image_array, tag_family):
        if tag_family == "36h11":
            return FakeDetectionResult(tag_ids=[0, 1, 2, 3], sorted_corner_detections=[
                FakeDetection(0, (0, 0)), FakeDetection(1, (10, 0)),
                FakeDetection(2, (10, 10)), FakeDetection(3, (0, 10)),
            ])
        return FakeDetectionResult(
            tag_ids=row_tag_ids,
            sorted_row_detections=[FakeDetection(i, c) for i, c in enumerate(row_centers)],
        )

    monkeypatch.setattr(pipeline_module, "detect_apriltags", fake_detect_apriltags)
    monkeypatch.setattr(pipeline_module, "crop_image", lambda *a, **k: cropped_image)
    monkeypatch.setattr(pipeline_module, "apply_median_blur", lambda image: image)


def test_process_scan_assigns_sequential_question_indices(monkeypatch, cropped_image):
    legacy_rows = worksheet_id_to_rows(42)
    _patch_detection(monkeypatch, cropped_image, legacy_rows, row_centers=[(300, 400), (300, 500)])

    result = pipeline_module.process_scan(
        cropped_image,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=FakeOCRProvider(roll_number="1234"),
    )

    assert result.worksheet_id == 42
    assert result.template_name == "regular"
    assert result.roll_number == "1234"
    # "regular" has 2 question ROI columns per row tag -> 2 row tags * 2 columns = 4 marks.
    assert [m.question_index for m in result.question_marks] == [1, 2, 3, 4]


def test_process_scan_infers_basic_omr_from_omr_v2_row_metadata(monkeypatch, cropped_image):
    omr_v2_rows = worksheet_id_to_rows(7, page_no=2, first_question_index=40)
    _patch_detection(monkeypatch, cropped_image, omr_v2_rows, row_centers=[(300, 400)])

    result = pipeline_module.process_scan(
        cropped_image,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=FakeOCRProvider(roll_number="0001"),
    )

    assert result.template_name == "basic_omr"
    assert result.first_question_index == 40
    # "basic_omr" has 3 question ROI columns per row tag -> 1 row tag * 3 columns = 3 marks.
    assert [m.question_index for m in result.question_marks] == [40, 41, 42]


def test_process_scan_keeps_question_marks_when_roll_number_is_invalid(monkeypatch, cropped_image):
    """An illegible roll number must not discard the page's bubble marks -- the tags that let us
    get this far already prove the geometry is fine, so this is a data problem for the admin
    dashboard to resolve (pick the right student), not a reason to fail the whole scan."""
    legacy_rows = worksheet_id_to_rows(1)
    _patch_detection(monkeypatch, cropped_image, legacy_rows, row_centers=[(300, 400)])

    result = pipeline_module.process_scan(
        cropped_image,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=FakeOCRProvider(roll_number="not-a-number"),
    )

    assert result.roll_number is None
    assert result.roll_number_confidence is None
    assert result.worksheet_id == 1
    assert [m.question_index for m in result.question_marks] == [1, 2]


def test_process_scan_template_hint_overrides_inference(monkeypatch, cropped_image):
    legacy_rows = worksheet_id_to_rows(1)
    _patch_detection(monkeypatch, cropped_image, legacy_rows, row_centers=[(300, 400)])

    result = pipeline_module.process_scan(
        cropped_image,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=FakeOCRProvider(roll_number="1234"),
        template_hint="basic_omr",
    )

    assert result.template_name == "basic_omr"


def test_process_scan_skip_corner_tags_never_touches_corner_detection(monkeypatch, cropped_image):
    """With an admin vouching for the photo, corner (36h11) detection and dewarp are bypassed
    entirely -- row-tag decoding and everything after still run on the resized photo."""
    legacy_rows = worksheet_id_to_rows(42)
    _patch_detection(monkeypatch, cropped_image, legacy_rows, row_centers=[(300, 400)])

    def no_corners(image_array, tag_family):
        assert tag_family == "25h9", "corner tags must not be detected when skipped"
        return FakeDetectionResult(
            tag_ids=legacy_rows, sorted_row_detections=[FakeDetection(0, (300, 400))]
        )

    monkeypatch.setattr(pipeline_module, "detect_apriltags", no_corners)
    monkeypatch.setattr(pipeline_module, "crop_image", lambda *a, **k: pytest.fail("dewarp must be skipped"))

    raw_photo = np.zeros((900, 700, 3), dtype=np.uint8)
    result = pipeline_module.process_scan(
        raw_photo,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=FakeOCRProvider(roll_number="1234"),
        skip_corner_tags=True,
    )

    assert result.worksheet_id == 42
    assert result.dewarped_image_array.shape == (1754, 1240, 3)
    assert [m.question_index for m in result.question_marks] == [1, 2]


def test_process_scan_uses_admin_entered_roll_number_and_paper_code_without_ocr(monkeypatch, cropped_image):
    legacy_rows = worksheet_id_to_rows(1)
    _patch_detection(monkeypatch, cropped_image, legacy_rows, row_centers=[(300, 400)])

    class ExplodingOCR:
        def recognize(self, image_array):
            raise AssertionError("OCR must not run for fields the admin already entered")

    result = pipeline_module.process_scan(
        cropped_image,
        target_width=1240,
        target_height=1754,
        bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=ExplodingOCR(),
        roll_number_override="0042",
        question_paper_code_override="d",
    )

    assert result.roll_number == "0042"
    assert result.question_paper_code == "D"


class ExplodingOCRProvider:
    def recognize(self, image_array) -> str:
        raise AssertionError("a personalized template has no handwritten fields; OCR must not run")


@pytest.mark.parametrize("template", ["regular_personalized", "basic_omr_personalized"])
def test_process_scan_personalized_template_never_runs_ocr(monkeypatch, cropped_image, template):
    centers = [(100.0, 100.0 + 120 * i) for i in range(10)]
    _patch_detection(monkeypatch, cropped_image, worksheet_id_to_rows(3491), centers)

    result = pipeline_module.process_scan(
        cropped_image, target_width=1240, target_height=1754, bubble_classifier=FakeBubbleClassifier(),
        ocr_provider=ExplodingOCRProvider(), template_hint=template,
    )

    assert result.template_name == template
    assert result.worksheet_id == 3491
    assert result.roll_number is None and result.question_paper_code == ""
    assert result.question_marks


def test_identify_scan_reads_only_the_row_tags(monkeypatch, cropped_image):
    _patch_detection(monkeypatch, cropped_image, worksheet_id_to_rows(3491), [(100.0, 100.0)])
    result = pipeline_module.identify_scan(cropped_image, target_width=1240, target_height=1754)
    assert (result.worksheet_id, result.page_no, result.template_name) == (3491, 1, "regular")
