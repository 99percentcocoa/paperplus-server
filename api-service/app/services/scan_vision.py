"""Run vision-service on a stored photo, with the right template.

vision-service can only guess a sheet's template from its row-tag format, and several templates
(e.g. a worksheet and its personalized variant) share a row count. So we first ask /identify which
worksheet is in the photo, look that worksheet's template up in our DB, and hand it to /process as
`template_hint`. Identification is best-effort: if it fails for any reason, /process runs without a
hint (vision-service's own guess, which is right for every sheet printed before personalized
variants existed) and reports whatever is actually wrong with the photo.
"""

import logging

from sqlmodel import Session

from app.domain.errors import VisionClientError
from app.models import Worksheet, WorksheetTemplate
from app.services.vision_client import VisionClient
from shared.contracts import ProcessingResult

logger = logging.getLogger(__name__)


def template_hint_for_worksheet(session: Session, worksheet_id: int | None) -> str | None:
    if worksheet_id is None:
        return None
    worksheet = session.get(Worksheet, worksheet_id)
    if worksheet is None or worksheet.template_id is None:
        return None
    template = session.get(WorksheetTemplate, worksheet.template_id)
    return template.name if template else None


def worksheet_student_id(session: Session, worksheet_id: int | None) -> str | None:
    """The student a personalized worksheet was printed for, else None."""
    if worksheet_id is None:
        return None
    worksheet = session.get(Worksheet, worksheet_id)
    return worksheet.student_id if worksheet is not None else None


def process_with_template(
    session: Session,
    vision_client: VisionClient,
    image_path: str,
    correlation_id: str,
    *,
    skip_corner_tags: bool = False,
    roll_number: str | None = None,
    question_paper_code: str | None = None,
) -> ProcessingResult:
    """Raises VisionClientError exactly as vision_client.process does."""
    template_hint = None
    try:
        identified = vision_client.identify(image_path, correlation_id, skip_corner_tags=skip_corner_tags)
        template_hint = template_hint_for_worksheet(session, identified.worksheet_id)
    except VisionClientError as exc:
        logger.warning("Could not identify worksheet before processing; using vision-service's own template guess: %s", exc)

    return vision_client.process(
        image_path, correlation_id, template_hint=template_hint, skip_corner_tags=skip_corner_tags,
        roll_number=roll_number, question_paper_code=question_paper_code,
    )

