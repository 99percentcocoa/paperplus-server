"""Personalized worksheets: printed for one student, so a scan identifies the student from its
worksheet_id (worksheets.student_id) and needs no handwritten roll number. Real Postgres, fake
vision/communication clients, same fixtures as test_submission_service."""

import pytest
from sqlmodel import Session, delete, select

from app.domain.errors import VisionClientError
from app.models import Scan, Submission, WorksheetTemplate
from app.services.submission_service import handle_incoming_image
from shared.contracts import ProcessingResult, QuestionMark
from tests.fakes import FakeCommunicationClient, FakeVisionClient
from tests.test_submission_service import select_submission_ids, session, worksheet_with_questions  # noqa: F401


@pytest.fixture
def personalized(session: Session, worksheet_with_questions):  # noqa: F811
    worksheet, student = worksheet_with_questions
    template = session.exec(select(WorksheetTemplate).where(WorksheetTemplate.name == "regular_personalized")).first()
    created = template is None
    if created:
        template = WorksheetTemplate(name="regular_personalized")
        session.add(template)
        session.flush()
    worksheet.student_id = student.student_id
    worksheet.template_id = template.id
    session.add(worksheet)
    session.commit()

    yield worksheet, student

    # The shared fixture deletes the worksheet next, so it must stop referencing the template first.
    worksheet.template_id = None
    session.add(worksheet)
    session.commit()
    if created:
        session.delete(template)
        session.commit()


def _result(worksheet_id, roll_number=None) -> ProcessingResult:
    return ProcessingResult(
        worksheet_id=worksheet_id, page_no=1, first_question_index=1, template_name="regular_personalized",
        roll_number=roll_number, roll_number_confidence=None, question_paper_code="",
        question_marks=[
            QuestionMark(question_index=1, marked_option="A", confidence=0.9),
            QuestionMark(question_index=2, marked_option="B", confidence=0.9),
        ],
    )


def test_scan_without_roll_number_is_graded_to_the_worksheets_student(session: Session, personalized):
    worksheet, student = personalized
    vision, comm = FakeVisionClient(_result(worksheet.worksheet_id)), FakeCommunicationClient()

    handle_incoming_image(session, vision, comm, "+911234567890", "/fake/path.jpg", "corr-personalized-1")

    submission = session.exec(select(Submission).where(Submission.worksheet_id == worksheet.worksheet_id)).one()
    assert submission.student_id == student.student_id and submission.score == 1
    scan = session.exec(select(Scan).where(Scan.correlation_id == "corr-personalized-1")).one()
    assert scan.roll_number == student.student_id  # recorded, so the dashboard shows who it was
    assert "Your marks: 1/2" in comm.sent_messages[0][1]


def test_template_recorded_for_the_worksheet_is_passed_to_process(session: Session, personalized):
    worksheet, _ = personalized
    vision = FakeVisionClient(_result(worksheet.worksheet_id))

    handle_incoming_image(session, vision, FakeCommunicationClient(), "+911234567890", "/fake/path.jpg", "corr-personalized-2")

    assert vision.process_calls == [{"template_hint": "regular_personalized", "roll_number": None}]


def test_identify_failure_falls_back_to_processing_without_a_hint(session: Session, personalized):
    worksheet, student = personalized

    class IdentifyDown(FakeVisionClient):
        def identify(self, image_path, correlation_id, skip_corner_tags=False):
            raise VisionClientError("identify unavailable")

    vision = IdentifyDown(_result(worksheet.worksheet_id))
    handle_incoming_image(session, vision, FakeCommunicationClient(), "+911234567890", "/fake/path.jpg", "corr-personalized-3")

    assert vision.process_calls[0]["template_hint"] is None
    assert select_submission_ids(session, worksheet.worksheet_id)  # still graded


def test_admin_entered_roll_number_wins_over_the_worksheets_student(session: Session, personalized):
    """A human who explicitly names a student is not silently overridden by the worksheet link."""
    worksheet, _ = personalized
    vision, comm = FakeVisionClient(_result(worksheet.worksheet_id, roll_number="0000")), FakeCommunicationClient()

    handle_incoming_image(
        session, vision, comm, "+911234567890", "/fake/path.jpg", "corr-personalized-4", roll_number="0000"
    )

    assert select_submission_ids(session, worksheet.worksheet_id) == []  # "0000" isn't a registered student


def test_sheet_not_linked_to_a_student_still_needs_a_roll_number(session: Session, worksheet_with_questions):  # noqa: F811
    worksheet, _ = worksheet_with_questions
    vision, comm = FakeVisionClient(_result(worksheet.worksheet_id)), FakeCommunicationClient()

    handle_incoming_image(session, vision, comm, "+911234567890", "/fake/path.jpg", "corr-personalized-5")

    assert select_submission_ids(session, worksheet.worksheet_id) == []



def test_marks_on_bubbles_past_the_answer_key_are_ignored_and_not_padded_into_the_page(session: Session, personalized):
    """A short answer key ends the assessment before the printed page does: marks on the unused
    bubbles are disregarded, and the submission isn't padded with blank answers up to the page's end."""
    from app.models import Attempt, WorksheetPage

    worksheet, _ = personalized  # keyed questions 1-2
    session.add(WorksheetPage(worksheet_id=worksheet.worksheet_id, page_no=1, first_question_index=1, last_question_index=78))
    session.commit()
    result = _result(worksheet.worksheet_id)
    result = result.model_copy(update={"question_marks": [
        *result.question_marks,
        QuestionMark(question_index=3, marked_option="A", confidence=0.9),
        QuestionMark(question_index=4, marked_option="D", confidence=0.9),
    ]})
    try:
        handle_incoming_image(
            session, FakeVisionClient(result), FakeCommunicationClient(), "+911234567890", "/fake/path.jpg", "corr-personalized-6"
        )
        submission = session.exec(select(Submission).where(Submission.worksheet_id == worksheet.worksheet_id)).one()
        attempts = session.exec(select(Attempt).where(Attempt.submission_id == submission.submission_id)).all()
        assert len(attempts) == 2 and submission.score == 1
    finally:
        session.rollback()
        session.exec(delete(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet.worksheet_id))
        session.commit()
