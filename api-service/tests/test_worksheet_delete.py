"""delete_worksheets against the real dev DB (ids from a reserved high range, cleaned up after)."""

import random
from pathlib import Path

import pytest
from sqlalchemy import func
from sqlmodel import Session, delete, select

from app.db.session import engine
from app.domain.worksheet_delete import WorksheetDeleteError, delete_worksheets
from app.domain.worksheet_import import insert_worksheet
from app.generation.composition import compose_omr_worksheet, compose_worksheet
from app.models import (
    Attempt,
    OMRAnswerSet,
    ProcessingEvent,
    Question,
    QuestionOption,
    QuestionPaperVariant,
    Scan,
    ScanReview,
    StudentSkillMastery,
    Submission,
    Worksheet,
    WorksheetPage,
)
from tests.conftest import ENV_FROM_NUMBER

HOMEWORK_ID = 52_410_000  # far above real ids; see test_generation_service.py
OMR_ID = 52_410_001
TEST_IDS = [HOMEWORK_ID, OMR_ID]
TEST_TEMPLATE = "test_worksheet_delete"


@pytest.fixture
def session():
    with Session(engine) as s:
        yield s


def _wipe(session: Session) -> None:
    session.rollback()
    session.exec(delete(ScanReview).where(ScanReview.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(Scan).where(Scan.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(Attempt).where(Attempt.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(Submission).where(Submission.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(QuestionPaperVariant).where(QuestionPaperVariant.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(OMRAnswerSet).where(OMRAnswerSet.template_name == TEST_TEMPLATE))
    question_ids = list(session.exec(select(Question.question_id).where(Question.worksheet_id.in_(TEST_IDS))).all())
    if question_ids:
        session.exec(delete(QuestionOption).where(QuestionOption.question_id.in_(question_ids)))
    session.exec(delete(Question).where(Question.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(WorksheetPage).where(WorksheetPage.worksheet_id.in_(TEST_IDS)))
    session.exec(delete(Worksheet).where(Worksheet.worksheet_id.in_(TEST_IDS)))
    session.commit()


@pytest.fixture
def sheets(session):
    """A generated homework sheet and a generated 2-page OMR sheet, both unused."""
    _wipe(session)
    homework = compose_worksheet("homework", "A", "en", random.Random(1))
    insert_worksheet(session, homework, worksheet_id=HOMEWORK_ID, worksheet_category="homework", commit=False)
    insert_worksheet(session, compose_omr_worksheet(78), worksheet_id=OMR_ID, worksheet_category="omr",
                     template_name="basic_omr", commit=False)
    for worksheet_id in TEST_IDS:
        worksheet = session.get(Worksheet, worksheet_id)
        worksheet.worksheet_metadata = {"generator": {"version": 2}}
        session.add(worksheet)
    session.commit()
    yield
    _wipe(session)


def _row_counts(session: Session) -> dict[str, int]:
    question_ids = list(session.exec(select(Question.question_id).where(Question.worksheet_id.in_(TEST_IDS))).all())
    options = 0
    if question_ids:
        options = session.exec(select(func.count()).select_from(QuestionOption).where(QuestionOption.question_id.in_(question_ids))).one()
    return {
        "worksheets": len(session.exec(select(Worksheet).where(Worksheet.worksheet_id.in_(TEST_IDS))).all()),
        "questions": len(question_ids),
        "options": options,
        "pages": len(session.exec(select(WorksheetPage).where(WorksheetPage.worksheet_id.in_(TEST_IDS))).all()),
    }


def test_preview_reports_but_deletes_nothing(session, sheets):
    before = _row_counts(session)
    plan = delete_worksheets(session, TEST_IDS)
    assert not plan.deleted
    assert (plan.question_count, plan.option_count, plan.page_count) == (98, 392, 2)
    assert _row_counts(session) == before == {"worksheets": 2, "questions": 98, "options": 392, "pages": 2}


def test_execute_removes_the_worksheets_and_everything_under_them(session, sheets):
    plan = delete_worksheets(session, TEST_IDS, execute=True)
    assert plan.deleted and plan.worksheet_ids == TEST_IDS
    assert _row_counts(session) == {"worksheets": 0, "questions": 0, "options": 0, "pages": 0}
    # The ids are free again.
    insert_worksheet(session, compose_omr_worksheet(39), worksheet_id=HOMEWORK_ID, worksheet_category="omr",
                     template_name="basic_omr")
    assert session.get(Worksheet, HOMEWORK_ID).worksheet_category == "omr"


@pytest.mark.parametrize("usage", ["scan", "review"])
def test_a_used_worksheet_blocks_the_whole_batch(session, sheets, usage):
    if usage == "scan":
        session.add(Scan(correlation_id="corr-delete-test", worksheet_id=OMR_ID))
    else:
        session.add(ScanReview(worksheet_id=OMR_ID, correlation_id="corr-delete-test", error_reason="test"))
    session.commit()
    before = _row_counts(session)

    with pytest.raises(WorksheetDeleteError) as error:
        delete_worksheets(session, TEST_IDS, execute=True)
    assert str(OMR_ID) in str(error.value)
    assert ("received photo" if usage == "scan" else "failed-scan review") in str(error.value)
    assert "--delete-submissions" in str(error.value)
    assert _row_counts(session) == before  # the unused homework sheet in the batch is kept too


def test_worksheets_not_made_by_the_generator_need_the_override(session, sheets):
    worksheet = session.get(Worksheet, HOMEWORK_ID)
    worksheet.worksheet_metadata = {}
    session.add(worksheet)
    session.commit()

    with pytest.raises(WorksheetDeleteError, match="generate_worksheets.py"):
        delete_worksheets(session, TEST_IDS, execute=True)
    assert _row_counts(session)["worksheets"] == 2

    assert delete_worksheets(session, TEST_IDS, include_non_generated=True, execute=True).deleted
    assert _row_counts(session)["worksheets"] == 0


def test_a_missing_id_refuses_the_batch(session, sheets):
    with pytest.raises(WorksheetDeleteError, match="not in the database"):
        delete_worksheets(session, TEST_IDS + [OMR_ID + 1], execute=True)
    assert _row_counts(session)["worksheets"] == 2
    with pytest.raises(WorksheetDeleteError):
        delete_worksheets(session, [], execute=True)


def test_worksheet_specific_answer_keys_go_but_shared_code_keys_stay(session, sheets):
    question = session.exec(select(Question).where(Question.worksheet_id == OMR_ID)).first()
    session.add(QuestionPaperVariant(worksheet_id=OMR_ID, question_paper_code="F",
                                     question_id=question.question_id, correct_option_label="A"))
    session.add(OMRAnswerSet(template_name=TEST_TEMPLATE, question_paper_code="F", worksheet_id=OMR_ID,
                             answer_key_json={"1": "A"}))
    session.commit()
    shared_before = session.exec(select(func.count()).select_from(OMRAnswerSet).where(OMRAnswerSet.worksheet_id.is_(None))).one()

    plan = delete_worksheets(session, TEST_IDS, execute=True)
    assert (plan.variant_count, plan.answer_set_count) == (1, 1)
    assert session.exec(select(QuestionPaperVariant).where(QuestionPaperVariant.worksheet_id == OMR_ID)).all() == []
    assert session.exec(select(OMRAnswerSet).where(OMRAnswerSet.template_name == TEST_TEMPLATE)).all() == []
    shared_after = session.exec(select(func.count()).select_from(OMRAnswerSet).where(OMRAnswerSet.worksheet_id.is_(None))).one()
    assert shared_after == shared_before


# --- delete_submissions=True: sheets that were only ever test-scanned ------------------------
# scan_env (conftest) gives a worksheet + student and grades fake scans through the real
# handle_incoming_image, so these rows are exactly what a real WhatsApp submission leaves behind.


def _usage_counts(session: Session, worksheet_id: int, student_id: str) -> dict[str, int]:
    submission_ids = list(session.exec(select(Submission.submission_id).where(Submission.worksheet_id == worksheet_id)).all())
    events = 0
    if submission_ids:
        events = len(session.exec(select(ProcessingEvent).where(ProcessingEvent.submission_id.in_(submission_ids))).all())
    return {
        "worksheets": len(session.exec(select(Worksheet).where(Worksheet.worksheet_id == worksheet_id)).all()),
        "submissions": len(submission_ids),
        "attempts": len(session.exec(select(Attempt).where(Attempt.worksheet_id == worksheet_id)).all()),
        "scans": len(session.exec(select(Scan).where(Scan.worksheet_id == worksheet_id)).all()),
        "events": events,
        "mastery": len(session.exec(select(StudentSkillMastery).where(StudentSkillMastery.student_id == student_id)).all()),
    }


def test_test_submissions_block_deletion_unless_asked_for(session, scan_env):
    worksheet_id, student_id = scan_env.worksheet.worksheet_id, scan_env.student.student_id
    scan_env.run_scan({1: "A", 2: "B", 3: "A", 4: "A"})
    before = _usage_counts(session, worksheet_id, student_id)
    assert before["submissions"] == 1 and before["attempts"] == 4 and before["scans"] == 1 and before["mastery"] == 1

    with pytest.raises(WorksheetDeleteError, match="--delete-submissions"):
        delete_worksheets(session, [worksheet_id], include_non_generated=True, execute=True)
    assert _usage_counts(session, worksheet_id, student_id) == before

    # Preview with the flag: reports whose work it is, deletes nothing.
    plan = delete_worksheets(session, [worksheet_id], include_non_generated=True, delete_submissions=True)
    assert (plan.submission_count, plan.attempt_count, plan.scan_count) == (1, 4, 1)
    assert [(s.student_id, s.student_name, s.submission_count) for s in plan.students] == [(student_id, "Corrections Test", 1)]
    assert not plan.deleted and _usage_counts(session, worksheet_id, student_id) == before


def test_delete_submissions_removes_the_sheet_and_all_student_work_on_it(session, scan_env):
    worksheet_id, student_id = scan_env.worksheet.worksheet_id, scan_env.student.student_id
    scan_env.run_scan({1: "A", 2: "B", 3: "A", 4: "A"})
    scan_env.run_scan({1: "A", 2: "A", 3: "A", 4: "A"})  # a rescan of the same sheet
    scan_env.run_failed_scan()  # a photo that vision couldn't read: no worksheet id, must survive
    stored = [p for p in scan_env.storage.rglob("*") if p.is_file()]
    doomed = [p for p in stored if "crt-" in p.name and not p.name.startswith(f"crt-{worksheet_id}-3")]
    assert len(doomed) >= 4  # 2 uploads + 2 dewarped (+ checked images)

    plan = delete_worksheets(session, [worksheet_id], include_non_generated=True, delete_submissions=True, execute=True)

    assert plan.deleted and plan.scan_count == 2 and plan.mastery_recalculated == 1
    assert _usage_counts(session, worksheet_id, student_id) == {
        "worksheets": 0, "submissions": 0, "attempts": 0, "scans": 0, "events": 0, "mastery": 0,
    }
    assert session.exec(select(Question).where(Question.worksheet_id == worksheet_id)).all() == []
    # The images of the deleted scans are gone; the unrelated failed scan's photo is kept.
    assert plan.files_removed >= 4 and not any(p.exists() for p in doomed)
    survivors = session.exec(select(Scan).where(Scan.from_number == ENV_FROM_NUMBER)).all()
    assert len(survivors) == 1 and survivors[0].worksheet_id is None and Path(survivors[0].upload_path).exists()


def test_mastery_is_recalculated_from_the_attempts_that_remain(session, scan_env, sheets):
    """The student has real work on one sheet (3 of 4 right on skill 1A) and a test submission on
    a generated sheet that got one 1A question wrong. Deleting the generated sheet must take the
    mastery score back to what the real work alone gives."""
    student_id = scan_env.student.student_id
    scan_env.run_scan({1: "A", 2: "B", 3: "A", 4: "A"})

    question = session.exec(select(Question).where(Question.worksheet_id == HOMEWORK_ID, Question.skill_code == "1A")).first()
    submission = Submission(student_id=student_id, worksheet_id=HOMEWORK_ID, worksheet_category="homework")
    session.add(submission)
    session.flush()
    session.add(Attempt(student_id=student_id, submission_id=submission.submission_id, question_id=question.question_id,
                        worksheet_id=HOMEWORK_ID, is_correct=False, skill_code="1A"))
    mastery = session.get(StudentSkillMastery, (student_id, "1A"))
    assert mastery.mastery_score == pytest.approx(0.75)
    mastery.mastery_score = 0.6  # what grading that test submission would have made it: 3 of 5
    session.add(mastery)
    session.commit()

    plan = delete_worksheets(session, [HOMEWORK_ID], delete_submissions=True, execute=True)

    assert plan.deleted and plan.submission_count == 1 and plan.attempt_count == 1
    session.expire_all()
    assert session.get(StudentSkillMastery, (student_id, "1A")).mastery_score == pytest.approx(0.75)
    # The real sheet and its submission are untouched.
    kept = scan_env.worksheet.worksheet_id
    assert len(session.exec(select(Submission).where(Submission.worksheet_id == kept)).all()) == 1
    assert len(session.exec(select(Attempt).where(Attempt.worksheet_id == kept)).all()) == 4
