"""generate_personalized_worksheets / reprint, against the real dev DB (own school, students and
batches, cleaned up after each test)."""

import pypdfium2 as pdfium
import pytest
from sqlmodel import Session, delete, select

from app.db.session import engine
from app.domain.grading import resolve_answer_key
from app.generation.service import GenerationError, generate_personalized_worksheets, render_existing, set_batch_answer_key
from app.models import Question, QuestionOption, School, Student, Worksheet, WorksheetBatch, WorksheetPage

SCHOOL = "GPZ"
STUDENTS = {"GPZ-1": "Asha Patil", "GPZ-2": "Bhavesh Rao", "GPZ-3": "Chitra Joshi"}
KEY = ["A", "B", "C", "D"] * 2


@pytest.fixture
def session():
    with Session(engine) as s:
        yield s


@pytest.fixture
def env(session):
    session.add(School(school_code=SCHOOL, school_name="ZP School Vadgaon"))
    session.flush()
    for student_id, name in STUDENTS.items():
        session.add(Student(
            student_id=student_id, student_name=name, student_school_code=SCHOOL if student_id != "GPZ-3" else None,
        ))
    session.commit()
    yield session
    session.rollback()
    ids = list(session.exec(select(Worksheet.worksheet_id).where(Worksheet.student_id.in_(list(STUDENTS)))).all())
    for worksheet_id in ids:
        session.exec(delete(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet_id))
        for question in session.exec(select(Question).where(Question.worksheet_id == worksheet_id)).all():
            session.exec(delete(QuestionOption).where(QuestionOption.question_id == question.question_id))
        session.exec(delete(Question).where(Question.worksheet_id == worksheet_id))
        session.exec(delete(Worksheet).where(Worksheet.worksheet_id == worksheet_id))
    session.exec(delete(WorksheetBatch).where(WorksheetBatch.name.like("gpz-%")))
    session.exec(delete(Student).where(Student.student_id.in_(list(STUDENTS))))
    session.exec(delete(School).where(School.school_code == SCHOOL))
    session.commit()


def _omr(session, tmp_path, ids, **overrides):
    kwargs = dict(
        batch_name="gpz-omr", project_code="paperplus", student_ids=ids, worksheet_type="omr", language="en",
        output_dir=tmp_path, omr_question_count=8, answer_key=KEY,
    )
    kwargs.update(overrides)
    return generate_personalized_worksheets(session, **kwargs)


def _text(pdf_bytes: bytes) -> str:
    return "".join(page.get_textpage().get_text_range() for page in pdfium.PdfDocument(pdf_bytes))


def test_omr_batch_links_each_sheet_to_its_student_and_stores_the_key(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1", "GPZ-2"])

    assert len(result.worksheets) == 2 and result.batch_id
    batch = env.get(WorksheetBatch, result.batch_id)
    assert (batch.name, batch.worksheet_type, batch.project_code) == ("gpz-omr", "omr", "paperplus")
    sheets = env.exec(select(Worksheet).where(Worksheet.batch_id == result.batch_id).order_by(Worksheet.student_id)).all()
    assert [w.student_id for w in sheets] == ["GPZ-1", "GPZ-2"]
    for sheet in sheets:
        assert sheet.worksheet_category == "omr"
        # No printed code, so grading must resolve the key from the worksheet itself.
        assert list(resolve_answer_key(env, sheet.worksheet_id, "").values()) == KEY
    # Distinct worksheet ids: the id is what identifies the student on a scan.
    assert len({w.worksheet_id for w in sheets}) == 2


def test_printed_name_and_school_come_from_the_student_rows(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1", "GPZ-3"])
    by_student = {w.student_id: w.worksheet_id for w in env.exec(select(Worksheet).where(Worksheet.batch_id == result.batch_id)).all()}
    texts = {item.worksheet_id: _text(item.pdfs[0]) for item in result.worksheets}

    assert "Asha Patil" in texts[by_student["GPZ-1"]] and "ZP School Vadgaon" in texts[by_student["GPZ-1"]]
    assert "Chitra Joshi" in texts[by_student["GPZ-3"]]  # no school: blank, not an error


def test_rerunning_a_batch_only_adds_missing_students(env, tmp_path):
    first = _omr(env, tmp_path, ["GPZ-1"])
    second = _omr(env, tmp_path, ["GPZ-1", "GPZ-2"], answer_key=None)  # key only matters for new content

    assert second.batch_id == first.batch_id
    assert second.skipped_student_ids == ["GPZ-1"]
    assert len(second.worksheets) == 1
    assert env.exec(select(Worksheet).where(Worksheet.batch_id == first.batch_id)).all().__len__() == 2

    with pytest.raises(GenerationError, match="already has a worksheet"):
        _omr(env, tmp_path, ["GPZ-1", "GPZ-2"])


def test_a_batch_name_cannot_be_reused_with_different_settings(env, tmp_path):
    _omr(env, tmp_path, ["GPZ-1"])
    with pytest.raises(GenerationError, match="different settings"):
        _omr(env, tmp_path, ["GPZ-2"], omr_question_count=16, answer_key=["A"] * 16)


def _homework(session, tmp_path, ids, **overrides):
    kwargs = dict(
        batch_name="gpz-homework", project_code="paperplus", student_ids=ids, worksheet_type="homework",
        language="en", output_dir=tmp_path,
    )
    kwargs.update(overrides)
    return generate_personalized_worksheets(session, **kwargs)


def _set_levels(session, **levels):
    for student_id, level in levels.items():
        student = session.get(Student, student_id.replace("_", "-"))
        student.current_level = level
        session.add(student)
    session.commit()


def test_homework_gives_each_student_their_own_questions_at_their_own_level(env, tmp_path):
    _set_levels(env, GPZ_1="A", GPZ_2="A", GPZ_3="C")
    result = _homework(env, tmp_path, ["GPZ-1", "GPZ-2", "GPZ-3"])

    sheets = {w.student_id: w for w in env.exec(select(Worksheet).where(Worksheet.batch_id == result.batch_id)).all()}
    assert [sheets[s].worksheet_json["level"] for s in ("GPZ-1", "GPZ-2", "GPZ-3")] == ["A", "A", "C"]
    # Two students at the same level still get different sheets.
    assert sheets["GPZ-1"].worksheet_json != sheets["GPZ-2"].worksheet_json
    for sheet in sheets.values():
        assert len(resolve_answer_key(env, sheet.worksheet_id)) == 20
        assert "seed" in sheet.worksheet_metadata["generator"]
    assert not hasattr(env.get(WorksheetBatch, result.batch_id), "content_mode")


def test_homework_refuses_students_with_no_level_and_writes_nothing(env, tmp_path):
    _set_levels(env, GPZ_1="B")  # GPZ-2 has none
    with pytest.raises(GenerationError, match=r"no current level.*GPZ-2"):
        _homework(env, tmp_path, ["GPZ-1", "GPZ-2"])
    assert env.exec(select(Worksheet).where(Worksheet.student_id.in_(list(STUDENTS)))).all() == []
    assert list(tmp_path.rglob("*.pdf")) == []


def test_a_homework_top_up_gives_the_late_joiner_their_own_sheet(env, tmp_path):
    _set_levels(env, GPZ_1="A", GPZ_2="A")
    first = _homework(env, tmp_path, ["GPZ-1"])
    second = _homework(env, tmp_path, ["GPZ-1", "GPZ-2"])

    assert second.batch_id == first.batch_id and second.skipped_student_ids == ["GPZ-1"]
    assert len(second.worksheets) == 1
    assert env.get(Worksheet, second.worksheets[0].worksheet_id).student_id == "GPZ-2"


def test_practice_worksheets_cannot_be_personalized(env, tmp_path):
    with pytest.raises(GenerationError, match="homework or omr"):
        _homework(env, tmp_path, ["GPZ-1"], worksheet_type="practice")


def test_set_batch_answer_key_updates_every_sheet_and_the_batch_copy(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1", "GPZ-2"], answer_key=None)
    assert set_batch_answer_key(env, result.batch_id, ["d", "C", "B"]) == 2
    env.commit()

    for sheet in env.exec(select(Worksheet).where(Worksheet.batch_id == result.batch_id)).all():
        assert sheet.max_score == 3 and sheet.total_question_count == 8
        assert list(resolve_answer_key(env, sheet.worksheet_id, "").values()) == ["D", "C", "B"]
    assert env.get(WorksheetBatch, result.batch_id).params["answer_key"] == ["D", "C", "B"]

    # A top-up now continues with the new key, not the stale one.
    later = _omr(env, tmp_path, ["GPZ-1", "GPZ-2", "GPZ-3"], answer_key=None)
    (new_sheet,) = [env.get(Worksheet, w.worksheet_id) for w in later.worksheets]
    assert list(resolve_answer_key(env, new_sheet.worksheet_id, "").values()) == ["D", "C", "B"]

    with pytest.raises(GenerationError, match="have 8 questions"):
        set_batch_answer_key(env, result.batch_id, ["A"] * 9)


def test_reprint_keeps_the_worksheet_id_and_shows_the_current_name(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1"])
    worksheet_id = result.worksheets[0].worksheet_id

    student = env.get(Student, "GPZ-1")
    student.student_name = "Asha Patil-Kulkarni"
    env.add(student)
    env.commit()
    reprint = render_existing(env, [worksheet_id], tmp_path / "reprint")

    assert [w.worksheet_id for w in reprint.worksheets] == [worksheet_id]
    assert "Asha Patil-Kulkarni" in _text(reprint.worksheets[0].pdfs[0])
    assert env.get(Worksheet, worksheet_id).student_id == "GPZ-1"


def test_merge_writes_one_print_file_per_school(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1", "GPZ-2", "GPZ-3"], merge=True)
    names = sorted(path.name for path in result.merged_paths)
    assert names == ["gpz-omr_GPZ_print.pdf", "gpz-omr_no-school_print.pdf"]
    pages = {path.name: len(pdfium.PdfDocument(str(path))) for path in result.merged_paths}
    assert pages["gpz-omr_GPZ_print.pdf"] == 2  # two students, one page each (8 questions)
    assert pages["gpz-omr_no-school_print.pdf"] == 1


def test_refuses_bad_requests_without_writing_anything(env, tmp_path):
    with pytest.raises(GenerationError, match="not in the database"):
        _omr(env, tmp_path, ["GPZ-1", "NOPE"])
    with pytest.raises(GenerationError, match="not in project"):
        _omr(env, tmp_path, ["GPZ-1"], project_code="navodaya")
    with pytest.raises(GenerationError, match="at most 8 questions"):
        _omr(env, tmp_path, ["GPZ-1"], answer_key=["A"] * 9)
    with pytest.raises(GenerationError, match="empty"):
        _omr(env, tmp_path, ["GPZ-1"], answer_key=[])
    with pytest.raises(GenerationError, match="duplicates"):
        _omr(env, tmp_path, ["GPZ-1", "GPZ-1"])
    assert env.exec(select(Worksheet).where(Worksheet.student_id.in_(list(STUDENTS)))).all() == []
    assert list(tmp_path.rglob("*.pdf")) == []


def test_dry_run_rolls_everything_back(env, tmp_path):
    result = _omr(env, tmp_path, ["GPZ-1"], dry_run=True)
    assert len(result.worksheets) == 1
    assert env.exec(select(Worksheet).where(Worksheet.student_id == "GPZ-1")).all() == []
    assert env.exec(select(WorksheetBatch).where(WorksheetBatch.name == "gpz-omr")).all() == []
    assert list(tmp_path.rglob("*.pdf")) == []


def test_a_shorter_answer_key_ends_the_assessment_early_but_prints_the_full_sheet(env, tmp_path):
    short_key = ["B", "C", "D"]  # the sheet has 8 questions
    result = _omr(env, tmp_path, ["GPZ-1", "GPZ-2"], answer_key=short_key)

    sheets = env.exec(select(Worksheet).where(Worksheet.batch_id == result.batch_id)).all()
    for sheet in sheets:
        assert sheet.total_question_count == 8 and sheet.max_score == 3
        assert list(resolve_answer_key(env, sheet.worksheet_id, "").values()) == short_key  # only 3 are keyed
    assert env.get(WorksheetBatch, result.batch_id).params["answer_key"] == short_key


def test_topping_up_a_batch_reuses_its_key_and_refuses_a_different_one(env, tmp_path):
    first = _omr(env, tmp_path, ["GPZ-1"], answer_key=["A", "B", "C"])
    second = _omr(env, tmp_path, ["GPZ-1", "GPZ-2"], answer_key=None, omr_question_count=78)

    assert second.batch_id == first.batch_id
    (new_sheet,) = [w for w in env.exec(select(Worksheet).where(Worksheet.batch_id == first.batch_id)).all() if w.student_id == "GPZ-2"]
    assert new_sheet.total_question_count == 8 and new_sheet.max_score == 3  # the batch's size and key, not the 78 default
    assert list(resolve_answer_key(env, new_sheet.worksheet_id, "").values()) == ["A", "B", "C"]
    with pytest.raises(GenerationError, match="different settings"):
        _omr(env, tmp_path, ["GPZ-3"], answer_key=["A", "B"])
