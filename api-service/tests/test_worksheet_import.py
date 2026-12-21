import pytest
from sqlmodel import Session, delete, select

from app.db.session import engine
from app.domain.errors import InvalidSubmissionDataError
from app.domain.worksheet_import import (
    infer_worksheet_category,
    insert_question_paper_variant,
    insert_worksheet,
    next_student_id,
    parse_generated_filename,
    seed_skills,
    set_worksheet_answer_key,
    upsert_school,
    upsert_student,
    worksheet_exists,
)
from app.models import Question, QuestionOption, School, Skill, Student, Worksheet
from app.models.worksheet import QuestionPaperVariant, WorksheetPage, WorksheetTemplate


@pytest.fixture
def session():
    with Session(engine) as s:
        yield s


def _cleanup_worksheet(session: Session, worksheet_id: int) -> None:
    session.exec(delete(QuestionPaperVariant).where(QuestionPaperVariant.worksheet_id == worksheet_id))
    session.exec(delete(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet_id))
    for question in session.exec(select(Question).where(Question.worksheet_id == worksheet_id)).all():
        session.exec(delete(QuestionOption).where(QuestionOption.question_id == question.question_id))
    session.exec(delete(Question).where(Question.worksheet_id == worksheet_id))
    session.exec(delete(Worksheet).where(Worksheet.worksheet_id == worksheet_id))
    session.commit()


WORKSHEET_JSON = {
    "title": "Test Worksheet",
    "level": "A",
    "language": "en",
    "worksheet_category": "homework",
    "questions": [
        {
            "index": 1,
            "question_text": "2 + 2",
            "skill_code": "WI1",
            "options": ["3", "4", "5", "6"],
            "correct_option": "B",
        },
        {
            "index": 2,
            "question_text": "5 - 2",
            "skill_code": "WI1",
            "options": ["2", "3", "4", "5"],
            "correct_option": "B",
        },
    ],
}


def test_parse_generated_filename_id_and_language():
    details = parse_generated_filename("1000_mr.json")
    assert details["worksheet_id"] == 1000
    assert details["language"] == "mr"


def test_parse_generated_filename_rejects_unsupported_name():
    with pytest.raises(ValueError):
        parse_generated_filename("not-a-worksheet.txt")


def test_infer_worksheet_category_prefers_payload_value():
    assert infer_worksheet_category({"worksheet_category": "homework"}) == "homework"


def test_infer_worksheet_category_falls_back_to_filename():
    assert infer_worksheet_category({}, filename="8001_en_practice.json") == "practice"


def test_infer_worksheet_category_defaults_to_practice():
    assert infer_worksheet_category({}) == "practice"


def test_insert_worksheet_requires_questions(session: Session):
    with pytest.raises(InvalidSubmissionDataError):
        insert_worksheet(session, {"questions": []})


def test_insert_worksheet_auto_id_creates_questions_and_options(session: Session):
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="homework")
    worksheet_id = result["worksheet_id"]
    try:
        assert worksheet_id is not None
        assert len(result["question_ids"]) == 2
        assert worksheet_exists(session, worksheet_id)

        worksheet = session.get(Worksheet, worksheet_id)
        assert worksheet.worksheet_category == "homework"
        assert worksheet.max_score == 2
        assert worksheet.lang == "en"

        first_question = session.get(Question, result["question_ids"][0])
        assert first_question.index == 1
        assert first_question.skill_code == "WI1"

        options = session.exec(select(QuestionOption).where(QuestionOption.question_id == first_question.question_id)).all()
        assert {o.option_label for o in options} == {"A", "B", "C", "D"}
        correct = [o for o in options if o.is_correct]
        assert len(correct) == 1
        assert correct[0].option_label == "B"
    finally:
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_worksheet_explicit_id_is_respected(session: Session):
    explicit_id = 900123
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_id=explicit_id, worksheet_category="homework")
    try:
        assert result["worksheet_id"] == explicit_id
    finally:
        _cleanup_worksheet(session, explicit_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_worksheet_infers_category_when_omitted(session: Session):
    payload = dict(WORKSHEET_JSON)
    payload["worksheet_category"] = "practice"
    result = insert_worksheet(session, payload)
    worksheet_id = result["worksheet_id"]
    try:
        worksheet = session.get(Worksheet, worksheet_id)
        assert worksheet.worksheet_category == "practice"
    finally:
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def _omr_question(index: int) -> dict:
    return {
        "index": index,
        "question_text": f"Q{index}",
        "skill_code": "omr",
        "options": ["1", "2", "3", "4"],
        "correct_option": "A",
    }


def test_insert_worksheet_multi_page_basic_omr_creates_worksheet_pages(session: Session):
    """A basic_omr worksheet with 78 questions (2 pages of 39) must get page_count=2 and two
    WorksheetPage rows -- this is the exact gap that let submission_merge.py's page-aware
    rescan behavior silently never trigger for any real worksheet.
    """
    payload = {
        "title": "78-question OMR",
        "language": "en",
        "worksheet_category": "omr",
        "questions": [_omr_question(i) for i in range(1, 79)],
    }
    result = insert_worksheet(session, payload, worksheet_category="omr")
    worksheet_id = result["worksheet_id"]
    try:
        worksheet = session.get(Worksheet, worksheet_id)
        assert worksheet.page_count == 2
        assert worksheet.template_id is not None
        template = session.get(WorksheetTemplate, worksheet.template_id)
        assert template.name == "basic_omr"

        pages = session.exec(
            select(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet_id).order_by(WorksheetPage.page_no)
        ).all()
        assert [(p.page_no, p.first_question_index, p.last_question_index) for p in pages] == [
            (1, 1, 39),
            (2, 40, 78),
        ]
    finally:
        _cleanup_worksheet(session, worksheet_id)


def test_insert_worksheet_single_page_no_worksheet_pages(session: Session):
    """Regression guard: a single-page worksheet (well under its template's questions-per-page)
    must not get any WorksheetPage rows -- resolve_page_range() returning None for it is the
    intended single-page behavior, not a gap.
    """
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="homework")
    worksheet_id = result["worksheet_id"]
    try:
        worksheet = session.get(Worksheet, worksheet_id)
        assert worksheet.page_count == 1
        pages = session.exec(select(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet_id)).all()
        assert pages == []
    finally:
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_worksheet_unregistered_template_raises(session: Session):
    with pytest.raises(ValueError, match="Unregistered template_name"):
        insert_worksheet(session, WORKSHEET_JSON, worksheet_category="homework", template_name="not_a_real_template")


def test_insert_worksheet_reuses_worksheet_template_row(session: Session):
    """Two worksheets using the same template must share one WorksheetTemplate row, not create
    a duplicate -- WorksheetTemplate.name is unique.
    """
    result1 = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="homework")
    worksheet_id1 = result1["worksheet_id"]
    payload2 = {**WORKSHEET_JSON, "title": "Second worksheet"}
    result2 = insert_worksheet(session, payload2, worksheet_category="homework")
    worksheet_id2 = result2["worksheet_id"]
    try:
        w1 = session.get(Worksheet, worksheet_id1)
        w2 = session.get(Worksheet, worksheet_id2)
        assert w1.template_id == w2.template_id
        matching = session.exec(select(WorksheetTemplate).where(WorksheetTemplate.name == "regular")).all()
        assert len(matching) == 1
    finally:
        _cleanup_worksheet(session, worksheet_id1)
        _cleanup_worksheet(session, worksheet_id2)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_question_paper_variant_overrides_canonical_answer(session: Session):
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="omr")
    worksheet_id = result["worksheet_id"]
    try:
        variant_ids = insert_question_paper_variant(session, worksheet_id, "b", ["C", "D"])
        assert len(variant_ids) == 2

        variants = session.exec(
            select(QuestionPaperVariant).where(
                QuestionPaperVariant.worksheet_id == worksheet_id, QuestionPaperVariant.question_paper_code == "B"
            )
        ).all()
        by_label = sorted(v.correct_option_label for v in variants)
        assert by_label == ["C", "D"]
    finally:
        session.exec(delete(QuestionPaperVariant).where(QuestionPaperVariant.worksheet_id == worksheet_id))
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_question_paper_variant_rejects_invalid_code(session: Session):
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="omr")
    worksheet_id = result["worksheet_id"]
    try:
        with pytest.raises(ValueError):
            insert_question_paper_variant(session, worksheet_id, "Z", ["A", "B"])
    finally:
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_insert_question_paper_variant_rejects_length_mismatch(session: Session):
    result = insert_worksheet(session, WORKSHEET_JSON, worksheet_category="omr")
    worksheet_id = result["worksheet_id"]
    try:
        with pytest.raises(InvalidSubmissionDataError):
            insert_question_paper_variant(session, worksheet_id, "A", ["A"])
    finally:
        _cleanup_worksheet(session, worksheet_id)
        session.exec(delete(Skill).where(Skill.skill_code == "WI1"))
        session.commit()


def test_seed_skills_is_idempotent_and_covers_known_codes(session: Session, tmp_path):
    skills_file = tmp_path / "skills.json"
    skills_file.write_text(
        '[{"code": "SEEDTEST", "skill": "Seed Test Skill", "difficulty_level": "1"}]',
        encoding="utf-8",
    )
    try:
        count = seed_skills(session, skills_path=skills_file)
        assert count == 1
        skill = session.get(Skill, "SEEDTEST")
        assert skill.skill_name == "Seed Test Skill"

        # Re-seeding with an updated name updates the existing row rather than duplicating it.
        skills_file.write_text(
            '[{"code": "SEEDTEST", "skill": "Updated Name", "difficulty_level": "2"}]',
            encoding="utf-8",
        )
        seed_skills(session, skills_path=skills_file)
        session.refresh(skill)
        assert skill.skill_name == "Updated Name"
        assert skill.skill_level == "2"
    finally:
        session.exec(delete(Skill).where(Skill.skill_code == "SEEDTEST"))
        session.commit()


def test_upsert_school_and_student_and_next_id(session: Session):
    school = upsert_school(session, "WITEST", "Worksheet Import Test School")
    session.commit()
    try:
        assert school.school_code == "WITEST"

        first_id = next_student_id(session)
        student = upsert_student(session, first_id, "Test Student One", "WITEST")
        session.commit()

        second_id = next_student_id(session)
        assert int(second_id) == int(first_id) + 1

        # upsert is idempotent: re-inserting the same id returns the existing row, not a duplicate.
        same_student = upsert_student(session, first_id, "Ignored Name", "WITEST")
        session.commit()
        assert same_student.student_id == student.student_id
        assert same_student.student_name == "Test Student One"
    finally:
        session.exec(delete(Student).where(Student.student_school_code == "WITEST"))
        session.exec(delete(School).where(School.school_code == "WITEST"))
        session.commit()


def test_set_worksheet_answer_key_replaces_the_correct_option_per_question(session: Session):
    from app.generation.composition import compose_omr_worksheet

    worksheet_id = insert_worksheet(session, compose_omr_worksheet(4), worksheet_id=None, worksheet_category="omr")["worksheet_id"]
    try:
        assert set_worksheet_answer_key(session, worksheet_id, ["a", "B", "C", "D"]) == 4
        session.commit()
        from app.domain.grading import resolve_answer_key

        assert resolve_answer_key(session, worksheet_id) == {1: "A", 2: "B", 3: "C", 4: "D"}

        set_worksheet_answer_key(session, worksheet_id, ["D", "D", "D", "D"])  # replaces, never accumulates
        session.commit()
        assert set(resolve_answer_key(session, worksheet_id).values()) == {"D"}

        with pytest.raises(ValueError, match="4 question"):
            set_worksheet_answer_key(session, worksheet_id, ["A"])
        with pytest.raises(ValueError, match="A-D"):
            set_worksheet_answer_key(session, worksheet_id, ["A", "B", "C", "E"])
    finally:
        session.rollback()
        _cleanup_worksheet(session, worksheet_id)
