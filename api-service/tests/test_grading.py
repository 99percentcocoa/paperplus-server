from app.domain.grading import grade_marks
from shared.contracts import QuestionMark


def test_grade_marks_computes_score_and_payload():
    answer_key = {1: "A", 2: "B", 3: "C"}
    marks = [
        QuestionMark(question_index=1, marked_option="A", confidence=0.9),  # correct
        QuestionMark(question_index=2, marked_option="C", confidence=0.9),  # incorrect
        QuestionMark(question_index=3, marked_option=None, confidence=0.0),  # unanswered
    ]

    payload, score = grade_marks(marks, answer_key)

    assert score == 1
    assert payload == [
        {"question_index": 1, "selected_option": "A", "is_correct": True},
        {"question_index": 2, "selected_option": "C", "is_correct": False},
        {"question_index": 3, "selected_option": "", "is_correct": False},
    ]


def test_grade_marks_missing_answer_key_entry_is_incorrect():
    payload, score = grade_marks([QuestionMark(question_index=5, marked_option="A", confidence=0.9)], {})
    assert score == 0
    assert payload[0]["is_correct"] is False


def test_grade_marks_disregards_marks_past_the_last_keyed_question():
    """An OMR sheet prints a full grid of bubbles but its key may be shorter: marks past the key
    aren't graded, counted or returned."""
    marks = [QuestionMark(question_index=i, marked_option="A", confidence=0.9) for i in (1, 2, 3, 4)]

    answers, score = grade_marks(marks, {1: "A", 2: "B"})

    assert [a["question_index"] for a in answers] == [1, 2]
    assert score == 1


def test_grade_marks_still_counts_an_unkeyed_question_inside_the_key_as_wrong():
    marks = [QuestionMark(question_index=i, marked_option="A", confidence=0.9) for i in (1, 2, 3)]
    answers, score = grade_marks(marks, {1: "A", 3: "A"})  # question 2 has no key
    assert [(a["question_index"], a["is_correct"]) for a in answers] == [(1, True), (2, False), (3, True)]
