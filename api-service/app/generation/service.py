"""Worksheet generation end to end: compose -> insert -> render -> write -> commit.

The worksheet row is inserted *before* its PDF is rendered, so the PDF's row tags always carry
the id the database actually holds (the old generator printed a placeholder id 0 unless an id was
passed, and inserting the JSON was a separate, forgettable step). The batch is committed only
after every PDF has rendered and been written; on any failure the DB is rolled back and the
files written so far are deleted, so a worksheet never exists only on paper or only in the DB.

Each worksheet gets its own seed (batch seed + position), stored in worksheet_metadata, so any
single worksheet can be regenerated identically. Reprints don't need it: render_existing()
renders straight from the stored worksheet_json.
"""

import copy
import logging
import random
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
from sqlmodel import Session, select

from app.domain.worksheet_import import insert_worksheet, set_worksheet_answer_key
from app.generation.composition import compose_omr_worksheet, compose_worksheet
from app.generation.render import SheetOwner, is_personalized, page_specs, render_worksheet_pdfs
from app.models import School, Skill, Student, Worksheet, WorksheetBatch, WorksheetPage, WorksheetTemplate
from shared.row_tags import MAX_WORKSHEET_ID
from shared.worksheet_templates import PERSONALIZED_TEMPLATE, QUESTIONS_PER_PAGE

logger = logging.getLogger(__name__)

# Bump when a change would make the same seed produce a different worksheet.
#   1: port of the pre-v2 generator (identical output for the same seed).
#   2: no repeated question within a worksheet (composition._draw_unseen_question).
GENERATOR_VERSION = 2
WORKSHEET_TYPES = ("homework", "practice", "omr")
DEFAULT_OMR_QUESTION_COUNT = 2 * QUESTIONS_PER_PAGE["basic_omr"]


class GenerationError(Exception):
    """A batch was refused before anything was written."""


@dataclass
class RenderedWorksheet:
    worksheet_id: int
    pdfs: list[bytes]
    pdf_paths: list[Path] = field(default_factory=list)


@dataclass
class GenerationResult:
    worksheets: list[RenderedWorksheet]
    batch_seed: int | None
    merged_path: Path | None = None


def _template_name(worksheet_type: str) -> str:
    return "basic_omr" if worksheet_type == "omr" else "regular"


def _pdf_filename(worksheet_id: int, worksheet_json: dict, page_no: int, page_count: int) -> str:
    """Same naming as the old generator: <id>_<lang>_<type>_<LEVEL>[_page<n>].pdf."""
    language = worksheet_json.get("language") or "en"
    category = worksheet_json.get("worksheet_category") or "practice"
    level = "BASIC_OMR" if category == "omr" else str(worksheet_json.get("level") or "").upper()
    page_suffix = f"_page{page_no}" if page_count > 1 else ""
    return f"{worksheet_id}_{language}_{category}_{level}{page_suffix}.pdf"


def _check_ids_free(session: Session, start_id: int, count: int) -> None:
    ids = list(range(start_id, start_id + count))
    if start_id < 0 or ids[-1] > MAX_WORKSHEET_ID:
        raise GenerationError(f"Worksheet ids must be between 0 and {MAX_WORKSHEET_ID} (what the row tags can encode).")
    taken = session.exec(select(Worksheet.worksheet_id).where(Worksheet.worksheet_id.in_(ids))).all()
    if taken:
        raise GenerationError(
            f"Worksheet id(s) already exist, nothing generated: {sorted(taken)}. "
            "Pick a free --start-id, or reprint existing sheets with render_worksheet_pdf.py."
        )


def _check_skills_seeded(session: Session, worksheets: list[dict]) -> None:
    """insert_worksheet would silently create placeholder skills for unknown codes; generated
    sheets must only use real catalog skills, so refuse instead."""
    needed = {q["skill_code"] for sheet in worksheets for q in sheet["questions"] if q.get("skill_code")}
    if not needed:
        return
    known = set(session.exec(select(Skill.skill_code).where(Skill.skill_code.in_(sorted(needed)))).all())
    missing = sorted(needed - known)
    if missing:
        raise GenerationError(f"Skills missing from the database: {missing}. Run scripts/seed_skills.py first.")


def _write_merged(pdf_pages: list[bytes], path: Path) -> None:
    merged = pdfium.PdfDocument.new()
    for pdf_bytes in pdf_pages:
        source = pdfium.PdfDocument(pdf_bytes)
        merged.import_pages(source)
    merged.save(str(path))


def _write_outputs(rendered: list[RenderedWorksheet], worksheet_jsons: list[dict], output_dir: Path,
                   merge_name: str | None, written: list[Path]) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for item, worksheet_json in zip(rendered, worksheet_jsons):
        for page_no, pdf_bytes in enumerate(item.pdfs, start=1):
            path = output_dir / _pdf_filename(item.worksheet_id, worksheet_json, page_no, len(item.pdfs))
            path.write_bytes(pdf_bytes)
            written.append(path)
            item.pdf_paths.append(path)
    if merge_name is None:
        return None
    merged_path = output_dir / merge_name
    _write_merged([pdf for item in rendered for pdf in item.pdfs], merged_path)
    written.append(merged_path)
    return merged_path


def _merge_name(rendered: list[RenderedWorksheet], worksheet_json: dict) -> str:
    first, last = rendered[0].worksheet_id, rendered[-1].worksheet_id
    language = worksheet_json.get("language") or "en"
    category = worksheet_json.get("worksheet_category") or "practice"
    level = "BASIC_OMR" if category == "omr" else str(worksheet_json.get("level") or "").upper()
    return f"{first}to{last}_{language}_{category}_{level}_print.pdf"


def _render_inserted(
    session: Session, worksheet_id: int, worksheet_json: dict, template_name: str, owner: SheetOwner | None = None
) -> list[bytes]:
    pages = session.exec(select(WorksheetPage).where(WorksheetPage.worksheet_id == worksheet_id)).all()
    specs = page_specs(template_name, len(worksheet_json["questions"]), pages)
    return render_worksheet_pdfs(worksheet_id, worksheet_json, template_name, specs, owner)


def sheet_owner(session: Session, student_id: str) -> SheetOwner:
    """Name and school as they are in the DB right now. A student with no school prints a blank one."""
    student = session.get(Student, student_id)
    if student is None:
        raise GenerationError(f"Student {student_id!r} (the owner of a personalized worksheet) is not in the database.")
    school = session.get(School, student.student_school_code) if student.student_school_code else None
    return SheetOwner(name=student.student_name, school=school.school_name if school else "")


def generate_worksheets(
    session: Session,
    *,
    worksheet_type: str,
    language: str,
    count: int,
    output_dir: Path,
    level: str | None = None,
    start_id: int | None = None,
    seed: int | None = None,
    title: str | None = None,
    omr_question_count: int = DEFAULT_OMR_QUESTION_COUNT,
    merge: bool = False,
    dry_run: bool = False,
) -> GenerationResult:
    """Generate `count` worksheets, insert them, and write their PDFs to output_dir.

    start_id=None lets the database assign ids. dry_run renders everything, then rolls back and
    writes no files. Raises GenerationError (nothing written) for an invalid request.
    """
    if worksheet_type not in WORKSHEET_TYPES:
        raise GenerationError(f"worksheet_type must be one of {WORKSHEET_TYPES}, got {worksheet_type!r}")
    if count < 1:
        raise GenerationError("count must be at least 1")
    if worksheet_type != "omr" and not level:
        raise GenerationError("level is required for homework and practice worksheets")
    if worksheet_type == "omr" and omr_question_count < 1:
        raise GenerationError("omr_question_count must be at least 1")
    if start_id is not None:
        _check_ids_free(session, start_id, count)

    template_name = _template_name(worksheet_type)
    batch_seed = None
    worksheet_jsons: list[dict] = []
    seeds: list[int | None] = []
    if worksheet_type == "omr":
        worksheet_jsons = [compose_omr_worksheet(omr_question_count, language=language, title=title) for _ in range(count)]
        seeds = [None] * count
    else:
        batch_seed = seed if seed is not None else secrets.randbits(32)
        for index in range(count):
            sheet_seed = batch_seed + index
            try:
                worksheet_jsons.append(compose_worksheet(worksheet_type, level, language, random.Random(sheet_seed), title=title))
            except ValueError as exc:
                raise GenerationError(str(exc)) from exc
            seeds.append(sheet_seed)
        _check_skills_seeded(session, worksheet_jsons)

    written: list[Path] = []
    try:
        rendered = []
        for index, worksheet_json in enumerate(worksheet_jsons):
            inserted = insert_worksheet(
                session,
                worksheet_json,
                worksheet_id=None if start_id is None else start_id + index,
                worksheet_category=worksheet_type,
                template_name=template_name,
                commit=False,
            )
            worksheet_id = inserted["worksheet_id"]
            worksheet = session.get(Worksheet, worksheet_id)
            generator_info = {"version": GENERATOR_VERSION}
            if seeds[index] is not None:
                generator_info["seed"] = seeds[index]
            worksheet.worksheet_metadata = {**(worksheet.worksheet_metadata or {}), "generator": generator_info}
            session.add(worksheet)
            session.flush()
            rendered.append(RenderedWorksheet(worksheet_id, _render_inserted(session, worksheet_id, worksheet_json, template_name)))

        if dry_run:
            session.rollback()
            return GenerationResult(rendered, batch_seed)

        merged_path = _write_outputs(
            rendered, worksheet_jsons, output_dir,
            _merge_name(rendered, worksheet_jsons[0]) if merge else None, written,
        )
        session.commit()
    except Exception:
        session.rollback()
        for path in written:
            path.unlink(missing_ok=True)
        raise

    logger.info(
        "Generated %s %s worksheet(s) %s-%s (seed=%s)",
        len(rendered), worksheet_type, rendered[0].worksheet_id, rendered[-1].worksheet_id, batch_seed,
    )
    return GenerationResult(rendered, batch_seed, merged_path)


def render_existing(session: Session, worksheet_ids: list[int], output_dir: Path, merge: bool = False) -> GenerationResult:
    """Reprint worksheets already in the database from their stored worksheet_json. Same worksheet
    id, so a reprinted sheet scans exactly like the original; a personalized sheet's name and
    school are read from the student's row now, not from when it was first generated."""
    found = {w.worksheet_id: w for w in session.exec(select(Worksheet).where(Worksheet.worksheet_id.in_(worksheet_ids))).all()}
    missing = [i for i in worksheet_ids if i not in found]
    if missing:
        raise GenerationError(f"Worksheet id(s) not in the database: {missing}")

    rendered, worksheet_jsons = [], []
    for worksheet_id in worksheet_ids:
        worksheet = found[worksheet_id]
        if not worksheet.worksheet_json or not worksheet.worksheet_json.get("questions"):
            raise GenerationError(f"Worksheet {worksheet_id} has no stored questions to render.")
        template = session.get(WorksheetTemplate, worksheet.template_id) if worksheet.template_id else None
        template_name = template.name if template else _template_name(worksheet.worksheet_category)
        worksheet_json = {"worksheet_category": worksheet.worksheet_category, **worksheet.worksheet_json}
        owner = None
        if is_personalized(template_name):
            if not worksheet.student_id:
                raise GenerationError(f"Worksheet {worksheet_id} uses a personalized template but has no student.")
            owner = sheet_owner(session, worksheet.student_id)
        rendered.append(RenderedWorksheet(worksheet_id, _render_inserted(session, worksheet_id, worksheet_json, template_name, owner)))
        worksheet_jsons.append(worksheet_json)

    written: list[Path] = []
    try:
        merged_path = _write_outputs(
            rendered, worksheet_jsons, output_dir,
            _merge_name(rendered, worksheet_jsons[0]) if merge else None, written,
        )
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return GenerationResult(rendered, None, merged_path)


# --- personalized worksheets -----------------------------------------------------------------

PERSONALIZED_TYPES = ("homework", "omr")


@dataclass
class PersonalizedResult:
    batch_id: int | None
    worksheets: list[RenderedWorksheet]
    skipped_student_ids: list[str]  # already had a worksheet in this batch
    merged_paths: list[Path] = field(default_factory=list)  # one print file per school


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-") or "batch"


def _get_or_create_batch(
    session: Session, *, project_code: str, name: str, worksheet_type: str, language: str,
    omr_question_count: int | None, answer_key: list[str] | None = None,
) -> WorksheetBatch:
    """Re-running a batch tops it up instead of creating a second one. A top-up without --answer-key
    / --questions continues the batch (an OMR batch's stored size and key are used); one that names
    a different key, type or language is a different batch."""
    batch = session.exec(
        select(WorksheetBatch).where(WorksheetBatch.project_code == project_code, WorksheetBatch.name == name)
    ).first()
    if batch is None:
        params = {"generator_version": GENERATOR_VERSION}
        if worksheet_type == "omr":
            params.update(omr_question_count=omr_question_count, answer_key=answer_key)
        batch = WorksheetBatch(
            project_code=project_code, name=name, worksheet_type=worksheet_type, language=language, params=params,
        )
        session.add(batch)
        session.flush()
        return batch
    same = (batch.worksheet_type, batch.language) == (worksheet_type, language)
    key_differs = answer_key is not None and batch.params.get("answer_key") != answer_key
    if not same or key_differs:
        raise GenerationError(
            f"Batch {name!r} already exists with different settings "
            f"({batch.worksheet_type} {batch.language}); use a new --batch-name."
        )
    return batch


def generate_personalized_worksheets(
    session: Session,
    *,
    batch_name: str,
    project_code: str,
    student_ids: list[str],
    worksheet_type: str,
    language: str,
    output_dir: Path,
    title: str | None = None,
    omr_question_count: int = DEFAULT_OMR_QUESTION_COUNT,
    answer_key: list[str] | None = None,
    merge: bool = False,
    dry_run: bool = False,
) -> PersonalizedResult:
    """One worksheet per student, printed with their name and school and no handwritten fields. Each
    gets its own worksheet_id, linked to the student in the DB -- that link, not a roll number on the
    paper, is how a scan finds its student.

    homework: every student gets their own freshly composed worksheet at their own current_level.
    omr: every student gets the same blank sheet; answer_key (A-D per question) is required for it to
    be gradeable, and is stored on each worksheet's own question_options. The sheet is always printed
    with omr_question_count questions; a shorter key just ends the assessment early (max_score is the
    key's length, and grading disregards marks past it).

    Idempotent per batch: students who already have a worksheet in it are skipped (reprint those with
    render_existing).
    """
    if worksheet_type not in PERSONALIZED_TYPES:
        raise GenerationError(f"Personalized worksheets are homework or omr, got {worksheet_type!r}")
    if not student_ids:
        raise GenerationError("No students to generate worksheets for.")
    if len(set(student_ids)) != len(student_ids):
        raise GenerationError("The student list contains duplicates.")
    if worksheet_type == "omr" and omr_question_count < 1:
        raise GenerationError("omr_question_count must be at least 1")
    if answer_key is not None and worksheet_type != "omr":
        raise GenerationError("An answer key is only given for omr worksheets; homework questions carry their own.")
    if answer_key is not None and not answer_key:
        raise GenerationError("The answer key is empty.")
    if answer_key is not None and len(answer_key) > omr_question_count:
        raise GenerationError(
            f"The answer key has {len(answer_key)} entries but at most {omr_question_count} questions are allowed "
            "(raise --questions for a longer sheet)."
        )
    if answer_key is not None and any(label.strip().upper() not in {"A", "B", "C", "D"} for label in answer_key):
        raise GenerationError("Answer key labels must be A-D.")
    if answer_key is not None:
        answer_key = [label.strip().upper() for label in answer_key]

    students = session.exec(select(Student).where(Student.student_id.in_(student_ids))).all()
    missing = sorted(set(student_ids) - {s.student_id for s in students})
    if missing:
        raise GenerationError(f"Students not in the database: {missing}")
    wrong_project = sorted(s.student_id for s in students if s.project_code != project_code)
    if wrong_project:
        raise GenerationError(f"Students not in project {project_code!r}: {wrong_project}")
    # School, then name: sheets for one class come out together, ready to hand out.
    students.sort(key=lambda s: (s.student_school_code or "", s.student_name, s.student_id))

    template_name = PERSONALIZED_TEMPLATE[_template_name(worksheet_type)]
    written: list[Path] = []
    try:
        batch = _get_or_create_batch(
            session, project_code=project_code, name=batch_name, worksheet_type=worksheet_type, language=language,
            omr_question_count=omr_question_count if worksheet_type == "omr" else None, answer_key=answer_key,
        )
        if worksheet_type == "omr":
            omr_question_count = batch.params["omr_question_count"]
            answer_key = batch.params.get("answer_key")

        already = set(session.exec(select(Worksheet.student_id).where(Worksheet.batch_id == batch.batch_id)).all())
        todo = [s for s in students if s.student_id not in already]
        skipped = [s.student_id for s in students if s.student_id in already]
        if not todo:
            raise GenerationError(
                f"Every one of these students already has a worksheet in batch {batch_name!r}. "
                "Reprint them with render_worksheet_pdf.py instead."
            )

        contents = _compose_personalized_contents(
            session, todo, worksheet_type, language, title, omr_question_count, answer_key
        )

        rendered: list[RenderedWorksheet] = []
        for student, (worksheet_json, seed) in zip(todo, contents):
            inserted = insert_worksheet(
                session, copy.deepcopy(worksheet_json), worksheet_id=None, worksheet_category=worksheet_type,
                template_name=template_name, commit=False,
            )
            worksheet = session.get(Worksheet, inserted["worksheet_id"])
            worksheet.student_id = student.student_id
            worksheet.batch_id = batch.batch_id
            if worksheet_type == "omr" and answer_key is not None:
                worksheet.max_score = len(answer_key)
            generator_info = {"version": GENERATOR_VERSION}
            if seed is not None:
                generator_info["seed"] = seed
            worksheet.worksheet_metadata = {**(worksheet.worksheet_metadata or {}), "generator": generator_info}
            session.add(worksheet)
            session.flush()
            owner = sheet_owner(session, student.student_id)
            rendered.append(RenderedWorksheet(
                worksheet.worksheet_id,
                _render_inserted(session, worksheet.worksheet_id, worksheet_json, template_name, owner),
            ))

        if dry_run:
            session.rollback()
            return PersonalizedResult(None, rendered, skipped)

        merged_paths = _write_personalized_outputs(
            rendered, todo, [worksheet_json for worksheet_json, _ in contents],
            output_dir / _slug(batch_name), batch_name, merge, written,
        )
        session.commit()
    except Exception:
        session.rollback()
        for path in written:
            path.unlink(missing_ok=True)
        raise

    logger.info(
        "Generated %s personalized %s worksheet(s) in batch %s (%s), %s skipped",
        len(rendered), worksheet_type, batch.batch_id, batch_name, len(skipped),
    )
    return PersonalizedResult(batch.batch_id, rendered, skipped, merged_paths)


def _compose_personalized_contents(
    session: Session, students: list[Student], worksheet_type: str, language: str, title: str | None,
    omr_question_count: int, answer_key: list[str] | None,
) -> list[tuple[dict, int | None]]:
    """(worksheet_json, seed) per student, in order. OMR sheets are identical (no seed); homework
    sheets are each composed from their own seed at the student's current level."""
    if worksheet_type == "omr":
        worksheet_json = compose_omr_worksheet(omr_question_count, language=language, title=title)
        if answer_key is not None:
            for question, label in zip(worksheet_json["questions"], answer_key):
                question["correct_option"] = label
        return [(worksheet_json, None) for _ in students]

    no_level = sorted(s.student_id for s in students if not s.current_level)
    if no_level:
        raise GenerationError(
            f"Students with no current level, so no homework level to print: {no_level}. Set their level first."
        )
    contents = []
    for student in students:
        seed = secrets.randbits(32)
        try:
            worksheet_json = compose_worksheet("homework", student.current_level, language, random.Random(seed), title=title)
        except ValueError as exc:
            raise GenerationError(f"Student {student.student_id}: {exc}") from exc
        contents.append((worksheet_json, seed))
    _check_skills_seeded(session, [worksheet_json for worksheet_json, _ in contents])
    return contents


def _write_personalized_outputs(
    rendered: list[RenderedWorksheet], students: list[Student], worksheet_jsons: list[dict], directory: Path,
    batch_name: str, merge: bool, written: list[Path],
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    for item, worksheet_json in zip(rendered, worksheet_jsons):
        for page_no, pdf_bytes in enumerate(item.pdfs, start=1):
            path = directory / _pdf_filename(item.worksheet_id, worksheet_json, page_no, len(item.pdfs))
            path.write_bytes(pdf_bytes)
            written.append(path)
            item.pdf_paths.append(path)
    if not merge:
        return []
    by_school: dict[str, list[bytes]] = {}
    for item, student in zip(rendered, students):
        by_school.setdefault(student.student_school_code or "no-school", []).extend(item.pdfs)
    merged_paths = []
    for school_code, pdfs in by_school.items():
        path = directory / f"{_slug(batch_name)}_{_slug(school_code)}_print.pdf"
        _write_merged(pdfs, path)
        written.append(path)
        merged_paths.append(path)
    return merged_paths


def set_batch_answer_key(session: Session, batch_id: int, correct_labels: list[str]) -> int:
    """Set (or replace) the answer key of every worksheet in an OMR batch, and the batch's own copy
    -- a later top-up of the batch reuses it. A key shorter than the sheet ends the assessment early,
    exactly as at generation. Returns the number of worksheets updated; commits nothing."""
    batch = session.get(WorksheetBatch, batch_id)
    if batch is None:
        raise GenerationError(f"Batch {batch_id} not found.")
    if batch.worksheet_type != "omr":
        raise GenerationError(f"Batch {batch_id} is {batch.worksheet_type}; only omr batches have a batch-wide answer key.")
    labels = [label.strip().upper() for label in correct_labels]
    if not labels:
        raise GenerationError("The answer key is empty.")
    size = batch.params["omr_question_count"]
    if len(labels) > size:
        raise GenerationError(f"The answer key has {len(labels)} entries but batch {batch_id}'s sheets have {size} questions.")
    worksheet_ids = session.exec(select(Worksheet.worksheet_id).where(Worksheet.batch_id == batch_id)).all()
    try:
        for worksheet_id in worksheet_ids:
            set_worksheet_answer_key(session, worksheet_id, labels, allow_shorter=True)
            session.get(Worksheet, worksheet_id).max_score = len(labels)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    batch.params = {**batch.params, "answer_key": labels}
    session.add(batch)
    session.flush()
    return len(worksheet_ids)
