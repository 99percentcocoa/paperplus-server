#!/usr/bin/env python3
"""Generate worksheets: compose the questions, insert them into the database, and write the
printable PDFs -- in one step, so a printed sheet always carries an id the database holds.
Replaces the old repo's batch_generate_worksheets.py + bulk_insert_worksheets.py.

    python3 scripts/generate_worksheets.py --type homework --level A --language mr --count 50
    python3 scripts/generate_worksheets.py --type practice --level D3 --language en --count 5 --seed 42
    python3 scripts/generate_worksheets.py --type omr --start-id 990001 --count 100 --merge
    python3 scripts/generate_worksheets.py --type homework --level C --count 3 --dry-run

Personalized sheets -- one per student, their name and school printed, no handwritten roll number
(the sheet's id is linked to the student in the database):

    python3 scripts/generate_worksheets.py --personalize --batch-name "Grade3-wk12" --type homework \
        --school-code PSV --merge
    python3 scripts/generate_worksheets.py --personalize --batch-name "Navodaya-mock1" --project navodaya \
        --type omr --student-ids N-1,N-2,N-3 --answer-key A,B,C,D,...

Personalized homework is composed per student, at the student's own current level (no --level), so
every sheet's questions are different. Personalized OMR sheets are identical. Practice sheets can't
be personalized. Re-running a batch adds sheets only for students who lack one. Reprint a lost
sheet (same worksheet id) with scripts/render_worksheet_pdf.py.

Ids: omit --start-id and the database assigns them; with --start-id the whole range must be free
(nothing is written otherwise -- reprint existing sheets with render_worksheet_pdf.py).
PDFs go to --out-dir (default <STORAGE_ROOT>/worksheets/), named like the old generator's
(<id>_<lang>_<type>_<LEVEL>[_page<n>].pdf); --merge also writes one print-ready PDF of the batch.
Every homework/practice worksheet records its seed in worksheet_metadata.generator, so it can be
regenerated identically; --seed fixes the batch's first seed (sheet i uses seed + i). (Not for
--personalize: each personalized sheet draws its own seed.)
Run scripts/seed_skills.py once before the first homework/practice batch.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT.parent))

from sqlmodel import Session, select

from app.core.config import settings
from app.db.session import engine
from app.generation.service import (
    DEFAULT_OMR_QUESTION_COUNT,
    GenerationError,
    generate_personalized_worksheets,
    generate_worksheets,
)
from app.models import Student


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate, insert and render worksheets.")
    parser.add_argument("--type", dest="worksheet_type", choices=["homework", "practice", "omr"], required=True)
    parser.add_argument("--level", help="Homework: A-G. Practice: theme + level, e.g. A1, S3, M4, D5. Not used for omr.")
    parser.add_argument("--language", choices=["en", "mr"], default="en")
    parser.add_argument("--count", type=int, default=1, help="How many worksheets (default 1).")
    parser.add_argument("--start-id", type=int, help="First worksheet id; the range must be free. Default: database-assigned.")
    parser.add_argument("--seed", type=int, help="Seed of the first worksheet (homework/practice). Default: random.")
    parser.add_argument("--title", help="Title override stored with the worksheet.")
    parser.add_argument("--questions", type=int, default=DEFAULT_OMR_QUESTION_COUNT,
                        help=f"OMR only: total questions across pages (default {DEFAULT_OMR_QUESTION_COUNT} = 2 pages).")
    parser.add_argument("--out-dir", type=Path, default=Path(settings.storage_root) / "worksheets")
    parser.add_argument("--merge", action="store_true", help="Also write one combined PDF of the whole batch for printing.")
    parser.add_argument("--dry-run", action="store_true", help="Generate and render, then roll back; write no files.")
    personalized = parser.add_argument_group("personalized worksheets (one per student)")
    personalized.add_argument("--personalize", action="store_true",
                              help="Print one sheet per student, with their name and school. Homework (at each "
                              "student's current level) or omr only.")
    personalized.add_argument("--batch-name", help="Names this run; re-running the same name only adds missing students.")
    personalized.add_argument("--project", default="paperplus", help="Project the students belong to (default paperplus).")
    personalized.add_argument("--student-ids", help="Comma-separated student ids.")
    personalized.add_argument("--school-code", help="Every active student of this school.")
    personalized.add_argument("--answer-key", help="OMR only: comma-separated correct options A-D, one per question. "
                              "May be shorter than --questions: the sheet then has only that many questions, "
                              "and marks on the remaining bubbles are ignored.")
    args = parser.parse_args()

    if args.personalize:
        _generate_personalized(parser, args)
        return
    if args.batch_name or args.student_ids or args.school_code or args.answer_key:
        parser.error("--batch-name, --student-ids, --school-code and --answer-key need --personalize")

    if args.worksheet_type == "omr" and args.level:
        parser.error("--level is not used for omr worksheets")

    with Session(engine) as session:
        try:
            result = generate_worksheets(
                session,
                worksheet_type=args.worksheet_type,
                level=args.level,
                language=args.language,
                count=args.count,
                start_id=args.start_id,
                seed=args.seed,
                title=args.title,
                omr_question_count=args.questions,
                output_dir=args.out_dir,
                merge=args.merge,
                dry_run=args.dry_run,
            )
        except GenerationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1)

    ids = [w.worksheet_id for w in result.worksheets]
    pages = sum(len(w.pdfs) for w in result.worksheets)
    seed_note = f", seeds {result.batch_seed}-{result.batch_seed + len(ids) - 1}" if result.batch_seed is not None else ""
    if args.dry_run:
        print(f"Dry run: would generate {len(ids)} {args.worksheet_type} worksheet(s), {pages} page(s){seed_note}. Nothing written.")
        return
    print(f"Generated {len(ids)} {args.worksheet_type} worksheet(s), ids {ids[0]}-{ids[-1]}, {pages} page(s){seed_note}.")
    print(f"PDFs: {args.out_dir}")
    if result.merged_path:
        print(f"Print file: {result.merged_path}")


def _generate_personalized(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.batch_name:
        parser.error("--personalize needs --batch-name")
    if bool(args.student_ids) == bool(args.school_code):
        parser.error("--personalize needs exactly one of --student-ids or --school-code")
    if args.start_id or args.count != 1:
        parser.error("--start-id and --count don't apply to --personalize (one sheet per student, ids assigned by the database)")
    if args.worksheet_type == "practice":
        parser.error("practice worksheets can't be personalized; use --type homework or omr")
    if args.level or args.seed is not None:
        parser.error("--level and --seed don't apply to --personalize: homework uses each student's current level")
    answer_key = [label.strip() for label in args.answer_key.split(",") if label.strip()] if args.answer_key else None

    with Session(engine) as session:
        if args.student_ids:
            student_ids = [value.strip() for value in args.student_ids.split(",") if value.strip()]
        else:
            student_ids = list(session.exec(
                select(Student.student_id).where(
                    Student.student_school_code == args.school_code, Student.project_code == args.project,
                    Student.is_active == True,  # noqa: E712
                )
            ).all())
            if not student_ids:
                print(f"Error: no active {args.project!r} students found for school {args.school_code!r}.", file=sys.stderr)
                raise SystemExit(1)
        try:
            result = generate_personalized_worksheets(
                session,
                batch_name=args.batch_name, project_code=args.project, student_ids=student_ids,
                worksheet_type=args.worksheet_type, language=args.language,
                title=args.title, omr_question_count=args.questions, answer_key=answer_key,
                output_dir=args.out_dir, merge=args.merge, dry_run=args.dry_run,
            )
        except GenerationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1)

    ids = [w.worksheet_id for w in result.worksheets]
    pages = sum(len(w.pdfs) for w in result.worksheets)
    skipped = f"; {len(result.skipped_student_ids)} student(s) already had one" if result.skipped_student_ids else ""
    if args.dry_run:
        print(f"Dry run: would generate {len(ids)} personalized worksheet(s), {pages} page(s){skipped}. Nothing written.")
        return
    print(f"Batch {result.batch_id} ({args.batch_name}): generated {len(ids)} personalized worksheet(s), ids {ids[0]}-{ids[-1]}, {pages} page(s){skipped}.")
    print(f"PDFs: {args.out_dir}")
    for path in result.merged_paths:
        print(f"Print file: {path}")
    if args.worksheet_type == "omr" and answer_key is None:
        print("Note: no --answer-key given, so these sheets can't be graded until one is set "
              "(scripts/set_batch_answer_key.py).")


if __name__ == "__main__":
    main()
