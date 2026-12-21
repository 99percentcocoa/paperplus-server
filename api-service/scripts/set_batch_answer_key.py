#!/usr/bin/env python3
"""Set (or replace) the answer key of every worksheet in a personalized OMR batch.

A personalized OMR sheet prints no question paper code, so its key can't be looked up by code: it
is stored on each worksheet's own question_options (set it at generation with --answer-key, or
afterwards with this script). The key may be shorter than the sheet, as at generation.

    python3 scripts/set_batch_answer_key.py --batch-id 7 --answer-key A,B,C,D,A,B,...
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT.parent))

from sqlmodel import Session

from app.db.session import engine
from app.generation.service import GenerationError, set_batch_answer_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Set the answer key of every worksheet in a batch.")
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--answer-key", required=True, help="Comma-separated correct options A-D, one per question in order.")
    args = parser.parse_args()
    labels = [label.strip() for label in args.answer_key.split(",") if label.strip()]

    with Session(engine) as session:
        try:
            count = set_batch_answer_key(session, args.batch_id, labels)
        except GenerationError as exc:
            session.rollback()
            print(f"Error: {exc} Nothing changed.", file=sys.stderr)
            raise SystemExit(1)
        session.commit()
    print(f"Set the answer key ({len(labels)} questions) on {count} worksheet(s) in batch {args.batch_id}.")


if __name__ == "__main__":
    main()
