"""Ask a question about the notes from the terminal (same answers as /ask in the bot).

Usage: python ask.py "what does hyperkalemia do to the ECG?"
       python ask.py --passages "..."   (also print the passages retrieval found, with scores)
"""
import sys

import db
import rag


def main(argv: list[str]) -> None:
    show = "--passages" in argv
    question = " ".join(a for a in argv if a != "--passages").strip()
    if not question:
        raise SystemExit(__doc__)
    result = rag.answer(db.connect(), question)
    print(rag.format_answer(result))
    if show:
        print(f"\n[{result.status}] retrieved:")
        for p in result.passages:
            print(f"  {p.score:.3f}  page {p.page}: {p.text[:90]}...")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:])
