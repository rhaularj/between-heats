"""Retrieval over Chloe's notes, for questions she asks herself (/ask).

1. Index: each page is split into short overlapping passages, and each passage is embedded once.
2. Retrieve: the question is embedded and compared with every passage (cosine similarity).
3. Answer: a model answers from the top passages only, and a second model checks the answer
   against them. Every answer shows its page numbers.

Usage: python rag.py   (rebuild the index)
"""
import math
import re
from array import array
from dataclasses import dataclass

import db
import llm


@dataclass
class Passage:
    file: str
    page: int
    text: str
    score: float = 0.0


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?:;])\s+", text) if s]


def chunk_page(text: str, chunk_words: int, overlap_sentences: int = 1) -> list[str]:
    """Group sentences into passages of about chunk_words words.

    The last overlap_sentences of a passage also start the next one, so a fact that
    spans a boundary is still whole in at least one passage.
    """
    sentences = []
    for s in split_sentences(text):
        words = s.split()
        # A very long "sentence" (a list with no full stops) is cut into pieces.
        sentences += [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]

    chunks, current = [], []
    for s in sentences:
        current.append(s)
        if sum(len(x.split()) for x in current) >= chunk_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
    # Keep the tail unless it is only the overlap already in the previous passage.
    if current and (not chunks or len(current) > overlap_sentences or not overlap_sentences):
        chunks.append(" ".join(current))
    return chunks


def to_blob(vector: list[float]) -> bytes:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector)).tobytes()


def from_blob(blob: bytes) -> array:
    return array("f", blob)


def build_index(conn, cfg: dict | None = None, embed=llm.embed) -> int:
    """(Re)build the passage index from the pages table. Returns the number of passages."""
    cfg = cfg or db.load_config()
    rag = cfg["rag"]
    rows = []
    for page in conn.execute("SELECT file, page, text FROM pages ORDER BY file, page"):
        for position, text in enumerate(chunk_page(page["text"], rag["chunk_words"], rag["overlap_sentences"])):
            rows.append((page["file"], page["page"], position, text))
    vectors = embed([r[3] for r in rows], "passage", cfg) if rows else []
    conn.execute("DELETE FROM chunks")
    conn.executemany(
        "INSERT INTO chunks (file, page, position, text, model, embedding) VALUES (?, ?, ?, ?, ?, ?)",
        [(*r, rag["embed_model"], to_blob(v)) for r, v in zip(rows, vectors)],
    )
    conn.commit()
    return len(rows)


def retrieve(conn, question: str, cfg: dict | None = None, embed=llm.embed) -> list[Passage]:
    """The top_k passages most similar to the question, best first."""
    cfg = cfg or db.load_config()
    rag = cfg["rag"]
    rows = conn.execute("SELECT file, page, text, model, embedding FROM chunks").fetchall()
    if not rows:
        raise RuntimeError("The notes aren't indexed yet. Run: python rag.py")
    if any(r["model"] != rag["embed_model"] for r in rows):
        raise RuntimeError("The index was built with a different embedding model. Run: python rag.py")
    q = from_blob(to_blob(embed([question], "query", cfg)[0]))
    scored = [Passage(r["file"], r["page"], r["text"], sum(a * b for a, b in zip(q, from_blob(r["embedding"]))))
              for r in rows]
    scored.sort(key=lambda p: p.score, reverse=True)
    return scored[:rag["top_k"]]


ANSWER_SYSTEM = (
    "You answer a nursing student's question using ONLY the passages from her own notes. "
    "Never add facts that are not in the passages. Reply with JSON only."
)

ANSWER_PROMPT = """Passages from the student's notes:

{passages}

Question: {question}

If the passages answer the question, answer in at most 80 words, in plain language, using only facts from the passages,
and list the page numbers you used. If they don't answer it, set "found" to false.

Reply with this JSON shape:
{{"found": true, "answer": "...", "pages": [1]}}"""

CHECK_SYSTEM = "You are a strict fact-checker for nursing study answers. Reply with JSON only."

CHECK_PROMPT = """Passages from the student's notes:

{passages}

Question: {question}
Proposed answer: {answer}

Is every fact in the proposed answer stated in the passages? If anything relies on facts that are not in the passages,
it is NOT supported.

Reply with this JSON shape:
{{"supported": true, "reason": "short reason"}}"""


@dataclass
class Answer:
    status: str                 # "answered", "not_in_notes" or "unverified"
    text: str                   # the answer (empty unless answered)
    pages: list[int]            # pages the answer used
    passages: list[Passage]     # what retrieval found, best first


def _passages_block(passages: list[Passage]) -> str:
    return "\n\n".join(f"[page {p.page}] {p.text}" for p in passages)


def answer(conn, question: str, cfg: dict | None = None, chat=llm.chat, embed=llm.embed) -> Answer:
    """Answer from the notes, or say the notes don't cover it.

    The answer is shown only if (1) retrieval found a close enough passage, (2) the answer model
    says the passages answer it, citing retrieved pages, and (3) the checker model agrees every
    fact is in those passages. If a model fails or disagrees, Chloe gets the passages themselves.
    """
    cfg = cfg or db.load_config()
    hits = retrieve(conn, question, cfg, embed)
    relevant = [p for p in hits if p.score >= cfg["rag"]["min_score"]]
    if not relevant:
        return Answer("not_in_notes", "", [], hits)

    block = _passages_block(relevant)
    retrieved_pages = {p.page for p in relevant}
    try:
        reply = llm.parse_json(chat(cfg["models"]["answerer"], ANSWER_PROMPT.format(passages=block, question=question),
                                    system=ANSWER_SYSTEM, cfg=cfg))
        if not reply.get("found"):
            return Answer("not_in_notes", "", [], relevant)
        text = str(reply.get("answer", "")).strip()
        pages = sorted({int(p) for p in reply.get("pages", []) if int(p) in retrieved_pages})
        if not text or not pages:
            return Answer("unverified", "", [], relevant)
        verdict = llm.parse_json(chat(cfg["models"]["checker"],
                                      CHECK_PROMPT.format(passages=block, question=question, answer=text),
                                      system=CHECK_SYSTEM, cfg=cfg))
    except (llm.LLMError, ValueError, TypeError) as exc:
        print(f"  /ask fell back to passages: {exc}")
        return Answer("unverified", "", [], relevant)
    if verdict.get("supported") is not True:
        return Answer("unverified", "", [], relevant)
    return Answer("answered", text, pages, relevant)


def _excerpt(text: str, words: int = 45) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


def format_answer(result: Answer) -> str:
    if result.status == "answered":
        pages = ", ".join(str(p) for p in result.pages)
        return f"{result.text}\n\nFrom your notes, page{'s' if len(result.pages) > 1 else ''} {pages}."
    if result.status == "not_in_notes":
        return ("Your notes don't seem to cover that, so I won't guess. "
                "Try asking with the words your notes use, or check your textbook.")
    lines = ["I couldn't check an answer for that, so here's what your notes say:"]
    lines += [f"\nPage {p.page}: {_excerpt(p.text)}" for p in result.passages]
    return "\n".join(lines)


if __name__ == "__main__":
    count = build_index(db.connect())
    print(f"Indexed {count} passages for /ask.")
