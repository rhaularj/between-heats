"""Retrieval over Chloe's notes, for questions she asks herself (/ask).

1. Index: each page is split into short overlapping passages, and each passage is embedded once.
2. Retrieve: the question is embedded and compared with every passage (cosine similarity).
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


if __name__ == "__main__":
    count = build_index(db.connect())
    print(f"Indexed {count} passages for /ask.")
