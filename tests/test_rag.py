"""Retrieval tests with a fake embedding (word counts), so no network is needed."""
import re
import zlib

import pytest

import db
import rag

CFG = db.load_config()
STOPWORDS = {"the", "and", "what", "does", "how", "who", "can", "with", "into", "such"}


def fake_embed(texts, input_type, cfg=None):
    """Bag of words hashed into 4096 slots: similar wording gives similar vectors."""
    vectors = []
    for t in texts:
        v = [0.0] * 4096
        for w in set(re.findall(r"[a-z]{3,}", t.lower())) - STOPWORDS:
            v[zlib.crc32(w.encode()) % 4096] += 1
        vectors.append(v)
    return vectors


def notes_db():
    conn = db.connect(":memory:")
    pages = {
        1: "Hyperkalemia is a serum potassium above 5.0 mEq/L. It causes peaked T waves on the ECG. "
           "Severe hyperkalemia can cause cardiac arrest.",
        2: "Metabolic acidosis lowers the pH and the bicarbonate. The lungs compensate with Kussmaul breathing, "
           "which blows off carbon dioxide.",
        3: "Isotonic fluids such as normal saline stay in the extracellular space. Hypotonic fluids move into cells.",
    }
    for page, text in pages.items():
        conn.execute("INSERT INTO pages (file, page, text) VALUES ('notes.pdf', ?, ?)", (page, text))
    return conn


def test_split_sentences_handles_wrapped_lines():
    assert rag.split_sentences("One line\nwraps here. Two!  Three?") == ["One line wraps here.", "Two!", "Three?"]


def test_chunks_overlap_by_one_sentence():
    text = " ".join(f"Sentence number {i} has five words." for i in range(10))
    chunks = rag.chunk_page(text, chunk_words=12, overlap_sentences=1)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert rag.split_sentences(a)[-1] == rag.split_sentences(b)[0]
    assert "Sentence number 9" in chunks[-1]


def test_long_list_without_full_stops_is_split():
    chunks = rag.chunk_page(" ".join(["word"] * 250), chunk_words=90, overlap_sentences=0)
    assert [len(c.split()) for c in chunks] == [90, 90, 70]


def test_index_and_retrieve_best_page():
    conn = notes_db()
    assert rag.build_index(conn, CFG, embed=fake_embed) == 3
    hits = rag.retrieve(conn, "What ECG change does hyperkalemia cause?", CFG, embed=fake_embed)
    assert hits[0].page == 1 and hits[0].score > hits[-1].score
    hits = rag.retrieve(conn, "How do the lungs compensate for metabolic acidosis?", CFG, embed=fake_embed)
    assert hits[0].page == 2


def test_rebuilding_replaces_old_passages():
    conn = notes_db()
    rag.build_index(conn, CFG, embed=fake_embed)
    rag.build_index(conn, CFG, embed=fake_embed)
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 3


def test_retrieve_needs_an_index_from_the_same_model():
    conn = notes_db()
    with pytest.raises(RuntimeError, match="indexed"):
        rag.retrieve(conn, "anything", CFG, embed=fake_embed)
    rag.build_index(conn, CFG, embed=fake_embed)
    other = {**CFG, "rag": {**CFG["rag"], "embed_model": "another/model"}}
    with pytest.raises(RuntimeError, match="different embedding model"):
        rag.retrieve(conn, "anything", other, embed=fake_embed)


def fake_chat(answer_reply, check_reply='{"supported": true, "reason": "ok"}'):
    calls = []

    def chat(models, prompt, system=None, cfg=None):
        calls.append((models, prompt))
        if models == CFG["models"]["answerer"]:
            if isinstance(answer_reply, Exception):
                raise answer_reply
            return answer_reply
        return check_reply
    return chat, calls


def indexed():
    conn = notes_db()
    rag.build_index(conn, CFG, embed=fake_embed)
    return conn


Q = "What ECG change does hyperkalemia cause?"


def test_grounded_answer_cites_retrieved_pages():
    chat, calls = fake_chat('{"found": true, "answer": "Peaked T waves.", "pages": [1, 99]}')
    result = rag.answer(indexed(), Q, CFG, chat=chat, embed=fake_embed)
    assert result.status == "answered" and result.pages == [1]  # page 99 wasn't retrieved, so it is dropped
    assert "[page 1]" in calls[0][1] and calls[1][0] == CFG["models"]["checker"]
    assert rag.format_answer(result) == "Peaked T waves.\n\nFrom your notes, page 1."


def test_off_topic_question_is_refused_without_a_model_call():
    chat, calls = fake_chat('{"found": true, "answer": "x", "pages": [1]}')
    result = rag.answer(indexed(), "Who won the swimming relay yesterday afternoon?", CFG, chat=chat, embed=fake_embed)
    assert result.status == "not_in_notes" and calls == []
    assert "don't seem to cover" in rag.format_answer(result)


def test_model_says_not_found():
    chat, _ = fake_chat('{"found": false, "answer": "", "pages": []}')
    assert rag.answer(indexed(), Q, CFG, chat=chat, embed=fake_embed).status == "not_in_notes"


def test_checker_rejects_answer_then_passages_are_shown():
    chat, _ = fake_chat('{"found": true, "answer": "Flat T waves.", "pages": [1]}',
                        '{"supported": false, "reason": "notes say peaked"}')
    result = rag.answer(indexed(), Q, CFG, chat=chat, embed=fake_embed)
    assert result.status == "unverified" and result.text == ""
    text = rag.format_answer(result)
    assert "Flat" not in text and "Page 1: Hyperkalemia" in text


def test_model_failure_falls_back_to_passages():
    import llm
    for reply in (llm.LLMError("all models failed"), "not json at all"):
        chat, _ = fake_chat(reply)
        assert rag.answer(indexed(), Q, CFG, chat=chat, embed=fake_embed).status == "unverified"


def test_answer_citing_no_retrieved_page_is_not_shown():
    chat, calls = fake_chat('{"found": true, "answer": "Peaked T waves.", "pages": [42]}')
    assert rag.answer(indexed(), Q, CFG, chat=chat, embed=fake_embed).status == "unverified"
    assert len(calls) == 1  # no checker call needed
