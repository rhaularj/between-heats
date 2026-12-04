import csv

import eval as evaluation


def sheet(tmp_path, marks):
    path = tmp_path / "review.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "grounded (y/n)"])
        w.writerows([i, m] for i, m in enumerate(marks))
    return path


def test_score_passes_at_95_percent(tmp_path):
    assert evaluation.score_review(sheet(tmp_path, ["y"] * 19 + ["n"]))


def test_score_fails_below_95_percent(tmp_path):
    assert not evaluation.score_review(sheet(tmp_path, ["y"] * 18 + ["n", "n"]))


def test_unmarked_sheet_does_not_pass(tmp_path):
    assert not evaluation.score_review(sheet(tmp_path, ["", ""]))


def test_retrieval_eval_scores_pages_and_refusals(tmp_path):
    from rag import Passage
    import db
    path = tmp_path / "set.csv"
    path.write_text("question,expected_page\nq1,1\nq2,2\noff,\n", encoding="utf-8")
    results = {"q1": [(1, 0.6), (2, 0.3)], "q2": [(3, 0.5), (2, 0.4)], "off": [(1, 0.1)]}
    fake = lambda conn, q, cfg: [Passage("n.pdf", p, "", s) for p, s in results[q]]
    cfg = db.load_config()
    assert evaluation.eval_retrieval(None, cfg, path, retrieve=fake)  # q2 found at rank 2: still a hit
    results["off"] = [(1, 0.9)]  # an off-topic question that would be answered
    assert not evaluation.eval_retrieval(None, cfg, path, retrieve=fake)
