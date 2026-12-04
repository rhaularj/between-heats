import json

import pytest
import requests

import db
import llm

CFG = db.load_config()


class FakeResponse:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.ok = status < 400
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def ok(content):
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]})


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def fake_post(replies, calls):
    def post(url, headers, json, timeout):
        calls.append(json["model"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    return post


def test_falls_back_to_next_model_then_caches(tmp_path, monkeypatch, env):
    calls = []
    replies = [FakeResponse(503, {"error": "busy"}), requests.Timeout(), ok("hello")]
    monkeypatch.setattr(llm.requests, "post", fake_post(replies, calls))

    assert llm.chat(["a", "b"], "hi", cache_dir=tmp_path, cfg=CFG) == "hello"
    assert calls == ["a", "a", "b"]  # two tries on a, then b
    # Same request again is served from the cache: no new call.
    assert llm.chat(["a", "b"], "hi", cache_dir=tmp_path, cfg=CFG) == "hello"
    assert len(calls) == 3


def test_retry_after_429(tmp_path, monkeypatch, env):
    calls = []
    replies = [FakeResponse(429, {"error": "rate"}, {"Retry-After": "2"}), ok("done")]
    monkeypatch.setattr(llm.requests, "post", fake_post(replies, calls))
    assert llm.chat(["a"], "hi", cache_dir=tmp_path, cfg=CFG) == "done"
    assert calls == ["a", "a"]


def test_bad_key_fails_fast(tmp_path, monkeypatch, env):
    calls = []
    monkeypatch.setattr(llm.requests, "post", fake_post([FakeResponse(401, {"error": "bad key"})], calls))
    with pytest.raises(llm.LLMError, match="401"):
        llm.chat(["a", "b"], "hi", cache_dir=tmp_path, cfg=CFG)
    assert calls == ["a"]


def test_embed_batches_and_caches_each_text(tmp_path, monkeypatch, env):
    calls = []

    def post(url, headers, json, timeout):
        calls.append(json)
        assert url.endswith("/embeddings") and json["model"] == CFG["rag"]["embed_model"]
        data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(json["input"])]
        return FakeResponse(200, {"data": data})

    monkeypatch.setattr(llm, "EMBED_BATCH", 2)
    monkeypatch.setattr(llm.requests, "post", post)
    texts = ["a", "bb", "ccc"]
    assert llm.embed(texts, "passage", CFG, cache_dir=tmp_path) == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [c["input"] for c in calls] == [["a", "bb"], ["ccc"]]
    assert calls[0]["input_type"] == "passage"

    # Cached texts are not sent again; only the new one is.
    assert llm.embed(["bb", "dddd"], "passage", CFG, cache_dir=tmp_path) == [[2.0, 1.0], [4.0, 1.0]]
    assert calls[-1]["input"] == ["dddd"]
    # A query is embedded separately from a passage with the same text.
    llm.embed(["a"], "query", CFG, cache_dir=tmp_path)
    assert calls[-1]["input_type"] == "query"


def test_embed_bad_request_fails_fast(tmp_path, monkeypatch, env):
    calls = []
    monkeypatch.setattr(llm.requests, "post", fake_post([FakeResponse(404, {"error": "no model"})], calls))
    with pytest.raises(llm.LLMError, match="404"):
        llm.embed(["a"], "query", CFG, cache_dir=tmp_path)
    assert len(calls) == 1


def test_parse_json_strips_code_fences():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
