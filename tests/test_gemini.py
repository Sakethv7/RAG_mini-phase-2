# The app on google-genai, with a fake Gemini API behind the real client. No network.
import json
import os
import sys

import httpx
import pytest
from fastapi.testclient import TestClient
from google import genai
from google.genai import errors, types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def app(tmp_path, monkeypatch):
    for name, value in {"GOOGLE_API_KEY": "fake", "VECTOR_BACKEND": "local", "AUTH_MODE": "off",
                        "EMBED_PROVIDER": "gemini", "GEMINI_EMBED_DIM": "768", "TYPESAFE_API_KEY": "",
                        "GUARD_BACKEND": "llm", "ROUTE_BACKEND": "llm", "RERANK_BACKEND": "off",
                        "S3_BUCKET": "", "INDEX_DIR": str(tmp_path / "index"),
                        "UPLOAD_DIR": str(tmp_path / "docs"),
                        "DECISION_LOG": str(tmp_path / "decisions.jsonl")}.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("server", None)
    import server
    return server


def fake_gemini(server, handler):
    transport = httpx.Client(transport=httpx.MockTransport(handler))
    server.rag.client = genai.Client(api_key="fake", http_options=types.HttpOptions(httpx_client=transport))


def embeddings(request):
    n = len(json.loads(request.content)["requests"])
    return httpx.Response(200, json={"embeddings": [{"values": [3.0] * 768}] * n})


def quota(request):
    return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "q"}})


def no_text(request):
    return httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})


def test_embed_request_is_768_with_no_task_type(app):
    sent = []

    def handler(request):
        sent.extend(json.loads(request.content)["requests"])
        return embeddings(request)

    fake_gemini(app, handler)
    out = app.rag.embed([f"text {i}" for i in range(101)])
    assert out.shape == (101, 768)
    assert float((out[0] ** 2).sum()) == pytest.approx(1.0)
    assert len(sent) == 101
    assert all(r["outputDimensionality"] == 768 and "taskType" not in r for r in sent)
    assert sent[0]["model"] == "models/gemini-embedding-001"


def upload(app):
    return TestClient(app.app).post("/upload", files={"file": ("a.txt", b"hello world")})


def test_upload_quota_is_429(app):
    fake_gemini(app, quota)
    assert upload(app).status_code == 429


def test_upload_other_error_is_500_with_one_attempt(app):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "x"}})

    fake_gemini(app, handler)
    assert upload(app).status_code == 500
    assert len(calls) == 1


def test_quota_from_chat_is_an_api_error(app):
    fake_gemini(app, quota)
    with pytest.raises(errors.APIError) as e:
        app.rag._generate("hi")
    assert e.value.code == 429


def test_system_prompt_only_when_given(app):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "SAFE"}]}}]})

    fake_gemini(app, handler)
    app.rag._generate("a")
    app.rag._generate("b", "be brief")
    assert "systemInstruction" not in sent[0]
    assert sent[1]["systemInstruction"]["parts"][0]["text"] == "be brief"


def test_empty_text_raises_runtime_error(app):
    fake_gemini(app, no_text)
    with pytest.raises(RuntimeError):
        app.rag._generate("hi")


def test_guarded_empty_answer_is_502_not_400(app, monkeypatch):
    def handler(request):
        if "Contents" in request.url.path or "Embed" in request.url.path:
            return embeddings(request)
        body = request.content.decode()
        for marker, reply in (("You classify", "SAFE"), ("You route", "LOOKUP")):
            if marker in body:
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": reply}]}}]})
        return no_text(request)

    fake_gemini(app, handler)
    assert upload(app).status_code == 200
    r = TestClient(app.app).post("/ask/guarded", json={"question": "hello?"})
    assert r.status_code == 502


def test_guard_quota_is_503(app):
    fake_gemini(app, quota)
    r = TestClient(app.app).post("/ask/guarded", json={"question": "hello?"})
    assert r.status_code == 503
