"""A failed engine step must not kill the API's generation loop: the error is logged,
the requests the engine held are answered with 503, GET /health reports the failure,
and the server keeps serving. Covers both paths out of an exhausted paged KV pool:
503 errors without preemption, and preemption (no errors at all).

Run:
    pytest tests/test_api_recovery.py -v
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from core.api import create_app

MAX_TOKENS = 32                      # "Hello" (1 token) + 32 -> 3 blocks of 16 tokens per request
POOL_TOKENS = 96                    # 6 blocks: 4 concurrent requests need 12


def sse_events(lines):
    for line in lines:
        if line.startswith("data:"):
            data = line[len("data:"):].strip()
            yield data if data == "[DONE]" else json.loads(data)


@pytest.fixture(scope="module")
def reference(env):
    """Greedy text of one request in a pool that is never exhausted."""
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=1, max_len=256, eos_id=tokenizer.eos_token_id)
    with TestClient(app) as client:
        r = client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": MAX_TOKENS,
                                                 "temperature": 0.0, "ignore_eos": True})
    assert r.status_code == 200
    return r.json()["choices"][0]["text"]


def concurrent(client, n, **extra):
    payload = {"prompt": "Hello", "max_tokens": MAX_TOKENS, "temperature": 0.0, "ignore_eos": True, **extra}
    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(lambda _: client.post("/v1/completions", json=payload), range(n)))


def memory_is_released(client):
    stats = client.get("/debug/memory").json()
    return stats["active_requests"] == stats["waiting_requests"] == 0 and stats["allocated_tokens_capacity"] == 0


# --- 1. the generation loop survives a failed step -----------------------------
def crash_runner(app, delay=0.0, succeed_first=0):
    """Make every engine step fail (`succeed_first` steps run normally first). Returns the
    original runner method; call it again to re-arm the counter."""
    runner = app.state.service.engine.runner
    original = getattr(runner, "_original_run", None) or runner.run
    runner._original_run = original
    calls = []

    def failing(batch):
        calls.append(1)
        if len(calls) <= succeed_first:
            return original(batch)
        time.sleep(delay)                    # lets every concurrent request reach the engine
        raise MemoryError("KV Cache OOM: simulated step failure")

    runner.run = failing
    return original


def test_failed_step_answers_503_and_the_loop_survives(env, caplog):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=4, max_len=256, eos_id=tokenizer.eos_token_id)
    run = crash_runner(app, delay=0.5)
    with TestClient(app) as client, caplog.at_level(logging.ERROR, logger="lightllm.api"):
        responses = concurrent(client, 3)
        assert [r.status_code for r in responses] == [503] * 3
        assert all("simulated step failure" in r.json()["detail"] for r in responses)
        assert "engine step failed" in caplog.text and "aborted 3 request(s)" in caplog.text

        report = client.get("/health")
        assert report.status_code == 503                        # the failure is visible to probes
        body = report.json()
        assert body["status"] == "error" and body["failed_steps"] == 1
        assert body["last_error"]["type"] == "MemoryError"
        assert body["last_error"]["affected_requests"] == 3
        assert body["last_error"]["message"] == "KV Cache OOM: simulated step failure"
        assert memory_is_released(client)

        app.state.service.engine.runner.run = run               # the engine works again
        r = client.post("/v1/completions", json={"prompt": "The capital of France is",
                                                 "max_tokens": 5, "temperature": 0.0})
        assert r.status_code == 200 and len(r.json()["choices"][0]["text"]) > 0
        report = client.get("/health")
        assert report.status_code == 200
        assert report.json() == {"status": "ok", "failed_steps": 1,
                                 "last_error": body["last_error"]}   # history kept after recovery


@pytest.mark.parametrize("stream", [False, True])
def test_request_that_cannot_fit_gets_503(env, stream):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=2, max_len=256, kv_tokens=POOL_TOKENS,
                     eos_id=tokenizer.eos_token_id)
    with TestClient(app) as client:
        r = client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 4096,
                                                 "temperature": 0.0, "stream": stream})
        assert r.status_code == 503 and "KV Cache OOM" in r.json()["detail"]
        assert client.get("/health").status_code == 200


# --- 2. streaming ---------------------------------------------------------------
def test_failure_before_the_first_token_is_a_plain_503(env):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=2, max_len=256, eos_id=tokenizer.eos_token_id)
    crash_runner(app)
    with TestClient(app) as client:
        with client.stream("POST", "/v1/completions", json={
                "prompt": "Hello", "max_tokens": 8, "temperature": 0.0, "stream": True}) as resp:
            assert resp.status_code == 503                       # not a 200 stream that dies
            resp.read()
            assert "simulated step failure" in resp.json()["detail"]


def test_failure_mid_stream_ends_the_stream_with_an_error_event(env):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=2, max_len=256, eos_id=tokenizer.eos_token_id)
    with TestClient(app) as client:
        for path, payload in (("completions", {"prompt": "Hello"}),
                              ("chat/completions", {"messages": [{"role": "user", "content": "Hello"}]})):
            run = crash_runner(app, succeed_first=1)             # the prefill succeeds, the decode fails
            events = []
            with client.stream("POST", f"/v1/{path}", json={**payload, "max_tokens": 8, "temperature": 0.0,
                                                            "stream": True}) as resp:
                assert resp.status_code == 200                   # the stream had already started
                assert resp.headers["content-type"].startswith("text/event-stream")
                events = list(sse_events(resp.iter_lines()))
            assert events[-1] == "[DONE]"
            assert events[-2]["choices"][0]["finish_reason"] == "error"
            assert events[-3]["error"] == {"message": "KV Cache OOM: simulated step failure",
                                           "type": "engine_error", "code": 503}
            assert len(events) >= 4 and "error" not in events[0]
        app.state.service.engine.runner.run = run
        assert memory_is_released(client)


# --- 3. the real thing: an exhausted paged KV pool -------------------------------
def test_pool_overflow_without_preemption_returns_503(env):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=4, max_len=256, kv_tokens=POOL_TOKENS,
                     eos_id=tokenizer.eos_token_id, preempt=False)
    with TestClient(app) as client:
        responses = concurrent(client, 4)
        assert [r.status_code for r in responses] == [503] * 4, "an exhausted pool must not hang or crash"
        assert all("KV Cache OOM" in r.json()["detail"] for r in responses)
        assert client.get("/health").json()["last_error"]["type"] == "MemoryError"
        assert memory_is_released(client)
        assert concurrent(client, 1)[0].status_code == 200       # the loop is alive
        assert client.get("/health").json()["status"] == "ok"


def test_pool_overflow_with_preemption_serves_every_request(env, reference):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=4, max_len=256, kv_tokens=POOL_TOKENS,
                     eos_id=tokenizer.eos_token_id, preempt=True)
    with TestClient(app) as client:
        responses = concurrent(client, 4)
        assert [r.status_code for r in responses] == [200] * 4
        assert [r.json()["choices"][0]["text"] for r in responses] == [reference] * 4
        assert all(r.json()["choices"][0]["finish_reason"] == "length" for r in responses)
        stats = client.get("/debug/memory").json()
        assert stats["preemptions"] > 0 and memory_is_released(client)
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "failed_steps": 0, "last_error": None}
        assert not app.state.service.active
