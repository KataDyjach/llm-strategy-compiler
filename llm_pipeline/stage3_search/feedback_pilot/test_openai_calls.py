from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from llm_pipeline.stage3_search.feedback_pilot import openai_calls as p


SETTINGS = p.OpenAISettings("gpt-5.4-2026-03-05", "medium", 16000, 2.5, 0.25, 15.0)
BODY = b'{"request":"Propose one configuration for trial 9."}'


class Fake:
    offline_only = True

    def __init__(self):
        self.payloads = []
        self.raw = {
            "id": "resp_fixture", "object": "response", "model": SETTINGS.model, "status": "completed",
            "service_tier": "default",
            "output": [{"type": "reasoning", "summary": [{"text": "hidden"}]},
                       {"type": "message", "role": "assistant", "phase": "commentary",
                        "content": [{"type": "output_text", "text": "intermediate"}]},
                       {"type": "message", "role": "assistant", "phase": "final_answer",
                        "content": [{"type": "output_text", "text": '{"factors":5}'}]}],
            "usage": {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300,
                      "input_tokens_details": {"cached_tokens": 60},
                      "output_tokens_details": {"reasoning_tokens": 80}},
        }

    def send(self, payload):
        self.payloads.append(deepcopy(payload))
        return self.raw


def test_stateless_text_envelope_receipt_budget_and_replay(tmp_path):
    fake = Fake()
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    assert client.call("scalar", BODY, 9) == '{"factors":5}'
    assert fake.payloads == [{"input": [{"role": "user", "content": BODY.decode()}],
                             "model": SETTINGS.model, "reasoning": {"effort": "medium"},
                             "max_output_tokens": 16000, "store": False, "service_tier": "default"}]
    assert (tmp_path / "requests/scalar_009.json").read_bytes() == BODY
    saved = json.loads((tmp_path / "replies/scalar_009.json").read_bytes())
    assert saved["response"] == fake.raw and client.has_receipt("scalar", 9)
    assert saved["response_sha256"] == sha256(p._encoded(fake.raw)).hexdigest()
    totals = client.summary()
    assert totals["calls"] == 1
    assert totals["usd"] == pytest.approx((140 * 2.5 + 60 * 0.25 + 100 * 15) / 1e6)
    assert totals["arms"]["scalar"]["usage"]["reasoning_tokens"] == 80
    assert p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake).call("scalar", BODY, 9) == '{"factors":5}'
    assert len(fake.payloads) == 1
    with pytest.raises(RuntimeError, match="Changed request"):
        client.call("scalar", BODY + b" ", 9)
    with pytest.raises(RuntimeError, match="Inconsistent saved"):
        p.OpenAICalls(tmp_path, replace(SETTINGS, reasoning_effort="high"), 2, adapter=fake).summary()


def test_mixed_cache_lifetimes_and_reasoning_billed_once(tmp_path):
    fake = Fake()
    fake.raw["usage"]["input_tokens_details"].update(cache_write_tokens=40, cache_write_tokens_details={
        "ttl_30m_tokens": 30, "ttl_12h_tokens": 10})
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    client.call("financial", BODY, 9)
    assert client.summary()["usd"] == pytest.approx((2.5*(100+1.25*30+2.5*10) + 60*0.25 + 100*15) / 1e6)


@pytest.mark.parametrize("status,refuse", [("incomplete", False), ("completed", True)])
def test_incomplete_and_refusal_lose_one_trial_and_keep_usage(tmp_path, status, refuse):
    fake = Fake()
    fake.raw["status"] = status
    if refuse:
        fake.raw["output"][-1]["content"].append({"type": "refusal", "refusal": "declined"})
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    assert client.call("financial", BODY, 9) == ""
    assert client.call("financial", BODY, 9) == ""
    assert client.summary()["calls"] == 1 and client.summary()["usd"] > 0 and len(fake.payloads) == 1


def test_uncertain_dispatch_blocks_resumption_and_other_arm(tmp_path):
    class Timeout(Fake):
        def send(self, payload):
            self.payloads.append(payload)
            raise TimeoutError("interrupted")

    fake = Timeout()
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    with pytest.raises(RuntimeError, match="Unresolved OpenAI dispatch"):
        client.call("scalar", BODY, 9)
    resumed = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    for arm in ("scalar", "financial"):
        with pytest.raises(RuntimeError, match="Unresolved dispatch"):
            resumed.call(arm, BODY, 9)
    assert len(fake.payloads) == 1
    incident, = (tmp_path / "incidents").glob("*.json")
    assert json.loads(incident.read_bytes())["dispatch_id"]


def test_changed_raw_receipt_and_wrong_model_stop_replay(tmp_path):
    fake = Fake()
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    client.call("scalar", BODY, 9)
    path = tmp_path / "replies/scalar_009.json"
    saved = json.loads(path.read_bytes())
    saved["response"]["output"][-1]["content"][0]["text"] = "tampered"
    path.write_text(json.dumps(saved))
    with pytest.raises(RuntimeError, match="Inconsistent saved"):
        client.call("scalar", BODY, 9)
    assert len(fake.payloads) == 1
    fake.raw["model"] = "gpt-different"
    wrong = p.OpenAICalls(tmp_path / "other", SETTINGS, 2, adapter=fake)
    with pytest.raises(RuntimeError, match="Unexpected provider"):
        wrong.call("financial", BODY, 9)
    assert wrong.has_receipt("financial", 9)


def test_budget_and_transport_guards_before_dispatch(tmp_path):
    fake = Fake()
    client = p.OpenAICalls(tmp_path, SETTINGS, 0.01, adapter=fake)
    with pytest.raises(RuntimeError, match="Spending ceiling"):
        client.call("financial", BODY, 9)
    assert not list((tmp_path / "intents").iterdir()) and not fake.payloads
    with pytest.raises(ValueError, match="explicitly offline"):
        p.OpenAICalls(tmp_path, SETTINGS, 2)
    with pytest.raises(ValueError, match="paid path"):
        p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake, paid=True)


def test_max_tokens_only_grades_visible_final_text(tmp_path):
    fake = Fake()
    fake.raw.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    fake.raw["output"][-1]["status"] = "incomplete"
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, adapter=fake)
    assert client.call("scalar", BODY, 9) == '{"factors":5}'
    fake.raw["id"] = "resp_empty"
    fake.raw["output"] = fake.raw["output"][:-1]
    assert client.call("scalar", BODY, 10) == ""
    assert client.summary()["calls"] == 2


@pytest.mark.parametrize("status,code,eligible", [(401, "invalid_api_key", True), (429, "rate_limit_exceeded", True),
                                                  (429, "credit_balance_exhausted", False), (503, "overload", False)])
def test_explicit_recovery_of_confirmed_rejections_only(tmp_path, monkeypatch, status, code, eligible):
    import httpx
    monkeypatch.setenv("OPENAI_API_KEY", "fake-no-network")
    time_now = [1000.0]
    monkeypatch.setattr(p.time, "time", lambda: time_now[0])
    sent = []
    def send(url, *, json, headers, timeout, follow_redirects):
        assert url == p.ENDPOINT and follow_redirects is False and timeout == 600
        sent.append(json)
        request = httpx.Request("POST", url, headers=headers)
        if len(sent) == 1:
            return httpx.Response(status, json={"error": {"code": code, "type": "error", "message": "omit me"}},
                                  headers={"x-request-id": "req_test", "retry-after": "10"}, request=request)
        return httpx.Response(200, json=Fake().raw, request=request)
    monkeypatch.setattr(httpx, "post", send)
    client = p.OpenAICalls(tmp_path, SETTINGS, 2, paid=True)
    with pytest.raises(RuntimeError, match="no automatic retry"):
        client.call("financial", BODY, 9)
    dispatch = json.loads((tmp_path / "intents/financial_009.json").read_bytes())["dispatch_id"]
    with pytest.raises(RuntimeError, match="Unresolved dispatch"):
        client.call("financial", BODY, 9)
    assert len(sent) == 1
    if not eligible:
        with pytest.raises(RuntimeError, match="lacks a verified"):
            p.prepare_retry(tmp_path, "financial", 9, dispatch)
        return
    with pytest.raises(RuntimeError, match="Retry-After"):
        p.prepare_retry(tmp_path, "financial", 9, dispatch)
    time_now[0] += 11
    p.prepare_retry(tmp_path, "financial", 9, dispatch)
    assert len(sent) == 1 and (tmp_path / "rejected_attempts" / (dispatch + ".json")).is_file()
    assert client.call("financial", BODY, 9) == '{"factors":5}'
    assert sent[0] == sent[1] and client.summary()["calls"] == 1
