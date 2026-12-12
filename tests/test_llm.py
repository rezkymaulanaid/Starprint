import copy
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import llm
import research
from llm import FatalLLMError, LLMSettings, RateLimitError, chat_json, resolve_settings
from utils import ResearchError

ENV_NAMES = (
    "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY",
    "GROQ_API_KEY", "GROQ_MODEL", "OPENROUTER_API_KEY", "OPENAI_API_KEY",
)


@pytest.fixture()
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _cfg(**research_cfg):
    return {"research": research_cfg}


# ---- settings resolution -----------------------------------------------------

def test_default_is_groq_with_its_free_plan_pacing(clean_env, cfg):
    settings = resolve_settings(cfg, api_key="k")
    assert settings.provider == "groq"
    assert settings.base_url == "https://api.groq.com/openai/v1"
    assert settings.model == "openai/gpt-oss-120b"
    assert settings.pause_seconds == 62
    assert settings.max_tokens_field == "max_completion_tokens"
    assert settings.extra_body == {"reasoning_effort": "low"}


def test_env_switches_provider_without_touching_the_config(clean_env, cfg):
    clean_env.setenv("LLM_PROVIDER", "openrouter")
    clean_env.setenv("LLM_MODEL", "vendor/model-x")
    clean_env.setenv("LLM_API_KEY", "sk-generic")
    settings = resolve_settings(cfg)
    assert settings.base_url == "https://openrouter.ai/api/v1"
    assert settings.model == "vendor/model-x"
    assert settings.api_key == "sk-generic"
    assert settings.pause_seconds == 0
    assert settings.max_tokens_field == "max_tokens"
    assert "reasoning_effort" not in settings.extra_body


def test_providers_without_a_default_model_demand_one(clean_env):
    clean_env.setenv("LLM_API_KEY", "k")
    with pytest.raises(ResearchError, match="No model configured"):
        resolve_settings(_cfg(provider="openrouter"))
    with pytest.raises(ResearchError, match="No model configured"):
        resolve_settings(_cfg(provider="openai"))


def test_custom_provider_needs_a_base_url(clean_env):
    clean_env.setenv("LLM_API_KEY", "k")
    with pytest.raises(ResearchError, match="needs a base URL"):
        resolve_settings(_cfg(provider="custom", model="m"))
    settings = resolve_settings(_cfg(provider="custom", model="m", base_url="https://gw.example.com/v1"))
    assert settings.base_url == "https://gw.example.com/v1"
    assert settings.pause_seconds == 0


def test_base_url_is_validated_and_tidied(clean_env):
    clean_env.setenv("LLM_API_KEY", "k")
    base = {"provider": "custom", "model": "m"}
    tidy = resolve_settings(_cfg(**base, base_url="https://gw.example.com/v1/chat/completions/"))
    assert tidy.base_url == "https://gw.example.com/v1"
    assert resolve_settings(_cfg(**base, base_url="http://localhost:1234/v1")).base_url == "http://localhost:1234/v1"
    for bad in ("http://gw.example.com/v1", "gw.example.com/v1", "ftp://x/v1", "https://user:pw@gw.example.com/v1"):
        with pytest.raises(ResearchError):
            resolve_settings(_cfg(**base, base_url=bad))


def test_missing_key_message_names_every_accepted_variable(clean_env):
    with pytest.raises(ResearchError, match="LLM_API_KEY or GROQ_API_KEY"):
        resolve_settings(_cfg())
    with pytest.raises(ResearchError, match="OPENROUTER_API_KEY"):
        resolve_settings(_cfg(provider="openrouter", model="m"))


def test_key_precedence_and_blank_values(clean_env):
    clean_env.setenv("GROQ_API_KEY", "provider-key")
    assert resolve_settings(_cfg()).api_key == "provider-key"
    clean_env.setenv("LLM_API_KEY", "generic-key")
    assert resolve_settings(_cfg()).api_key == "generic-key"
    assert resolve_settings(_cfg(), api_key="explicit").api_key == "explicit"
    clean_env.setenv("LLM_API_KEY", "")           # empty GitHub secrets arrive as ""
    assert resolve_settings(_cfg()).api_key == "provider-key"


def test_legacy_groq_model_variable_only_applies_to_groq(clean_env):
    clean_env.setenv("GROQ_MODEL", "legacy/model")
    clean_env.setenv("LLM_API_KEY", "k")
    assert resolve_settings(_cfg()).model == "legacy/model"
    assert resolve_settings(_cfg(provider="openrouter", model="chosen/model")).model == "chosen/model"


def test_the_key_never_appears_in_repr(clean_env):
    settings = resolve_settings(_cfg(), api_key="sk-very-secret")
    assert "sk-very-secret" not in repr(settings)


def test_bad_config_values_fail_loudly(clean_env):
    clean_env.setenv("LLM_API_KEY", "k")
    with pytest.raises(ResearchError, match="Unknown research.provider"):
        resolve_settings(_cfg(provider="nope"))
    with pytest.raises(ResearchError, match="max_tokens_field"):
        resolve_settings(_cfg(max_tokens_field="max_len"))
    with pytest.raises(ResearchError, match="extra_body must be a mapping"):
        resolve_settings(_cfg(extra_body=["x"]))


# ---- one request against a fake transport ------------------------------------

class _Resp:
    def __init__(self, status, text="", headers=None, json_body=None):
        self.status_code, self.text, self.headers, self._json = status, text, headers or {}, json_body

    def json(self):
        if self._json is None:
            raise ValueError("not json")
        return self._json


def _completion(content, finish="stop"):
    return _Resp(200, json_body={"choices": [{"message": {"content": content}, "finish_reason": finish}]})


def _settings(**over):
    values = dict(
        provider="custom", base_url="https://gw.example.com/v1", model="m", pause_seconds=0.0,
        max_tokens=100, max_tokens_field="max_tokens", api_key="sk-secret-123",
    )
    values.update(over)
    return LLMSettings(**values)


def _script(monkeypatch, replies):
    seen = []

    def fake_post(url, headers, json, timeout):
        seen.append({"url": url, "headers": headers, "payload": dict(json)})
        return replies.pop(0)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    return seen


def test_request_shape_headers_and_extra_fields(monkeypatch):
    seen = _script(monkeypatch, [_completion('{"ok": true}')])
    settings = _settings(extra_body={"reasoning": {"effort": "low"}}, extra_headers={"X-Title": "Starprint"})
    assert chat_json("user", "system", settings) == {"ok": True}
    call = seen[0]
    assert call["url"] == "https://gw.example.com/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-secret-123"
    assert call["headers"]["X-Title"] == "Starprint"
    assert call["payload"]["reasoning"] == {"effort": "low"}
    assert call["payload"]["max_tokens"] == 100 and "max_completion_tokens" not in call["payload"]
    assert call["payload"]["messages"][0] == {"role": "system", "content": "system"}


def test_unsupported_json_mode_and_temperature_are_dropped(monkeypatch):
    seen = _script(monkeypatch, [
        _Resp(400, "response_format is not supported by this model"),
        _Resp(400, "Unsupported value: temperature does not support 0.85"),
        _completion('{"ok": 1}'),
    ])
    assert chat_json("u", "s", _settings()) == {"ok": 1}
    assert "response_format" in seen[0]["payload"] and "temperature" in seen[0]["payload"]
    assert "response_format" not in seen[1]["payload"] and "temperature" in seen[1]["payload"]
    assert "response_format" not in seen[2]["payload"] and "temperature" not in seen[2]["payload"]


def test_token_field_is_swapped_once_when_rejected(monkeypatch):
    seen = _script(monkeypatch, [
        _Resp(400, "Unsupported parameter: 'max_tokens' is not supported. Use 'max_completion_tokens'."),
        _completion("{}"),
    ])
    chat_json("u", "s", _settings(max_tokens_field="max_tokens"))
    assert "max_tokens" in seen[0]["payload"]
    assert "max_completion_tokens" in seen[1]["payload"] and "max_tokens" not in seen[1]["payload"]
    # Rejecting the second name too is a real error, not an endless swap.
    _script(monkeypatch, [_Resp(400, "bad max_tokens"), _Resp(400, "bad max_completion_tokens")])
    with pytest.raises(FatalLLMError, match="HTTP 400"):
        chat_json("u", "s", _settings())


def test_a_parameter_you_set_yourself_is_never_dropped(monkeypatch):
    seen = _script(monkeypatch, [_Resp(400, "temperature invalid")])
    with pytest.raises(FatalLLMError):
        chat_json("u", "s", _settings(extra_body={"temperature": 5}))
    assert len(seen) == 1


@pytest.mark.parametrize("status,needle", [
    (401, "Authentication failed"), (403, "Authentication failed"),
    (402, "out of credits"), (404, "Check the base URL"), (422, "HTTP 422"),
])
def test_client_errors_are_fatal_with_a_hint(monkeypatch, status, needle):
    seen = _script(monkeypatch, [_Resp(status, "nope")])
    with pytest.raises(FatalLLMError, match=needle):
        chat_json("u", "s", _settings())
    assert len(seen) == 1                      # no pointless retries


def test_error_text_never_leaks_the_key(monkeypatch):
    _script(monkeypatch, [_Resp(418, "echo of sk-secret-123 in the body")])
    with pytest.raises(FatalLLMError) as caught:
        chat_json("u", "s", _settings())
    assert "sk-secret-123" not in str(caught.value) and "***" in str(caught.value)


def test_rate_limits_carry_retry_after(monkeypatch):
    _script(monkeypatch, [_Resp(429, "slow", headers={"retry-after": "7.5"})])
    with pytest.raises(RateLimitError) as caught:
        chat_json("u", "s", _settings())
    assert caught.value.retry_after == 7.5
    _script(monkeypatch, [_Resp(429, "Please try again in 14m22.4s.")])
    with pytest.raises(RateLimitError) as caught:
        chat_json("u", "s", _settings())
    assert abs(caught.value.retry_after - 862.4) < 0.01
    _script(monkeypatch, [_Resp(413, "too large")])
    with pytest.raises(RateLimitError):
        chat_json("u", "s", _settings())


def test_server_errors_and_network_failures_are_retryable_not_fatal(monkeypatch):
    _script(monkeypatch, [_Resp(503, "down")])
    with pytest.raises(ResearchError) as caught:
        chat_json("u", "s", _settings())
    assert not isinstance(caught.value, FatalLLMError)

    def boom(*a, **k):
        raise llm.requests.ConnectionError("connection refused")

    monkeypatch.setattr(llm.requests, "post", boom)
    with pytest.raises(ResearchError, match="Could not reach") as caught:
        chat_json("u", "s", _settings())
    assert not isinstance(caught.value, FatalLLMError)


def test_html_instead_of_json_points_at_the_base_url(monkeypatch):
    _script(monkeypatch, [_Resp(200, "<html>", headers={"content-type": "text/html"})])
    with pytest.raises(FatalLLMError, match="did not return JSON.*web page"):
        chat_json("u", "s", _settings())


def test_odd_but_valid_response_shapes(monkeypatch):
    parts = [{"type": "text", "text": '{"a": '}, {"type": "text", "text": "1}"}]
    _script(monkeypatch, [_completion(parts)])
    assert chat_json("u", "s", _settings()) == {"a": 1}
    _script(monkeypatch, [_completion('```json\n{"a": 2}\n```')])
    assert chat_json("u", "s", _settings()) == {"a": 2}
    _script(monkeypatch, [_completion('Sure! Here it is: {"a": 3} Hope it helps.')])
    assert chat_json("u", "s", _settings()) == {"a": 3}


@pytest.mark.parametrize("reply,needle", [
    (_Resp(200, json_body={"error": {"message": "overloaded"}}), "returned an error"),
    (_Resp(200, json_body={"choices": []}), "no choices"),
    (_Resp(200, json_body={"choices": [{"error": {"code": 502, "message": "upstream died"}, "message": {"content": ""}}]}), "upstream died"),
    (_Resp(200, json_body=[1, 2]), "not an object"),
    (_completion(""), "empty completion"),
    (_completion('{"a":', finish="length"), "cut off"),
    (_completion("no json here"), "no JSON object"),
])
def test_bad_completions_raise_research_errors(monkeypatch, reply, needle):
    _script(monkeypatch, [reply])
    with pytest.raises(ResearchError, match=needle):
        chat_json("u", "s", _settings())


# ---- end to end over a real socket (a local OpenAI-compatible server) ---------

class _FakeProvider:
    """A tiny OpenAI-compatible server, so the real `requests` stack is exercised."""

    def __init__(self, respond):
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                status, ctype, payload = respond(body)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _answer(sample_episode):
    def respond(body):
        prompt = body["messages"][-1]["content"]
        number = int(re.search(r"Create variant (\d) of 3", prompt).group(1))
        content = json.dumps({"thesis": sample_episode["thesis"], "variant": sample_episode["variants"][number - 1]})
        return 200, "application/json", {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    return respond


def _run(monkeypatch, cfg, server_url, **research_cfg):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    monkeypatch.setenv("LLM_API_KEY", "sk-e2e")
    run_cfg = copy.deepcopy(cfg)
    run_cfg["research"] = {"provider": "custom", "model": "my-model", "base_url": server_url, **research_cfg}
    return research.generate_episode(
        {"id": "x", "topic": "T", "thesis_angle": "a"}, [], run_cfg, "2026-12-14"
    )


def test_end_to_end_with_a_custom_openai_compatible_server(monkeypatch, cfg, sample_episode):
    server = _FakeProvider(_answer(sample_episode))
    try:
        episode = _run(monkeypatch, cfg, server.url)
    finally:
        server.close()
    assert [v["variant"] for v in episode["variants"]] == [1, 2, 3]
    assert len(server.requests) == 3
    first = server.requests[0]
    assert first["path"] == "/v1/chat/completions"
    assert first["auth"] == "Bearer sk-e2e"
    assert first["body"]["model"] == "my-model" and first["body"]["max_tokens"] == 5500


def test_end_to_end_adapts_to_a_picky_provider(monkeypatch, cfg, sample_episode):
    answer = _answer(sample_episode)

    def picky(body):
        if "response_format" in body:
            return 400, "application/json", {"error": {"message": "response_format is not supported"}}
        if "max_tokens" in body:
            return 400, "application/json", {"error": {"message": "Use max_completion_tokens instead of max_tokens"}}
        return answer(body)

    server = _FakeProvider(picky)
    try:
        episode = _run(monkeypatch, cfg, server.url)
    finally:
        server.close()
    assert len(episode["variants"]) == 3
    assert "max_completion_tokens" in server.requests[-1]["body"]


def test_end_to_end_bad_key_stops_at_once(monkeypatch, cfg, sample_episode):
    server = _FakeProvider(lambda body: (401, "application/json", {"error": {"message": "Invalid API key"}}))
    try:
        with pytest.raises(FatalLLMError, match="Authentication failed"):
            _run(monkeypatch, cfg, server.url)
    finally:
        server.close()
    assert len(server.requests) == 1


def test_end_to_end_wrong_base_url_gives_a_clear_error(monkeypatch, cfg):
    server = _FakeProvider(lambda body: (200, "text/html", b"<html>dashboard</html>"))
    try:
        with pytest.raises(FatalLLMError, match="web page"):
            _run(monkeypatch, cfg, server.url)
    finally:
        server.close()


def test_end_to_end_rate_limit_then_success(monkeypatch, cfg, sample_episode):
    answer, state = _answer(sample_episode), {"limited": False}

    def respond(body):
        if not state["limited"]:
            state["limited"] = True
            return 429, "application/json", {"error": {"message": "slow down"}}
        return answer(body)

    sleeps = []
    monkeypatch.setattr(research.time, "sleep", sleeps.append)
    server = _FakeProvider(respond)
    try:
        episode = _run(monkeypatch, cfg, server.url, pause_seconds=0)
    finally:
        server.close()
    assert len(episode["variants"]) == 3 and len(server.requests) == 4
