import json
from types import SimpleNamespace

import httpx
import pytest

from amlab.llm import (
    CachingClient,
    ChatMessage,
    LLMConfig,
    LLMConfigError,
    LLMError,
    LLMRefusal,
    MeteredClient,
    TokenBudgetExceeded,
    TokenMeter,
    assert_pinned,
    available_providers,
    create_client,
    load_llm_config,
    register_provider,
)
from amlab.llm.providers import AnthropicClient, OpenAICompatibleClient, ScriptedClient


def write_yaml(tmp_path, text):
    p = tmp_path / "llm.yaml"
    p.write_text(text)
    return p


def test_config_resolution_order(tmp_path):
    p = write_yaml(tmp_path, """
default: {provider: anthropic, model: claude-opus-5-5, effort: medium}
critic: {model: claude-sonnet-5-5}
""")
    env = {"AMLAB_LLM_EFFORT": "high", "AMLAB_CRITIC_LLM_MAX_TOKENS": "1234"}
    exp = load_llm_config("experimenter", p, env=env)
    crit = load_llm_config("critic", p, env=env)
    assert (exp.model, exp.effort) == ("claude-opus-5-5", "high")
    assert (crit.model, crit.max_tokens, crit.effort) == ("claude-sonnet-5-5", 1234, "high")
    pinned = load_llm_config("critic", p, env=env, use_env=False)
    assert pinned.effort == "medium" and pinned.max_tokens == 8000


def test_config_errors(tmp_path):
    with pytest.raises(LLMConfigError):
        load_llm_config("experimenter", tmp_path / "missing.yaml", env={})
    p = write_yaml(tmp_path, "default: {provider: x, model: m}\n")
    with pytest.raises(LLMConfigError):
        load_llm_config("experimenter", p, env={"AMLAB_LLM_TEMPERATURE": "hot"})


def test_pinning_and_fingerprint(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-secret-value")
    a = LLMConfig(provider="anthropic", model="m1", effort="low", api_key_env="MY_KEY")
    assert_pinned(a, {"provider": "anthropic", "model": "m1"})
    with pytest.raises(LLMConfigError):
        assert_pinned(a, {"model": "m2"})
    b = a.model_copy(update={"timeout_s": 5})
    assert a.fingerprint() == b.fingerprint()  # timeouts do not change behaviour
    assert a.fingerprint() != a.model_copy(update={"effort": "high"}).fingerprint()
    assert "sk-secret-value" not in json.dumps(a.public_dict())  # only the variable name


def test_registry_extensible():
    class Echo(ScriptedClient):
        provider = "echo"

    register_provider("echo-test", lambda cfg: Echo(["hi"], model=cfg.model))
    assert "echo-test" in available_providers()
    client = create_client(LLMConfig(provider="echo-test", model="e"))
    assert client.complete("s", [ChatMessage("user", "q")]).text == "hi"
    with pytest.raises(LLMConfigError):
        register_provider("echo-test", lambda cfg: client)
    with pytest.raises(LLMConfigError):
        create_client(LLMConfig(provider="nope", model="x"))


def test_scripted_from_file(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(["a", "b"]))
    c = create_client(LLMConfig(provider="scripted", model="s", extra={"replies_file": str(f)}))
    assert [c.complete("", []).text for _ in range(2)] == ["a", "b"]
    with pytest.raises(LLMError):
        c.complete("", [])


def openai_client(handler, monkeypatch, **cfg):
    monkeypatch.setenv("TEST_OAI_KEY", "sk-test")
    config = LLMConfig(provider="openai_compatible", model="gpt-x", base_url="http://llm.test/v1",
                       api_key_env="TEST_OAI_KEY", max_retries=1, **cfg)
    return OpenAICompatibleClient(config, transport=httpx.MockTransport(handler))


def test_openai_compatible_request_and_usage(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "gpt-x-2026", "choices": [{"message": {"content": "ok"},
                                                "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2}})

    client = openai_client(handler, monkeypatch, temperature=0.2)
    resp = client.complete("sys", [ChatMessage("user", "hi")])
    assert resp.text == "ok" and resp.input_tokens == 11 and resp.output_tokens == 2
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert seen["body"]["temperature"] == 0.2


def test_openai_compatible_retries_then_fails(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="busy")

    monkeypatch.setattr("time.sleep", lambda s: None)
    client = openai_client(handler, monkeypatch)
    with pytest.raises(LLMError, match="503"):
        client.complete("s", [ChatMessage("user", "q")])
    assert len(calls) == 2


def test_openai_compatible_content_filter(monkeypatch):
    client = openai_client(lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}),
        monkeypatch)
    with pytest.raises(LLMRefusal):
        client.complete("s", [ChatMessage("user", "q")])


def test_openai_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        OpenAICompatibleClient(LLMConfig(provider="openai_compatible", model="m"))


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_anthropic(stop_reason="end_turn"):
    response = SimpleNamespace(
        stop_reason=stop_reason, model="claude-opus-5-5",
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text="hello")],
        usage=SimpleNamespace(input_tokens=7, output_tokens=3),
        stop_details=SimpleNamespace(category="cyber"))
    return SimpleNamespace(messages=FakeMessages(response))


def test_anthropic_request_shape():
    sdk = fake_anthropic()
    client = AnthropicClient(LLMConfig(provider="anthropic", model="claude-opus-5-5",
                                       effort="medium"), sdk_client=sdk)
    resp = client.complete("sys", [ChatMessage("user", "q")])
    assert resp.text == "hello" and resp.total_tokens == 10
    kw = sdk.messages.kwargs
    assert kw["output_config"] == {"effort": "medium"}
    assert "temperature" not in kw  # not sent unless configured
    assert kw["system"] == "sys" and kw["messages"] == [{"role": "user", "content": "q"}]


def test_anthropic_refusal():
    client = AnthropicClient(LLMConfig(provider="anthropic", model="m"),
                             sdk_client=fake_anthropic("refusal"))
    with pytest.raises(LLMRefusal, match="cyber"):
        client.complete("s", [ChatMessage("user", "q")])


def test_anthropic_missing_key_names_the_variable(monkeypatch):
    pytest.importorskip("anthropic")
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "MY_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(LLMConfigError, match="'MY_KEY'"):
        AnthropicClient(LLMConfig(provider="anthropic", model="m", api_key_env="MY_KEY"))


def test_cli_reports_config_errors_without_traceback(monkeypatch, capsys):
    from amlab.cli.main import main

    monkeypatch.setattr("amlab.cli.main.load_env", lambda: None)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AMLAB_LLM_PROVIDER", "anthropic")
    assert main(["llm-check"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_metered_client_records_and_enforces_cap():
    records = []
    meter = TokenMeter(cap=10)
    client = MeteredClient(ScriptedClient(["x" * 40, "y"]), "experimenter", meter,
                           records.append)
    client.complete("s" * 8, [ChatMessage("user", "q")])
    assert meter.used >= 10 and records[0]["role"] == "experimenter"
    assert records[0]["prompt_sha256"] and records[0]["response"] == "x" * 40
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s", [ChatMessage("user", "q")])


def test_caching_client(tmp_path):
    inner = ScriptedClient(["first"])
    cache = CachingClient(inner, tmp_path, "fp")
    assert cache.complete("s", [ChatMessage("user", "q")]).text == "first"
    assert cache.complete("s", [ChatMessage("user", "q")]).text == "first"  # served from disk
    assert len(inner.calls) == 1


def test_openai_compatible_quota_is_unavailable_without_retry(monkeypatch):
    from amlab.llm import LLMUnavailable

    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": {"type": "insufficient_quota",
                                                   "message": "No spendable credit is left"}})

    client = openai_client(handler, monkeypatch)
    with pytest.raises(LLMUnavailable) as info:
        client.complete("s", [ChatMessage("user", "q")])
    assert info.value.quota and len(calls) == 1


def test_openai_compatible_outage_is_unavailable_but_bad_request_is_not(monkeypatch):
    from amlab.llm import LLMUnavailable

    monkeypatch.setattr("time.sleep", lambda s: None)
    busy = openai_client(lambda r: httpx.Response(429, text="slow down",
                                                  headers={"retry-after": "3"}), monkeypatch)
    with pytest.raises(LLMUnavailable) as info:
        busy.complete("s", [ChatMessage("user", "q")])
    assert not info.value.quota
    bad = openai_client(lambda r: httpx.Response(400, text="bad field"), monkeypatch)
    with pytest.raises(LLMError) as info2:
        bad.complete("s", [ChatMessage("user", "q")])
    assert not isinstance(info2.value, LLMUnavailable)
