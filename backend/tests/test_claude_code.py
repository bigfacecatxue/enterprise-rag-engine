"""Tests for the subscription-backed Claude client."""

import json
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from rag_engine.llm.claude_code import ClaudeCodeClient, ClaudeCodeError, UsageLimitError

SIGNED_IN = {"authMethod": "claude.ai", "subscriptionType": "pro"}


def _cli(reply, status=SIGNED_IN, returncode=0):
    """Patch subprocess.run to act as the claude CLI."""

    def run(cmd, **kwargs):
        if cmd[1] == "auth":
            return CompletedProcess(cmd, 0, json.dumps(status), "")
        return CompletedProcess(cmd, returncode, json.dumps(reply), "")

    return patch("rag_engine.llm.claude_code.subprocess.run", side_effect=run)


def test_api_key_never_reaches_the_cli(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-paid")
    with _cli({"result": "hi"}) as run:
        assert ClaudeCodeClient().run("p", model="m") == "hi"
    assert run.call_count == 2
    for call in run.call_args_list:
        assert "ANTHROPIC_API_KEY" not in call.kwargs["env"]


@pytest.mark.parametrize(
    "status", [{"authMethod": "api_key"}, {"authMethod": "claude.ai"}, {}]
)
def test_refuses_to_run_without_a_subscription(status):
    with _cli({"result": "hi"}, status=status), pytest.raises(ClaudeCodeError):
        ClaudeCodeClient().run("p", model="m")


def test_replies_are_cached_per_request(tmp_path):
    client = ClaudeCodeClient(cache_dir=tmp_path)
    with _cli({"structured_output": {"ok": True}}) as run:
        for _ in range(2):
            assert client.run("p", model="m", schema={"type": "object"}) == {"ok": True}
        assert run.call_count == 2  # auth check + one prompt
        client.run("other", model="m", schema={"type": "object"})
        assert run.call_count == 3


def test_failures_raise_and_are_not_cached(tmp_path):
    client = ClaudeCodeClient(cache_dir=tmp_path)
    failing = _cli({"is_error": True, "result": "boom"}, returncode=1)
    with failing, pytest.raises(ClaudeCodeError, match="boom"):
        client.run("p", model="m")
    assert list(tmp_path.iterdir()) == []


def test_usage_limit_has_its_own_error():
    reply = {"is_error": True, "result": "You've hit your session limit"}
    with _cli(reply, returncode=1), pytest.raises(UsageLimitError):
        ClaudeCodeClient().run("p", model="m")


def test_works_as_an_anthropic_client():
    with _cli({"result": "answer"}):
        response = ClaudeCodeClient().messages.create(
            model="m", max_tokens=10, temperature=0.0,
            messages=[{"role": "user", "content": "q"}],
        )
    assert response.content[0].text == "answer"


def test_structured_output_through_the_anthropic_interface():
    schema = {"type": "object", "properties": {"filings": {"type": "array"}}}
    with _cli({"structured_output": {"filings": [2]}}) as run:
        response = ClaudeCodeClient().messages.create(
            model="m", max_tokens=10, messages=[{"role": "user", "content": "q"}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
    assert json.loads(response.content[0].text) == {"filings": [2]}
    cmd = run.call_args.args[0]
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == schema
