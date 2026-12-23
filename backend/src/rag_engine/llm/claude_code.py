"""Claude client that runs on a Claude subscription via the Claude Code CLI.

Used by the evaluation framework so that eval runs never bill the Claude API.
Responses are cached on disk: rerunning an interrupted eval only pays for the
calls that had not finished.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

# Any of these would make the CLI bill somewhere other than the subscription.
_BILLING_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_PROFILE",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)

_USAGE_LIMIT = re.compile(r"(usage|session|weekly|rate) limit|hit your .*limit", re.IGNORECASE)


class ClaudeCodeError(RuntimeError):
    """A CLI call failed or returned something unusable."""


class UsageLimitError(ClaudeCodeError):
    """The subscription's usage limit was reached; retrying now is pointless."""


def _subscription_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _BILLING_ENV_VARS}


class ClaudeCodeClient:
    """Runs single-turn, tool-free prompts through ``claude -p``.

    Also exposes ``messages.create(...)`` so it can be injected wherever the
    pipeline expects an ``anthropic.Anthropic`` client. The CLI has no
    equivalent of ``temperature`` or ``max_tokens``, so those are ignored.
    """

    def __init__(self, cache_dir: str | Path = "", timeout: float = 300.0) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._timeout = timeout
        self._subscription_checked = False

    @property
    def messages(self) -> ClaudeCodeClient:
        return self

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        system: str = "",
        output_config: dict[str, Any] | None = None,
        **_ignored: Any,
    ) -> SimpleNamespace:
        """Mimic ``Anthropic().messages.create`` for a single user message.

        Supports a JSON schema in ``output_config``, as structured outputs do.
        """
        if len(messages) != 1:
            raise ClaudeCodeError("Only single-turn prompts are supported")
        fmt = (output_config or {}).get("format") or {}
        schema = fmt.get("schema") if fmt.get("type") == "json_schema" else None
        reply = self.run(messages[0]["content"], model=model, system=system, schema=schema)
        text = reply if schema is None else json.dumps(reply)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn"
        )

    def run(
        self,
        prompt: str,
        *,
        model: str,
        system: str = "",
        schema: dict[str, Any] | None = None,
        effort: str = "",
    ) -> Any:
        """Return the reply text, or the validated object if `schema` is given."""
        request = [prompt, model, system, schema, effort]
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        cache_path = self._cache_dir / f"{key}.json" if self._cache_dir else None
        if cache_path and cache_path.exists():
            return json.loads(cache_path.read_text())["reply"]

        reply = self._invoke(prompt, model, system, schema, effort)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Write then rename, so an interrupted run leaves no partial entry.
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"model": model, "reply": reply}))
            tmp.replace(cache_path)
        return reply

    def _invoke(
        self,
        prompt: str,
        model: str,
        system: str,
        schema: dict[str, Any] | None,
        effort: str,
    ) -> Any:
        self._require_subscription()
        cmd = [
            "claude", "-p",
            "--model", model,
            "--output-format", "json",
            "--system-prompt", system or "Follow the user's instructions exactly.",
            # Keep the prompt clean: no tools, plugins, MCP servers or settings.
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        if effort:
            cmd += ["--effort", effort]

        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                env=_subscription_env(),
                cwd=tempfile.gettempdir(),  # outside the repo: no CLAUDE.md
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ClaudeCodeError(f"claude CLI did not complete: {exc}") from exc

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            data = {}
        if proc.returncode != 0 or not data or data.get("is_error"):
            detail = str(data.get("result") or proc.stderr or proc.stdout)[:500]
            if data.get("api_error_status") == 429 or _USAGE_LIMIT.search(detail):
                raise UsageLimitError(detail)
            raise ClaudeCodeError(f"claude CLI failed: {detail}")

        reply = data.get("structured_output") if schema is not None else data.get("result")
        if not reply:
            raise ClaudeCodeError("claude CLI returned an empty reply")
        return reply

    def _require_subscription(self) -> None:
        """Refuse to run unless the CLI is signed in with a claude.ai plan."""
        if self._subscription_checked:
            return
        try:
            proc = subprocess.run(
                ["claude", "auth", "status"],
                capture_output=True, text=True, timeout=30, env=_subscription_env(),
            )
            status = json.loads(proc.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            raise ClaudeCodeError(f"Could not check the Claude sign-in: {exc}") from exc
        if status.get("authMethod") != "claude.ai" or not status.get("subscriptionType"):
            raise ClaudeCodeError(
                "Claude Code is not signed in with a claude.ai subscription. "
                "Run `claude auth login` first; evals never use a paid API key."
            )
        self._subscription_checked = True
