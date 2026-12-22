"""Host-only HTTP bridge exposing the locked-down headless Claude Code CLI to unplug's worker.

Runs natively on the host with zero third-party dependencies (stdlib only) so the Docker worker
container can offload musical post-processing to the host's Claude subscription without mounting
OAuth credentials inside the container or paying for Anthropic API calls.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 256 * 1024
ALLOWED_MODELS = {"opus", "sonnet", "haiku"}
_SEMAPHORE = threading.Semaphore(1)


def _parse_bind(raw: str) -> tuple[str, int]:
    host, _, port_str = (raw or "127.0.0.1:8011").rpartition(":")
    host = host.strip() or "127.0.0.1"
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(f"LLM_BRIDGE_BIND must be an IP address, got {host!r}") from exc
    if addr.is_unspecified or addr.is_global:
        raise ValueError(f"Refusing to bind llm_bridge on non-private/wildcard address: {host}")
    port = int(port_str or "8011")
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid port: {port}")
    return host, port


def invoke_claude_cli(
    *,
    claude_bin: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    timeout_seconds: float = 120.0,
    oauth_token: str = "",
) -> dict[str, Any]:
    """Run headless Claude Code CLI with zero tools inside an empty temp directory."""
    if not claude_bin or not os.path.isfile(claude_bin) or not os.access(claude_bin, os.X_OK):
        raise RuntimeError(f"Claude CLI binary not executable: {claude_bin!r}")
    safe_model = model if model in ALLOWED_MODELS else "opus"

    cmd = [
        claude_bin,
        "-p",
        "--model", safe_model,
        "--tools", "",
        "--restricted",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--permission-prompts", "none",
        "--output-format", "json",
        "--json-schema", json.dumps(json_schema),
        "--system-prompt", system_prompt,
    ]
    env = os.environ.copy()
    if oauth_token:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = oauth_token

    with _SEMAPHORE:
        with tempfile.TemporaryDirectory(prefix="unplug_claude_") as tmpdir:
            try:
                proc = subprocess.run(
                    cmd,
                    input=user_prompt,
                    capture_output=True,
                    text=True,
                    cwd=tmpdir,
                    env=env,
                    timeout=timeout_seconds,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Claude CLI timed out after {timeout_seconds}s") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise RuntimeError(f"Claude CLI exited with code {proc.returncode}: {detail}")

    try:
        envelope = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Claude CLI returned non-JSON stdout") from exc

    if not isinstance(envelope, dict) or envelope.get("is_error"):
        detail = str(envelope.get("result") if isinstance(envelope, dict) else "unknown error")[:300]
        raise RuntimeError(f"Claude CLI error: {detail}")

    structured = envelope.get("structured_output")
    if isinstance(structured, dict):
        return structured

    raw_result = envelope.get("result")
    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Claude CLI result was not valid JSON") from exc
        if isinstance(parsed, dict):
            return parsed

    raise RuntimeError("Claude CLI did not return structured JSON output")


def make_handler(
    *,
    token: str,
    claude_bin: str,
    default_model: str,
    timeout_seconds: float,
    oauth_token: str = "",
):
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"[llm-bridge] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            if not header.startswith("Bearer "):
                return False
            supplied = header[7:].strip()
            return hmac.compare_digest(supplied, token)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self._send_json(200, {
                    "ok": True,
                    "claude_present": os.path.isfile(claude_bin) and os.access(claude_bin, os.X_OK),
                    "model": default_model,
                })
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/refine":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413 if length > MAX_BODY_BYTES else 400, {"ok": False, "error": "Invalid payload size"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"ok": False, "error": "Expected JSON object"})
                return
            system_prompt = payload.get("system_prompt")
            user_prompt = payload.get("user_prompt")
            json_schema = payload.get("json_schema")
            model = payload.get("model") or default_model
            if not isinstance(system_prompt, str) or not isinstance(user_prompt, str) or not isinstance(json_schema, dict):
                self._send_json(400, {"ok": False, "error": "Missing required prompt/schema fields"})
                return
            try:
                data = invoke_claude_cli(
                    claude_bin=claude_bin,
                    model=str(model),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_schema=json_schema,
                    timeout_seconds=timeout_seconds,
                    oauth_token=oauth_token,
                )
            except RuntimeError as exc:
                self._send_json(502, {"ok": False, "error": str(exc)[:300]})
                return
            self._send_json(200, {"ok": True, "data": data})

    return BridgeHandler


def main() -> None:
    token = os.environ.get("LLM_BRIDGE_TOKEN", "").strip()
    if not token:
        raise SystemExit("LLM_BRIDGE_TOKEN is required; refusing to start.")
    bind = os.environ.get("LLM_BRIDGE_BIND", "127.0.0.1:8011")
    host, port = _parse_bind(bind)
    claude_bin = os.environ.get("CLAUDE_BIN", "/home/ubuntu/.local/bin/claude").strip()
    default_model = os.environ.get("CLAUDE_MODEL", "opus").strip() or "opus"
    timeout_seconds = float(os.environ.get("CLAUDE_TIMEOUT_SECONDS", "120"))
    oauth_token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip()

    handler = make_handler(
        token=token,
        claude_bin=claude_bin,
        default_model=default_model,
        timeout_seconds=timeout_seconds,
        oauth_token=oauth_token,
    )
    server = ThreadingHTTPServer((host, port), handler)
    sys.stderr.write(f"[llm-bridge] Listening on {host}:{port} (model={default_model})\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
