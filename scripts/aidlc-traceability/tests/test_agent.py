# SPDX-License-Identifier: MIT
# Copyright (c) 2026 AIDLC Traceability Tool Contributors
"""Agent tests: the real strands/boto3/urllib3 stack against a local fake AWS endpoint."""

from __future__ import annotations

import json
import struct
import threading
from binascii import crc32
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from traceability.agent import (
    create_component_code_agent,
    create_req_story_agent,
    run_component_code_analysis,
    run_req_story_analysis,
)
from tests.conftest import make_artifact

STS_RESPONSE = (
    b'<GetCallerIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetCallerIdentityResult>'
    b"<Arn>arn:aws:iam::123456789012:user/t</Arn><UserId>t</UserId><Account>123456789012</Account>"
    b"</GetCallerIdentityResult></GetCallerIdentityResponse>"
)


def _event(name: str, payload: dict) -> bytes:
    """Encode one AWS event-stream message."""
    headers = b""
    for key, value in ((":message-type", "event"), (":event-type", name), (":content-type", "application/json")):
        headers += bytes([len(key)]) + key.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", crc32(prelude)) + headers + body
    return message + struct.pack(">I", crc32(message))


def _reply(delta: dict, stop_reason: str, start: dict | None = None) -> bytes:
    events = [("messageStart", {"role": "assistant"})]
    if start:
        events.append(("contentBlockStart", {"contentBlockIndex": 0, "start": start}))
    events += [
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": delta}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": stop_reason}),
        ("metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}),
    ]
    return b"".join(_event(name, payload) for name, payload in events)


@pytest.fixture
def bedrock(monkeypatch, tmp_path):
    """Serve queued Bedrock replies on localhost; yields (replies, received request bodies)."""
    replies: list[bytes] = []
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.endswith("/converse-stream"):
                requests.append(json.loads(body))
                content_type, data = "application/vnd.amazon.eventstream", replies.pop(0)
            else:
                content_type, data = "text/xml", STS_RESPONSE
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
    yield replies, requests
    server.shutdown()
    server.server_close()


def test_req_story_agent_round_trip(bedrock):
    replies, requests = bedrock
    answer = {
        "relationships": [
            {"source_id": "FR-001", "target_id": "US-1.1", "relationship_type": "implemented_by"},
            {"source_id": "FR-001", "target_id": "NOPE"},
        ],
        "insights": "ok",
    }
    replies.append(_reply({"text": json.dumps(answer)}, "end_turn"))

    rels, insights = run_req_story_analysis(
        create_req_story_agent(), [make_artifact("FR-001")], [make_artifact("US-1.1")]
    )

    assert [(r.source_id, r.target_id, r.relationship_type) for r in rels] == [("FR-001", "US-1.1", "implemented_by")]
    assert insights == ["Skipped 1 invalid relationships", "ok"]
    assert "requirements traceability specialist" in requests[0]["system"][0]["text"]


def test_component_code_agent_runs_tool(bedrock, tmp_path):
    replies, requests = bedrock
    source = tmp_path / "settings.py"
    source.write_text("class ConfigManager: ...\n", encoding="utf-8")
    replies.append(
        _reply(
            {"toolUse": {"input": json.dumps({"file_path": str(source)})}},
            "tool_use",
            start={"toolUse": {"toolUseId": "t1", "name": "read_source_code_file"}},
        )
    )
    answer = {"relationships": [{"source_id": "ConfigManager", "target_id": "CODE:settings.py"}]}
    replies.append(_reply({"text": json.dumps(answer)}, "end_turn"))

    rels, _ = run_component_code_analysis(
        create_component_code_agent(), [make_artifact("ConfigManager")], [make_artifact("CODE:settings.py")]
    )

    assert [(r.source_id, r.target_id) for r in rels] == [("ConfigManager", "CODE:settings.py")]
    assert requests[0]["toolConfig"]["tools"][0]["toolSpec"]["name"] == "read_source_code_file"
    tool_result = requests[1]["messages"][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == "success"
    assert "class ConfigManager" in tool_result["content"][0]["text"]
