"""Regression tests for NemoChonk server fixes:
- single-request batch error isolation (one failing slot never kills sibling concurrent requests),
- --no-grammar covering strict: true tools and returning HTTP 400 on JSON response_format,
- /health returning 503 {"status": "loading", "loaded": false} until loaded, then 200 {"status": "ok", "loaded": true}.
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.models.nemochonk import NemoChonk  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TOOL_STRICT = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


class IsolatedErrorBatchEngine(MockEngine):
    """2-slot batch engine: one request ends with finish='error' while a concurrent sibling finishes 'stop'."""

    def __init__(self, tok: ByteTokenizer):
        super().__init__(tok, "healthy reply", max_context=4096, batch=2)
        self.barrier = threading.Barrier(2, timeout=5)
        self.dead = False

    def alive(self) -> bool:
        return not self.dead

    def generate(self, ids, max_new, sampling=None, cancel=None, on_progress=None, **_kw):
        self.requests.append((list(ids), dict(sampling or {})))
        text = self.tok.decode(ids)
        is_bad = "TRIGGER_REDRAW_FAIL" in text
        if "CONCURRENT_PAIR" in text:
            self.barrier.wait()
        if is_bad:
            self.last = {"finish": "error", "reused": 0, "prompt_ms": 1.0, "decode_ms": 1.0}
            return
        for t in self.tok.encode("healthy reply")[:max_new]:
            yield t
        self.last = {"finish": "stop", "reused": 0, "prompt_ms": 1.0, "decode_ms": 1.0}


class TestErrorIsolation(unittest.TestCase):
    def test_single_slot_grammar_error_does_not_kill_sibling_or_engine(self):
        tok = ByteTokenizer()
        dialect = NemoChonk()
        engine = IsolatedErrorBatchEngine(tok)
        svc = Service(engine, tok, dialect.template(), dialect=dialect, grammar=True)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(content: str, stream: bool = False):
                req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    data=json.dumps({
                        "model": "basalt",
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": 16,
                        "stream": stream,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return r.status, r.read().decode()
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, e.read().decode()

            results = {}

            def run(key: str, prompt: str):
                results[key] = post(prompt)

            t_bad = threading.Thread(target=run, args=("bad", "CONCURRENT_PAIR TRIGGER_REDRAW_FAIL"))
            t_ok = threading.Thread(target=run, args=("ok", "CONCURRENT_PAIR sibling request"))
            t_bad.start()
            t_ok.start()
            t_bad.join(10)
            t_ok.join(10)

            self.assertEqual(results["bad"][0], 500)
            self.assertIn("error", json.loads(results["bad"][1]))
            self.assertEqual(results["ok"][0], 200)
            self.assertEqual(json.loads(results["ok"][1])["choices"][0]["message"]["content"], "healthy reply")
            self.assertTrue(engine.alive())

            # Follow-up request succeeds on the same live engine without restart.
            code, body = post("follow-up after isolated error")
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "healthy reply")
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestNoGrammarStrict(unittest.TestCase):
    def test_no_grammar_blocks_strict_tools_and_rejects_json_formats(self):
        tok = ByteTokenizer()
        dialect = NemoChonk()
        engine = MockEngine(tok, "plain reply", max_context=4096)
        svc = Service(engine, tok, dialect.template(), dialect=dialect, grammar=False)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(body: dict):
                req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    data=json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], **body}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())

            # strict: true tools succeed with NO grammar attached
            for tc in (None, "auto", "required", {"type": "function", "function": {"name": "get_weather"}}):
                payload = {"tools": [TOOL_STRICT]}
                if tc is not None:
                    payload["tool_choice"] = tc
                code, _ = post(payload)
                self.assertEqual(code, 200)
                self.assertIsNone(engine.requests[-1][1].get("_grammar"))

            # json_schema (strict: true and false) + json_object return HTTP 400 citing --no-grammar
            for fmt in (
                {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA, "strict": True}},
                {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA, "strict": False}},
                {"type": "json_object"},
            ):
                code, body = post({"response_format": fmt})
                self.assertEqual(code, 400)
                self.assertIn("--no-grammar", body["error"]["message"])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestHealthReadiness(unittest.TestCase):
    def test_health_503_loading_then_200_ok(self):
        tok = ByteTokenizer()
        dialect = NemoChonk()

        class ToggleEngine(MockEngine):
            is_up = False

            def alive(self) -> bool:
                return self.is_up

        engine = ToggleEngine(tok, "ok", max_context=65536)
        svc = Service(engine, tok, dialect.template(), dialect=dialect, grammar=True)
        svc.loading = True
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def get_health():
                try:
                    with urllib.request.urlopen(base + "/health", timeout=5) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())

            code, body = get_health()
            self.assertEqual(code, 503)
            self.assertEqual(body["status"], "loading")
            self.assertFalse(body["loaded"])

            engine.is_up = True
            svc.loading = False
            code, body = get_health()
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "ok")
            self.assertTrue(body["loaded"])
            self.assertEqual(body["max_context"], 65536)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
