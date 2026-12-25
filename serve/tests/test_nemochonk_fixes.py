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


def sse_frames(body):
    frames = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
    if not frames or frames[-1] != "[DONE]":
        raise AssertionError("stream did not end with [DONE]")
    return [json.loads(frame) for frame in frames[:-1]]


class TestTekkenCalls(unittest.TestCase):
    def test_bad_arguments_cannot_complete_or_take_the_next_call(self):
        good = '[TOOL_CALLS]second[CALL_ID]ok[ARGS] {"arg":{"text":"[TOOL_CALLS]}"}}'
        for bad in ('first[ARGS]{"k":}', 'first[ARGS]{"k":', 'first[ARGS]', 'first', 'first[ARGS][]',
                    'first[CALL_ID][ARGS]{}', '[ARGS]{}', 'first[ARGS]{"k":NaN}'):
            reply = "[TOOL_CALLS]" + bad + good
            for stream in (False, True):
                for size in (1, len(reply)):
                    with self.subTest(bad=bad, stream=stream, size=size):
                        parser = NemoChonk().parser(stream_tools=stream)
                        events = [ev for i in range(0, len(reply), size) for ev in parser.feed(reply[i:i + size])]
                        events += parser.finish()
                        calls = [e.call for e in events if e.kind == "tool_call"]
                        self.assertEqual([(c.name, c.id, c.arguments) for c in calls],
                                         [("second", "ok", {"arg": {"text": "[TOOL_CALLS]}"}})])
                        if stream:
                            args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == "ok")
                            self.assertEqual(json.loads(args), calls[0].arguments)
        parser = NemoChonk().parser()
        events = parser.feed('[TOOL_CALLS]first[ARGS]{"k":') + parser.finish()
        self.assertNotIn("tool_call", [e.kind for e in events])

    def test_openai_streams_parallel_calls_reasoning_and_usage(self):
        class TekkenTokenizer(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]", "</s>"]

        tok, dialect = TekkenTokenizer(), NemoChonk()
        valid = ('[THINK]compare[/THINK][TOOL_CALLS]get_weather[CALL_ID]one[ARGS]{"city":"Paris"}'
                 '[TOOL_CALLS]get_weather[CALL_ID]two[ARGS]{"city":"Rome"}</s>')
        invalid = '[TOOL_CALLS]get_weather[ARGS]{"city":}</s>'
        engine = MockEngine(tok, [valid, invalid, invalid])
        svc = Service(engine, tok, dialect.template(), dialect=dialect, grammar=True)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(stream):
            body = {"model": "basalt", "messages": [{"role": "user", "content": "weather"}],
                    "tools": [TOOL_STRICT], "stream": stream}
            if stream:
                body["stream_options"] = {"include_usage": True}
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
                return sse_frames(r.read().decode()) if stream else json.load(r)

        frames = post(True)
        self.assertEqual(engine.requests[-1][1]["_grammar"]["kind"], "tools")
        self.assertEqual(frames[-1]["choices"], [])
        self.assertGreater(frames[-1]["usage"]["completion_tokens"], 0)
        choices = [f["choices"][0] for f in frames[:-1]]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in choices), "compare")
        parts = [p for c in choices for p in c["delta"].get("tool_calls", [])]
        self.assertEqual([(p["index"], p["id"], p["function"]["name"]) for p in parts if "id" in p],
                         [(0, "one", "get_weather"), (1, "two", "get_weather")])
        for i, city in enumerate(("Paris", "Rome")):
            args = "".join(p["function"]["arguments"] for p in parts if p["index"] == i)
            self.assertEqual(json.loads(args), {"city": city})

        self.assertNotEqual(post(True)[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertFalse(post(False)["choices"][0]["message"].get("tool_calls"))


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

            code, body = post("TRIGGER_REDRAW_FAIL", stream=True)
            self.assertEqual(code, 200)
            frames = sse_frames(body)
            self.assertEqual(frames[-1]["error"]["type"], "server_error")
            self.assertIn("grammar", frames[-1]["error"]["message"])
            self.assertFalse(any(c["finish_reason"] for f in frames for c in f.get("choices", [])))
            self.assertEqual(svc.slot_stats(), {"total": 2, "active": 0, "queue_depth": 0})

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
            code, body = get_health()
            self.assertEqual((code, body["loaded"]), (503, False))
            svc.loading = False
            code, body = get_health()
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "ok")
            self.assertTrue(body["loaded"])
            self.assertEqual(body["max_context"], 65536)

            engine.is_up = False
            code, body = get_health()
            self.assertEqual((code, body["loaded"]), (503, False))
            engine.is_up = True
            code, body = get_health()
            self.assertEqual((code, body["loaded"]), (200, True))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
