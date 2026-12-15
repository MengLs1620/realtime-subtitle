"""Self-contained tests for ``realtime_subtitle.sessions.qwen_realtime_client``.

No real network and no paid API: the client's background asyncio loop runs for
real, but its transport is an injected in-process fake (``FakeTransport``) that
lets each test script server events and inspect every frame the client sent.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time

import pytest

from realtime_subtitle.sessions import qwen_realtime_client as qwen

WAIT_TIMEOUT = 4.0
MODEL = "qwen3-asr-flash-realtime"
TEXT = qwen.EVENT_TRANSCRIPT_TEXT
COMPLETED = qwen.EVENT_TRANSCRIPT_COMPLETED
FAILED = qwen.EVENT_TRANSCRIPT_FAILED
FINISHED = qwen.EVENT_SESSION_FINISHED
ERROR = qwen.EVENT_ERROR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def wait_until(predicate, *, timeout: float = WAIT_TIMEOUT, message: str = "condition"):
    """Poll ``predicate`` from the test thread until it is truthy."""
    deadline = time.monotonic() + timeout
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except BaseException as exc:  # pragma: no cover - diagnostic only
            last_error = exc
        time.sleep(0.005)
    suffix = f" (last error: {last_error!r})" if last_error is not None else ""
    raise AssertionError(f"timed out waiting for {message}{suffix}")


def wait_for_events(conn, event_type: str, count: int = 1) -> None:
    wait_until(
        lambda: sum(1 for event in conn.events() if event.get("type") == event_type) >= count,
        message=f"{count}x {event_type} on the fake connection",
    )


def text_event(
    item_id: str | None,
    text: str | None,
    stash: str | None,
    language: str | None = None,
    event_id: str | None = None,
) -> dict:
    event: dict = {
        "type": TEXT,
        "event_id": event_id
        or f"ev_text_{item_id}_{len(text or '')}_{len(stash or '')}",
        "text": text,
        "stash": stash,
    }
    if item_id is not None:
        event["item_id"] = item_id
    if language is not None:
        event["language"] = language
    return event


def completed_event(
    item_id: str | None,
    transcript: str,
    *,
    event_id: str = "ev_completed",
    language: str | None = None,
) -> dict:
    event: dict = {
        "type": COMPLETED,
        "event_id": event_id,
        "transcript": transcript,
    }
    if item_id is not None:
        event["item_id"] = item_id
    if language is not None:
        event["language"] = language
    return event


class Recorder:
    """Thread-safe callback recorder (also remembers which thread called)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.partials: list[tuple[str, str | None]] = []
        self.finals: list[tuple[str, str | None]] = []
        self.errors: list[BaseException] = []
        self.callback_threads: set[str] = set()

    def _record_thread(self) -> None:
        self.callback_threads.add(threading.current_thread().name)

    def on_partial(self, text: str, language: str | None) -> None:
        with self._lock:
            self.partials.append((text, language))
            self._record_thread()

    def on_final(self, text: str, language: str | None) -> None:
        with self._lock:
            self.finals.append((text, language))
            self._record_thread()

    def on_error(self, error: BaseException) -> None:
        with self._lock:
            self.errors.append(error)
            self._record_thread()


# ---------------------------------------------------------------------------
# In-process fake transport
# ---------------------------------------------------------------------------


_EOF = object()


class FakeConnectionClosed(ConnectionError):
    """Raised by the fake socket when the peer (or a simulated failure) closes."""


class FakeConnection:
    """Async fake WebSocket mimicking the small surface the client uses."""

    def __init__(
        self,
        *,
        auto_handshake: bool = False,
        auto_finish: bool = True,
        finish_delay: float = 0.0,
        session_id: str = "sess_fake",
    ) -> None:
        self._loop = asyncio.get_running_loop()
        self._inbox: asyncio.Queue = asyncio.Queue()
        self.session_id = session_id
        self.auto_handshake = auto_handshake
        self.auto_finish = auto_finish
        self.finish_delay = finish_delay
        self.block_send = False
        self.fail_blocked_send = False
        self.send_started = threading.Event()
        self._send_gate = asyncio.Event()
        self._sent_lock = threading.Lock()
        self.sent: list[str] = []
        self.closed = False
        self.close_calls = 0

    # -- test-side controls (called from the test thread) -------------------

    def push_event(self, event: dict) -> None:
        self._loop.call_soon_threadsafe(
            self._inbox.put_nowait, json.dumps(event, ensure_ascii=False)
        )

    def push_raw(self, raw) -> None:
        self._loop.call_soon_threadsafe(self._inbox.put_nowait, raw)

    def close_from_server(self) -> None:
        self._loop.call_soon_threadsafe(self._inbox.put_nowait, _EOF)

    def release_send(self) -> None:
        self._loop.call_soon_threadsafe(self._send_gate.set)

    # -- connection surface used by the client ------------------------------

    async def send(self, data: str) -> None:
        if self.block_send:
            self.send_started.set()
            await self._send_gate.wait()
        if self.fail_blocked_send:
            raise FakeConnectionClosed("simulated send failure")
        if self.closed:
            raise FakeConnectionClosed("send on a closed connection")
        with self._sent_lock:
            self.sent.append(data)
        try:
            payload = json.loads(data)
        except ValueError:
            payload = None
        event_type = payload.get("type") if isinstance(payload, dict) else None
        if event_type == qwen.EVENT_SESSION_UPDATE and self.auto_handshake:
            self._schedule(
                {
                    "type": qwen.EVENT_SESSION_UPDATED,
                    "session": {
                        "id": self.session_id,
                        "object": "realtime.session",
                        "model": MODEL,
                    },
                }
            )
        if event_type == qwen.EVENT_SESSION_FINISH and self.auto_finish:
            self._loop.call_later(
                self.finish_delay,
                self._inbox.put_nowait,
                json.dumps(
                    {"event_id": "ev_session_finished", "type": FINISHED},
                    ensure_ascii=False,
                ),
            )

    async def recv(self):
        item = await self._inbox.get()
        if item is _EOF:
            raise FakeConnectionClosed("server closed the connection")
        return item

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1
        self._inbox.put_nowait(_EOF)

    # -- inspection ---------------------------------------------------------

    def _schedule(self, event: dict) -> None:
        self._loop.call_soon(
            self._inbox.put_nowait, json.dumps(event, ensure_ascii=False)
        )

    def events(self) -> list[dict]:
        with self._sent_lock:
            raw = list(self.sent)
        parsed: list[dict] = []
        for item in raw:
            try:
                parsed.append(json.loads(item))
            except ValueError:  # pragma: no cover - the client only sends JSON
                pass
        return parsed

    def append_events(self) -> list[dict]:
        return [e for e in self.events() if e.get("type") == qwen.EVENT_AUDIO_APPEND]

    def sent_audio_bytes(self) -> list[bytes]:
        return [base64.b64decode(e["audio"]) for e in self.append_events()]


class FakeTransport:
    """Async transport factory handing out scripted ``FakeConnection`` objects."""

    def __init__(
        self,
        *,
        auto_handshake: bool = False,
        auto_finish: bool = True,
        finish_delay: float = 0.0,
        behaviors: list | None = None,
    ) -> None:
        self.auto_handshake = auto_handshake
        self.auto_finish = auto_finish
        self.finish_delay = finish_delay
        self.behaviors = list(behaviors or [])
        self.connections: list[FakeConnection] = []
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    async def __call__(self, url: str, headers: dict, **kwargs):
        with self._lock:
            self.calls.append(
                {"url": url, "headers": dict(headers), "kwargs": dict(kwargs)}
            )
            behavior = self.behaviors.pop(0) if self.behaviors else None
            index = len(self.connections) + 1
        if isinstance(behavior, BaseException):
            raise behavior
        options = {
            "auto_handshake": self.auto_handshake,
            "auto_finish": self.auto_finish,
            "finish_delay": self.finish_delay,
            "session_id": f"sess_{index}",
        }
        if isinstance(behavior, dict):
            options.update(behavior)
        elif behavior is not None:
            raise AssertionError(f"unsupported fake transport behavior: {behavior!r}")
        conn = FakeConnection(**options)
        with self._lock:
            self.connections.append(conn)
        return conn


@pytest.fixture
def make_client():
    """Factory building clients wired to fakes; always stops them at teardown."""
    created: list[qwen.QwenRealtimeClient] = []

    def _make(*, transport=None, recorder=None, **overrides):
        rec = recorder if recorder is not None else Recorder()
        if transport is None:
            transport = FakeTransport(auto_handshake=True, auto_finish=True)
        params = {
            "api_key": "sk-test-not-real",
            "workspace_id": "ws-test-123",
            "region": "cn-beijing",
            "model": MODEL,
            "on_partial": rec.on_partial,
            "on_final": rec.on_final,
            "on_error": rec.on_error,
            "connect_timeout": 1.0,
            "handshake_timeout": 1.5,
            "send_timeout": 0.6,
            "finish_timeout": 0.4,
            "close_timeout": 0.4,
            "stop_timeout": 2.5,
            "reconnect_interval": 0.02,
            "reconnect_max_interval": 0.05,
            "audio_queue_size": 16,
            "transport_factory": transport,
        }
        params.update(overrides)
        client = qwen.QwenRealtimeClient(**params)
        created.append(client)
        return client, rec, transport

    yield _make
    for client in created:
        try:
            client.stop()
        except Exception:  # pragma: no cover - teardown best effort
            pass


def start_and_wait_ready(client, transport, *, index: int = 0) -> FakeConnection:
    client.start()
    wait_until(
        lambda: len(transport.connections) > index,
        message=f"fake connection #{index + 1} to be created",
    )
    conn = transport.connections[index]
    wait_until(lambda: client.ready, message="client to become ready")
    return conn


# ===========================================================================
# Pure functions: URL / headers / session.update / events
# ===========================================================================


def test_build_realtime_url_beijing_and_singapore():
    assert qwen.build_realtime_url("ws-abc") == (
        "wss://ws-abc.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )
    assert qwen.build_realtime_url(" ws-abc ", "AP-SOUTHEAST-1", "qwen3-asr-flash-realtime") == (
        "wss://ws-abc.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )
    # The model is URL-encoded into the query string.
    encoded = qwen.build_realtime_url("ws1", "cn-beijing", "custom/model:v1")
    assert encoded.endswith("/api-ws/v1/realtime?model=custom%2Fmodel%3Av1")


@pytest.mark.parametrize(
    "workspace, region, model",
    [
        ("", "cn-beijing", MODEL),
        ("   ", "cn-beijing", MODEL),
        ("ws bad", "cn-beijing", MODEL),
        ("ws/abc", "cn-beijing", MODEL),
        ("ws?abc", "cn-beijing", MODEL),
        ("-leading-dash", "cn-beijing", MODEL),
        ("ws-ok", "us-east-1", MODEL),
        ("ws-ok", "", MODEL),
        ("ws-ok", "cn-beijing", ""),
        ("ws-ok", "cn-beijing", "bad model"),
        (None, "cn-beijing", MODEL),
    ],
)
def test_build_realtime_url_rejects_bad_inputs(workspace, region, model):
    with pytest.raises(ValueError):
        qwen.build_realtime_url(workspace, region, model)


def test_build_auth_headers():
    headers = qwen.build_auth_headers("  sk-abc  ")
    assert headers["Authorization"] == "Bearer sk-abc"
    assert headers["OpenAI-Beta"] == "realtime=v1"
    for bad in ("", "   ", "sk-bad\r\nX-Evil: 1", "sk-bad\n", 123):
        with pytest.raises(ValueError):
            qwen.build_auth_headers(bad)


def test_session_update_defaults_match_qwen_protocol():
    event = qwen.build_session_update(event_id="event_fixed")
    assert event == {
        "event_id": "event_fixed",
        "type": "session.update",
        "session": {
            "modalities": ["text"],
            "input_audio_format": "pcm",
            "sample_rate": 16000,
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.0,
                "silence_duration_ms": 400,
            },
        },
    }
    # No language hint -> no input_audio_transcription block (auto detection).
    assert "input_audio_transcription" not in event["session"]
    generated_a = qwen.build_session_update()
    generated_b = qwen.build_session_update()
    assert generated_a["event_id"].startswith("event_")
    assert generated_a["event_id"] != generated_b["event_id"]


def test_session_update_with_language_and_overrides():
    event = qwen.build_session_update(
        language=" zh ",
        threshold=0.35,
        silence_duration_ms=650,
        input_audio_format="OPUS",
        sample_rate=8000,
        event_id="evt_update",
    )
    session = event["session"]
    assert session["input_audio_transcription"] == {"language": "zh"}
    assert session["input_audio_format"] == "opus"
    assert session["sample_rate"] == 8000
    assert session["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.35,
        "silence_duration_ms": 650,
    }

    negative = qwen.build_session_update(threshold=-0.25, silence_duration_ms=200)
    assert negative["session"]["turn_detection"]["threshold"] == -0.25
    assert negative["session"]["turn_detection"]["silence_duration_ms"] == 200
    assert qwen.build_session_update(threshold=1, silence_duration_ms=6000)[
        "session"
    ]["turn_detection"]["threshold"] == 1.0


@pytest.mark.parametrize("language", [None, "", "   ", "auto", "AUTO", " Auto "])
def test_session_update_omits_language_block_for_auto(language):
    event = qwen.build_session_update(language=language)
    assert "input_audio_transcription" not in event["session"]


def test_session_update_omits_null_vad_tunables():
    event = qwen.build_session_update(threshold=None, silence_duration_ms=None)
    assert event["session"]["turn_detection"] == {"type": "server_vad"}
    only_threshold = qwen.build_session_update(threshold=None)
    assert only_threshold["session"]["turn_detection"] == {
        "type": "server_vad",
        "silence_duration_ms": 400,
    }
    only_silence = qwen.build_session_update(silence_duration_ms=None)
    assert only_silence["session"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.0,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 1.01},
        {"threshold": -1.01},
        {"threshold": True},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": "0.2"},
        {"silence_duration_ms": 199},
        {"silence_duration_ms": 6001},
        {"silence_duration_ms": 400.0},
        {"silence_duration_ms": True},
        {"input_audio_format": "mp3"},
        {"input_audio_format": None},
        {"sample_rate": 44100},
        {"sample_rate": 16000.0},
        {"sample_rate": True},
        {"language": 5},
    ],
)
def test_session_update_validation(kwargs):
    with pytest.raises(ValueError):
        qwen.build_session_update(**kwargs)


def test_audio_append_and_finish_event_builders():
    raw = bytes(range(16))
    event = qwen.build_audio_append(raw, event_id="ev_audio")
    assert event == {
        "event_id": "ev_audio",
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(raw).decode("ascii"),
    }
    # bytearray / memoryview are accepted too; event ids are generated.
    assert qwen.build_audio_append(bytearray(raw))["audio"] == event["audio"]
    assert qwen.build_audio_append(memoryview(raw))["audio"] == event["audio"]
    auto = qwen.build_audio_append(raw)
    assert auto["event_id"].startswith("event_")

    finish = qwen.build_finish_event(event_id="ev_finish")
    assert finish == {"event_id": "ev_finish", "type": "session.finish"}
    assert qwen.build_finish_event()["event_id"].startswith("event_")


def test_audio_append_validation():
    with pytest.raises(ValueError):
        qwen.build_audio_append(b"")
    with pytest.raises(TypeError):
        qwen.build_audio_append("not bytes")
    with pytest.raises(ValueError):
        qwen.build_audio_append(b"x" * (qwen.MAX_AUDIO_APPEND_BYTES + 1))


def test_merge_partial_text_concatenates_text_and_stash():
    assert qwen.merge_partial_text("", "今天") == "今天"
    assert qwen.merge_partial_text("今天", "天气") == "今天天气"
    # The trailing space of the confirmed prefix must not be trimmed away
    # before it is joined with the tentative suffix.
    assert qwen.merge_partial_text("hello ", "world") == "hello world"
    assert qwen.merge_partial_text("hello", "") == "hello"
    assert qwen.merge_partial_text(None, "stash") == "stash"
    assert qwen.merge_partial_text("text", None) == "text"
    assert qwen.merge_partial_text(None, None) == ""
    assert qwen.merge_partial_text("   padded  ", " tail ") == "padded   tail"
    # DashScope sometimes wraps ASR text; strip the wrapper defensively.
    assert qwen.merge_partial_text("<asr_text>你好", "") == "你好"
    assert qwen.merge_partial_text("<asr_text>你好", "世界</asr_text>") == "你好世界"


def test_finalize_transcript_prefers_transcript_then_draft():
    assert qwen.finalize_transcript("最终稿。", "草稿", "后缀") == "最终稿。"
    assert qwen.finalize_transcript("", "今天", "天气") == "今天天气"
    assert qwen.finalize_transcript(None, "hello ", "world") == "hello world"
    assert qwen.finalize_transcript("   ", "draft ", "tail") == "draft tail"
    assert qwen.finalize_transcript(None, None, None) == ""
    assert qwen.finalize_transcript("<asr_text>完成</asr_text>", "x", "y") == "完成"


def test_parse_server_event_accepts_json_objects_only():
    assert qwen.parse_server_event('{"type": "session.updated"}') == {
        "type": "session.updated"
    }
    assert qwen.parse_server_event(b'{"type": "session.updated"}') == {
        "type": "session.updated"
    }
    for bad in (
        "",
        "   ",
        "not json",
        "[1, 2]",
        '"a string"',
        "null",
        "42",
        None,
        123,
        b"\xff\xfe",
    ):
        assert qwen.parse_server_event(bad) is None


def test_server_error_from_event_extracts_fields():
    error = qwen.server_error_from_event(
        {
            "type": "error",
            "event_id": "evt_outer",
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_value",
                "message": "bad value for threshold",
                "param": "session.turn_detection.threshold",
                "event_id": "evt_request",
            },
        }
    )
    assert isinstance(error, qwen.QwenRealtimeError)
    assert isinstance(error, RuntimeError)
    assert not isinstance(error, qwen.QwenRealtimeConnectionError)
    assert error.message == "bad value for threshold"
    assert error.code == "invalid_value"
    assert error.error_type == "invalid_request_error"
    assert error.param == "session.turn_detection.threshold"
    assert error.event_id == "evt_request"
    rendered = str(error)
    assert "bad value for threshold" in rendered
    assert "code=invalid_value" in rendered
    assert "param=session.turn_detection.threshold" in rendered

    fallback = qwen.server_error_from_event(
        {"type": FAILED, "error": {"code": "asr_failed"}},
        default_message="transcription failed",
    )
    assert fallback.message == "transcription failed"
    assert fallback.code == "asr_failed"
    assert fallback.error_type is None

    for weird in ({"type": "error"}, {"type": "error", "error": "oops"}, {}):
        default = qwen.server_error_from_event(weird)
        assert default.message == "Qwen realtime server error"


# ===========================================================================
# Pure state machine: TranscriptAccumulator
# ===========================================================================


def test_accumulator_accumulates_text_plus_stash_then_final_transcript():
    acc = qwen.TranscriptAccumulator(default_language="zh")
    assert acc.apply(text_event("i1", "", "今天")) == qwen.TranscriptUpdate(
        "partial", "今天", "zh", "i1"
    )
    assert acc.apply(text_event("i1", "", "今天天气")) == qwen.TranscriptUpdate(
        "partial", "今天天气", "zh", "i1"
    )
    # The server moving "今天" from stash into text keeps the same cumulative
    # draft ("今天" + "天气"), so it is not a new partial for the UI.
    assert acc.apply(text_event("i1", "今天", "天气")) is None
    # Re-sending the same cumulative draft is not emitted twice either.
    assert acc.apply(text_event("i1", "今天", "天气")) is None
    assert acc.apply(text_event("i1", "今天天气", "不错，")) == qwen.TranscriptUpdate(
        "partial", "今天天气不错，", "zh", "i1"
    )
    # Both fields non-empty at once are concatenated in order.
    assert acc.apply(text_event("i1", "今天天气不错，", "阳光")) == qwen.TranscriptUpdate(
        "partial", "今天天气不错，阳光", "zh", "i1"
    )
    final = acc.apply(
        completed_event("i1", "今天天气不错，阳光明媚。", event_id="ev_final_1", language="zh")
    )
    assert final == qwen.TranscriptUpdate("final", "今天天气不错，阳光明媚。", "zh", "i1")
    # Everything after the final for this item is ignored.
    assert acc.apply(text_event("i1", "今天天气", "不错")) is None
    assert acc.apply(completed_event("i1", "重复", event_id="ev_final_1_new")) is None
    assert acc.apply(completed_event("i1", "重复", event_id="ev_final_1")) is None


def test_accumulator_empty_partial_is_not_emitted():
    acc = qwen.TranscriptAccumulator(default_language="en")
    assert acc.apply(text_event("i1", "", "")) is None
    assert acc.apply(text_event("i1", None, None)) is None
    assert acc.apply(text_event("i1", "hi", "")) == qwen.TranscriptUpdate(
        "partial", "hi", "en", "i1"
    )


def test_accumulator_final_dedupes_by_event_id_and_item_id_but_allows_new_items():
    acc = qwen.TranscriptAccumulator()
    first = acc.apply(completed_event("i1", "第一句", event_id="ev_f1"))
    assert first == qwen.TranscriptUpdate("final", "第一句", None, "i1")
    # Same item, new event id -> duplicate final for that item is suppressed.
    assert acc.apply(completed_event("i1", "第一句", event_id="ev_f1_dup")) is None
    # Same event id replayed (even with another item id) -> suppressed.
    assert acc.apply(completed_event("i2", "另一句", event_id="ev_f1")) is None
    # A new item may legitimately repeat the exact same text.
    assert acc.apply(completed_event("i2", "第一句", event_id="ev_f2")) == qwen.TranscriptUpdate(
        "final", "第一句", None, "i2"
    )


def test_accumulator_empty_transcript_falls_back_to_latest_draft():
    acc = qwen.TranscriptAccumulator(default_language="en")
    acc.apply(text_event("i1", "hello ", "world"))
    assert acc.apply(completed_event("i1", "", event_id="ev_f1")) == qwen.TranscriptUpdate(
        "final", "hello world", "en", "i1"
    )

    acc.apply(text_event("i2", "你", "好"))
    acc.apply(text_event("i2", "你好", "吗"))
    assert acc.apply(completed_event("i2", None, event_id="ev_f2", language="zh")) == (
        qwen.TranscriptUpdate("final", "你好吗", "zh", "i2")
    )

    # Nothing to emit for an empty item, and the item is still closed.
    assert acc.apply(completed_event("i3", "", event_id="ev_f3")) is None
    assert acc.apply(text_event("i3", "", "late")) is None
    assert acc.apply(completed_event("i3", "late", event_id="ev_f3_dup")) is None


def test_accumulator_mark_failed_closes_item_but_allows_later_transcript():
    acc = qwen.TranscriptAccumulator()
    assert acc.apply(text_event("i1", "坏", "的")) is not None
    acc.mark_failed("i1")
    # Late drafts for the failed item are ignored.
    assert acc.apply(text_event("i1", "坏的", "更多")) is None
    # If a completed transcript still arrives for that item, it is accepted once.
    assert acc.apply(completed_event("i1", "恢复的文本", event_id="ev_failed_item")) == (
        qwen.TranscriptUpdate("final", "恢复的文本", None, "i1")
    )
    assert acc.apply(completed_event("i1", "恢复的文本", event_id="ev_failed_item_2")) is None

    # Failing an item with no draft keeps a later empty transcript silent.
    acc.mark_failed("i2")
    assert acc.apply(completed_event("i2", "", event_id="ev_empty_failed")) is None


def test_accumulator_items_are_independent_and_reset_clears_state():
    acc = qwen.TranscriptAccumulator()
    assert acc.apply(text_event("i1", "a", "")) == qwen.TranscriptUpdate(
        "partial", "a", None, "i1"
    )
    assert acc.apply(text_event("i2", "b", "")) == qwen.TranscriptUpdate(
        "partial", "b", None, "i2"
    )
    assert acc.apply(completed_event("i1", "A", event_id="eax")) == qwen.TranscriptUpdate(
        "final", "A", None, "i1"
    )
    # i2 is unaffected by i1's final.
    assert acc.apply(text_event("i2", "b", "c")) == qwen.TranscriptUpdate(
        "partial", "bc", None, "i2"
    )
    assert acc.apply(completed_event("i2", "BC", event_id="ebx")) == qwen.TranscriptUpdate(
        "final", "BC", None, "i2"
    )
    # reset() models a brand-new session: same item ids may start over.
    acc.reset()
    assert acc.apply(text_event("i1", "a", "")) == qwen.TranscriptUpdate(
        "partial", "a", None, "i1"
    )
    assert acc.apply(completed_event("i1", "A", event_id="eax")) == qwen.TranscriptUpdate(
        "final", "A", None, "i1"
    )


def test_accumulator_language_fallback_and_anonymous_events():
    acc = qwen.TranscriptAccumulator(default_language="ja")
    assert acc.apply(text_event("i1", "", "こんにちは")) == qwen.TranscriptUpdate(
        "partial", "こんにちは", "ja", "i1"
    )
    assert acc.apply(text_event("i2", "hello", "", language="en")) == qwen.TranscriptUpdate(
        "partial", "hello", "en", "i2"
    )
    # Completed without language keeps the language seen on that item's drafts.
    assert acc.apply(completed_event("i2", "hello", event_id="ev_en")) == (
        qwen.TranscriptUpdate("final", "hello", "en", "i2")
    )

    # Out-of-contract events without item_id still work via the anonymous draft.
    assert acc.apply(text_event(None, "", "匿名")) == qwen.TranscriptUpdate(
        "partial", "匿名", "ja", None
    )
    assert acc.apply(completed_event(None, "", event_id="ev_anon")) == qwen.TranscriptUpdate(
        "final", "匿名", "ja", None
    )
    assert acc.apply(completed_event(None, "", event_id="ev_anon")) is None
    acc.mark_failed(None)
    assert acc.apply(text_event(None, "", "再来")) == qwen.TranscriptUpdate(
        "partial", "再来", "ja", None
    )


def test_accumulator_rejects_bad_max_items():
    with pytest.raises(ValueError):
        qwen.TranscriptAccumulator(max_items=0)
    with pytest.raises(ValueError):
        qwen.TranscriptAccumulator(max_items=True)


# ===========================================================================
# Client construction / validation
# ===========================================================================


def test_client_constructor_validation():
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="", workspace_id="ws")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws bad")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", region="us-east-1")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", language=123)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", threshold=1.5)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", silence_duration_ms=100)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", input_audio_format="mp3")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", sample_rate=44100)
    with pytest.raises(TypeError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", on_partial="not-callable")
    with pytest.raises(TypeError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", on_final=42)
    with pytest.raises(TypeError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", on_error=object())
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", audio_queue_size=0)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", reconnect_interval=0)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(
            api_key="k", workspace_id="ws", reconnect_interval=2.0, reconnect_max_interval=1.0
        )
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", connect_timeout=-1)
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", url="https://not-ws.example")
    with pytest.raises(ValueError):
        qwen.QwenRealtimeClient(
            api_key="k", workspace_id="ws", transport_kwargs={"additional_headers": {}}
        )
    with pytest.raises(TypeError):
        qwen.QwenRealtimeClient(api_key="k", workspace_id="ws", transport_factory=123)

    # A full URL override may be used without a workspace id.
    client = qwen.QwenRealtimeClient(
        api_key="  sk-key  ",
        workspace_id="",
        url="wss://gateway.example.test/rt?model=custom",
    )
    assert client.url == "wss://gateway.example.test/rt?model=custom"
    assert client.state == "idle"
    assert client.ready is False
    assert client.is_running is False
    assert client.stop() is True
    with pytest.raises(RuntimeError):
        client.start()  # a stopped instance cannot be restarted


def test_send_audio_frame_input_validation(make_client):
    client, _rec, transport = make_client()  # never started
    with pytest.raises(TypeError):
        client.send_audio_frame("not-bytes")  # type: ignore[arg-type]
    assert client.send_audio_frame(b"") is False
    assert client.send_audio_frame(bytearray()) is False
    with pytest.raises(ValueError):
        client.send_audio_frame(b"x" * (qwen.MAX_AUDIO_APPEND_BYTES + 1))
    # Not started -> not ready -> counted drop, never queued.
    assert client.send_audio_frame(b"\x00\x01") is False
    assert client.stats().dropped_not_ready == 1
    assert transport.calls == []


# ===========================================================================
# Integration with real worker thread + fake transport
# ===========================================================================


def test_session_flow_callbacks_audio_base64_final_dedup_and_stop(make_client):
    transport = FakeTransport(auto_handshake=False, auto_finish=True)
    client, rec, _ = make_client(transport=transport)

    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="first connection")
    conn = transport.connections[0]
    wait_for_events(conn, qwen.EVENT_SESSION_UPDATE)

    # --- handshake request: URL, headers, transport kwargs ----------------
    call = transport.calls[0]
    assert call["url"] == (
        "wss://ws-test-123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )
    assert call["headers"] == {
        "Authorization": "Bearer sk-test-not-real",
        "OpenAI-Beta": "realtime=v1",
    }
    assert call["kwargs"]["open_timeout"] == 1.0
    assert call["kwargs"]["ping_interval"] == 20.0
    assert call["kwargs"]["ping_timeout"] == 20.0
    assert call["kwargs"]["max_size"] == qwen.DEFAULT_MAX_MESSAGE_BYTES
    assert "additional_headers" not in call["kwargs"]

    update = conn.events()[0]
    assert update["type"] == "session.update"
    assert update["event_id"].startswith("event_")
    assert update["session"]["modalities"] == ["text"]
    assert update["session"]["input_audio_format"] == "pcm"
    assert update["session"]["sample_rate"] == 16000
    assert update["session"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.0,
        "silence_duration_ms": 400,
    }
    assert "input_audio_transcription" not in update["session"]

    # --- audio is NOT sent before session.updated --------------------------
    wait_until(lambda: client.state == "handshaking", message="handshaking state")
    assert client.ready is False
    assert client.send_audio_frame(b"\x01\x02\x03\x04") is False
    time.sleep(0.06)
    assert conn.append_events() == []
    assert client.stats().dropped_not_ready == 1

    # --- session.updated confirms the session and unlocks audio ------------
    conn.push_event({"type": qwen.EVENT_SESSION_CREATED, "session": {"id": "sess_1"}})
    conn.push_event(
        {
            "type": qwen.EVENT_SESSION_UPDATED,
            "session": {"id": "sess_1", "model": MODEL, "input_audio_format": "pcm"},
        }
    )
    wait_until(lambda: client.ready, message="ready after session.updated")
    assert client.session_id == "sess_1"
    assert client.state == "ready"

    payload = b"\x10\x00\xfe\xff" * 8  # 32 bytes of synthetic PCM16le
    assert client.send_audio_frame(payload) is True
    wait_until(lambda: len(conn.append_events()) == 1, message="audio append sent")
    append = conn.append_events()[0]
    assert append["type"] == "input_audio_buffer.append"
    assert append["event_id"].startswith("event_")
    assert base64.b64decode(append["audio"]) == payload
    assert append["audio"] == base64.b64encode(payload).decode("ascii")

    # --- partial drafts: text + stash, cumulative per item -----------------
    conn.push_event(text_event("item_1", "", "今天", language="zh"))
    wait_until(lambda: rec.partials == [("今天", "zh")], message="first partial")
    conn.push_event(text_event("item_1", "今天", "天气", language="zh"))
    wait_until(
        lambda: rec.partials == [("今天", "zh"), ("今天天气", "zh")],
        message="second partial",
    )
    # repeated identical draft -> no duplicate callback
    conn.push_event(text_event("item_1", "今天", "天气", language="zh"))

    # --- final transcript, duplicate completed events, late partial --------
    conn.push_event(
        completed_event("item_1", "今天天气不错。", event_id="ev_final_1", language="zh")
    )
    wait_until(
        lambda: rec.finals == [("今天天气不错。", "zh")], message="first final"
    )
    # duplicate completed: same item, and same event id replayed
    conn.push_event(
        completed_event("item_1", "今天天气不错。", event_id="ev_final_dup", language="zh")
    )
    conn.push_event(
        completed_event("item_1", "另一个文本", event_id="ev_final_1", language="zh")
    )
    # late draft after completion must not resurrect the row
    conn.push_event(text_event("item_1", "今天天气", "不错", language="zh"))

    # --- second item, empty transcript falls back to latest draft ----------
    conn.push_event(text_event("item_2", "hello ", "world", language="en"))
    wait_until(
        lambda: rec.partials[-1] == ("hello world", "en"), message="item_2 partial"
    )
    conn.push_event(completed_event("item_2", "", event_id="ev_final_2"))
    wait_until(
        lambda: rec.finals
        == [("今天天气不错。", "zh"), ("hello world", "en")],
        message="fallback final for item_2",
    )

    # malformed frames are counted and skipped, not fatal
    conn.push_raw("not-json{")
    conn.push_raw(b'["array", "not", "object"]')

    wait_until(
        lambda: client.stats().received_events == 11
        and client.stats().malformed_events == 2,
        message="all scripted server events processed",
    )
    assert rec.partials == [
        ("今天", "zh"),
        ("今天天气", "zh"),
        ("hello world", "en"),
    ]
    assert rec.finals == [("今天天气不错。", "zh"), ("hello world", "en")]
    assert rec.errors == []
    # Every callback ran on the client's own worker thread, never on the test
    # (main) thread.
    assert rec.callback_threads == {"QwenRealtimeClient"}
    assert "MainThread" not in rec.callback_threads

    stats = client.stats()
    assert stats.state == "ready"
    assert stats.session_id == "sess_1"
    assert stats.connect_attempts == 1
    assert stats.connections_ready == 1
    assert stats.reconnect_count == 0
    assert stats.sent_frames == 1
    assert stats.partials_emitted == 3
    assert stats.finals_emitted == 2
    assert stats.server_errors == 0
    assert stats.connection_failures == 0
    assert stats.dropped_frames == 1
    assert stats.dropped_not_ready == 1

    # --- stop(): finish is sent once, then the socket is closed ------------
    sent_audio_before_stop = len(conn.append_events())
    assert client.stop() is True
    assert client.state == "stopped"
    assert not client.is_running
    types = [e["type"] for e in conn.events()]
    assert types.count("session.finish") == 1
    assert types[-1] == "session.finish"
    assert sum(1 for t in types if t == "input_audio_buffer.append") == sent_audio_before_stop
    assert conn.closed is True
    assert conn.close_calls >= 1
    assert rec.errors == []
    # after stop: ignored, counted, and stop() is idempotent
    assert client.send_audio_frame(b"after-stop") is False
    assert client.stats().dropped_not_ready == 2
    assert client.stop() is True
    assert sum(1 for t in [e["type"] for e in conn.events()] if t == "session.finish") == 1


def test_handshake_language_and_vad_overrides_reach_session_update(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, _rec, _ = make_client(
        transport=transport,
        language="zh",
        threshold=0.25,
        silence_duration_ms=550,
        input_audio_format="pcm",
        sample_rate=16000,
    )
    conn = start_and_wait_ready(client, transport)
    update = conn.events()[0]
    assert update["session"]["input_audio_transcription"] == {"language": "zh"}
    assert update["session"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.25,
        "silence_duration_ms": 550,
    }
    assert client.stop() is True


def test_url_override_is_passed_to_transport_and_works_without_workspace(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    url = "wss://gateway.example.test/api-ws/v1/realtime?model=my-model"
    client, _rec, _ = make_client(transport=transport, workspace_id="", url=url)
    assert client.url == url
    conn = start_and_wait_ready(client, transport)
    assert transport.calls[0]["url"] == url
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer sk-test-not-real"
    assert conn.events()[0]["type"] == "session.update"
    assert client.stop() is True


def test_send_audio_frame_is_non_blocking_and_queue_is_bounded(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, _rec, _ = make_client(
        transport=transport, audio_queue_size=2, send_timeout=1.0
    )
    conn = start_and_wait_ready(client, transport)

    conn.block_send = True  # first append blocks inside the worker's send()
    assert client.send_audio_frame(b"frame-1") is True
    assert conn.send_started.wait(2.0), "worker never entered the blocked send"

    started = time.perf_counter()
    results = [
        client.send_audio_frame(b"frame-2"),
        client.send_audio_frame(b"frame-3"),
        client.send_audio_frame(b"frame-4"),
        client.send_audio_frame(b"frame-5"),
    ]
    elapsed = time.perf_counter() - started
    assert results == [True, True, False, False]
    assert elapsed < 0.25, f"send_audio_frame blocked for {elapsed:.3f}s"
    mid = client.stats()
    assert mid.dropped_queue_full == 2
    assert mid.dropped_frames == 2
    assert mid.sent_frames == 0

    conn.release_send()
    wait_until(lambda: client.stats().sent_frames == 3, message="queued frames flushed")
    assert conn.sent_audio_bytes() == [b"frame-1", b"frame-2", b"frame-3"]
    assert client.stats().dropped_queue_full == 2
    assert client.stop() is True


def test_error_and_failed_events_are_reported_but_do_not_kill_the_session(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, rec, _ = make_client(transport=transport)
    conn = start_and_wait_ready(client, transport)

    conn.push_event(
        {
            "type": ERROR,
            "event_id": "evt_err_outer",
            "error": {
                "type": "server_error",
                "code": "rate_limit_exceeded",
                "message": "slow down",
                "param": "session",
                "event_id": "evt_request",
            },
        }
    )
    wait_until(lambda: len(rec.errors) == 1, message="server error callback")
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeError)
    assert not isinstance(err, qwen.QwenRealtimeConnectionError)
    assert err.code == "rate_limit_exceeded"
    assert err.error_type == "server_error"
    assert err.param == "session"
    assert err.event_id == "evt_request"
    assert "slow down" in str(err)

    conn.push_event(
        {
            "type": FAILED,
            "item_id": "item_bad",
            "content_index": 0,
            "error": {"code": "asr_failed", "message": "decode failed"},
        }
    )
    wait_until(lambda: len(rec.errors) == 2, message="transcription.failed callback")
    failed = rec.errors[1]
    assert isinstance(failed, qwen.QwenRealtimeError)
    assert failed.code == "asr_failed"
    assert "decode failed" in str(failed)

    # The session is still alive and ready for the next utterance.
    assert client.ready is True
    assert client.state == "ready"
    conn.push_event(text_event("item_bad", "", "迟到的草稿", language="zh"))
    conn.push_event(text_event("item_good", "hello", " world", language="en"))
    wait_until(
        lambda: rec.partials == [("hello world", "en")], message="good item partial"
    )
    conn.push_event(
        completed_event("item_good", "hello world", event_id="ev_good", language="en")
    )
    wait_until(lambda: rec.finals == [("hello world", "en")], message="good item final")

    stats = client.stats()
    assert stats.server_errors == 2
    assert stats.connection_failures == 0
    assert stats.reconnect_count == 0
    assert stats.connections_ready == 1
    # last_error keeps the most recent error reported through on_error.
    assert "decode failed" in (stats.last_error or "")
    assert rec.errors == [err, failed]
    assert client.stop() is True
    assert rec.errors == [err, failed]  # graceful stop adds no error


def test_handshake_error_event_is_reported_and_reconnects(make_client):
    transport = FakeTransport(
        behaviors=[{"auto_handshake": False}, {"auto_handshake": True}]
    )
    client, rec, _ = make_client(transport=transport, reconnect_interval=0.02)
    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="first connection")
    conn1 = transport.connections[0]
    wait_for_events(conn1, qwen.EVENT_SESSION_UPDATE)
    assert client.state == "handshaking"

    conn1.push_event(
        {
            "type": ERROR,
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_value",
                "message": "Invalid threshold",
                "param": "session.turn_detection.threshold",
                "event_id": "evt_update",
            },
        }
    )
    wait_until(lambda: len(transport.connections) == 2, message="reconnect after error")
    conn2 = transport.connections[1]
    wait_until(lambda: client.ready, message="second session ready")
    wait_for_events(conn2, qwen.EVENT_SESSION_UPDATE)

    assert len(rec.errors) == 1
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeError)
    assert not isinstance(err, qwen.QwenRealtimeConnectionError)
    assert err.code == "invalid_value"
    assert err.param == "session.turn_detection.threshold"
    assert "Invalid threshold" in str(err)
    assert "evt_update" in str(err)
    assert conn1.closed is True
    assert conn2.closed is False
    stats = client.stats()
    assert stats.server_errors == 1
    assert stats.connection_failures == 0
    assert stats.reconnect_count == 1
    assert stats.connect_attempts == 2
    assert stats.connections_ready == 1
    assert rec.partials == [] and rec.finals == []
    assert client.stop() is True


def test_handshake_timeout_reconnects(make_client):
    transport = FakeTransport(
        behaviors=[{"auto_handshake": False}, {"auto_handshake": True}]
    )
    client, rec, _ = make_client(
        transport=transport, handshake_timeout=0.12, reconnect_interval=0.02
    )
    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="first connection")
    wait_for_events(transport.connections[0], qwen.EVENT_SESSION_UPDATE)

    wait_until(lambda: len(transport.connections) == 2, message="reconnect after timeout")
    wait_until(lambda: client.ready, message="second session ready")
    assert len(rec.errors) == 1
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeTimeoutError)
    assert "session.updated" in str(err)
    assert transport.connections[0].closed is True
    stats = client.stats()
    assert stats.connection_failures == 1
    assert stats.server_errors == 0
    assert stats.reconnect_count == 1
    assert stats.connections_ready == 1
    assert client.stop() is True


def test_connect_failure_reconnects_and_reports_error(make_client):
    transport = FakeTransport(
        behaviors=[FakeConnectionClosed("simulated connection refused"), {"auto_handshake": True}]
    )
    client, rec, _ = make_client(
        transport=transport, reconnect_interval=0.02, reconnect_max_interval=0.04
    )
    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="second connection")
    conn = transport.connections[0]
    wait_until(lambda: client.ready, message="second session ready")
    wait_for_events(conn, qwen.EVENT_SESSION_UPDATE)

    assert len(rec.errors) == 1
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeConnectionError)
    assert "simulated connection refused" in str(err)
    stats = client.stats()
    assert stats.connect_attempts == 2
    assert stats.reconnect_count == 1
    assert stats.connections_ready == 1
    assert stats.connection_failures == 1
    assert stats.server_errors == 0
    assert conn.events()[0]["type"] == "session.update"
    assert client.stop() is True


def test_reconnect_resends_session_update_and_never_replays_stale_audio(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, rec, _ = make_client(
        transport=transport,
        audio_queue_size=8,
        send_timeout=0.6,
        reconnect_interval=0.02,
        reconnect_max_interval=0.04,
    )
    conn1 = start_and_wait_ready(client, transport)
    wait_for_events(conn1, qwen.EVENT_SESSION_UPDATE)

    # Block the first append inside send(); while it is stuck, queue two more
    # frames, then fail the blocked send to simulate the connection dropping.
    conn1.block_send = True
    assert client.send_audio_frame(b"frame-1") is True
    assert conn1.send_started.wait(2.0), "worker never entered the blocked send"
    assert client.send_audio_frame(b"frame-2") is True
    assert client.send_audio_frame(b"frame-3") is True
    conn1.fail_blocked_send = True
    conn1.release_send()

    wait_until(lambda: len(transport.connections) == 2, message="reconnect after send failure")
    conn2 = transport.connections[1]
    wait_until(lambda: client.ready, message="second session ready")
    wait_for_events(conn2, qwen.EVENT_SESSION_UPDATE)
    wait_until(lambda: client.stats().dropped_stale == 2, message="queued frames discarded")

    # The new connection first gets a fresh session.update, then NO old audio.
    assert conn2.events()[0]["type"] == "session.update"
    assert conn2.events()[0]["event_id"] != conn1.events()[0]["event_id"]
    assert conn2.append_events() == []
    assert conn2.sent_audio_bytes() == []
    assert conn1.closed is True
    assert len(rec.errors) == 1
    assert isinstance(rec.errors[0], qwen.QwenRealtimeConnectionError)
    assert "simulated send failure" in str(rec.errors[0])

    # Only audio sent after the new session is confirmed reaches connection 2.
    assert client.send_audio_frame(b"frame-4") is True
    wait_until(lambda: len(conn2.append_events()) == 1, message="new audio on second session")
    assert conn2.sent_audio_bytes() == [b"frame-4"]

    stats = client.stats()
    assert stats.reconnect_count == 1
    assert stats.connect_attempts == 2
    assert stats.connections_ready == 2
    assert stats.sent_frames == 1
    assert stats.dropped_send_failed == 1
    assert stats.dropped_stale == 2
    assert stats.dropped_frames == 3
    assert client.stop() is True


def test_audio_is_dropped_while_reconnecting_and_before_new_session_is_ready(make_client):
    # First connection handshakes and then dies; second connection is manual so
    # the test can observe the not-ready window between connect and updated.
    transport = FakeTransport(
        behaviors=[{"auto_handshake": True}, {"auto_handshake": False}]
    )
    client, rec, _ = make_client(
        transport=transport, reconnect_interval=0.03, reconnect_max_interval=0.05
    )
    conn1 = start_and_wait_ready(client, transport)
    conn1.close_from_server()
    wait_until(lambda: len(transport.connections) == 2, message="second connection")
    conn2 = transport.connections[1]
    wait_for_events(conn2, qwen.EVENT_SESSION_UPDATE)
    wait_until(lambda: client.state == "handshaking", message="second handshake")

    for _ in range(5):
        assert client.send_audio_frame(b"during-reconnect") is False
    time.sleep(0.06)
    assert conn2.append_events() == []
    stats = client.stats()
    assert stats.dropped_not_ready == 5
    assert stats.dropped_stale == 0
    assert len(rec.errors) == 1
    assert isinstance(rec.errors[0], qwen.QwenRealtimeConnectionError)

    conn2.push_event(
        {
            "type": qwen.EVENT_SESSION_UPDATED,
            "session": {"id": "sess_2", "model": MODEL},
        }
    )
    wait_until(lambda: client.ready, message="second session ready")
    assert client.send_audio_frame(b"after-ready") is True
    wait_until(lambda: len(conn2.append_events()) == 1, message="audio after ready")
    assert conn2.sent_audio_bytes() == [b"after-ready"]
    assert client.stop() is True


def test_unsolicited_session_finished_is_reported_and_reconnects(make_client):
    transport = FakeTransport(
        behaviors=[{"auto_handshake": True}, {"auto_handshake": True}]
    )
    client, rec, _ = make_client(
        transport=transport, reconnect_interval=0.02, reconnect_max_interval=0.04
    )
    conn1 = start_and_wait_ready(client, transport)
    conn1.push_event({"type": FINISHED, "event_id": "ev_finished_unasked"})

    wait_until(lambda: len(transport.connections) == 2, message="reconnect after finished")
    conn2 = transport.connections[1]
    wait_until(
        lambda: client.ready and client.session_id == "sess_2",
        message="second session ready",
    )
    wait_for_events(conn2, qwen.EVENT_SESSION_UPDATE)
    assert conn1.closed is True
    assert len(rec.errors) == 1
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeConnectionError)
    assert "session.finished" in str(err)
    stats = client.stats()
    assert stats.reconnect_count == 1
    assert stats.connect_attempts == 2
    assert stats.connections_ready == 2
    assert stats.connection_failures == 1
    assert stats.server_errors == 0
    assert client.stop() is True
    assert len(rec.errors) == 1  # graceful stop after reconnect adds no error


def test_stop_during_handshake_sends_no_finish_and_exits_promptly(make_client):
    transport = FakeTransport(auto_handshake=False, auto_finish=True)
    client, rec, _ = make_client(
        transport=transport, handshake_timeout=5.0, stop_timeout=1.0
    )
    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="first connection")
    conn = transport.connections[0]
    wait_for_events(conn, qwen.EVENT_SESSION_UPDATE)
    wait_until(lambda: client.state == "handshaking", message="handshaking state")
    assert client.send_audio_frame(b"too-early") is False
    assert client.stats().dropped_not_ready == 1

    started = time.perf_counter()
    assert client.stop() is True
    elapsed = time.perf_counter() - started
    assert elapsed < 0.8, f"stop() took {elapsed:.3f}s during handshake"
    types = [e["type"] for e in conn.events()]
    assert types == ["session.update"]  # no session.finish before a confirmed session
    assert conn.closed is True
    assert client.state == "stopped"
    assert not client.is_running
    assert rec.errors == []
    stats = client.stats()
    assert stats.last_close == "stopped"
    assert stats.connections_ready == 0
    assert client.stop() is True


def test_stop_during_connect_cancels_pending_connection(make_client):
    entered = threading.Event()
    cancelled = threading.Event()

    async def hanging_factory(url, headers, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()  # a connect() that never completes
        finally:
            cancelled.set()

    client, rec, _ = make_client(
        transport=None,
        transport_factory=hanging_factory,
        connect_timeout=10.0,
        stop_timeout=1.0,
    )
    client.start()
    assert entered.wait(2.0), "transport factory was never called"
    assert client.state == "connecting"
    assert client.send_audio_frame(b"x") is False

    started = time.perf_counter()
    assert client.stop() is True
    elapsed = time.perf_counter() - started
    assert elapsed < 0.8, f"stop() took {elapsed:.3f}s while connecting"
    assert cancelled.wait(1.0), "pending connect was not cancelled"
    assert client.state == "stopped"
    assert not client.is_running
    assert rec.errors == []
    stats = client.stats()
    assert stats.connect_attempts == 1
    assert stats.connections_ready == 0
    assert stats.last_close == "stopped"


def test_stop_during_reconnect_backoff_exits_promptly(make_client):
    transport = FakeTransport(behaviors=[FakeConnectionClosed("network down")])
    client, rec, _ = make_client(
        transport=transport,
        reconnect_interval=5.0,
        reconnect_max_interval=10.0,
        stop_timeout=1.0,
    )
    client.start()
    wait_until(
        lambda: len(rec.errors) == 1 and client.state == "reconnecting",
        message="client waiting in reconnect backoff",
    )
    assert len(transport.calls) == 1
    started = time.perf_counter()
    assert client.stop() is True
    elapsed = time.perf_counter() - started
    assert elapsed < 0.6, f"stop() took {elapsed:.3f}s during reconnect backoff"
    assert client.state == "stopped"
    assert not client.is_running
    time.sleep(0.08)
    assert len(transport.calls) == 1  # the 5s backoff did not lead to another attempt
    assert len(transport.connections) == 0
    stats = client.stats()
    assert stats.connect_attempts == 1
    assert stats.connection_failures == 1
    assert stats.reconnect_count == 0
    assert stats.last_close == "connection_lost"


def test_stop_waits_for_final_then_timeout_when_session_finished_never_comes(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=False)
    client, rec, _ = make_client(
        transport=transport, finish_timeout=0.12, stop_timeout=1.5
    )
    conn = start_and_wait_ready(client, transport)

    started = time.perf_counter()
    assert client.stop() is True
    elapsed = time.perf_counter() - started
    # Bounded by finish_timeout (+ small polling/cleanup slack), not by stop_timeout.
    assert 0.10 <= elapsed < 0.9, f"stop() took {elapsed:.3f}s with finish_timeout=0.12"

    assert [e["type"] for e in conn.events()][-1] == "session.finish"
    assert conn.closed is True
    assert client.state == "stopped"
    wait_until(lambda: len(rec.errors) == 1, message="finish timeout error")
    err = rec.errors[0]
    assert isinstance(err, qwen.QwenRealtimeTimeoutError)
    assert "session.finished" in str(err)
    stats = client.stats()
    assert stats.connection_failures == 1
    assert stats.last_close == "finish_timeout"
    assert "session.finished" in (stats.last_error or "")
    assert client.stop() is True


def test_stop_flushes_already_queued_audio_before_session_finish(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, rec, _ = make_client(
        transport=transport, audio_queue_size=8, finish_timeout=0.6
    )
    conn = start_and_wait_ready(client, transport)
    conn.block_send = True
    assert client.send_audio_frame(b"tail-1") is True
    assert conn.send_started.wait(2.0)
    assert client.send_audio_frame(b"tail-2") is True
    assert client.send_audio_frame(b"tail-3") is True
    assert client.send_audio_frame(b"tail-4") is True

    # Releasing the blocked send lets the worker flush tail-1..tail-4 (the
    # frames accepted before stop) and only then send session.finish.
    conn.release_send()
    assert client.stop() is True
    types = [e["type"] for e in conn.events()]
    assert types == ["session.update"] + ["input_audio_buffer.append"] * 4 + [
        "session.finish"
    ]
    assert conn.sent_audio_bytes() == [b"tail-1", b"tail-2", b"tail-3", b"tail-4"]
    stats = client.stats()
    assert stats.sent_frames == 4
    assert stats.dropped_stale == 0
    assert stats.dropped_send_failed == 0
    assert rec.errors == []
    assert conn.closed is True


def test_stop_from_on_error_callback_prevents_reconnect(make_client):
    transport = FakeTransport(auto_handshake=False)
    rec = Recorder()
    holder: dict = {}
    stop_returns: list[bool] = []

    def on_error(error):
        rec.on_error(error)
        # e.g. the integrator decides an invalid-request error is unrecoverable.
        stop_returns.append(holder["client"].stop())

    client, _, _ = make_client(transport=transport, recorder=rec, on_error=on_error)
    holder["client"] = client
    client.start()
    wait_until(lambda: len(transport.connections) == 1, message="first connection")
    conn = transport.connections[0]
    wait_for_events(conn, qwen.EVENT_SESSION_UPDATE)
    conn.push_event(
        {
            "type": ERROR,
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_value",
                "message": "unrecoverable config error",
            },
        }
    )

    wait_until(lambda: client.state == "stopped", message="client stopped from on_error")
    assert stop_returns == [False]  # called on the worker thread: no self-join
    time.sleep(0.08)
    assert len(transport.connections) == 1  # stop() inside on_error prevented a retry
    assert len(rec.errors) == 1
    assert isinstance(rec.errors[0], qwen.QwenRealtimeError)
    assert rec.errors[0].code == "invalid_value"
    assert "session.finish" not in [e["type"] for e in conn.events()]
    assert conn.closed is True
    assert client.stop() is True


def test_stop_before_start_then_start_raises_and_stop_is_idempotent(make_client):
    client, _rec, transport = make_client()
    assert client.state == "idle"
    assert client.stop() is True
    assert client.state == "stopped"
    assert client.stop() is True
    with pytest.raises(RuntimeError):
        client.start()
    assert transport.calls == []


def test_start_is_idempotent_while_running(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    client, _rec, _ = make_client(transport=transport)
    client.start()
    client.start()  # no second worker / connection
    wait_until(lambda: client.ready, message="client ready")
    time.sleep(0.05)
    assert len(transport.connections) == 1
    assert client.stop() is True
    conn = transport.connections[0]
    assert [e["type"] for e in conn.events()].count("session.finish") == 1


def test_stop_from_callback_does_not_deadlock(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    rec = Recorder()
    calls: list[tuple] = []

    def on_final(text, language):
        rec.on_final(text, language)
        calls.append(("callback_thread", threading.current_thread().name))
        # Calling stop() from the worker thread must not try to join itself.
        calls.append(("stop_return", holder["client"].stop()))

    client, _, _ = make_client(
        transport=transport,
        recorder=rec,
        on_final=on_final,
        finish_timeout=0.5,
        stop_timeout=1.5,
    )
    holder = {"client": client}
    conn = start_and_wait_ready(client, transport)

    conn.push_event(
        completed_event("item_1", "马上停下", event_id="ev_stop_inside", language="zh")
    )
    wait_until(lambda: len(rec.finals) == 1, message="final callback")
    wait_until(lambda: client.state == "stopped", message="client to stop itself")
    assert calls == [("callback_thread", "QwenRealtimeClient"), ("stop_return", False)]
    assert rec.finals == [("马上停下", "zh")]
    assert rec.errors == []
    assert "session.finish" in [e["type"] for e in conn.events()]
    assert conn.closed is True
    # A later stop() from the main thread is a harmless no-op.
    assert client.stop() is True
    assert not client.is_running


def test_callback_exceptions_are_contained(make_client):
    transport = FakeTransport(auto_handshake=True, auto_finish=True)
    rec = Recorder()

    def broken_partial(text, language):
        rec.on_partial(text, language)
        raise RuntimeError("callback exploded")

    # recorder=rec so that rec.on_final is wired to the fixture's on_final slot;
    # only on_partial is overridden by the broken callback.
    client, _, _ = make_client(
        transport=transport, recorder=rec, on_partial=broken_partial
    )
    conn = start_and_wait_ready(client, transport)
    conn.push_event(text_event("item_1", "still", "alive", language="en"))
    conn.push_event(
        completed_event("item_1", "still alive", event_id="ev_after_broken", language="en")
    )
    wait_until(lambda: rec.finals == [("still alive", "en")], message="final after broken callback")
    # The draft callback did run (and raised); its cumulative text is text+stash.
    assert rec.partials == [("stillalive", "en")]
    assert rec.errors == []
    assert client.ready is True
    assert client.stats().finals_emitted == 1
    assert client.stop() is True


def test_default_transport_uses_websockets_connect_with_bearer_header(
    make_client, monkeypatch
):
    import websockets.asyncio.client as ws_client

    captured: dict = {}
    fake_holder: dict = {}

    async def fake_connect(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        conn = FakeConnection(
            auto_handshake=True, auto_finish=True, session_id="sess_default"
        )
        fake_holder["conn"] = conn
        return conn

    monkeypatch.setattr(ws_client, "connect", fake_connect)
    client, rec, _ = make_client(
        transport=None,
        transport_factory=None,
        workspace_id="ws-default",
        region="ap-southeast-1",
        model="qwen3-asr-flash-realtime",
        connect_timeout=2.5,
        close_timeout=0.75,
        ping_interval=15.0,
        ping_timeout=12.0,
        transport_kwargs={"proxy": None},
    )
    client.start()
    wait_until(
        lambda: "conn" in fake_holder and client.ready,
        message="client ready through default websockets transport",
    )
    conn = fake_holder["conn"]
    assert captured["url"] == (
        "wss://ws-default.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )
    kwargs = captured["kwargs"]
    headers = kwargs["additional_headers"]
    assert headers == {
        "Authorization": "Bearer sk-test-not-real",
        "OpenAI-Beta": "realtime=v1",
    }
    assert kwargs["open_timeout"] == 2.5
    assert kwargs["close_timeout"] == 0.75
    assert kwargs["ping_interval"] == 15.0
    assert kwargs["ping_timeout"] == 12.0
    assert kwargs["max_size"] == qwen.DEFAULT_MAX_MESSAGE_BYTES
    assert kwargs["proxy"] is None  # transport_kwargs passed through

    assert client.send_audio_frame(b"\x00\x01\x02\x03") is True
    wait_until(lambda: len(conn.append_events()) == 1, message="audio via default transport")
    assert conn.sent_audio_bytes() == [b"\x00\x01\x02\x03"]
    assert client.stop() is True
    assert rec.errors == []
