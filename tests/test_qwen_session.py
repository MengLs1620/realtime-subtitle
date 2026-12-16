"""Integration tests for the pure-cloud Qwen ASR + DeepSeek draft provider.

No real network, microphone, or model is touched: a small synchronous fake
translator stands in for one per-row DeepSeek draft translator, while the real
``LocalSubtitlePipeline`` and the real Qwen session row/display helpers run.
"""
from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import MagicMock

import pytest

import realtime_subtitle.core.config as config
from realtime_subtitle.sessions.qwen_session import QwenRealtimeSession
from server import ProviderManager


def _frame_rows(frames):
    rows = {}
    for frame in frames:
        if frame.get("type") != "update":
            continue
        for row in frame.get("local_segments") or []:
            rows[row["id"]] = row
    return rows


async def _wait_for(predicate, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out waiting for pipeline update")


class _RecordingTranslator:
    def __init__(self, calls, lock):
        self.calls = calls
        self.lock = lock
        self.previous_source = ""
        self.previous_translation = ""
        self.closed = False
        self.counter = 0

    def translate(self, source, source_language="en", target_language="zh", *, is_partial=False, context_pairs=None):
        with self.lock:
            self.counter += 1
            number = self.counter
            self.calls.append({
                "source": source,
                "source_language": source_language,
                "target_language": target_language,
                "is_partial": is_partial,
                "context_pairs": list(context_pairs or []),
                "previous_source": self.previous_source,
                "previous_translation": self.previous_translation,
                "number": number,
            })
            self.previous_source = source
            self.previous_translation = f"译文{number}：{source}"
            return self.previous_translation

    def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_row_revisions_replace_placeholder_and_finalize_without_second_llm():
    frames = []
    loop = asyncio.get_running_loop()

    async def broadcast(frame):
        frames.append(frame)

    session = QwenRealtimeSession(MagicMock(enabled=False), broadcast)
    session.loop = loop
    session.translation = "one_way"
    session.translation_target_lang = "zh"
    session._translation_disabled = False

    calls = []
    lock = threading.Lock()
    translators = []

    def make_translator():
        translator = _RecordingTranslator(calls, lock)
        translators.append(translator)
        return translator

    session._make_row_translator = make_translator
    from realtime_subtitle.local_inference.subtitle_pipeline import LocalSubtitlePipeline

    pipeline = LocalSubtitlePipeline(
        session._make_row_translator,
        session._publish_local_frame,
        session._finalize_local_row,
        session._broadcast_qwen_error,
        max_concurrency=1,
    )
    session._subtitle_pipeline = pipeline
    try:
        session._on_qwen_partial("Hello", "en")
        await _wait_for(lambda: any(r.get("translation") == "译文1：Hello" for r in _frame_rows(frames).values()))

        session._on_qwen_partial("Hello everyone,", "en")
        await _wait_for(lambda: any(
            r.get("source") == "Hello everyone,"
            and r.get("translation") == "译文2：Hello everyone,"
            for r in _frame_rows(frames).values()
        ))

        session._on_qwen_final("Hello everyone, welcome.", "en")
        await _wait_for(lambda: any(
            r.get("source") == "Hello everyone, welcome."
            and r.get("translation") == "译文3：Hello everyone, welcome."
            and r.get("is_final") is True
            for r in _frame_rows(frames).values()
        ))

        rows = list(_frame_rows(frames).values())
        assert len(rows) == 1, "all revisions must stay on the same subtitle row"
        assert rows[0]["target_language"] == "zh"
        assert rows[0]["source_language"] == "en"
        assert [call["number"] for call in calls] == [1, 2, 3]
        assert [call["is_partial"] for call in calls] == [True, True, False]
        assert calls[0]["target_language"] == "zh"

        # The reused generic finalization must not issue another LLM call:
        # the only three translator calls are the two drafts and the final one.
        await asyncio.to_thread(pipeline.close)
        await asyncio.sleep(0.05)
        assert len(calls) == 3
        assert translators and all(t.closed for t in translators)
    finally:
        if not pipeline._closed:
            await asyncio.to_thread(pipeline.close)
        session._clear_stopped_local_state(session._local_stop_event)


def test_translation_mode_mapping_and_source_only():
    session = QwenRealtimeSession(MagicMock(enabled=False), lambda frame: asyncio.sleep(0))
    session.translation = "one_way"
    assert session.get_translation_mode() == "accurate"

    ok, mode, needs_restart = session.set_translation_mode("hybrid")
    assert (ok, mode, needs_restart) == (True, "accurate", False)
    assert session.get_translation_mode() == "accurate"

    ok, mode, needs_restart = session.set_translation_mode("off")
    assert (ok, mode, needs_restart) == (True, "off", False)
    assert session.get_translation_mode() == "off"
    assert not session._translation_enabled()

    ok, mode, needs_restart = session.set_translation_mode("accurate")
    assert ok and mode == "accurate" and not needs_restart
    assert session._translation_enabled()
    assert session.set_translation_mode("bogus")[0] is False


def test_qwen_provider_manager_wiring_and_same_language_is_not_translated():
    session_mod, SessionClass, get_key = ProviderManager._provider_modules(None, "qwen")
    assert session_mod.__name__.endswith("qwen_session")
    assert SessionClass is QwenRealtimeSession
    assert callable(get_key)

    # Same source/target still passes through the pipeline as a required=False
    # row and must never call a translator.
    session = QwenRealtimeSession(MagicMock(enabled=False), lambda frame: asyncio.sleep(0))
    session.translation = "one_way"
    session.translation_target_lang = "zh"
    session.set_translation_mode("accurate")
    calls = []
    session._make_row_translator = lambda: calls.append("created")
    from realtime_subtitle.local_inference.subtitle_pipeline import LocalSubtitlePipeline

    frames = []
    pipeline = LocalSubtitlePipeline(
        session._make_row_translator,
        lambda frame: frames.append(frame),
        lambda row: None,
        lambda error: None,
        max_concurrency=1,
    )
    try:
        pipeline.update("你好。", False, "zh", "zh", translation_enabled=True)
        pipeline.update("你好。", True, "zh", "zh", translation_enabled=True)
        time.sleep(0.1)
        assert calls == []
        rows = _frame_rows(frames)
        assert rows and next(iter(rows.values()))["requires_translation"] is False
    finally:
        pipeline.close()
        session._clear_stopped_local_state(session._local_stop_event)


def test_qwen_runtime_config_validation(monkeypatch):
    session = QwenRealtimeSession(MagicMock(enabled=False), lambda frame: asyncio.sleep(0))
    session.translation = "one_way"
    monkeypatch.setattr(config, "QWEN_REALTIME_URL", "")
    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "")
    with pytest.raises(ValueError, match="WORKSPACE_ID"):
        session._require_runtime_config()

    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "ws-test")
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    with pytest.raises(ValueError, match="DeepSeek"):
        session._require_runtime_config()

    session._translation_disabled = True
    # Source-only mode does not require any LLM settings.
    session._require_runtime_config()


def test_qwen_runtime_config_round_trip(monkeypatch):
    """UI-pushed values update the live config without exposing other secrets."""
    original = {
        name: getattr(config, name)
        for name in (
            "QWEN_REALTIME_WORKSPACE_ID", "QWEN_REALTIME_REGION", "QWEN_REALTIME_MODEL",
            "QWEN_REALTIME_LANGUAGE",
            "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "_LLM_API_KEYS", "_LLM_API_KEY_INDEX",
        )
    }
    try:
        config.configure_qwen_provider(
            workspace_id="ws-test-123",
            region="ap-southeast-1",
            model="qwen3-asr-flash-realtime",
            deepseek_api_key="ds-test-key",
            deepseek_model="deepseek-flash",
            deepseek_base_url="https://api.deepseek.com/",
        )
        assert config.QWEN_REALTIME_WORKSPACE_ID == "ws-test-123"
        assert config.QWEN_REALTIME_REGION == "ap-southeast-1"
        assert config.LLM_BASE_URL == "https://api.deepseek.com"
        assert config.get_llm_api_key() == "ds-test-key"
        assert config.get_llm_api_keys() == ["ds-test-key"]
        assert config.LLM_MODEL == "deepseek-flash"
        assert config.LLM_REQUEST_JSON is not None  # imported config stays usable
        # Language updates use an explicit flag so "auto" can clear even an
        # environment-provided fixed language; omission preserves it.
        config.QWEN_REALTIME_LANGUAGE = "ko"
        config.configure_qwen_provider(workspace_id="ws-test-123")
        assert config.QWEN_REALTIME_LANGUAGE == "ko"
        config.configure_qwen_provider(language="ja", update_language=True)
        assert config.QWEN_REALTIME_LANGUAGE == "ja"
        config.configure_qwen_provider(language="auto", update_language=True)
        assert config.QWEN_REALTIME_LANGUAGE is None
        config.configure_qwen_provider(language="", update_language=True)
        assert config.QWEN_REALTIME_LANGUAGE is None
        with pytest.raises(ValueError, match="Unsupported Qwen"):
            config.configure_qwen_provider(language="xx-invalid", update_language=True)
    finally:
        for name, value in original.items():
            if isinstance(value, str):
                monkeypatch.setattr(config, name, value)
            else:
                setattr(config, name, value)


def test_qwen_config_sanitizes_inherited_openrouter_model(monkeypatch):
    """A browser opened before switching to qwen must not send an OpenRouter slug to DeepSeek."""
    for name in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.setattr(config, name, None)
    try:
        config.LLM_BASE_URL = "https://api.deepseek.com"
        config.LLM_MODEL = "openai/gpt-oss-120b:google-vertex"
        assert config.normalize_qwen_deepseek_model(config.LLM_MODEL, config.LLM_BASE_URL) == "deepseek-flash"
        # Sanitize both when the bad slug comes from the browser and when an
        # inherited runtime default is used without a browser-supplied model.
        config.configure_qwen_provider(
            workspace_id="ws-test",
            deepseek_base_url="https://api.deepseek.com",
            deepseek_model="openai/gpt-oss-120b:google-vertex",
        )
        assert config.LLM_MODEL == "deepseek-flash"
        config.LLM_MODEL = "openai/gpt-oss-120b:google-vertex"
        config.configure_qwen_provider(workspace_id="ws-test")
        assert config.LLM_MODEL == "deepseek-flash"
        # A legitimate non-DeepSeek gateway keeps its OpenRouter-style slug.
        config.configure_qwen_provider(
            deepseek_base_url="https://openrouter.ai/api/v1",
            deepseek_model="openai/gpt-oss-120b:google-vertex",
        )
        assert config.LLM_MODEL == "openai/gpt-oss-120b:google-vertex"
        assert config.LLM_BASE_URL == "https://openrouter.ai/api/v1"
    finally:
        config.LLM_BASE_URL = "https://api.deepseek.com"
        config.LLM_MODEL = "deepseek-flash"


def test_qwen_language_normalization_accepts_official_codes_only():
    assert config.QWEN_REALTIME_LANGUAGE_CODES
    assert "ja" in config.QWEN_REALTIME_LANGUAGE_CODES
    assert "ko" in config.QWEN_REALTIME_LANGUAGE_CODES
    assert "auto" not in config.QWEN_REALTIME_LANGUAGE_CODES
    for value in ("", None, "auto", " AUTO "):
        assert config.normalize_qwen_realtime_language(value) is None
    for value, expected in (("ja", "ja"), (" KO ", "ko"), ("yue", "yue")):
        assert config.normalize_qwen_realtime_language(value) == expected
    with pytest.raises(ValueError):
        config.normalize_qwen_realtime_language("not-a-language")


@pytest.mark.asyncio
async def test_worker_session_starts_streams_stops_and_cleans_up(monkeypatch):
    """Whole session lifecycle with a fake SDK client, no network/audio device."""
    import realtime_subtitle.sessions.qwen_session as qwen_session_mod

    frames = []

    async def broadcast(frame):
        frames.append(frame)

    class FakeClient:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            self.stopped = False
            self.sent = []
            FakeClient.instances.append(self)

        def start(self):
            self.started = True
            self.kwargs["on_partial"]("Hello", "en")
            self.kwargs["on_partial"]("Hello everyone,", "en")
            self.kwargs["on_final"]("Hello everyone, welcome.", "en")

        def stop(self):
            self.stopped = True
            return True

        def send_audio_frame(self, data):
            self.sent.append(bytes(data))
            return True

    monkeypatch.setattr(qwen_session_mod, "QwenRealtimeClient", FakeClient)
    monkeypatch.setattr(config, "QWEN_REALTIME_URL", "")
    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "ws-test")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(config, "LLM_MODEL", "deepseek-flash")
    monkeypatch.setattr(config, "LLM_API_KEY", "ds-test")
    monkeypatch.setattr(config, "_LLM_API_KEYS", ["ds-test"])
    monkeypatch.setattr(config, "QWEN_REALTIME_LANGUAGE", "ja")

    session = QwenRealtimeSession(MagicMock(enabled=False), broadcast)
    session._make_row_translator = lambda: _RecordingTranslator([], threading.Lock())
    monkeypatch.setattr(session, "_record_star_usage", lambda **kwargs: None)
    audio_starts = []
    audio_stops = []
    monkeypatch.setattr(session, "_start_audio_streamer", lambda ws: audio_starts.append(ws))
    monkeypatch.setattr(session, "_stop_audio_streamer", lambda: audio_stops.append(True))
    session.translation_target_lang = "zh"

    assert session.start("dash-test", "pcm_s16le", "one_way", asyncio.get_running_loop()) is True
    await _wait_for(lambda: any(
        r.get("is_final") is True and r.get("translation")
        for r in _frame_rows(frames).values()
    ), timeout=5.0)
    # The fake emits its scripted callbacks synchronously from start(); the
    # real worker installs audio capture right after start() returns. Let the
    # worker reach that point before asserting on the capture stub.
    await _wait_for(lambda: bool(audio_starts), timeout=5.0)
    fake = FakeClient.instances[-1]
    assert fake.started
    assert fake.kwargs["api_key"] == "dash-test"
    assert fake.kwargs["workspace_id"] == "ws-test"
    assert fake.kwargs["model"] == "qwen3-asr-flash-realtime"
    assert fake.kwargs["language"] == "ja"
    assert audio_starts, "audio capture begins after the client starts"
    sink = audio_starts[-1]
    assert sink.send(b"\x01\x02\x03\x04") is True
    assert fake.sent == [b"\x01\x02\x03\x04"]

    await asyncio.to_thread(session.stop)
    await _wait_for(lambda: fake.stopped and session.thread is None)
    assert audio_stops
    assert session._qwen_client is None
    assert session._subtitle_pipeline is None
    assert session.ws is None


@pytest.mark.asyncio
async def test_worker_session_auto_language_passes_none(monkeypatch):
    """The default "auto" choice must omit the Qwen language field (pass None)."""
    import realtime_subtitle.sessions.qwen_session as qwen_session_mod

    async def broadcast(frame):
        return None

    class FakeClient:
        instance = None

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            FakeClient.instance = self

        def start(self):
            return None

        def stop(self):
            return True

        def send_audio_frame(self, data):
            return True

    monkeypatch.setattr(qwen_session_mod, "QwenRealtimeClient", FakeClient)
    monkeypatch.setattr(config, "QWEN_REALTIME_URL", "")
    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "ws-test")
    monkeypatch.setattr(config, "QWEN_REALTIME_LANGUAGE", None)
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    session = QwenRealtimeSession(MagicMock(enabled=False), broadcast)
    session.translation = "one_way"
    session._translation_disabled = True  # source-only: no LLM config needed
    monkeypatch.setattr(session, "_record_star_usage", lambda **kwargs: None)
    monkeypatch.setattr(session, "_start_audio_streamer", lambda ws: None)
    monkeypatch.setattr(session, "_stop_audio_streamer", lambda: None)
    session.translation_target_lang = "zh"
    session.start("dash-test", "pcm_s16le", "one_way", asyncio.get_running_loop())
    try:
        await _wait_for(lambda: FakeClient.instance is not None)
        assert FakeClient.instance.kwargs["language"] is None
    finally:
        await asyncio.to_thread(session.stop)
