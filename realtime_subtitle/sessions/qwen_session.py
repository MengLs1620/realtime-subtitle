"""Pure-cloud Qwen realtime ASR + DeepSeek draft translation session.

The session intentionally loads no local ASR or translation model. Audio is
streamed to Alibaba Cloud Model Studio's Qwen realtime ASR; each evolving text
hypothesis is fed to the existing row-revision pipeline, whose per-row
translator calls an OpenAI-compatible LLM with the previous translation as a
provisional draft. The pipeline's existing ``local_segments`` frames are used
to revise one subtitle row in place (source and translation) and only the
latest revision is allowed to reach the UI.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Optional

import realtime_subtitle.core.config as config
from realtime_subtitle.llm.draft_translate import DeepSeekDraftTranslator
from realtime_subtitle.local_inference.subtitle_pipeline import LocalSubtitlePipeline
from realtime_subtitle.sessions.local_session import LocalInferenceSession
from realtime_subtitle.sessions.qwen_realtime_client import QwenRealtimeClient

logger = logging.getLogger(__name__)


def get_api_key() -> str:
    """Return the DashScope key used by the realtime ASR stream."""
    key = (
        os.environ.get("DASHSCOPE_API_KEY", "")
        or getattr(config, "DASHSCOPE_API_KEY", "")
        or ""
    ).strip()
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")
    return key


class _QwenAudioSink:
    """Adapt the capture stream's ``send(payload)`` to the Qwen client API."""

    def __init__(self, client: QwenRealtimeClient) -> None:
        self._client = client

    def send(self, payload: bytes) -> bool:
        return bool(self._client.send_audio_frame(payload))


class QwenRealtimeSession(LocalInferenceSession):
    """Qwen realtime ASR -> DeepSeek draft revisions.

    ``LocalInferenceSession`` is reused only for its row protocol and final
    display/log/OSC helpers. Its local recognizer, Hy-MT3 loader, hosted relay
    and runtime ``_apply_machine_translation`` path are not started here.
    """

    PROVIDER_NAME = "QwenRealtime"
    PROVIDER_KEY = "qwen"

    def __init__(self, logger_obj, broadcast_callback):
        super().__init__(logger_obj, broadcast_callback)
        # The generic Soniox/Gemini finalize path must never make a second LLM
        # call: the row translator has already produced every revision.
        self._llm_refine_mode = "off"
        self._translation_disabled = False
        self._qwen_client: QwenRealtimeClient | None = None
        self._last_qwen_language = "en"
        self._last_qwen_error_broadcast_at = 0.0
        self._startup_error = None

    # ------------------------------------------------------------------
    # Language / translation mode helpers
    # ------------------------------------------------------------------
    def _translation_enabled(self) -> bool:
        return bool(super()._translation_enabled() and not self._translation_disabled)

    def get_translation_mode(self) -> str:
        return "accurate" if self._translation_enabled() else "off"

    def set_translation_mode(self, mode: str) -> tuple[bool, str, bool]:
        """Map the UI's translation choice onto this single streaming path.

        ``off`` keeps source transcription only. ``accurate`` is the mode the
        Qwen settings UI sends for DeepSeek streaming draft translation. Older
        UI values are accepted as aliases so switching providers cannot leave
        the session stuck in an unknown mode.
        """
        normalized = str(mode or "").strip().lower()
        if normalized not in ("off", "fast", "accurate", "hybrid"):
            return False, f"Invalid translation mode: {mode}", False
        self._translation_disabled = normalized == "off"
        return True, ("off" if self._translation_disabled else "accurate"), False

    def set_translation_target_lang(self, lang: str) -> tuple[bool, str]:
        normalized = config.canonicalize_target_lang(lang)
        if not config.is_supported_language_code(normalized):
            return False, f"Unsupported translation target language: {lang}"
        self.translation_target_lang = normalized or "en"
        return True, "ok"

    def _osc_translation_language_for_comparison(self, source_tokens: list[dict]) -> str:
        # This provider is one-way only (the provider manager downgrades a
        # two-way request); no local Hy-MT language alias is needed here.
        return config.canonicalize_target_lang(self.get_translation_target_lang()) or "en"

    # ------------------------------------------------------------------
    # Validation / lifecycle
    # ------------------------------------------------------------------
    def _require_runtime_config(self) -> None:
        if not (getattr(config, "QWEN_REALTIME_URL", "") or getattr(config, "QWEN_REALTIME_WORKSPACE_ID", "")):
            raise ValueError(
                "Qwen realtime ASR needs QWEN_REALTIME_WORKSPACE_ID "
                "(or the optional QWEN_REALTIME_URL override)"
            )
        if self._translation_enabled():
            if not (
                (getattr(config, "LLM_BASE_URL", "") or "").strip()
                and (getattr(config, "LLM_MODEL", "") or "").strip()
                and config.get_llm_api_keys()
            ):
                raise ValueError(
                    "DeepSeek draft translation is not configured: set "
                    "LLM_BASE_URL, LLM_API_KEY and LLM_MODEL"
                )

    def start(
        self,
        api_key: Optional[str],
        audio_format: str,
        translation: str,
        loop: asyncio.AbstractEventLoop,
        translation_target_lang: Optional[str] = None,
    ) -> bool:
        if self.thread and self.thread.is_alive():
            return False
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is required for Qwen realtime ASR")
        requested_translation = str(translation or "one_way").strip().lower()
        self.translation = requested_translation
        if requested_translation == "none":
            self._translation_disabled = True
        self._require_runtime_config()
        if translation_target_lang is not None:
            ok, message = self.set_translation_target_lang(translation_target_lang)
            if not ok:
                raise ValueError(message)

        self.api_key = api_key
        self.audio_format = audio_format
        self.loop = loop
        self.is_paused = False
        self.last_sent_count = 0
        self._startup_error = None
        self._last_qwen_language = "en"
        self._sentence_buffers.clear()
        self._pending_endpoint_speakers.clear()
        self._pairer.flush_all()
        self._pending_boundaries.clear()
        self._reset_osc_live_state()
        self._local_live_rows.clear()
        if not self._consume_preserve_transcript_run():
            self._run_start_monotonic = time.monotonic()
            self._begin_transcript_run()
        else:
            self._continue_transcript_run()
        if self.logger.enabled and self.logger.log_file is None:
            self.logger.init_log_file()
        self._local_stop_event = threading.Event()
        self.stop_event = self._local_stop_event
        self._ensure_vrchat_mute_listener()
        self.thread = threading.Thread(
            target=self._run_qwen_session,
            name="QwenRealtimeSession",
            daemon=True,
        )
        self.thread.start()
        return True

    def stop(self) -> None:
        stop_event = self._local_stop_event
        if stop_event is not None:
            stop_event.set()
        self._stop_audio_streamer()
        thread = self.thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            # A final draft request may still be in flight (bounded by the
            # draft timeout), and the client sends session.finish before exit.
            thread.join(timeout=35.0)
        if thread is None or not thread.is_alive():
            self._clear_stopped_local_state(stop_event)
        else:
            logger.warning(
                "Qwen realtime session is still draining after 35 seconds; "
                "the run thread will clear the final state"
            )

    def pause(self) -> bool:
        if self.is_paused:
            return False
        self.is_paused = True
        self.stop()
        return True

    def resume(
        self,
        api_key: Optional[str] = None,
        audio_format: Optional[str] = None,
        translation: Optional[str] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        translation_target_lang: Optional[str] = None,
    ) -> bool:
        if not self.is_paused:
            return False
        return self.start(
            api_key or self.api_key or get_api_key(),
            audio_format or self.audio_format or "pcm_s16le",
            translation or self.translation or "one_way",
            loop or self.loop,
            translation_target_lang=translation_target_lang or self.translation_target_lang,
        )

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------
    def _make_row_translator(self) -> DeepSeekDraftTranslator:
        """Create one draft translator for one subtitle row (pipeline worker thread)."""
        return DeepSeekDraftTranslator.from_config(
            config,
            timeout=float(config.QWEN_DRAFT_TIMEOUT_SECONDS),
            max_retries=0,
            disable_thinking=True,
        )

    def _broadcast_qwen_error(self, error: Exception | str, *, code: str = "qwen_error") -> None:
        """Report an error without letting reconnect noise spam the subtitle UI."""
        message = str(error)
        now = time.monotonic()
        print(f"⚠️  Qwen realtime: {message}")
        if now - self._last_qwen_error_broadcast_at < 10.0:
            return
        self._last_qwen_error_broadcast_at = now
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self.broadcast_callback({"type": "error", "code": code, "message": message}),
                loop,
            )
        except Exception:
            logger.debug("Failed to broadcast Qwen realtime error", exc_info=True)

    def _run_qwen_session(self) -> None:
        run_stop_event = self._local_stop_event
        pipeline: LocalSubtitlePipeline | None = None
        client: QwenRealtimeClient | None = None
        try:
            # Re-check here too: runtime settings could have changed between
            # ProviderManager.start() and this worker thread starting.
            self._require_runtime_config()
            pipeline = LocalSubtitlePipeline(
                self._make_row_translator,
                self._publish_local_frame,
                self._finalize_local_row,
                self._broadcast_qwen_error,
                max_concurrency=int(config.QWEN_DRAFT_MAX_CONCURRENCY),
            )
            self._subtitle_pipeline = pipeline
            client = QwenRealtimeClient(
                api_key=self.api_key or get_api_key(),
                workspace_id=config.QWEN_REALTIME_WORKSPACE_ID,
                region=config.QWEN_REALTIME_REGION,
                model=config.QWEN_REALTIME_MODEL,
                language=config.QWEN_REALTIME_LANGUAGE,
                on_partial=self._on_qwen_partial,
                on_final=self._on_qwen_final,
                on_error=self._on_qwen_error,
                url=config.QWEN_REALTIME_URL or None,
                threshold=float(config.QWEN_REALTIME_THRESHOLD),
                silence_duration_ms=int(config.QWEN_REALTIME_SILENCE_MS),
                reconnect_interval=float(config.QWEN_REALTIME_RECONNECT_SECONDS),
            )
            self._qwen_client = client
            self.ws = _QwenAudioSink(client)
            client.start()
            self._start_audio_streamer(self.ws)
            logger.info("Qwen realtime ASR session started (pure cloud)")
            while run_stop_event is not None and not run_stop_event.wait(0.2):
                self._record_star_usage(local_model=False)
        except Exception as error:
            self._startup_error = str(error)
            self._broadcast_qwen_error(error)
        finally:
            try:
                self._stop_audio_streamer()
            except Exception:
                logger.exception("Failed to stop audio streamer for Qwen session")
            if client is not None:
                try:
                    client.stop()
                except Exception:
                    logger.exception("Failed to stop Qwen realtime client")
            if pipeline is not None:
                try:
                    # Seal the last partial row and let the final translation
                    # and display/OSC side effects finish before clearing state.
                    pipeline.close()
                except Exception:
                    logger.exception("Failed to close Qwen subtitle pipeline")
            self._qwen_client = None
            self._subtitle_pipeline = None
            self.ws = None
            self._clear_stopped_local_state(run_stop_event)
            logger.info("Qwen realtime ASR session stopped")

    # ------------------------------------------------------------------
    # Qwen client callbacks (client worker thread; pipeline is thread-safe)
    # ------------------------------------------------------------------
    def _normalise_query_language(self, language: str | None) -> str:
        raw = str(language or "").strip()
        if not raw:
            return self._last_qwen_language
        normalized = config.normalize_hymt_language(raw) or config.normalize_language_code(raw)
        if normalized:
            self._last_qwen_language = normalized
        return self._last_qwen_language

    def _update_from_qwen(self, text: str, language: str | None, *, is_final: bool) -> None:
        pipeline = self._subtitle_pipeline
        if pipeline is None:
            return
        source = str(text or "")
        if not source.strip():
            return
        source_lang = self._normalise_query_language(language)
        target_lang = self._osc_translation_language_for_comparison([{"language": source_lang}])
        translation_enabled = self._translation_enabled()
        try:
            pipeline.update(
                source,
                is_final,
                source_lang,
                target_lang,
                translation_enabled=translation_enabled,
            )
        except Exception as error:
            self._broadcast_qwen_error(error)

    def _on_qwen_partial(self, text: str, language: str | None = None) -> None:
        self._update_from_qwen(text, language, is_final=False)

    def _on_qwen_final(self, text: str, language: str | None = None) -> None:
        self._update_from_qwen(text, language, is_final=True)

    def _on_qwen_error(self, error: Exception) -> None:
        # Connection errors are retried by the client. Keep the UI informed on
        # the first failure and at a low rate, without ending the session.
        self._broadcast_qwen_error(error)
