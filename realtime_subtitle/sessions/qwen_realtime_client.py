"""Self-contained Qwen-ASR-Realtime (``qwen3-asr-flash-realtime``) client.

This module talks to Alibaba Cloud Model Studio's Qwen realtime speech
recognition WebSocket endpoint directly, using the project's existing
``websockets`` dependency (``websockets.asyncio.client.connect``) instead of the
DashScope SDK.  It has no imports from the rest of the project, so it can be
used (and tested) on its own.

Protocol (verified against the official Model Studio docs, 2026-11/12):

* Endpoint: ``wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime``
  (or ``ap-southeast-1`` for Singapore), ``?model=<model>`` selects the model.
* Handshake header: ``Authorization: Bearer <API_KEY>`` (the official examples
  also send ``OpenAI-Beta: realtime=v1``; this module sends it too).
* Client events used here:
  - ``session.update`` with ``session.input_audio_format`` (``pcm``/``opus``),
    ``session.sample_rate``, optional ``session.input_audio_transcription``
    (``language``), and ``session.turn_detection`` (``server_vad`` +
    ``threshold`` / ``silence_duration_ms``).
  - ``input_audio_buffer.append`` with a base64 ``audio`` field.
  - ``session.finish`` to end the session; the server answers
    ``session.finished`` (after any remaining final transcript).
* Server events handled here:
  - ``session.updated`` confirms ``session.update``; audio is only sent after it.
  - ``conversation.item.input_audio_transcription.text`` carries ``text``
    (confirmed prefix) + ``stash`` (tentative suffix) -> cumulative draft.
  - ``conversation.item.input_audio_transcription.completed`` carries the
    final ``transcript`` for one ``item_id``.
  - ``conversation.item.input_audio_transcription.failed`` and ``error``.
  - ``session.finished``.

Threading model
---------------
``QwenRealtimeClient.start()`` spawns one daemon worker thread that owns a
private asyncio event loop and the WebSocket connection.  All callbacks
(``on_partial``, ``on_final``, ``on_error``) run synchronously on that worker
thread, in server-event order; keep them fast and do not block on the client.
``send_audio_frame()`` and ``stop()`` are safe to call from any thread.  Calling
``stop()`` from inside a callback is safe (it does not join its own thread).

Audio lifecycle
---------------
Frames passed to ``send_audio_frame`` are only accepted while the client is
``ready`` (after ``session.update`` was sent *and* ``session.updated`` arrived).
They go into a small bounded queue and the worker sends each as one
``input_audio_buffer.append`` event.  While connecting / handshaking /
reconnecting / stopping, frames are dropped and counted instead of buffered, so
audio recorded before a disconnect is never replayed into a new session.  The
queue is drained (and counted as dropped) whenever a connection ends.

Reconnect policy
----------------
While the client has not been stopped, any failed connect/handshake, connection
loss, or unexpected server ``session.finished`` is reported through
``on_error`` and retried with exponential backoff (``reconnect_interval`` up to
``reconnect_max_interval``, reset after a successful ``session.updated``).
Every new connection sends a fresh ``session.update`` and waits for
``session.updated`` before becoming ready again.  The client keeps retrying
until ``stop()`` is called; call ``stop()`` from ``on_error`` for configuration
errors that can never recover (for example an invalid API key).

Stop behaviour
--------------
``stop()`` sets a stop flag, wakes the worker, and (when a session was
confirmed) lets it flush the audio frames that were already accepted, send one
``session.finish``, and wait up to ``finish_timeout`` for ``session.finished``
before closing the socket.  If the session was not confirmed yet the socket is
simply closed.  ``stop()`` then joins the worker thread for at most
``stop_timeout`` seconds and returns whether the worker has exited.  Normal
shutdown never calls ``on_error``; only a missing ``session.finished`` within
``finish_timeout`` is reported as a timeout.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import queue
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any
from urllib.parse import quote, urlsplit

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_REGION",
    "SUPPORTED_REGIONS",
    "DEFAULT_INPUT_AUDIO_FORMAT",
    "SUPPORTED_INPUT_AUDIO_FORMATS",
    "DEFAULT_SAMPLE_RATE",
    "SUPPORTED_SAMPLE_RATES",
    "DEFAULT_THRESHOLD",
    "DEFAULT_SILENCE_DURATION_MS",
    "MAX_AUDIO_APPEND_BYTES",
    "QwenRealtimeState",
    "QwenRealtimeError",
    "QwenRealtimeConnectionError",
    "QwenRealtimeTimeoutError",
    "QwenRealtimeStats",
    "QwenRealtimeClient",
    "TranscriptUpdate",
    "TranscriptAccumulator",
    "build_realtime_url",
    "build_auth_headers",
    "normalize_language_hint",
    "build_session_update",
    "build_audio_append",
    "build_finish_event",
    "clean_asr_text",
    "merge_partial_text",
    "finalize_transcript",
    "parse_server_event",
    "server_error_from_event",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "qwen3-asr-flash-realtime"
DEFAULT_REGION = "cn-beijing"
SUPPORTED_REGIONS = ("cn-beijing", "ap-southeast-1")
DEFAULT_INPUT_AUDIO_FORMAT = "pcm"
SUPPORTED_INPUT_AUDIO_FORMATS = ("pcm", "opus")
DEFAULT_SAMPLE_RATE = 16000
SUPPORTED_SAMPLE_RATES = (8000, 16000)

# Official defaults are threshold=0.2 / silence_duration_ms=800; the client
# events doc recommends threshold=0.0 / silence_duration_ms=400 for responsive
# turn detection.  These match the project's QWEN_REALTIME_* defaults.
DEFAULT_THRESHOLD = 0.0
DEFAULT_SILENCE_DURATION_MS = 400
MIN_THRESHOLD = -1.0
MAX_THRESHOLD = 1.0
MIN_SILENCE_DURATION_MS = 200
MAX_SILENCE_DURATION_MS = 6000
DEFAULT_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
# Docs: one input_audio_buffer.append may carry at most 15 MiB of audio.
MAX_AUDIO_APPEND_BYTES = 15 * 1024 * 1024

EVENT_SESSION_UPDATE = "session.update"
EVENT_SESSION_CREATED = "session.created"
EVENT_SESSION_UPDATED = "session.updated"
EVENT_SESSION_FINISH = "session.finish"
EVENT_SESSION_FINISHED = "session.finished"
EVENT_ERROR = "error"
EVENT_AUDIO_APPEND = "input_audio_buffer.append"
EVENT_TRANSCRIPT_TEXT = "conversation.item.input_audio_transcription.text"
EVENT_TRANSCRIPT_COMPLETED = "conversation.item.input_audio_transcription.completed"
EVENT_TRANSCRIPT_FAILED = "conversation.item.input_audio_transcription.failed"

# How often non-blocking waits wake up to check the stop flag / audio queue.
_POLL_INTERVAL_SECONDS = 0.02
_WORKER_THREAD_NAME = "QwenRealtimeClient"

_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_ASR_TEXT_OPEN = "<asr_text>"
_ASR_TEXT_CLOSE = "</asr_text>"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class QwenRealtimeError(RuntimeError):
    """An error reported through ``on_error``.

    Server-sent ``error`` / ``conversation.item.input_audio_transcription.failed``
    events become instances of this class carrying the server's fields.  The
    connection/timeout failures use the subclasses below.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        error_type: str | None = None,
        param: str | None = None,
        event_id: str | None = None,
    ) -> None:
        self.message = str(message)
        self.code = code
        self.error_type = error_type
        self.param = param
        self.event_id = event_id
        details: list[str] = []
        if code:
            details.append(f"code={code}")
        if error_type:
            details.append(f"type={error_type}")
        if param:
            details.append(f"param={param}")
        if event_id:
            details.append(f"event_id={event_id}")
        full = self.message
        if details:
            full = f"{full} [{', '.join(details)}]"
        super().__init__(full)


class QwenRealtimeConnectionError(QwenRealtimeError):
    """Connect / handshake / transport failure (the client normally retries)."""


class QwenRealtimeTimeoutError(QwenRealtimeConnectionError):
    """A connect/handshake/send/finish wait exceeded its timeout."""


class QwenRealtimeState(str, Enum):
    """Lifecycle states exposed by ``QwenRealtimeClient.state``."""

    IDLE = "idle"
    CONNECTING = "connecting"
    HANDSHAKING = "handshaking"
    READY = "ready"
    RECONNECTING = "reconnecting"
    STOPPING = "stopping"
    STOPPED = "stopped"


# ---------------------------------------------------------------------------
# Pure helpers: URL / headers / event builders
# ---------------------------------------------------------------------------


def _new_event_id(prefix: str = "event") -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _coerce_text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def normalize_language_hint(language: Any) -> str | None:
    """Return a Qwen language hint, or ``None`` for automatic detection.

    ``None``, whitespace-only strings and ``"auto"`` (case-insensitive) all
    mean "let the server detect the language", in which case
    ``input_audio_transcription`` is omitted from ``session.update``.
    """
    if language is None:
        return None
    if not isinstance(language, str):
        raise ValueError("language must be a string or None")
    value = language.strip()
    if not value or value.lower() == "auto":
        return None
    return value


def build_realtime_url(
    workspace_id: str,
    region: str = DEFAULT_REGION,
    model: str = DEFAULT_MODEL,
) -> str:
    """Build the official Qwen-ASR-Realtime WebSocket URL.

    ``region`` is either ``cn-beijing`` or ``ap-southeast-1``; the host is
    ``{workspace}.{region}.maas.aliyuncs.com`` and the model is passed in the
    ``model`` query parameter, exactly as documented by Model Studio.
    """
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise ValueError("workspace_id is required to build the Qwen realtime URL")
    workspace = workspace_id.strip()
    if not _WORKSPACE_ID_RE.match(workspace):
        raise ValueError(
            "workspace_id may contain only letters, digits, '-' and '_' "
            f"(got {workspace_id!r})"
        )
    if not isinstance(region, str) or not region.strip():
        raise ValueError("region must be a non-empty string")
    region_key = region.strip().lower()
    if region_key not in SUPPORTED_REGIONS:
        raise ValueError(
            f"unsupported Qwen realtime region {region!r}; "
            f"expected one of {', '.join(SUPPORTED_REGIONS)}"
        )
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_name = model.strip()
    if any(ch.isspace() for ch in model_name):
        raise ValueError(f"model must not contain whitespace: {model!r}")
    return (
        f"wss://{workspace}.{region_key}.maas.aliyuncs.com/api-ws/v1/realtime"
        f"?model={quote(model_name, safe='')}"
    )


def build_auth_headers(api_key: str) -> dict[str, str]:
    """Return the WebSocket handshake headers for Qwen-ASR-Realtime."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key is required for the Qwen realtime client")
    if "\r" in api_key or "\n" in api_key:
        raise ValueError("api_key must not contain line breaks")
    key = api_key.strip()
    # OpenAI-Beta is what the official WebSocket examples send alongside the
    # bearer token; Authorization is the one that is actually required.
    return {"Authorization": f"Bearer {key}", "OpenAI-Beta": "realtime=v1"}


def _validate_session_options(
    *,
    language: Any,
    threshold: Any,
    silence_duration_ms: Any,
    input_audio_format: Any,
    sample_rate: Any,
) -> tuple[str | None, dict[str, Any]]:
    """Validate/normalise the tunables shared by the client and the builder."""
    hint = normalize_language_hint(language)

    if not isinstance(input_audio_format, str):
        raise ValueError("input_audio_format must be 'pcm' or 'opus'")
    audio_format = input_audio_format.strip().lower()
    if audio_format not in SUPPORTED_INPUT_AUDIO_FORMATS:
        raise ValueError(
            f"unsupported input_audio_format {input_audio_format!r}; "
            f"expected one of {', '.join(SUPPORTED_INPUT_AUDIO_FORMATS)}"
        )

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError("sample_rate must be the integer 16000 or 8000")
    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise ValueError(
            f"unsupported sample_rate {sample_rate!r}; "
            f"expected one of {', '.join(str(r) for r in SUPPORTED_SAMPLE_RATES)}"
        )

    turn_detection: dict[str, Any] = {"type": "server_vad"}
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be a number in [-1, 1] or None")
        threshold_value = float(threshold)
        if not math.isfinite(threshold_value) or not (
            MIN_THRESHOLD <= threshold_value <= MAX_THRESHOLD
        ):
            raise ValueError(
                f"threshold must be within [{MIN_THRESHOLD}, {MAX_THRESHOLD}] "
                f"(got {threshold!r})"
            )
        turn_detection["threshold"] = threshold_value

    if silence_duration_ms is not None:
        if isinstance(silence_duration_ms, bool) or not isinstance(
            silence_duration_ms, int
        ):
            raise ValueError("silence_duration_ms must be an integer or None")
        if not (MIN_SILENCE_DURATION_MS <= silence_duration_ms <= MAX_SILENCE_DURATION_MS):
            raise ValueError(
                "silence_duration_ms must be within "
                f"[{MIN_SILENCE_DURATION_MS}, {MAX_SILENCE_DURATION_MS}] "
                f"(got {silence_duration_ms!r})"
            )
        turn_detection["silence_duration_ms"] = silence_duration_ms

    return hint, turn_detection


def build_session_update(
    *,
    language: Any = None,
    threshold: Any = DEFAULT_THRESHOLD,
    silence_duration_ms: Any = DEFAULT_SILENCE_DURATION_MS,
    input_audio_format: Any = DEFAULT_INPUT_AUDIO_FORMAT,
    sample_rate: Any = DEFAULT_SAMPLE_RATE,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build the ``session.update`` body (pure function, no I/O).

    ``turn_detection`` is always ``server_vad``; ``threshold`` and
    ``silence_duration_ms`` are omitted when passed as ``None`` so the server
    defaults apply.  ``input_audio_transcription`` is omitted for automatic
    language detection.
    """
    hint, turn_detection = _validate_session_options(
        language=language,
        threshold=threshold,
        silence_duration_ms=silence_duration_ms,
        input_audio_format=input_audio_format,
        sample_rate=sample_rate,
    )
    audio_format = input_audio_format.strip().lower()
    session: dict[str, Any] = {
        "modalities": ["text"],
        "input_audio_format": audio_format,
        "sample_rate": sample_rate,
        "turn_detection": turn_detection,
    }
    if hint is not None:
        session["input_audio_transcription"] = {"language": hint}
    return {
        "event_id": event_id or _new_event_id(),
        "type": EVENT_SESSION_UPDATE,
        "session": session,
    }


def build_audio_append(data: Any, *, event_id: str | None = None) -> dict[str, Any]:
    """Build one ``input_audio_buffer.append`` event with base64 audio."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("audio data must be bytes-like")
    raw = bytes(data)
    if not raw:
        raise ValueError("audio data must not be empty")
    if len(raw) > MAX_AUDIO_APPEND_BYTES:
        raise ValueError(
            f"audio frame is {len(raw)} bytes; one append event may carry at most "
            f"{MAX_AUDIO_APPEND_BYTES} bytes (split it into smaller chunks)"
        )
    return {
        "event_id": event_id or _new_event_id(),
        "type": EVENT_AUDIO_APPEND,
        "audio": base64.b64encode(raw).decode("ascii"),
    }


def build_finish_event(*, event_id: str | None = None) -> dict[str, Any]:
    """Build the ``session.finish`` event that ends a Qwen realtime session."""
    return {"event_id": event_id or _new_event_id(), "type": EVENT_SESSION_FINISH}


def parse_server_event(raw: Any) -> dict[str, Any] | None:
    """Parse one server frame; return the event dict or ``None``.

    Binary frames are decoded as UTF-8.  Malformed JSON / non-object payloads
    return ``None`` (the client counts them as malformed instead of crashing).
    """
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def server_error_from_event(
    event: Mapping[str, Any],
    *,
    default_message: str = "Qwen realtime server error",
) -> QwenRealtimeError:
    """Turn a server ``error`` / ``...transcription.failed`` event into an error."""
    error: Mapping[str, Any] = {}
    if isinstance(event, Mapping):
        maybe_error = event.get("error")
        if isinstance(maybe_error, Mapping):
            error = maybe_error
    message = error.get("message") or default_message
    code = error.get("code")
    error_type = error.get("type")
    param = error.get("param")
    event_id = error.get("event_id")
    return QwenRealtimeError(
        str(message),
        code=str(code) if code is not None else None,
        error_type=str(error_type) if error_type is not None else None,
        param=str(param) if param is not None else None,
        event_id=str(event_id) if event_id is not None else None,
    )


# ---------------------------------------------------------------------------
# Pure helpers + state machine: transcript merging
# ---------------------------------------------------------------------------


def clean_asr_text(value: Any) -> str:
    """Normalise ASR text: drop outer whitespace and ``<asr_text>`` wrappers.

    The official realtime events normally contain plain text.  Some DashScope
    ASR responses wrap the result in ``<asr_text>...</asr_text>`` (the Yakutan
    reference strips that prefix), so strip it defensively.  Whitespace inside
    the text is preserved; only the outer edges are trimmed.
    """
    text = _coerce_text(value).strip()
    while text.startswith(_ASR_TEXT_OPEN):
        text = text[len(_ASR_TEXT_OPEN):].lstrip()
    if text.endswith(_ASR_TEXT_CLOSE):
        text = text[: -len(_ASR_TEXT_CLOSE)].rstrip()
    return text


def merge_partial_text(text: Any, stash: Any = "") -> str:
    """Return the cumulative draft for one item: confirmed ``text`` + ``stash``.

    Concatenation happens *before* trimming so that a trailing space in the
    confirmed prefix still separates it from the tentative suffix.
    """
    return clean_asr_text(_coerce_text(text) + _coerce_text(stash))


def finalize_transcript(transcript: Any, text: Any = "", stash: Any = "") -> str:
    """Pick the final text for an item.

    The ``completed`` event's ``transcript`` is authoritative.  If it is missing
    or empty, fall back to the latest accumulated ``text + stash`` (mirroring
    the Yakutan reference).  Returns ``""`` when nothing is available.
    """
    final = clean_asr_text(transcript)
    if final:
        return final
    return merge_partial_text(text, stash)


@dataclass(frozen=True)
class TranscriptUpdate:
    """One callback-worthy transcript change emitted by ``TranscriptAccumulator``."""

    kind: str  # "partial" | "final"
    text: str
    language: str | None = None
    item_id: str | None = None


@dataclass
class _ItemState:
    language: str | None = None
    text: str = ""
    stash: str = ""
    last_partial: str | None = None
    final_emitted: bool = False
    closed: bool = False


class TranscriptAccumulator:
    """Pure per-session accumulator for Qwen transcription events.

    ``apply()`` takes a parsed server event and returns at most one
    ``TranscriptUpdate`` (or ``None`` when nothing should be emitted):

    * ``.text`` events -> cumulative draft ``text + stash``.  Empty drafts and
      repeats of the previously emitted draft are not emitted.  A stale
      ``.text`` event for an item that already completed (or failed) is ignored.
    * ``.completed`` events -> final ``transcript`` (falling back to the latest
      draft when the transcript is empty).  Duplicate finals are suppressed
      both by ``item_id`` and by the completed event's own ``event_id``, and a
      completed item is never emitted twice.
    * ``mark_failed(item_id)`` closes an item after a transcription failure so
      late drafts for it are ignored (a later non-empty completed transcript
      would still be accepted).

    The class does no I/O and touches no threads; the client creates a fresh
    accumulator per WebSocket session.
    """

    def __init__(self, default_language: str | None = None, *, max_items: int = 512) -> None:
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive integer")
        self._default_language = normalize_language_hint(default_language)
        self._max_items = max_items
        self._items: "OrderedDict[str, _ItemState]" = OrderedDict()
        self._seen_final_event_ids: "OrderedDict[str, None]" = OrderedDict()
        self._anonymous_text = ""
        self._anonymous_stash = ""
        self._anonymous_language: str | None = None

    # -- public API ---------------------------------------------------------

    def reset(self) -> None:
        """Forget every item/draft (used when a new WebSocket session starts)."""
        self._items.clear()
        self._seen_final_event_ids.clear()
        self._anonymous_text = ""
        self._anonymous_stash = ""
        self._anonymous_language = None

    def apply(self, event: Mapping[str, Any]) -> TranscriptUpdate | None:
        """Apply one parsed server event; return what should be emitted."""
        if not isinstance(event, Mapping):
            return None
        event_type = event.get("type")
        if event_type == EVENT_TRANSCRIPT_TEXT:
            return self._apply_text(event)
        if event_type == EVENT_TRANSCRIPT_COMPLETED:
            return self._apply_completed(event)
        return None

    def mark_failed(self, item_id: Any) -> None:
        """Close an item after ``...transcription.failed`` (ignores late drafts)."""
        key = _event_item_id({"item_id": item_id})
        if key is None:
            self._anonymous_text = ""
            self._anonymous_stash = ""
            self._anonymous_language = None
            return
        record = self._items.get(key)
        if record is None:
            record = self._new_item(key)
        if record.final_emitted:
            return
        record.closed = True
        record.text = ""
        record.stash = ""
        record.last_partial = None

    # -- internals ----------------------------------------------------------

    def _new_item(self, item_id: str) -> _ItemState:
        record = _ItemState(language=self._default_language)
        self._items[item_id] = record
        while len(self._items) > self._max_items:
            self._items.popitem(last=False)
        return record

    def _remember_final_event_id(self, event_id: str | None) -> None:
        if event_id is None or event_id in self._seen_final_event_ids:
            return
        self._seen_final_event_ids[event_id] = None
        while len(self._seen_final_event_ids) > self._max_items:
            self._seen_final_event_ids.popitem(last=False)

    def _apply_text(self, event: Mapping[str, Any]) -> TranscriptUpdate | None:
        item_id = _event_item_id(event)
        raw_text = _coerce_text(event.get("text"))
        raw_stash = _coerce_text(event.get("stash"))
        event_language = _event_language(event)

        if item_id is None:
            # Out-of-contract events without item_id: no reliable correlation,
            # just emit the concatenated draft (and remember it for a fallback).
            self._anonymous_text = raw_text
            self._anonymous_stash = raw_stash
            self._anonymous_language = (
                event_language or self._anonymous_language or self._default_language
            )
            text = merge_partial_text(raw_text, raw_stash)
            if not text:
                return None
            return TranscriptUpdate("partial", text, self._anonymous_language, None)

        record = self._items.get(item_id)
        if record is None:
            record = self._new_item(item_id)
        if record.closed:
            return None
        record.text = raw_text
        record.stash = raw_stash
        record.language = event_language or record.language or self._default_language
        text = merge_partial_text(raw_text, raw_stash)
        if not text or text == record.last_partial:
            return None
        record.last_partial = text
        return TranscriptUpdate("partial", text, record.language, item_id)

    def _apply_completed(self, event: Mapping[str, Any]) -> TranscriptUpdate | None:
        event_id = _event_event_id(event)
        if event_id is not None and event_id in self._seen_final_event_ids:
            return None
        item_id = _event_item_id(event)
        event_language = _event_language(event)
        raw_transcript = _coerce_text(event.get("transcript"))

        if item_id is None:
            text = finalize_transcript(
                raw_transcript, self._anonymous_text, self._anonymous_stash
            )
            language = (
                event_language or self._anonymous_language or self._default_language
            )
            self._anonymous_text = ""
            self._anonymous_stash = ""
            self._anonymous_language = None
            self._remember_final_event_id(event_id)
            if not text:
                return None
            return TranscriptUpdate("final", text, language, None)

        record = self._items.get(item_id)
        if record is None:
            record = self._new_item(item_id)
        if record.final_emitted:
            return None
        text = finalize_transcript(raw_transcript, record.text, record.stash)
        language = event_language or record.language or self._default_language
        record.final_emitted = True
        record.closed = True
        record.text = ""
        record.stash = ""
        record.last_partial = None
        self._remember_final_event_id(event_id)
        if not text:
            return None
        return TranscriptUpdate("final", text, language, item_id)


def _event_item_id(event: Mapping[str, Any]) -> str | None:
    raw = event.get("item_id")
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _event_event_id(event: Mapping[str, Any]) -> str | None:
    raw = event.get("event_id")
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _event_language(event: Mapping[str, Any]) -> str | None:
    raw = event.get("language")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


# ---------------------------------------------------------------------------
# Statistics snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QwenRealtimeStats:
    """Point-in-time diagnostics returned by ``QwenRealtimeClient.stats()``."""

    state: str = QwenRealtimeState.IDLE.value
    session_id: str | None = None
    connect_attempts: int = 0
    connections_ready: int = 0
    reconnect_count: int = 0
    sent_frames: int = 0
    dropped_frames: int = 0
    dropped_not_ready: int = 0
    dropped_queue_full: int = 0
    dropped_stale: int = 0
    dropped_send_failed: int = 0
    received_events: int = 0
    malformed_events: int = 0
    server_errors: int = 0
    connection_failures: int = 0
    partials_emitted: int = 0
    finals_emitted: int = 0
    last_error: str | None = None
    last_close: str | None = None


_COUNTER_NAMES = (
    "connect_attempts",
    "connections_ready",
    "reconnect_count",
    "sent_frames",
    "dropped_not_ready",
    "dropped_queue_full",
    "dropped_stale",
    "dropped_send_failed",
    "received_events",
    "malformed_events",
    "server_errors",
    "connection_failures",
    "partials_emitted",
    "finals_emitted",
)


# ---------------------------------------------------------------------------
# Default transport (websockets native asyncio client)
# ---------------------------------------------------------------------------


async def _websockets_transport_factory(url: str, headers: dict[str, str], **kwargs: Any) -> Any:
    """Default transport: ``websockets.asyncio.client.connect`` (no SDK)."""
    try:
        from websockets.asyncio.client import connect as ws_connect
    except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
        raise QwenRealtimeConnectionError(
            f"the 'websockets' package is required for QwenRealtimeClient: {exc}"
        ) from exc
    return await ws_connect(url, additional_headers=headers, **kwargs)


def _describe_exception(exc: BaseException) -> str:
    text = str(exc).strip().replace("\n", " ")
    name = type(exc).__name__
    if not text:
        return name
    if not text.startswith(name):
        text = f"{name}: {text}"
    return text[:500]


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive number (got {value!r})")
    return number


def _validate_optional_positive_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _validate_positive_float(value, name)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class QwenRealtimeClient:
    """Background Qwen-ASR-Realtime WebSocket client.

    See the module docstring for the protocol, threading model, reconnect and
    stop behaviour.  Typical use::

        client = QwenRealtimeClient(
            api_key=..., workspace_id=..., region="cn-beijing",
            on_partial=lambda text, lang: ..., on_final=lambda text, lang: ...,
            on_error=lambda error: ...,
        )
        client.start()
        ...  # client.send_audio_frame(pcm16le_16k_mono_bytes) at ~100 ms cadence
        client.stop()
    """

    def __init__(
        self,
        api_key: str,
        workspace_id: str = "",
        region: str = DEFAULT_REGION,
        model: str = DEFAULT_MODEL,
        language: str | None = None,
        on_partial: Callable[[str, str | None], Any] | None = None,
        on_final: Callable[[str, str | None], Any] | None = None,
        on_error: Callable[[QwenRealtimeError], Any] | None = None,
        *,
        url: str | None = None,
        input_audio_format: str = DEFAULT_INPUT_AUDIO_FORMAT,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        threshold: float | None = DEFAULT_THRESHOLD,
        silence_duration_ms: int | None = DEFAULT_SILENCE_DURATION_MS,
        connect_timeout: float = 10.0,
        handshake_timeout: float = 10.0,
        send_timeout: float = 3.0,
        finish_timeout: float = 3.0,
        close_timeout: float = 2.0,
        stop_timeout: float = 8.0,
        reconnect_interval: float = 1.0,
        reconnect_max_interval: float = 10.0,
        audio_queue_size: int = 64,
        transport_factory: Callable[..., Awaitable[Any]] | None = None,
        transport_kwargs: Mapping[str, Any] | None = None,
        ping_interval: float | None = 20.0,
        ping_timeout: float | None = 20.0,
    ) -> None:
        # --- credentials, endpoint, callbacks (validated eagerly) -----------
        self._headers = build_auth_headers(api_key)
        if url is not None:
            if not isinstance(url, str) or not url.strip():
                raise ValueError("url must be a non-empty ws:// or wss:// URL")
            candidate = url.strip()
            parts = urlsplit(candidate)
            if parts.scheme not in ("ws", "wss") or not parts.netloc:
                raise ValueError(
                    f"url must be a full ws:// or wss:// URL (got {url!r})"
                )
            self._url = candidate
        else:
            self._url = build_realtime_url(workspace_id, region, model)

        for callback_name, callback in (
            ("on_partial", on_partial),
            ("on_final", on_final),
            ("on_error", on_error),
        ):
            if callback is not None and not callable(callback):
                raise TypeError(f"{callback_name} must be callable or None")

        # Validate session.update tunables exactly as build_session_update does,
        # so a bad value fails at construction instead of inside the worker.
        language_hint, _ = _validate_session_options(
            language=language,
            threshold=threshold,
            silence_duration_ms=silence_duration_ms,
            input_audio_format=input_audio_format,
            sample_rate=sample_rate,
        )

        self._language = language_hint
        self._input_audio_format = input_audio_format.strip().lower()
        self._sample_rate = sample_rate
        self._threshold = None if threshold is None else float(threshold)
        self._silence_duration_ms = silence_duration_ms

        self._connect_timeout = _validate_positive_float(connect_timeout, "connect_timeout")
        self._handshake_timeout = _validate_positive_float(
            handshake_timeout, "handshake_timeout"
        )
        self._send_timeout = _validate_positive_float(send_timeout, "send_timeout")
        self._finish_timeout = _validate_positive_float(finish_timeout, "finish_timeout")
        self._close_timeout = _validate_positive_float(close_timeout, "close_timeout")
        self._stop_timeout = _validate_positive_float(stop_timeout, "stop_timeout")
        self._reconnect_interval = _validate_positive_float(
            reconnect_interval, "reconnect_interval"
        )
        self._reconnect_max_interval = _validate_positive_float(
            reconnect_max_interval, "reconnect_max_interval"
        )
        if self._reconnect_max_interval < self._reconnect_interval:
            raise ValueError("reconnect_max_interval must be >= reconnect_interval")
        if (
            isinstance(audio_queue_size, bool)
            or not isinstance(audio_queue_size, int)
            or audio_queue_size < 1
        ):
            raise ValueError("audio_queue_size must be a positive integer")
        self._audio_queue_size = audio_queue_size

        self._ping_interval = _validate_optional_positive_float(ping_interval, "ping_interval")
        self._ping_timeout = _validate_optional_positive_float(ping_timeout, "ping_timeout")

        if transport_factory is not None and not callable(transport_factory):
            raise TypeError("transport_factory must be callable or None")
        if transport_kwargs is not None and not isinstance(transport_kwargs, Mapping):
            raise TypeError("transport_kwargs must be a mapping or None")
        extra_transport_kwargs = dict(transport_kwargs or {})
        for reserved in ("additional_headers", "uri"):
            if reserved in extra_transport_kwargs:
                raise ValueError(
                    f"transport_kwargs must not override {reserved!r}; "
                    "pass api_key / url to QwenRealtimeClient instead"
                )
        self._transport_factory = (
            transport_factory if transport_factory is not None else _websockets_transport_factory
        )
        # kwargs forwarded to the transport factory (the default factory is
        # websockets.asyncio.client.connect, so these are its keyword args).
        self._transport_kwargs: dict[str, Any] = {
            "open_timeout": self._connect_timeout,
            "close_timeout": self._close_timeout,
            "ping_interval": self._ping_interval,
            "ping_timeout": self._ping_timeout,
            "max_size": DEFAULT_MAX_MESSAGE_BYTES,
        }
        self._transport_kwargs.update(extra_transport_kwargs)

        self._on_partial = on_partial
        self._on_final = on_final
        self._on_error = on_error

        # --- runtime state ---------------------------------------------------
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._audio_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=self._audio_queue_size)
        self._thread: threading.Thread | None = None
        self._started = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_aio: asyncio.Event | None = None
        self._state = QwenRealtimeState.IDLE
        self._session_id: str | None = None
        self._last_close: str | None = None
        self._last_error: str | None = None
        self._counters: dict[str, int] = {name: 0 for name in _COUNTER_NAMES}
        self._poll_interval = _POLL_INTERVAL_SECONDS

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    @property
    def url(self) -> str:
        """The WebSocket URL this client connects to."""
        return self._url

    @property
    def state(self) -> QwenRealtimeState:
        with self._lock:
            return self._state

    @property
    def ready(self) -> bool:
        """True only after ``session.update`` was confirmed by ``session.updated``."""
        return self.state is QwenRealtimeState.READY

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    @property
    def is_running(self) -> bool:
        with self._lock:
            thread = self._thread
            return bool(
                thread is not None
                and thread.is_alive()
                and not self._stop_flag.is_set()
            )

    def stats(self) -> QwenRealtimeStats:
        """Return a consistent snapshot of the client's counters/state."""
        with self._lock:
            counters = dict(self._counters)
            dropped = (
                counters["dropped_not_ready"]
                + counters["dropped_queue_full"]
                + counters["dropped_stale"]
                + counters["dropped_send_failed"]
            )
            return QwenRealtimeStats(
                state=self._state.value,
                session_id=self._session_id,
                connect_attempts=counters["connect_attempts"],
                connections_ready=counters["connections_ready"],
                reconnect_count=counters["reconnect_count"],
                sent_frames=counters["sent_frames"],
                dropped_frames=dropped,
                dropped_not_ready=counters["dropped_not_ready"],
                dropped_queue_full=counters["dropped_queue_full"],
                dropped_stale=counters["dropped_stale"],
                dropped_send_failed=counters["dropped_send_failed"],
                received_events=counters["received_events"],
                malformed_events=counters["malformed_events"],
                server_errors=counters["server_errors"],
                connection_failures=counters["connection_failures"],
                partials_emitted=counters["partials_emitted"],
                finals_emitted=counters["finals_emitted"],
                last_error=self._last_error,
                last_close=self._last_close,
            )

    def start(self) -> None:
        """Start the background worker thread (non-blocking).

        Calling ``start()`` again while the client is running is a no-op.  A
        client instance cannot be restarted after ``stop()``; create a new one.
        Connection errors never raise here; they are reported through
        ``on_error`` and retried in the background.
        """
        with self._lock:
            if self._stop_flag.is_set() or self._state is QwenRealtimeState.STOPPED:
                raise RuntimeError(
                    "QwenRealtimeClient was stopped and cannot be restarted; "
                    "create a new instance"
                )
            if self._started:
                return
            self._started = True
            self._state = QwenRealtimeState.CONNECTING
            thread = threading.Thread(
                target=self._run,
                name=_WORKER_THREAD_NAME,
                daemon=True,
            )
            self._thread = thread
            try:
                # Start while holding the lock: a concurrent stop() can then
                # never observe an unstarted thread and try to join() it.
                # (_run blocks on this same lock until start() returns.)
                thread.start()
            except Exception:
                self._started = False
                self._thread = None
                self._state = QwenRealtimeState.IDLE
                raise

    def stop(self) -> bool:
        """Stop the client gracefully; safe from any thread and idempotent.

        The worker flushes already-accepted audio, sends ``session.finish``
        (only if a session was confirmed) and waits up to ``finish_timeout`` for
        ``session.finished`` before closing the socket.  This call then joins
        the worker for at most ``stop_timeout`` seconds.

        Returns ``True`` when the worker thread is not alive anymore at return
        time.  When called from inside a callback (i.e. on the worker thread)
        it does not join itself and returns ``False``; the worker exits as soon
        as the callback returns.
        """
        with self._lock:
            self._stop_flag.set()
            if self._state in (QwenRealtimeState.IDLE, QwenRealtimeState.STOPPED):
                self._state = QwenRealtimeState.STOPPED
            else:
                self._state = QwenRealtimeState.STOPPING
            loop = self._loop
            stop_aio = self._stop_aio
            thread = self._thread
        if loop is not None and stop_aio is not None:
            try:
                loop.call_soon_threadsafe(stop_aio.set)
            except RuntimeError:
                # The loop already finished closing; the worker is exiting.
                pass
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        thread.join(timeout=self._stop_timeout)
        if thread.is_alive():
            logger.warning(
                "QwenRealtimeClient worker did not exit within %.3fs of stop()",
                self._stop_timeout,
            )
            return False
        with self._lock:
            if self._state is not QwenRealtimeState.STOPPED:
                self._state = QwenRealtimeState.STOPPED
        return True

    def send_audio_frame(self, data: bytes) -> bool:
        """Queue one audio frame for the active session (never blocks).

        ``data`` is raw audio in the configured input format: for ``pcm`` it is
        PCM16 little-endian, 16 kHz, mono; for ``opus`` one Opus packet.  The
        frame is base64-encoded and sent as ``input_audio_buffer.append``.

        Returns ``True`` if the frame was accepted into the bounded queue.
        Returns ``False`` (and counts a drop) when the client is not ready
        (before ``session.updated``, during reconnect, or after ``stop()``) or
        when the queue is full.  Empty frames are ignored.  An oversized frame
        (> 15 MiB) raises ``ValueError``; non-bytes input raises ``TypeError``.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("audio frame must be bytes-like (PCM16le or Opus data)")
        raw = bytes(data)
        if not raw:
            return False
        if len(raw) > MAX_AUDIO_APPEND_BYTES:
            raise ValueError(
                f"audio frame is {len(raw)} bytes; one append event may carry at "
                f"most {MAX_AUDIO_APPEND_BYTES} bytes"
            )
        with self._lock:
            if self._stop_flag.is_set() or self._state is not QwenRealtimeState.READY:
                self._counters["dropped_not_ready"] += 1
                return False
            try:
                self._audio_queue.put_nowait(raw)
            except queue.Full:
                self._counters["dropped_queue_full"] += 1
                return False
        return True

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_aio = asyncio.Event()
        with self._lock:
            self._loop = loop
            self._stop_aio = stop_aio
            if self._stop_flag.is_set():
                stop_aio.set()
        try:
            loop.run_until_complete(self._main(stop_aio))
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # pragma: no cover - defensive last resort
            if not self._stop_flag.is_set():
                self._report_error(
                    self._wrap_exception(exc, "Qwen realtime client worker failed"),
                    kind="connection",
                )
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    try:
                        loop.run_until_complete(
                            asyncio.wait_for(
                                asyncio.gather(*pending, return_exceptions=True),
                                timeout=self._close_timeout,
                            )
                        )
                    except (asyncio.TimeoutError, TimeoutError):
                        pass
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
            try:
                asyncio.set_event_loop(None)
            except Exception:  # pragma: no cover
                pass
            try:
                loop.close()
            except Exception:  # pragma: no cover
                pass
            self._leave_ready_and_discard_pending_audio()
            with self._lock:
                self._loop = None
                self._stop_aio = None
                self._state = QwenRealtimeState.STOPPED

    async def _main(self, stop_aio: asyncio.Event) -> None:
        delay = self._reconnect_interval
        attempt_index = 0
        while not self._stop_flag.is_set():
            with self._lock:
                self._counters["connect_attempts"] += 1
                if attempt_index == 0:
                    self._state = QwenRealtimeState.CONNECTING
                else:
                    self._counters["reconnect_count"] += 1
                    self._state = QwenRealtimeState.RECONNECTING
            attempt_index += 1

            outcome, handshake_ok, error = await self._run_session_once(stop_aio)
            stopping = self._stop_flag.is_set()

            if error is not None and not stopping:
                kind = (
                    "server"
                    if isinstance(error, QwenRealtimeError)
                    and not isinstance(error, QwenRealtimeConnectionError)
                    else "connection"
                )
                self._report_error(error, kind=kind)
                # on_error is allowed to call stop(); honour that immediately
                # instead of reporting follow-up errors or reconnecting.
                stopping = self._stop_flag.is_set()

            if stopping:
                if outcome == "finish_timeout":
                    self._report_error(
                        QwenRealtimeTimeoutError(
                            "timed out waiting for session.finished after "
                            f"session.finish ({self._finish_timeout:g}s)"
                        ),
                        kind="connection",
                    )
                break

            if outcome == "session_finished_unexpected":
                self._report_error(
                    QwenRealtimeConnectionError(
                        "Qwen realtime server ended the session unexpectedly "
                        "(session.finished); reconnecting"
                    ),
                    kind="connection",
                )
                if self._stop_flag.is_set():
                    break
            elif outcome in ("stopped", "finish_timeout"):
                # "stopped" without a stop request should not happen; never
                # reconnect in a tight loop if it does.
                if outcome == "stopped":
                    break

            if handshake_ok:
                delay = self._reconnect_interval
            with self._lock:
                if not self._stop_flag.is_set():
                    # Surface the backoff wait as "reconnecting" (a failed first
                    # connect otherwise still looked like "connecting").
                    self._state = QwenRealtimeState.RECONNECTING
            await self._sleep_unless_stopped(delay, stop_aio)
            if not handshake_ok:
                delay = min(self._reconnect_max_interval, delay * 2.0)

    async def _sleep_unless_stopped(self, delay: float, stop_aio: asyncio.Event) -> None:
        if self._stop_flag.is_set():
            return
        try:
            await asyncio.wait_for(stop_aio.wait(), timeout=max(0.0, delay))
        except (asyncio.TimeoutError, TimeoutError):
            pass

    async def _connect(self, stop_aio: asyncio.Event) -> Any:
        """Open one transport connection; return ``None`` if stop won the race."""
        awaitable = self._transport_factory(
            self._url, dict(self._headers), **self._transport_kwargs
        )
        connect_task = asyncio.ensure_future(awaitable)
        stop_waiter = asyncio.create_task(stop_aio.wait())
        try:
            done, _pending = await asyncio.wait(
                {connect_task, stop_waiter},
                timeout=self._connect_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not stop_waiter.done():
                stop_waiter.cancel()
            await asyncio.gather(stop_waiter, return_exceptions=True)
        if connect_task in done:
            return connect_task.result()
        connect_task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(connect_task, return_exceptions=True),
                timeout=self._close_timeout,
            )
        except (asyncio.TimeoutError, TimeoutError):
            pass
        if self._stop_flag.is_set():
            return None
        raise QwenRealtimeTimeoutError(
            f"timed out connecting to the Qwen realtime endpoint after "
            f"{self._connect_timeout:g}s"
        )

    async def _run_session_once(
        self, stop_aio: asyncio.Event
    ) -> tuple[str, bool, QwenRealtimeError | None]:
        """One connection attempt: connect -> session.update -> pump."""
        handshake_ok = False
        ws: Any = None
        try:
            ws = await self._connect(stop_aio)
            if ws is None or self._stop_flag.is_set():
                self._set_last_close("stopped")
                return "stopped", False, None

            with self._lock:
                if not self._stop_flag.is_set():
                    self._state = QwenRealtimeState.HANDSHAKING

            handshake_result = await self._handshake(ws, stop_aio)
            if handshake_result == "stopped":
                self._set_last_close("stopped")
                return "stopped", False, None

            handshake_ok = True
            self._mark_ready()
            outcome = await self._pump(ws, stop_aio)
            self._set_last_close(outcome)
            return outcome, True, None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = self._wrap_exception(exc, "Qwen realtime connection failed")
            self._set_last_close("connection_lost")
            return "failed", handshake_ok, error
        finally:
            self._leave_ready_and_discard_pending_audio()
            if ws is not None:
                await self._close_connection(ws)

    def _mark_ready(self) -> None:
        with self._lock:
            if self._stop_flag.is_set():
                # stop() raced with session.updated; keep the state stopping so
                # stats reflect shutdown.  The pump still sends session.finish.
                self._state = QwenRealtimeState.STOPPING
            else:
                self._state = QwenRealtimeState.READY
            self._counters["connections_ready"] += 1

    def _set_last_close(self, reason: str) -> None:
        with self._lock:
            self._last_close = reason

    def _set_state(self, state: QwenRealtimeState) -> None:
        with self._lock:
            self._state = state

    async def _close_connection(self, ws: Any) -> None:
        try:
            await asyncio.wait_for(ws.close(), timeout=self._close_timeout)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("error while closing Qwen realtime websocket", exc_info=True)

    # -- handshake ---------------------------------------------------------

    async def _handshake(self, ws: Any, stop_aio: asyncio.Event) -> str:
        """Send session.update and wait for session.updated (or stop)."""
        update = build_session_update(
            language=self._language,
            threshold=self._threshold,
            silence_duration_ms=self._silence_duration_ms,
            input_audio_format=self._input_audio_format,
            sample_rate=self._sample_rate,
        )
        await self._send_json(ws, update, "session.update")

        recv_task: asyncio.Task[Any] | None = asyncio.create_task(ws.recv())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._handshake_timeout
        try:
            while True:
                if self._stop_flag.is_set():
                    return "stopped"
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise QwenRealtimeTimeoutError(
                        "timed out waiting for session.updated after "
                        f"session.update ({self._handshake_timeout:g}s)"
                    )
                done, _pending = await asyncio.wait(
                    {recv_task}, timeout=min(self._poll_interval, remaining)
                )
                if recv_task not in done:
                    continue
                try:
                    raw = recv_task.result()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    raise QwenRealtimeConnectionError(
                        "Qwen realtime connection closed during the session "
                        f"handshake: {_describe_exception(exc)}"
                    ) from exc
                if raw is None:
                    raise QwenRealtimeConnectionError(
                        "Qwen realtime connection closed during the session "
                        "handshake (recv returned None)"
                    )
                recv_task = asyncio.create_task(ws.recv())
                event = parse_server_event(raw)
                if event is None:
                    self._note_malformed_event()
                    continue
                with self._lock:
                    self._counters["received_events"] += 1
                event_type = event.get("type")
                if event_type == EVENT_SESSION_UPDATED:
                    self._record_session(event)
                    return "ready"
                if event_type == EVENT_SESSION_CREATED:
                    self._record_session(event)
                    continue
                if event_type == EVENT_ERROR:
                    raise server_error_from_event(event)
                if event_type == EVENT_SESSION_FINISHED:
                    raise QwenRealtimeConnectionError(
                        "Qwen realtime server sent session.finished before "
                        "session.updated"
                    )
                # Unknown / irrelevant events before the handshake completes are
                # ignored (e.g. input_audio_buffer.* cannot happen yet).
        finally:
            if recv_task is not None:
                if not recv_task.done():
                    recv_task.cancel()
                    await asyncio.gather(recv_task, return_exceptions=True)
                else:
                    try:
                        recv_task.result()
                    except BaseException:
                        pass

    def _record_session(self, event: Mapping[str, Any]) -> None:
        session = event.get("session")
        if not isinstance(session, Mapping):
            return
        session_id = session.get("id")
        if session_id is not None and str(session_id).strip():
            with self._lock:
                self._session_id = str(session_id).strip()

    # -- active session ----------------------------------------------------

    async def _pump(self, ws: Any, stop_aio: asyncio.Event) -> str:
        """Relay audio/control events until stop completes or the socket dies."""
        loop = asyncio.get_running_loop()
        accumulator = TranscriptAccumulator(default_language=self._language)
        recv_task: asyncio.Task[Any] | None = asyncio.create_task(ws.recv())
        finish_sent = False
        finish_deadline: float | None = None
        try:
            while True:
                if not finish_sent:
                    frame = self._pop_audio_frame()
                    if frame is not None:
                        # The frame was accepted while ready; send it now.
                        try:
                            await self._send_json(
                                ws,
                                build_audio_append(frame),
                                "input_audio_buffer.append",
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            with self._lock:
                                self._counters["dropped_send_failed"] += 1
                            raise
                        with self._lock:
                            self._counters["sent_frames"] += 1
                        continue
                    if self._stop_flag.is_set():
                        # All accepted audio has been flushed: end the session.
                        await self._send_json(
                            ws, build_finish_event(), "session.finish"
                        )
                        finish_sent = True
                        finish_deadline = loop.time() + self._finish_timeout
                        continue
                    timeout = self._poll_interval
                else:
                    remaining = (
                        finish_deadline if finish_deadline is not None else loop.time()
                    ) - loop.time()
                    if remaining <= 0:
                        return "finish_timeout"
                    timeout = min(self._poll_interval, remaining)

                done, _pending = await asyncio.wait(
                    {recv_task}, timeout=max(0.0, timeout)
                )
                if recv_task not in done:
                    continue
                try:
                    raw = recv_task.result()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if finish_sent or self._stop_flag.is_set():
                        self._set_last_close("closed_during_stop")
                        return "closed_during_stop"
                    raise QwenRealtimeConnectionError(
                        f"Qwen realtime connection lost: {_describe_exception(exc)}"
                    ) from exc
                if raw is None:
                    if finish_sent or self._stop_flag.is_set():
                        self._set_last_close("closed_during_stop")
                        return "closed_during_stop"
                    raise QwenRealtimeConnectionError(
                        "Qwen realtime connection lost: recv returned None"
                    )
                recv_task = asyncio.create_task(ws.recv())

                event = parse_server_event(raw)
                if event is None:
                    self._note_malformed_event()
                    continue
                outcome = self._handle_server_event(event, accumulator)
                if outcome == "session_finished":
                    if finish_sent or self._stop_flag.is_set():
                        return "finished"
                    return "session_finished_unexpected"
        finally:
            if recv_task is not None:
                if not recv_task.done():
                    recv_task.cancel()
                    await asyncio.gather(recv_task, return_exceptions=True)
                else:
                    try:
                        recv_task.result()
                    except BaseException:
                        pass

    def _pop_audio_frame(self) -> bytes | None:
        try:
            return self._audio_queue.get_nowait()
        except queue.Empty:
            return None

    def _leave_ready_and_discard_pending_audio(self) -> int:
        """Mark the connection unusable and drop (count) queued audio.

        Runs under the same lock as ``send_audio_frame`` so a frame can either
        be accepted before the state flips (and then dropped here) or rejected
        afterwards; it can never linger in the queue into a new connection.
        """
        drained = 0
        with self._lock:
            if self._state in (
                QwenRealtimeState.READY,
                QwenRealtimeState.HANDSHAKING,
            ):
                self._state = (
                    QwenRealtimeState.STOPPING
                    if self._stop_flag.is_set()
                    else QwenRealtimeState.RECONNECTING
                )
            while True:
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break
                drained += 1
            if drained:
                self._counters["dropped_stale"] += drained
        return drained

    async def _send_json(self, ws: Any, payload: Mapping[str, Any], what: str) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        try:
            await asyncio.wait_for(ws.send(data), timeout=self._send_timeout)
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise QwenRealtimeTimeoutError(
                f"timed out sending {what} to the Qwen realtime server "
                f"({self._send_timeout:g}s)"
            ) from exc

    def _note_malformed_event(self) -> None:
        with self._lock:
            self._counters["malformed_events"] += 1

    def _handle_server_event(
        self, event: Mapping[str, Any], accumulator: TranscriptAccumulator
    ) -> str | None:
        event_type = event.get("type")
        with self._lock:
            self._counters["received_events"] += 1

        if event_type == EVENT_TRANSCRIPT_TEXT:
            update = accumulator.apply(event)
            if update is not None:
                with self._lock:
                    self._counters["partials_emitted"] += 1
                self._invoke(self._on_partial, update.text, update.language)
            return None

        if event_type == EVENT_TRANSCRIPT_COMPLETED:
            update = accumulator.apply(event)
            if update is not None:
                with self._lock:
                    self._counters["finals_emitted"] += 1
                self._invoke(self._on_final, update.text, update.language)
            return None

        if event_type == EVENT_TRANSCRIPT_FAILED:
            accumulator.mark_failed(event.get("item_id"))
            error = server_error_from_event(
                event, default_message="Qwen realtime transcription failed"
            )
            self._report_error(error, kind="server")
            return None

        if event_type == EVENT_ERROR:
            error = server_error_from_event(event)
            self._report_error(error, kind="server")
            return None

        if event_type == EVENT_SESSION_FINISHED:
            return "session_finished"

        if event_type == EVENT_SESSION_UPDATED:
            self._record_session(event)

        return None

    # -- callbacks / errors ------------------------------------------------

    def _invoke(self, callback: Callable[..., Any] | None, *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            logger.exception("QwenRealtimeClient callback raised; ignored")

    def _report_error(self, error: QwenRealtimeError, *, kind: str) -> None:
        if not isinstance(error, QwenRealtimeError):
            error = QwenRealtimeError(str(error))
        with self._lock:
            if kind == "server":
                self._counters["server_errors"] += 1
            else:
                self._counters["connection_failures"] += 1
            self._last_error = str(error)
        self._invoke(self._on_error, error)

    def _wrap_exception(self, exc: BaseException, context: str) -> QwenRealtimeError:
        if isinstance(exc, QwenRealtimeError):
            return exc
        detail = _describe_exception(exc)
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            error: QwenRealtimeError = QwenRealtimeTimeoutError(f"{context}: {detail}")
        else:
            error = QwenRealtimeConnectionError(f"{context}: {detail}")
        error.__cause__ = exc
        return error
