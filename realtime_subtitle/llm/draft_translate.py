"""Draft-revising translation for realtime subtitles (OpenAI-compatible API).

This module is self-contained: only the standard library is required for the
prompt / merge logic, and ``requests`` for the default synchronous transport.
It is meant to be the per-row translator of ``LocalSubtitlePipeline``:

* One ``DeepSeekDraftTranslator`` belongs to one subtitle row. The pipeline
  calls :meth:`translate` for each growing revision of that row (one request
  in flight at a time) and :meth:`close` when the row is finished.
* A successful call remembers the last source / translation pair. When the old
  source token sequence is still a prefix of the new source (punctuation is
  ignored; contractions, numbers and CJK characters are kept), the old
  translation is sent as a "Provisional translation" draft, and the model is
  asked to rewrite the whole latest transcript, reusing only wording that is
  still accurate and removing content that is no longer supported.
* Partial results have a trailing ellipsis removed and never trigger a rescue
  request.
* A final result that looks incomplete may trigger one extra completion request
  *without* the draft. The stable beginning of the first result is preserved
  and the fresh result completes it (token-level common-prefix merge).
* No provider-specific fields are sent by default. Callers can add them through
  ``extra_json`` / ``extra_headers`` (for example
  ``{"thinking": {"type": "disabled"}}`` for DeepSeek thinking models) or use
  :func:`settings_from_config` to read the realtime-subtitle config module.

Every failure (transport error, non-2xx response, non-JSON 2xx response,
missing choices, empty translation, ...) raises :class:`DraftTranslationError`
and never overwrites the remembered draft, so the next revision can still use
the last good translation as its provisional draft.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
import threading
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

try:  # Keep the module importable for tests that inject ``completion_fn``.
    import requests
except Exception:  # pragma: no cover - exercised only when requests is absent
    requests = None  # type: ignore[assignment]


class DraftTranslationError(RuntimeError):
    """Raised when a draft translation request fails or yields no usable text."""


@dataclass
class DraftTranslateSettings:
    """Settings for :class:`DeepSeekDraftTranslator`.

    ``max_retries`` counts retries *after* the first attempt (default 1, so at
    most two attempts per request). ``extra_json`` is merged into the top-level
    request payload and may override the standard fields; ``extra_headers`` is
    merged into the HTTP headers and may override ``Authorization``.
    """

    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    timeout: float = 30.0
    max_tokens: int = 1024
    extra_json: Optional[Dict[str, Any]] = None
    extra_headers: Optional[Dict[str, str]] = None
    max_retries: int = 1


# Alias with the class name spelled out, for callers that prefer it.
DeepSeekDraftSettings = DraftTranslateSettings

# completion_fn(messages, temperature, max_tokens) -> assistant content (str)
CompletionFn = Callable[[List[Dict[str, str]], float, int], str]


# ---------------------------------------------------------------------------
# Language names
# ---------------------------------------------------------------------------

# Only a small set of common target languages is mapped; unknown codes are
# passed through verbatim so the caller can use any BCP-47 tag.
_LANGUAGE_NAMES: Dict[str, str] = {
    "zh": "Simplified Chinese",
    "zh-hans": "Simplified Chinese",
    "zh-cn": "Simplified Chinese",
    "zh-sg": "Simplified Chinese",
    "zh-hant": "Traditional Chinese",
    "zh-tw": "Traditional Chinese",
    "zh-hk": "Traditional Chinese",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "uk": "Ukrainian",
}


def _normalise_language_code(code: Any) -> str:
    return str(code or "").strip().lower().replace("_", "-")


def language_name(code: str) -> str:
    """Return a readable language name; unknown codes are returned unchanged."""

    raw = str(code or "").strip()
    if not raw:
        return ""
    return _LANGUAGE_NAMES.get(_normalise_language_code(raw), raw)


def _language_descriptor(code: str) -> str:
    raw = str(code or "").strip()
    name = _LANGUAGE_NAMES.get(_normalise_language_code(raw))
    if not name:
        return raw or "the target language"
    return f"{name} ({raw})"


# ---------------------------------------------------------------------------
# Source tokenisation and draft eligibility
# ---------------------------------------------------------------------------

# Order matters:
#   * numbers with decimal/thousands separators stay one token ("3.14", "1,000");
#   * Latin words with contractions stay one token ("don't", "it’s");
#   * CJK characters are individual tokens, so mixed text such as
#     "用Python写代码" becomes ("用", "Python", "写", "代", "码") and an
#     appended CJK character still extends the old token prefix;
#   * any other letter (Cyrillic, accented Latin, ...) is a single token.
# Punctuation is not matched at all, i.e. ignored (see _scan_token_spans).
# Non-punctuation symbols such as "$", "€" or "+" are kept as single-character
# tokens by _scan_token_spans, so a changed currency or "C++" vs "C" still
# invalidates the draft.
_TOKEN_RE = re.compile(
    r"\d+(?:[.,，]\d+)*"
    r"|[A-Za-z]+(?:['’][A-Za-z]+)*"
    r"|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
    r"|[^\W\d_]",
    re.UNICODE,
)


def _scan_token_spans(text: str) -> List[Tuple[int, int]]:
    """Return (start, end) spans of all tokens, in order.

    ``_TOKEN_RE`` matches numbers, Latin contractions, CJK characters and other
    letters. Characters between those matches are kept as tokens when they are
    non-punctuation symbols (currency signs, operators, emoji, ...); Unicode
    punctuation and whitespace are ignored.
    """

    spans: List[Tuple[int, int]] = []
    position = 0
    for match in _TOKEN_RE.finditer(text):
        for index in range(position, match.start()):
            char = text[index]
            if not char.isspace() and not unicodedata.category(char).startswith("P"):
                spans.append((index, index + 1))
        spans.append(match.span())
        position = match.end()
    for index in range(position, len(text)):
        char = text[index]
        if not char.isspace() and not unicodedata.category(char).startswith("P"):
            spans.append((index, index + 1))
    return spans


def draft_source_tokens(text: str) -> Tuple[str, ...]:
    """Tokenise source text for draft-prefix matching.

    Punctuation and whitespace are ignored. Contractions, numbers and CJK
    characters are preserved as described in the module docstring, and
    non-punctuation symbols (for example ``$``, ``€`` or ``+``) are kept as
    single-character tokens. The returned tokens keep their original case;
    prefix comparison is case-insensitive (see :func:`is_source_prefix`).
    """

    if not text:
        return ()
    return tuple(text[start:end] for start, end in _scan_token_spans(text))


def _token_spans(text: str) -> List[Tuple[int, int]]:
    return _scan_token_spans(text)


def is_source_prefix(previous_source: str, current_source: str) -> bool:
    """Whether the old source's token sequence is still a prefix of the new one.

    Punctuation-only edits (and pure case changes) keep the draft eligible;
    changing a word, number or contraction, or cutting the old source short,
    makes it ineligible.
    """

    previous_tokens = tuple(token.casefold() for token in draft_source_tokens(previous_source))
    if not previous_tokens:
        return False
    current_tokens = tuple(token.casefold() for token in draft_source_tokens(current_source))
    return current_tokens[: len(previous_tokens)] == previous_tokens


def strip_trailing_ellipsis(text: str) -> str:
    """Remove trailing ``...`` / ``…`` (and surrounding whitespace) from a partial result."""

    if not text:
        return ""
    return re.sub(r"(?:\.{3,}|…)+\s*$", "", text.rstrip()).rstrip()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_MAX_CONTEXT_PAIRS = 8


def _normalise_context(context_pairs: Optional[Sequence[Mapping[str, Any]]]) -> List[Tuple[str, str]]:
    """Keep the most recent (at most 8) valid completed context pairs."""

    if not context_pairs:
        return []
    try:
        pairs = list(context_pairs)
    except TypeError:
        return []
    result: List[Tuple[str, str]] = []
    for pair in pairs[-_MAX_CONTEXT_PAIRS:]:
        if not isinstance(pair, Mapping):
            continue
        source = str(pair.get("source") or "").strip()
        target = str(pair.get("target") or "").strip()
        if not source and not target:
            continue
        result.append((source, target))
    return result


def _format_context(pairs: Sequence[Tuple[str, str]]) -> str:
    if not pairs:
        return ""
    lines = [
        "Recent context (completed lines; use only as background for terminology, "
        "names and continuity; do NOT translate, repeat or continue it):"
    ]
    for source, target in pairs:
        if source and target:
            lines.append(f"- Source: {source}\n  Target: {target}")
        elif source:
            lines.append(f"- Source: {source}")
        else:
            lines.append(f"- Target: {target}")
    return "\n".join(lines)


def _build_system_prompt(source_language: str, target_language: str) -> str:
    source_key = _normalise_language_code(source_language)
    if not source_key or source_key == "auto":
        source_desc = "the automatically detected source language"
    else:
        source_desc = _language_descriptor(str(source_language))
    target_code = str(target_language or "").strip() or "en"
    target_desc = _language_descriptor(target_code)
    return (
        f"You are a realtime subtitle translator. Translate from {source_desc} into {target_desc}.\n"
        "Rules:\n"
        "- Output only the translation. Do not add notes, explanations, labels, or the source text; "
        "do not wrap the translation in quotation marks.\n"
        "- Translate the whole \"Latest transcript\" as it currently stands. It may be an unfinished "
        "fragment: translate only what is there and never invent missing content.\n"
        "- Keep the subtitle concise, natural and faithful to the spoken register. Drop empty filler "
        "only when it adds no meaning.\n"
        "- If a \"Provisional translation\" is given, it is an earlier draft of the same line. Rewrite "
        "the entire latest transcript from scratch. Reuse the draft's wording only where it is still "
        "accurate, natural and free of filler; revise whatever changed, and remove anything the latest "
        "transcript no longer supports. The latest transcript always takes precedence.\n"
        "- \"Recent context\" is background only, for terminology, names and continuity. Never translate, "
        "repeat or continue it.\n"
        "- For a partial transcript, translate only what has been said so far and do not add a trailing "
        "ellipsis. For a final transcript, give a complete, natural translation of the whole line."
    )


def build_messages(
    text: str,
    source_language: str = "auto",
    target_language: str = "en",
    *,
    draft: Optional[str] = None,
    context_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    is_partial: bool = False,
) -> List[Dict[str, str]]:
    """Build the system + user messages for one translation request.

    ``draft`` is only passed by :meth:`DeepSeekDraftTranslator.translate` when
    the previous source is still a token prefix of the new source. Context
    pairs are included as background only; the prompt explicitly forbids
    translating them.
    """

    parts: List[str] = []
    context_block = _format_context(_normalise_context(context_pairs))
    if context_block:
        parts.append(context_block)
    draft_text = (draft or "").strip()
    if draft_text:
        parts.append(
            f"Provisional translation: {draft_text}\n"
            "Rewrite the entire latest transcript below. Reuse wording from the provisional translation "
            "only where it is still accurate, natural and free of filler; revise anything that changed "
            "and remove any detail the latest transcript no longer supports."
        )
    label = "Partial transcript (unfinished)" if is_partial else "Final transcript"
    parts.append(f"{label}: {text}")
    return [
        {"role": "system", "content": _build_system_prompt(source_language, target_language)},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


# ---------------------------------------------------------------------------
# Completeness heuristic and prefix merge
# ---------------------------------------------------------------------------

# Relative thresholds only: the absolute ratio between source and translation
# lengths depends on the language pair (CJK -> English translations are
# naturally much longer than their source) and must NOT be used as a trigger.
_MIN_SOURCE_GROWTH_CHARS = 4
_MIN_SOURCE_GROWTH_RATIO = 1.25
_MAX_TRANSLATION_GROWTH_WHEN_SOURCE_GREW = 1.05


def looks_incomplete(
    source_text: str,
    translation: str,
    *,
    previous_source: str = "",
    previous_translation: str = "",
    source_is_continuation: bool = True,
    finish_reason: Optional[str] = None,
) -> Tuple[bool, str]:
    """Heuristically decide whether a final translation may have been cut short.

    Two independent signals:

    1. ``finish_reason == "length"`` from the API: the provider says the output
       hit a token limit, regardless of whether a previous revision exists.
    2. The source grew substantially relative to the previous successful
       revision of the same row while the translation did not grow at all
       (relative thresholds: source +>=4 chars and >=1.25x, translation growth
       <1.05x). This only applies when the previous source is still a token
       prefix of the current source (``source_is_continuation``), because only
       then is the previous translation a meaningful baseline. No absolute
       translation/source length ratio is used, so CJK -> English rows do not
       trigger rescue just because their translations are long.

    Returns ``(needs_rescue, reason)``. The caller performs at most one rescue
    request; this function never calls the model.
    """

    if str(finish_reason or "").strip().lower() == "length":
        return True, "finish_reason=length"
    if not source_is_continuation:
        return False, ""
    previous_source = (previous_source or "").strip()
    previous_translation = (previous_translation or "").strip()
    if not previous_source or not previous_translation:
        return False, ""
    source_chars = len((source_text or "").strip())
    translation_chars = len((translation or "").strip())
    added = source_chars - len(previous_source)
    source_ratio = source_chars / max(len(previous_source), 1)
    translation_ratio = translation_chars / max(len(previous_translation), 1)
    if (
        added >= _MIN_SOURCE_GROWTH_CHARS
        and source_ratio >= _MIN_SOURCE_GROWTH_RATIO
        and translation_ratio < _MAX_TRANSLATION_GROWTH_WHEN_SOURCE_GREW
    ):
        return True, (
            f"source grew +{added} chars ({source_ratio:.2f}x) "
            f"but translation grew {translation_ratio:.2f}x"
        )
    return False, ""


def merge_with_draft(fresh_translation: str, draft: str) -> str:
    """Merge a complete fresh translation with the stable (possibly partial) draft.

    ``draft`` is the stable translation currently shown; ``fresh_translation``
    is the complete retranslation produced by the rescue request.

    * If the fresh text starts with the draft, or the draft's entire token
      sequence is a prefix of the fresh text (case/punctuation-insensitive) and
      the draft ends on a token, the draft's exact opening wording is kept and
      only the fresh remainder is appended. This avoids UI flicker while still
      delivering the complete new text.
    * Otherwise the fresh translation is returned unchanged: it is already
      complete, and if it rewrote the opening there is no stable prefix worth
      preserving.

    If the fresh text is a strict prefix of the draft, the longer draft is kept
    instead. Otherwise the fresh text wins whenever the draft cannot be safely
    extended (``translate`` only merges rescue results that are longer than the
    primary translation).
    """

    fresh = (fresh_translation or "").strip()
    stable = (draft or "").strip()
    if not fresh:
        return stable
    if not stable:
        return fresh
    if fresh.startswith(stable):
        return fresh
    if stable.startswith(fresh):
        return stable

    draft_spans = _token_spans(stable)
    fresh_spans = _token_spans(fresh)
    if len(draft_spans) < 2 or len(fresh_spans) < len(draft_spans):
        return fresh
    for (d_start, d_end), (f_start, f_end) in zip(draft_spans, fresh_spans):
        if stable[d_start:d_end].casefold() != fresh[f_start:f_end].casefold():
            return fresh
    # Only splice when the draft ends exactly on its last token. Trailing
    # punctuation (a comma, a period, an ellipsis) would make the join awkward.
    if draft_spans[-1][1] != len(stable):
        return fresh
    tail = fresh[fresh_spans[len(draft_spans) - 1][1]:]
    if not tail:
        return fresh
    return stable + tail


# ---------------------------------------------------------------------------
# HTTP / completion transport
# ---------------------------------------------------------------------------

_RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429})


def build_chat_completions_url(base_url: str) -> str:
    """Return the Chat Completions endpoint for an OpenAI-compatible base URL."""

    value = str(base_url or "").strip().rstrip("/")
    if not value:
        raise DraftTranslationError("base_url is not configured")
    if value.endswith("/chat/completions"):
        return value
    return value + "/chat/completions"


class _AttemptFailure(Exception):
    """One failed completion attempt; ``retryable`` decides whether to try again."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class _CompletionResult:
    text: str
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class DeepSeekDraftTranslator:
    """Synchronous per-row draft-revising translator.

    Parameters
    ----------
    settings:
        A :class:`DraftTranslateSettings` instance.
    completion_fn:
        Optional test / integration hook with the signature
        ``completion_fn(messages, temperature, max_tokens) -> str``. When it is
        provided no HTTP session is created and no network is touched; retries
        still apply. Without it, the translator lazily creates a synchronous
        ``requests.Session`` and calls ``{base_url}/chat/completions`` with a
        Bearer token.

    Public state for integration / debugging (updated after every call):

    * ``previous_source`` / ``previous_translation`` /
      ``previous_target_language``: last successful revision, untouched by
      failures.
    * ``last_usage``: ``usage`` dict of the most recent HTTP response, or
      ``None`` for injected completion functions.
    * ``last_finish_reason``: finish reason of the most recent HTTP response.
    * ``last_rescue_attempted`` / ``last_rescue_error``: whether the latest
      call made a rescue request and, if that best-effort request failed, why.

    Thread-safety: a re-entrant lock serialises calls on one translator. The
    pipeline guarantees at most one in-flight request per row anyway.
    """

    def __init__(
        self,
        settings: DraftTranslateSettings,
        completion_fn: Optional[CompletionFn] = None,
    ) -> None:
        if settings is None:
            raise ValueError("settings is required")
        self.settings = settings
        self._completion_fn = completion_fn
        raw_retries = getattr(settings, "max_retries", 1)
        self._max_retries = max(0, int(1 if raw_retries is None else raw_retries))
        self._session: Any = None
        self._lock = threading.RLock()

        self.previous_source = ""
        self.previous_translation = ""
        self.previous_target_language = ""
        self.last_usage: Optional[Dict[str, Any]] = None
        self.last_finish_reason: Optional[str] = None
        self.last_rescue_attempted = False
        self.last_rescue_error: Optional[BaseException] = None

    # -- configuration helpers ------------------------------------------------

    def _build_payload(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        settings = self.settings
        payload: Dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "stream": False,
        }
        extra = settings.extra_json
        if extra:
            if not isinstance(extra, Mapping):
                raise DraftTranslationError("extra_json must be a mapping")
            payload.update(extra)
        return payload

    def _build_headers(self, api_key: str) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        extra = self.settings.extra_headers
        if extra:
            if not isinstance(extra, Mapping):
                raise DraftTranslationError("extra_headers must be a mapping")
            headers.update(extra)
        return headers

    def _get_session(self) -> Any:
        if self._session is None:
            if requests is None:
                raise DraftTranslationError(
                    "requests is not installed; install requests or inject completion_fn"
                )
            self._session = requests.Session()
        return self._session

    # -- one completion attempt ----------------------------------------------

    def _request_once(self, messages: List[Dict[str, str]], *, strip_partial: bool) -> _CompletionResult:
        try:
            if self._completion_fn is not None:
                return self._call_completion_fn(messages, strip_partial=strip_partial)
            return self._call_http(messages, strip_partial=strip_partial)
        except _AttemptFailure:
            raise
        except DraftTranslationError as exc:
            raise _AttemptFailure(str(exc), retryable=False) from exc

    def _call_completion_fn(
        self, messages: List[Dict[str, str]], *, strip_partial: bool
    ) -> _CompletionResult:
        assert self._completion_fn is not None
        try:
            raw = self._completion_fn(messages, self.settings.temperature, self.settings.max_tokens)
        except Exception as exc:
            raise _AttemptFailure(f"completion function failed: {exc}", retryable=True) from exc
        self.last_usage = None
        if raw is None:
            raise _AttemptFailure("completion function returned an empty response", retryable=True)
        if not isinstance(raw, str):
            raise _AttemptFailure(
                f"completion function returned {type(raw).__name__}, expected str", retryable=True
            )
        text = raw.strip()
        if strip_partial:
            text = strip_trailing_ellipsis(text)
        if not text:
            raise _AttemptFailure("completion returned an empty translation", retryable=True)
        self.last_finish_reason = None
        return _CompletionResult(text=text)

    def _call_http(
        self, messages: List[Dict[str, str]], *, strip_partial: bool
    ) -> _CompletionResult:
        settings = self.settings
        base_url = str(settings.base_url or "").strip()
        api_key = str(settings.api_key or "").strip()
        model = str(settings.model or "").strip()
        if not base_url:
            raise _AttemptFailure("base_url is not configured", retryable=False)
        if not api_key:
            raise _AttemptFailure("api_key is not configured", retryable=False)
        if not model:
            raise _AttemptFailure("model is not configured", retryable=False)

        try:
            url = build_chat_completions_url(base_url)
            payload = self._build_payload(messages)
            headers = self._build_headers(api_key)
            session = self._get_session()
        except DraftTranslationError as exc:
            raise _AttemptFailure(str(exc), retryable=False) from exc
        except Exception as exc:
            raise _AttemptFailure(f"could not prepare HTTP request: {exc}", retryable=False) from exc

        try:
            response = session.post(url, json=payload, headers=headers, timeout=settings.timeout)
        except Exception as exc:
            raise _AttemptFailure(f"HTTP request failed: {exc}", retryable=True) from exc

        try:
            status_code = int(getattr(response, "status_code", None))
        except (TypeError, ValueError):
            raise _AttemptFailure("HTTP response has no status code", retryable=True) from None

        raw_text = getattr(response, "text", "")
        if isinstance(raw_text, bytes):
            raw_text = raw_text.decode("utf-8", "replace")
        elif not isinstance(raw_text, str):
            raw_text = str(raw_text or "")

        if not (200 <= status_code < 300):
            retryable = status_code in _RETRYABLE_HTTP_STATUS or status_code >= 500
            raise _AttemptFailure(
                f"HTTP {status_code}: {raw_text[:500]}", retryable=retryable
            )

        try:
            data = json.loads(raw_text)
        except Exception as exc:
            raise _AttemptFailure(
                f"non-JSON response (HTTP {status_code}): {raw_text[:500]}", retryable=True
            ) from exc
        if not isinstance(data, dict):
            raise _AttemptFailure(
                "unexpected response format: top-level JSON is not an object", retryable=True
            )

        usage = data.get("usage")
        usage_dict = dict(usage) if isinstance(usage, dict) else None
        if usage_dict is not None:
            self.last_usage = usage_dict

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise _AttemptFailure(
                "unexpected response format: missing choices[0]", retryable=True
            )
        first = choices[0]
        finish_reason = first.get("finish_reason")
        self.last_finish_reason = finish_reason if isinstance(finish_reason, str) else None
        message = first.get("message")
        if not isinstance(message, dict):
            raise _AttemptFailure(
                "unexpected response format: missing choices[0].message", retryable=True
            )
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise _AttemptFailure(
                "unexpected response format: message content is not a string", retryable=True
            )

        text = content.strip()
        if strip_partial:
            text = strip_trailing_ellipsis(text)
        if not text:
            raise _AttemptFailure(
                f"empty translation from model (finish_reason={finish_reason!r})", retryable=True
            )
        return _CompletionResult(
            text=text,
            usage=usage_dict,
            finish_reason=self.last_finish_reason,
        )

    # -- retry loop -----------------------------------------------------------

    def _complete_with_retries(
        self, messages: List[Dict[str, str]], *, strip_partial: bool
    ) -> _CompletionResult:
        attempts = 0
        last_failure: Optional[_AttemptFailure] = None
        while attempts <= self._max_retries:
            attempts += 1
            try:
                return self._request_once(messages, strip_partial=strip_partial)
            except _AttemptFailure as exc:
                last_failure = exc
                if not exc.retryable:
                    break
        detail = str(last_failure) if last_failure is not None else "unknown error"
        raise DraftTranslationError(
            f"draft translation request failed after {attempts} attempt(s): {detail}"
        ) from last_failure

    # -- public API -----------------------------------------------------------

    def translate(
        self,
        text: str,
        source_language: str = "auto",
        target_language: str = "en",
        *,
        is_partial: bool = False,
        context_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> str:
        """Translate the latest revision of one subtitle row.

        ``is_partial=True`` marks an unfinished fragment: a trailing ellipsis is
        stripped from the result and no rescue request is made. ``is_partial=
        False`` marks the final text: if the result looks incomplete, one extra
        request without the provisional draft is made and its result is merged
        with the stable opening.

        Raises :class:`DraftTranslationError` when no usable translation could
        be obtained. Failed calls never update ``previous_source`` /
        ``previous_translation``; a failed rescue is best-effort and keeps the
        successful primary translation instead.
        """

        if not isinstance(text, str):
            raise DraftTranslationError("source text must be a string")
        source = text.strip()
        if not source:
            raise DraftTranslationError("source text is empty")
        target_raw = str(target_language or "").strip() or "en"
        target_key = _normalise_language_code(target_raw)
        partial = bool(is_partial)

        with self._lock:
            self.last_rescue_attempted = False
            self.last_rescue_error = None

            previous_source = self.previous_source
            previous_translation = self.previous_translation
            draft_eligible = bool(
                previous_source
                and previous_translation
                and _normalise_language_code(self.previous_target_language) == target_key
                and is_source_prefix(previous_source, source)
            )
            draft = previous_translation if draft_eligible else None

            messages = build_messages(
                source,
                source_language,
                target_raw,
                draft=draft,
                context_pairs=context_pairs,
                is_partial=partial,
            )
            primary = self._complete_with_retries(messages, strip_partial=partial)
            translation = primary.text

            if not partial:
                needs_rescue, _reason = looks_incomplete(
                    source,
                    translation,
                    previous_source=previous_source,
                    previous_translation=previous_translation,
                    source_is_continuation=draft_eligible,
                    finish_reason=primary.finish_reason,
                )
                if needs_rescue:
                    self.last_rescue_attempted = True
                    rescue_messages = build_messages(
                        source,
                        source_language,
                        target_raw,
                        draft=None,
                        context_pairs=context_pairs,
                        is_partial=False,
                    )
                    try:
                        rescue = self._complete_with_retries(
                            rescue_messages, strip_partial=False
                        )
                    except DraftTranslationError as exc:
                        # Best effort: the primary translation is already usable.
                        self.last_rescue_error = exc
                    else:
                        if len(rescue.text) > len(translation):
                            merged = merge_with_draft(rescue.text, translation)
                            if len(merged) > len(translation):
                                translation = merged

            # Success: only now replace the remembered revision.
            self.previous_source = source
            self.previous_translation = translation
            self.previous_target_language = target_key
            return translation

    def close(self) -> None:
        """Close the lazily created HTTP session (idempotent)."""

        with self._lock:
            session, self._session = self._session, None
            if session is not None:
                session.close()

    def __enter__(self) -> "DeepSeekDraftTranslator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        completion_fn: Optional[CompletionFn] = None,
        **kwargs: Any,
    ) -> "DeepSeekDraftTranslator":
        """Build a translator from the realtime-subtitle config module/object.

        All keyword arguments are forwarded to :func:`settings_from_config`
        (``timeout``, ``max_retries``, ``disable_thinking``).
        """

        return cls(settings_from_config(config, **kwargs), completion_fn=completion_fn)


def settings_from_config(
    config: Any,
    *,
    timeout: float = 30.0,
    max_retries: int = 1,
    disable_thinking: bool = False,
) -> DraftTranslateSettings:
    """Build :class:`DraftTranslateSettings` from ``realtime_subtitle.core.config``.

    The config module/object is read duck-typed, so this module never imports
    the project config itself. It reads ``LLM_BASE_URL``, an API key (via the
    round-robin ``get_llm_api_key()`` when available, otherwise the first
    ``LLM_API_KEY`` entry), ``LLM_MODEL``, ``LLM_TEMPERATURE``,
    ``LLM_REFINE_MAX_TOKENS``, ``LLM_REQUEST_JSON`` and
    ``LLM_REQUEST_HEADERS``.

    ``disable_thinking=True`` adds ``{"thinking": {"type": "disabled"}}`` to
    ``extra_json`` unless the config already provides a ``thinking`` field.
    It is off by default so the module stays provider-neutral; pass it for
    DeepSeek thinking models, or set ``LLM_REQUEST_JSON`` in ``.env``.
    """

    get_key = getattr(config, "get_llm_api_key", None)
    if callable(get_key):
        api_key = get_key() or ""
    else:
        raw = getattr(config, "LLM_API_KEY", "") or ""
        parts = [part.strip() for part in str(raw).split(",")]
        api_key = next((part for part in parts if part), "")

    extra_json: Dict[str, Any] = {}
    raw_json = getattr(config, "LLM_REQUEST_JSON", None)
    if isinstance(raw_json, Mapping):
        extra_json.update(raw_json)
    if disable_thinking:
        extra_json.setdefault("thinking", {"type": "disabled"})

    extra_headers: Dict[str, str] = {}
    raw_headers = getattr(config, "LLM_REQUEST_HEADERS", None)
    if isinstance(raw_headers, Mapping):
        extra_headers.update({str(key): str(value) for key, value in raw_headers.items()})

    try:
        temperature = float(getattr(config, "LLM_TEMPERATURE", 0.2))
    except (TypeError, ValueError):
        temperature = 0.2
    try:
        max_tokens = int(getattr(config, "LLM_REFINE_MAX_TOKENS", 1024))
    except (TypeError, ValueError):
        max_tokens = 1024

    return DraftTranslateSettings(
        base_url=str(getattr(config, "LLM_BASE_URL", "") or "").strip(),
        api_key=str(api_key).strip(),
        model=str(getattr(config, "LLM_MODEL", "") or "").strip(),
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        extra_json=extra_json or None,
        extra_headers=extra_headers or None,
        max_retries=max_retries,
    )
