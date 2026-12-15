"""Tests for the draft-revising subtitle translator.

All model calls are scripted (``completion_fn``) or go through a fake
``requests.Session``; no network and no real API key is ever used.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from realtime_subtitle.llm import draft_translate as dt
from realtime_subtitle.local_inference.subtitle_pipeline import LocalSubtitlePipeline
from realtime_subtitle.llm.draft_translate import (
    DeepSeekDraftSettings,
    DeepSeekDraftTranslator,
    DraftTranslateSettings,
    DraftTranslationError,
    build_chat_completions_url,
    build_messages,
    draft_source_tokens,
    is_source_prefix,
    language_name,
    looks_incomplete,
    merge_with_draft,
    settings_from_config,
    strip_trailing_ellipsis,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_settings(**overrides):
    values = dict(
        base_url="https://api.example.test/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.2,
        timeout=30.0,
        max_tokens=1024,
        extra_json=None,
        extra_headers=None,
        max_retries=1,
    )
    values.update(overrides)
    return DraftTranslateSettings(**values)


class ScriptedCompletion:
    """Fake ``completion_fn`` returning/raising scripted responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, messages, temperature, max_tokens):
        self.calls.append((messages, temperature, max_tokens))
        if not self.responses:
            raise AssertionError("unexpected extra completion call")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class ThreadSafeScriptedCompletion:
    """Thread-safe variant used by the LocalSubtitlePipeline integration test."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, messages, temperature, max_tokens):
        with self.lock:
            self.calls.append((messages, temperature, max_tokens))
            if not self.responses:
                raise AssertionError("unexpected extra completion call")
            item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def system_text(messages):
    assert [message["role"] for message in messages] == ["system", "user"]
    return messages[0]["content"]


def user_text(messages):
    assert [message["role"] for message in messages] == ["system", "user"]
    return messages[1]["content"]


class FakeResponse:
    def __init__(self, status_code=200, text=""):
        self.status_code = status_code
        self.text = text


class FakeSession:
    """Fake synchronous ``requests.Session`` capturing POST calls."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.posts = []
        self.closed = False

    def post(self, url, **kwargs):
        self.posts.append({"url": url, **kwargs})
        if not self.responses:
            raise AssertionError("unexpected extra HTTP request")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.closed = True


def http_json(content, *, finish_reason="stop", usage=None, status_code=200):
    body = {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ]
    }
    if usage is not None:
        body["usage"] = usage
    return FakeResponse(status_code=status_code, text=json.dumps(body, ensure_ascii=False))


def install_fake_session(monkeypatch, session):
    """Replace the module's ``requests`` with a stub whose Session() returns *session*."""

    monkeypatch.setattr(dt, "requests", SimpleNamespace(Session=lambda: session))


# ---------------------------------------------------------------------------
# Settings / pure helpers
# ---------------------------------------------------------------------------


def test_settings_defaults_and_alias():
    settings = DraftTranslateSettings(base_url="https://x.test", api_key="k", model="m")
    assert settings.temperature == 0.2
    assert settings.timeout == 30.0
    assert settings.max_tokens == 1024
    assert settings.extra_json is None
    assert settings.extra_headers is None
    assert settings.max_retries == 1
    assert DeepSeekDraftSettings is DraftTranslateSettings
    assert DeepSeekDraftTranslator(make_settings()).settings.temperature == 0.2


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("zh", "Simplified Chinese"),
        ("zh-CN", "Simplified Chinese"),
        ("zh_Hans", "Simplified Chinese"),
        ("zh-TW", "Traditional Chinese"),
        ("en", "English"),
        ("EN-us", "English"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("xx-YY", "xx-YY"),
        ("", ""),
    ],
)
def test_language_name_maps_common_codes_and_passes_unknown_through(code, expected):
    assert language_name(code) == expected


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.example.test/v1", "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test/v1/", "https://api.example.test/v1/chat/completions"),
        ("  https://api.example.test/v1/  ", "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test", "https://api.example.test/chat/completions"),
        (
            "https://api.example.test/v1/chat/completions",
            "https://api.example.test/v1/chat/completions",
        ),
        (
            "https://api.example.test/v1/chat/completions/",
            "https://api.example.test/v1/chat/completions",
        ),
    ],
)
def test_build_chat_completions_url(base_url, expected):
    assert build_chat_completions_url(base_url) == expected


@pytest.mark.parametrize("base_url", ["", "   ", "/"])
def test_build_chat_completions_url_rejects_empty_base(base_url):
    with pytest.raises(DraftTranslationError, match="base_url"):
        build_chat_completions_url(base_url)


def test_draft_source_tokens_preserve_contractions_numbers_and_cjk():
    assert draft_source_tokens("Don't stop, it’s 3.14 — 用Python写代码！") == (
        "Don't",
        "stop",
        "it’s",
        "3.14",
        "用",
        "Python",
        "写",
        "代",
        "码",
    )
    assert draft_source_tokens("1,000 people... こんにちは、世界！") == (
        "1,000",
        "people",
        "こ",
        "ん",
        "に",
        "ち",
        "は",
        "世",
        "界",
    )
    assert draft_source_tokens("   ... !!  ") == ()
    assert draft_source_tokens("") == ()
    # Symbols that carry meaning are kept; punctuation is still ignored.
    assert draft_source_tokens("It costs $5, not €6!") == (
        "It",
        "costs",
        "$",
        "5",
        "not",
        "€",
        "6",
    )
    assert draft_source_tokens("C++ (fast)") == ("C", "+", "+", "fast")


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("Hello, world!", "Hello world, again", True),
        ("Hello world", "Hello, world", True),
        ("Hello world", "hello world again", True),
        ("Don't stop", "Don't stop now", True),
        ("用Python写代码", "用Python写代码真方便", True),
        ("大家好", "大家好，欢迎来到直播间", True),
        ("It's 3.14 dollars", "It's 3.15 dollars", False),
        ("It costs $5", "It costs €5", False),
        ("C++ is fast", "C++ is fast and fun", True),
        ("C++ is fast", "C is fast", False),
        ("Don't stop", "Dont stop", False),
        ("Hello world", "Hello", False),
        ("Hello world", "Hello, wonderful world", False),
        ("...", "anything", False),
        ("", "anything", False),
    ],
)
def test_is_source_prefix(previous, current, expected):
    assert is_source_prefix(previous, current) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello...", "Hello"),
        ("Hello…", "Hello"),
        ("Hello……", "Hello"),
        ("Hello... ", "Hello"),
        ("Hello…...", "Hello"),
        ("Hello world.", "Hello world."),
        ("Hello..", "Hello.."),
        ("Hello... world", "Hello... world"),
        ("...", ""),
        ("", ""),
    ],
)
def test_strip_trailing_ellipsis(raw, expected):
    assert strip_trailing_ellipsis(raw) == expected


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def test_build_messages_partial_prompt_carries_target_language_and_rules():
    messages = build_messages("Hello", "en", "ja", is_partial=True)
    system = system_text(messages)
    user = user_text(messages)
    assert "English (en)" in system
    assert "Japanese (ja)" in system
    assert "Output only the translation" in system
    assert "unfinished" in system
    assert "final transcript" in system.lower()
    assert "Provisional translation" in system
    assert "Never translate" in system
    assert "Partial transcript (unfinished): Hello" in user
    assert "Final transcript" not in user
    assert "Provisional translation" not in user


def test_build_messages_final_prompt_and_unknown_language_code():
    messages = build_messages("Hello", "auto", "xx-YY", is_partial=False)
    system = system_text(messages)
    user = user_text(messages)
    assert "automatically detected source language" in system
    assert "xx-YY" in system
    assert "Final transcript: Hello" in user
    assert "Partial transcript" not in user


def test_build_messages_draft_asks_for_full_rewrite():
    user = user_text(build_messages("Hello everyone", "en", "zh", draft="大家好"))
    assert "Provisional translation: 大家好" in user
    assert "Rewrite the entire latest transcript" in user
    assert "remove any detail the latest transcript no longer supports" in user
    assert "Final transcript: Hello everyone" in user
    # A blank/None draft must not create a provisional block.
    assert "Provisional translation" not in user_text(build_messages("Hello", draft="   "))


def test_build_messages_context_is_background_only_and_capped():
    pairs = [{"source": f"src-{i}", "target": f"tgt-{i}"} for i in range(12)]
    user = user_text(build_messages("Latest words", "en", "zh", context_pairs=pairs))
    assert "Recent context" in user
    assert "do NOT translate, repeat or continue it" in user
    assert "src-4" in user and "tgt-4" in user
    assert "src-11" in user and "tgt-11" in user
    assert "src-0" not in user and "tgt-0" not in user
    assert "src-3" not in user and "tgt-3" not in user
    assert user.index("Recent context") < user.index("Final transcript: Latest words")
    assert "Recent context" not in user_text(build_messages("Latest words"))
    assert "Recent context" not in user_text(build_messages("Latest words", context_pairs=[]))


def test_build_messages_context_skips_invalid_entries():
    pairs = [
        None,
        {},
        {"source": "only source"},
        {"target": "only target"},
        {"source": " s ", "target": " t "},
        "garbage",
    ]
    user = user_text(build_messages("Hi", context_pairs=pairs))
    assert "Source: only source" in user
    assert "Target: only target" in user
    assert "- Source: s\n  Target: t" in user
    assert "garbage" not in user
    assert "Recent context" in user


# ---------------------------------------------------------------------------
# Completeness heuristic and merge (pure)
# ---------------------------------------------------------------------------


def test_looks_incomplete_finish_reason_length_always_triggers():
    assert looks_incomplete("Hi", "你好", finish_reason="length")[0] is True
    assert looks_incomplete("Hi", "你好", finish_reason="stop")[0] is False
    assert looks_incomplete("Hi", "你好", finish_reason=None)[0] is False
    assert looks_incomplete("Hi", "你好", finish_reason="LENGTH")[0] is True


def test_looks_incomplete_requires_previous_revision_and_continuation():
    new_source = "Hello everyone, welcome to the stream today"
    assert looks_incomplete(new_source, "大家好")[0] is False
    assert (
        looks_incomplete(
            new_source,
            "大家好",
            previous_source="Hello everyone",
            previous_translation="大家好",
            source_is_continuation=True,
        )[0]
        is True
    )
    assert (
        looks_incomplete(
            new_source,
            "大家好",
            previous_source="Hello everyone",
            previous_translation="大家好",
            source_is_continuation=False,
        )[0]
        is False
    )
    # Source untouched: no growth signal, so no rescue.
    assert (
        looks_incomplete(
            "Hello everyone",
            "大家好",
            previous_source="Hello everyone",
            previous_translation="大家好",
        )[0]
        is False
    )


def test_looks_incomplete_growth_thresholds_are_relative():
    previous_source = "Hello everyone"
    new_source = "Hello everyone, welcome to the stream today"
    previous_translation = "The weather is nice."  # 20 chars
    assert len(previous_translation) == 20

    # Source +29 chars (3.07x), translation unchanged -> suspicious.
    assert (
        looks_incomplete(
            new_source,
            previous_translation,
            previous_source=previous_source,
            previous_translation=previous_translation,
        )[0]
        is True
    )
    # Translation grew by exactly 5%: not below 1.05x -> no rescue.
    assert (
        looks_incomplete(
            new_source,
            previous_translation + "!",
            previous_source=previous_source,
            previous_translation=previous_translation,
        )[0]
        is False
    )
    assert (
        looks_incomplete(
            new_source,
            previous_translation + "!!",
            previous_source=previous_source,
            previous_translation=previous_translation,
        )[0]
        is False
    )

    # Source added only 1-2 chars: below the minimum growth -> no rescue.
    assert (
        looks_incomplete(
            "Hello everyone!",
            "大家好",
            previous_source="Hello everyone",
            previous_translation="大家好",
        )[0]
        is False
    )
    # Source grew +6 chars but only 1.16x (<1.25x) -> no rescue.
    long_source = "Hello everyone, welcome to the stream"
    assert (
        looks_incomplete(
            long_source + ", okay",
            "大家好",
            previous_source=long_source,
            previous_translation="大家好",
        )[0]
        is False
    )
    # Source grew enough and >=1.25x; translation which grew >5% -> no rescue.
    assert (
        looks_incomplete(
            new_source,
            "大家好，欢迎今天来到直播间。",
            previous_source=previous_source,
            previous_translation="大家好",
        )[0]
        is False
    )


def test_merge_with_draft_preserves_stable_opening_and_completes():
    # Fresh text literally extends the draft.
    assert (
        merge_with_draft("大家好，欢迎来到直播间。", "大家好")
        == "大家好，欢迎来到直播间。"
    )
    assert (
        merge_with_draft("Hello everyone, welcome to the stream today.", "Hello everyone, welcome")
        == "Hello everyone, welcome to the stream today."
    )
    # The fresh text differs in punctuation / wording inside the shared opening.
    # The draft's exact opening is preserved and only the fresh continuation is added.
    merged = merge_with_draft(
        "Hello, everyone! Welcome to the stream today.",
        "Hello everyone, welcome to the",
    )
    assert merged == "Hello everyone, welcome to the stream today."
    assert merged != "Hello, everyone! Welcome to the stream today."
    assert merged.endswith("stream today.")
    # CJK opening with ASCII punctuation in the draft, fresh adds the rest.
    assert (
        merge_with_draft("大家好, 欢迎来到直播间。", "大家好，欢迎来到")
        == "大家好，欢迎来到直播间。"
    )


def test_merge_with_draft_falls_back_to_fresh():
    fresh = "Hi folks, welcome to the stream today."
    assert merge_with_draft(fresh, "Hello everyone, welcome to the") == fresh
    # Draft ending in punctuation is not spliced.
    fresh2 = "Hello everyone! Welcome to the stream today."
    assert merge_with_draft(fresh2, "Hello everyone, welcome to the...") == fresh2
    assert merge_with_draft(fresh2, "Hello everyone, welcome to the.") == fresh2
    # Fresh is a strict prefix of the draft: keep the longer draft.
    assert merge_with_draft("Hello everyone", "Hello everyone, welcome") == "Hello everyone, welcome"
    # Empty inputs.
    assert merge_with_draft("", "draft") == "draft"
    assert merge_with_draft("fresh", "") == "fresh"
    assert merge_with_draft("", "") == ""


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def test_settings_from_config_reads_rt_config_fields():
    config = SimpleNamespace(
        LLM_BASE_URL=" https://api.example.test/v1/ ",
        LLM_API_KEY="key-a, key-b",
        LLM_MODEL="deepseek-v4-flash",
        LLM_TEMPERATURE=0.35,
        LLM_REFINE_MAX_TOKENS=512,
        LLM_REQUEST_JSON={"provider": {"order": ["deepseek"]}},
        LLM_REQUEST_HEADERS={"X-Test": "yes"},
        get_llm_api_key=lambda: "key-b",
    )
    settings = settings_from_config(config, timeout=12.5, max_retries=0, disable_thinking=True)
    assert settings.base_url == "https://api.example.test/v1/"
    assert settings.api_key == "key-b"
    assert settings.model == "deepseek-v4-flash"
    assert settings.temperature == 0.35
    assert settings.timeout == 12.5
    assert settings.max_tokens == 512
    assert settings.extra_json == {
        "provider": {"order": ["deepseek"]},
        "thinking": {"type": "disabled"},
    }
    assert settings.extra_headers == {"X-Test": "yes"}
    assert settings.max_retries == 0


def test_settings_from_config_falls_back_to_first_key_and_omits_empty_extras():
    config = SimpleNamespace(
        LLM_BASE_URL="https://api.example.test/v1",
        LLM_API_KEY=" first-key , second-key ",
        LLM_MODEL="model-x",
        LLM_REQUEST_JSON=None,
        LLM_REQUEST_HEADERS=None,
    )
    settings = settings_from_config(config)
    assert settings.api_key == "first-key"
    assert settings.temperature == 0.2
    assert settings.max_tokens == 1024
    assert settings.timeout == 30.0
    assert settings.max_retries == 1
    assert settings.extra_json is None
    assert settings.extra_headers is None


def test_settings_from_config_respects_an_explicit_thinking_setting():
    config = SimpleNamespace(
        LLM_BASE_URL="https://api.example.test/v1",
        LLM_MODEL="model-x",
        get_llm_api_key=lambda: "k",
        LLM_REQUEST_JSON={"thinking": {"type": "enabled"}},
    )
    settings = settings_from_config(config, disable_thinking=True)
    assert settings.extra_json == {"thinking": {"type": "enabled"}}


def test_translator_from_config_uses_injected_completion_and_settings():
    config = SimpleNamespace(
        LLM_BASE_URL="https://api.example.test/v1",
        LLM_MODEL="model-x",
        LLM_TEMPERATURE=0.1,
        LLM_REFINE_MAX_TOKENS=64,
        LLM_REQUEST_JSON={"foo": 1},
        get_llm_api_key=lambda: "key-x",
    )
    fake = ScriptedCompletion("你好")
    translator = DeepSeekDraftTranslator.from_config(
        config, completion_fn=fake, disable_thinking=True, timeout=7.5, max_retries=0
    )
    assert translator.settings.api_key == "key-x"
    assert translator.settings.model == "model-x"
    assert translator.settings.extra_json == {"foo": 1, "thinking": {"type": "disabled"}}
    assert translator.settings.timeout == 7.5
    assert translator.settings.max_tokens == 64
    assert translator.settings.temperature == 0.1
    assert translator.settings.max_retries == 0
    assert translator.translate("Hello", target_language="zh", is_partial=True) == "你好"
    messages, temperature, max_tokens = fake.calls[0]
    assert temperature == 0.1
    assert max_tokens == 64
    assert "Simplified Chinese" in system_text(messages)


# ---------------------------------------------------------------------------
# Draft lifecycle through translate() with an injected completion_fn
# ---------------------------------------------------------------------------


def test_first_call_has_no_draft_and_passes_sampling_settings():
    fake = ScriptedCompletion("大家好")
    translator = DeepSeekDraftTranslator(
        make_settings(temperature=0.15, max_tokens=256), fake
    )
    result = translator.translate(
        "Hello everyone", source_language="en", target_language="zh", is_partial=True
    )
    assert result == "大家好"
    assert len(fake.calls) == 1
    messages, temperature, max_tokens = fake.calls[0]
    assert temperature == 0.15
    assert max_tokens == 256
    user = user_text(messages)
    assert "Provisional translation" not in user
    assert "Partial transcript (unfinished): Hello everyone" in user
    assert "Simplified Chinese" in system_text(messages)
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    assert translator.previous_target_language == "zh"
    assert translator.last_rescue_attempted is False
    assert translator.last_rescue_error is None
    assert translator.last_usage is None


def test_same_prefix_second_revision_sends_provisional_translation():
    fake = ScriptedCompletion("大家好", "大家好，欢迎来到直播间。")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    assert translator.translate(
        "Hello everyone", source_language="en", target_language="zh", is_partial=True
    ) == "大家好"
    result = translator.translate(
        "Hello everyone, welcome to the stream",
        source_language="en",
        target_language="zh",
        is_partial=True,
    )
    assert result == "大家好，欢迎来到直播间。"
    assert len(fake.calls) == 2
    assert "Provisional translation" not in user_text(fake.calls[0][0])
    second_user = user_text(fake.calls[1][0])
    assert "Provisional translation: 大家好" in second_user
    assert "Rewrite the entire latest transcript" in second_user
    assert "remove any detail the latest transcript no longer supports" in second_user
    assert "Partial transcript (unfinished): Hello everyone, welcome to the stream" in second_user
    assert translator.previous_source == "Hello everyone, welcome to the stream"
    assert translator.previous_translation == "大家好，欢迎来到直播间。"


def test_only_the_latest_revision_is_kept_as_draft():
    fake = ScriptedCompletion("你好", "大家好", "大家好，欢迎")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello", target_language="zh", is_partial=True)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    translator.translate("Hello everyone, welcome", target_language="zh", is_partial=True)
    third_user = user_text(fake.calls[2][0])
    assert "Provisional translation: 大家好" in third_user
    assert "Provisional translation: 你好" not in third_user
    assert translator.previous_source == "Hello everyone, welcome"
    assert translator.previous_translation == "大家好，欢迎"


def test_draft_dropped_when_old_source_is_no_longer_a_prefix():
    fake = ScriptedCompletion("我想去商店", "我现在真的需要去商店")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(
        "I want to go to the store", source_language="en", target_language="zh", is_partial=True
    )
    result = translator.translate(
        "I really need to go to the store now",
        source_language="en",
        target_language="zh",
        is_partial=True,
    )
    assert result == "我现在真的需要去商店"
    second_user = user_text(fake.calls[1][0])
    assert "Provisional translation" not in second_user
    assert "我想去商店" not in second_user
    assert translator.previous_source == "I really need to go to the store now"
    assert translator.previous_translation == "我现在真的需要去商店"


@pytest.mark.parametrize(
    ("first_source", "second_source", "uses_draft"),
    [
        ("It's 3.14 dollars, right?", "It's 3.14 dollars, right? Yes.", True),
        ("It's 3.14 dollars, right?", "It's 3.15 dollars, right?", False),
        ("Don't stop", "Don't stop now!", True),
        ("Don't stop", "Dont stop", False),
        ("用Python写代码", "用Python写代码真方便", True),
        ("大家好", "大家好，欢迎来到直播间", True),
        ("Hello, world!", "Hello world... again", True),
        ("Hello world", "Hello, wonderful world", False),
        ("I paid $5", "I paid €5", False),
        ("C++ is fast", "C++ is fast and safe", True),
    ],
)
def test_draft_is_used_only_when_old_source_tokens_remain_a_prefix(
    first_source, second_source, uses_draft
):
    fake = ScriptedCompletion("OLD_DRAFT", "NEW_TRANSLATION")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(first_source, target_language="zh", is_partial=True)
    translator.translate(second_source, target_language="zh", is_partial=True)
    second_user = user_text(fake.calls[1][0])
    assert ("Provisional translation: OLD_DRAFT" in second_user) is uses_draft


def test_draft_dropped_when_target_language_changes():
    fake = ScriptedCompletion("大家好", "Hello everyone")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(
        "Hello everyone", source_language="en", target_language="zh", is_partial=True
    )
    result = translator.translate(
        "Hello everyone, welcome to the stream",
        source_language="en",
        target_language="en",
        is_partial=True,
    )
    assert result == "Hello everyone"
    second_user = user_text(fake.calls[1][0])
    assert "Provisional translation" not in second_user
    assert "大家好" not in second_user
    assert "English (en)" in system_text(fake.calls[1][0])
    assert translator.previous_target_language == "en"


def test_target_language_spelling_variants_still_match_for_draft():
    fake = ScriptedCompletion("大家好", "大家好，欢迎")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh-CN", is_partial=True)
    translator.translate("Hello everyone, welcome", target_language="zh_cn", is_partial=True)
    assert "Provisional translation: 大家好" in user_text(fake.calls[1][0])


# ---------------------------------------------------------------------------
# Partial mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("大家好...", "大家好"),
        ("大家好…", "大家好"),
        ("大家好……", "大家好"),
        ("大家好... ", "大家好"),
        ("大家好。", "大家好。"),
        ("大家好..", "大家好.."),
    ],
)
def test_partial_strips_trailing_ellipsis(raw, expected):
    fake = ScriptedCompletion(raw)
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    result = translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert result == expected
    assert translator.previous_translation == expected
    assert len(fake.calls) == 1


def test_partial_never_triggers_rescue_even_when_source_grows_and_translation_does_not():
    fake = ScriptedCompletion("大家好", "大家好...")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hello everyone, welcome to the stream today, it is great to see you",
        target_language="zh",
        is_partial=True,
    )
    assert result == "大家好"
    assert len(fake.calls) == 2
    assert translator.last_rescue_attempted is False
    assert "Provisional translation: 大家好" in user_text(fake.calls[1][0])
    assert translator.previous_source == (
        "Hello everyone, welcome to the stream today, it is great to see you"
    )
    assert translator.previous_translation == "大家好"


def test_partial_ellipsis_only_response_is_a_failure_and_preserves_state():
    fake = ScriptedCompletion("大家好", "...", "…", "大家好，欢迎。")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    with pytest.raises(DraftTranslationError, match="empty translation"):
        translator.translate("Hello everyone, welcome", target_language="zh", is_partial=True)
    assert len(fake.calls) == 3  # one attempt + one retry
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    assert translator.last_rescue_attempted is False
    result = translator.translate("Hello everyone, welcome", target_language="zh", is_partial=True)
    assert result == "大家好，欢迎。"
    assert len(fake.calls) == 4
    assert "Provisional translation: 大家好" in user_text(fake.calls[3][0])


# ---------------------------------------------------------------------------
# Final mode: completeness heuristic and rescue
# ---------------------------------------------------------------------------


def test_final_complete_translation_does_not_rescue_english_to_chinese():
    fake = ScriptedCompletion("大家好", "大家好，欢迎今天来到直播间。")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hello everyone, welcome to the stream today",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好，欢迎今天来到直播间。"
    assert len(fake.calls) == 2
    assert translator.last_rescue_attempted is False
    assert translator.last_rescue_error is None
    second_user = user_text(fake.calls[1][0])
    assert "Provisional translation: 大家好" in second_user
    assert "Final transcript: Hello everyone, welcome to the stream today" in second_user


@pytest.mark.parametrize(
    ("source_language", "previous_source", "previous_translation", "final_source", "final_translation"),
    [
        (
            "zh",
            "大家好",
            "Hello everyone",
            "大家好，欢迎来到直播间",
            "Hello everyone, welcome to the live stream.",
        ),
        (
            "ja",
            "今日はいい天気ですね",
            "The weather is nice today.",
            "今日はいい天気ですね、散歩に行きましょう",
            "The weather is nice today. Let's go for a walk.",
        ),
    ],
)
def test_final_cjk_to_english_normal_growth_does_not_trigger_rescue(
    source_language,
    previous_source,
    previous_translation,
    final_source,
    final_translation,
):
    # No absolute translation/source length ratio is used: Chinese/Japanese to
    # English translations are naturally longer than their sources and must not
    # cause a rescue request on every final.
    fake = ScriptedCompletion(previous_translation, final_translation)
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(
        previous_source, source_language=source_language, target_language="en", is_partial=True
    )
    result = translator.translate(
        final_source, source_language=source_language, target_language="en", is_partial=False
    )
    assert result == final_translation
    assert len(fake.calls) == 2
    assert translator.last_rescue_attempted is False
    assert "English (en)" in system_text(fake.calls[0][0])


@pytest.mark.parametrize(
    ("previous_source", "final_source"),
    [
        ("Hello everyone", "Hello everyone!"),
        ("Hello everyone, welcome to the stream", "Hello everyone, welcome to the stream, okay"),
    ],
)
def test_final_source_growth_below_threshold_does_not_rescue(previous_source, final_source):
    fake = ScriptedCompletion("大家好", "大家好")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(previous_source, target_language="zh", is_partial=True)
    result = translator.translate(final_source, target_language="zh", is_partial=False)
    assert result == "大家好"
    assert len(fake.calls) == 2
    assert translator.last_rescue_attempted is False


def test_final_prefix_mismatch_does_not_use_growth_rescue():
    fake = ScriptedCompletion("大家好", "大家好")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hi everyone, welcome to the stream today",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好"
    assert len(fake.calls) == 2
    assert translator.last_rescue_attempted is False
    assert "Provisional translation" not in user_text(fake.calls[1][0])


def test_final_suspected_incomplete_triggers_one_rescue_without_draft_and_merges():
    fake = ScriptedCompletion(
        "Hello everyone, welcome to the",  # partial revision
        "Hello everyone, welcome to the",  # final primary: unchanged despite longer source
        "Hello everyone! Welcome to the stream today.",  # rescue, no draft
    )
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate(
        "大家好，欢迎来到",
        source_language="zh",
        target_language="en",
        is_partial=True,
    )
    context = [{"source": "欢迎回来。", "target": "Welcome back."}]
    final_source = "大家好，欢迎来到直播间，今天和大家聊聊天"
    result = translator.translate(
        final_source,
        source_language="zh",
        target_language="en",
        is_partial=False,
        context_pairs=context,
    )
    # Draft opening is preserved verbatim; the fresh continuation completes it.
    assert result == "Hello everyone, welcome to the stream today."
    assert result != "Hello everyone! Welcome to the stream today."
    assert len(fake.calls) == 3

    primary_user = user_text(fake.calls[1][0])
    rescue_user = user_text(fake.calls[2][0])
    assert "Provisional translation: Hello everyone, welcome to the" in primary_user
    assert "Provisional translation" not in rescue_user
    assert "Hello everyone, welcome to the" not in rescue_user
    assert f"Final transcript: {final_source}" in rescue_user
    assert "Welcome back." in primary_user and "Welcome back." in rescue_user
    assert "do NOT translate" in rescue_user
    assert fake.calls[2][0][0] == fake.calls[1][0][0]  # same system prompt
    assert fake.calls[2][1:] == fake.calls[1][1:]  # same sampling settings

    assert translator.last_rescue_attempted is True
    assert translator.last_rescue_error is None
    assert translator.last_usage is None
    assert translator.last_finish_reason is None
    assert translator.previous_source == final_source
    assert translator.previous_translation == result


def test_rescue_result_starting_with_draft_is_used_complete():
    fake = ScriptedCompletion("大家好", "大家好", "大家好，欢迎今天来到直播间。")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hello everyone, welcome to the stream today",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好，欢迎今天来到直播间。"
    assert len(fake.calls) == 3
    assert translator.last_rescue_attempted is True
    assert translator.last_rescue_error is None
    assert "Provisional translation" not in user_text(fake.calls[2][0])
    assert translator.previous_translation == "大家好，欢迎今天来到直播间。"


def test_rescue_result_not_longer_than_primary_keeps_primary():
    fake = ScriptedCompletion("大家好", "大家好", "好")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hello everyone, welcome to the stream today",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好"
    assert len(fake.calls) == 3
    assert translator.last_rescue_attempted is True
    assert translator.last_rescue_error is None
    assert translator.previous_translation == "大家好"


def test_rescue_failure_keeps_primary_translation_and_records_error():
    fake = ScriptedCompletion(
        "大家好",
        "大家好",
        RuntimeError("rescue boom"),
        RuntimeError("rescue boom again"),
    )
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    result = translator.translate(
        "Hello everyone, welcome to the stream today",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好"
    assert len(fake.calls) == 4  # primary + one rescue attempt with one retry
    assert translator.last_rescue_attempted is True
    assert isinstance(translator.last_rescue_error, DraftTranslationError)
    assert "rescue boom again" in str(translator.last_rescue_error)
    assert "Provisional translation" not in user_text(fake.calls[2][0])
    assert translator.previous_source == "Hello everyone, welcome to the stream today"
    assert translator.previous_translation == "大家好"


# ---------------------------------------------------------------------------
# Failure handling with an injected completion_fn
# ---------------------------------------------------------------------------


def test_primary_failure_preserves_draft_and_next_call_reuses_it():
    fake = ScriptedCompletion(
        "大家好",
        RuntimeError("boom-1"),
        RuntimeError("boom-2"),
        "大家好，欢迎来到直播间。",
    )
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)

    with pytest.raises(DraftTranslationError) as excinfo:
        translator.translate(
            "Hello everyone, welcome to the stream",
            target_language="zh",
            is_partial=False,
        )
    assert "boom-2" in str(excinfo.value)
    assert "2 attempt" in str(excinfo.value)
    assert len(fake.calls) == 3  # first success + two failed primary attempts
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    assert translator.previous_target_language == "zh"
    assert translator.last_rescue_attempted is False
    assert translator.last_rescue_error is None

    result = translator.translate(
        "Hello everyone, welcome to the stream",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好，欢迎来到直播间。"
    assert len(fake.calls) == 4
    assert "Provisional translation: 大家好" in user_text(fake.calls[3][0])
    assert translator.previous_source == "Hello everyone, welcome to the stream"
    assert translator.previous_translation == "大家好，欢迎来到直播间。"
    assert translator.last_rescue_attempted is False


@pytest.mark.parametrize("bad_response", ["", "   ", None, 123])
def test_empty_or_non_string_responses_fail_and_preserve_draft(bad_response):
    fake = ScriptedCompletion(
        "大家好",
        bad_response,
        bad_response,
        "大家好，欢迎来到直播间。",
    )
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    with pytest.raises(DraftTranslationError):
        translator.translate(
            "Hello everyone, welcome to the stream",
            target_language="zh",
            is_partial=False,
        )
    assert len(fake.calls) == 3  # one success + two failed attempts
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    assert translator.last_rescue_attempted is False

    result = translator.translate(
        "Hello everyone, welcome to the stream",
        target_language="zh",
        is_partial=False,
    )
    assert result == "大家好，欢迎来到直播间。"
    assert len(fake.calls) == 4
    assert "Provisional translation: 大家好" in user_text(fake.calls[3][0])


@pytest.mark.parametrize(
    ("max_retries", "expected_calls"),
    [(0, 1), (1, 2), (3, 4)],
)
def test_retry_count_is_bounded_and_configurable(max_retries, expected_calls):
    fake = ScriptedCompletion(*[RuntimeError(f"boom-{index}") for index in range(6)])
    translator = DeepSeekDraftTranslator(make_settings(max_retries=max_retries), fake)
    with pytest.raises(DraftTranslationError, match="boom-"):
        translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert len(fake.calls) == expected_calls
    assert translator.previous_source == ""
    assert translator.previous_translation == ""
    assert translator.last_rescue_attempted is False


def test_transient_failure_is_retried_and_succeeds():
    fake = ScriptedCompletion(RuntimeError("temporary blip"), "大家好")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    result = translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert result == "大家好"
    assert len(fake.calls) == 2
    assert translator.previous_translation == "大家好"
    assert translator.last_rescue_attempted is False


def test_first_call_failure_leaves_state_empty_and_next_call_has_no_draft():
    fake = ScriptedCompletion(
        RuntimeError("first-1"), RuntimeError("first-2"), "大家好"
    )
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    with pytest.raises(DraftTranslationError):
        translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert translator.previous_source == ""
    assert translator.previous_translation == ""
    result = translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert result == "大家好"
    assert "Provisional translation" not in user_text(fake.calls[2][0])


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t", None])
def test_empty_source_is_rejected_without_calling_model(bad_text):
    fake = ScriptedCompletion()
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    with pytest.raises(DraftTranslationError):
        translator.translate(bad_text, target_language="zh", is_partial=True)
    assert fake.calls == []
    assert translator.previous_source == ""
    assert translator.previous_translation == ""


def test_close_is_idempotent_and_translator_still_works_with_injected_completion_fn():
    fake = ScriptedCompletion("大家好", "大家好，欢迎")
    translator = DeepSeekDraftTranslator(make_settings(), fake)
    translator.close()
    translator.close()
    assert translator.translate("Hello everyone", target_language="zh", is_partial=True) == "大家好"
    assert translator.translate(
        "Hello everyone, welcome", target_language="zh", is_partial=True
    ) == "大家好，欢迎"
    assert len(fake.calls) == 2


# ---------------------------------------------------------------------------
# HTTP transport: payload, headers, endpoint, usage, retries, errors
# ---------------------------------------------------------------------------


def test_http_payload_headers_endpoint_and_usage(monkeypatch):
    usage = {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36}
    session = FakeSession(http_json("你好，世界。", usage=usage))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(
        make_settings(
            base_url="https://api.deepseek.test/v1/",
            api_key="sk-test",
            model="deepseek-chat",
            temperature=0.3,
            timeout=12.5,
            max_tokens=321,
            extra_json={"thinking": {"type": "disabled"}, "top_p": 0.9},
            extra_headers={"X-Trace": "abc"},
        )
    )
    assert translator._session is None
    result = translator.translate("Hello world", source_language="en", target_language="zh")
    assert result == "你好，世界。"
    assert len(session.posts) == 1
    post = session.posts[0]
    assert post["url"] == "https://api.deepseek.test/v1/chat/completions"
    assert post["timeout"] == 12.5
    assert post["headers"] == {
        "Authorization": "Bearer sk-test",
        "Content-Type": "application/json",
        "X-Trace": "abc",
    }
    payload = post["json"]
    assert payload["model"] == "deepseek-chat"
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"
    assert "Simplified Chinese" in payload["messages"][0]["content"]
    assert "Final transcript: Hello world" in payload["messages"][1]["content"]
    assert "Provisional translation" not in payload["messages"][1]["content"]
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 321
    assert payload["stream"] is False
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["top_p"] == 0.9
    assert translator.last_usage == usage
    assert translator.last_finish_reason == "stop"
    assert translator.previous_source == "Hello world"
    assert translator.previous_translation == "你好，世界。"
    assert translator._session is session

    translator.close()
    assert session.closed is True
    assert translator._session is None
    translator.close()
    assert session.closed is True


def test_http_endpoint_accepts_base_url_with_chat_completions_already(monkeypatch):
    session = FakeSession(http_json("你好"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(
        make_settings(base_url="https://api.example.test/v1/chat/completions/")
    )
    assert translator.translate("Hello", target_language="zh", is_partial=True) == "你好"
    assert session.posts[0]["url"] == "https://api.example.test/v1/chat/completions"


def test_http_extra_json_is_merged_after_standard_fields(monkeypatch):
    session = FakeSession(http_json("你好"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(
        make_settings(
            extra_json={
                "temperature": 0.9,
                "model": "override-model",
                "thinking": {"type": "disabled"},
            }
        )
    )
    assert translator.translate("Hello", target_language="zh", is_partial=True) == "你好"
    payload = session.posts[0]["json"]
    assert payload["temperature"] == 0.9
    assert payload["model"] == "override-model"
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["stream"] is False
    assert payload["messages"][0]["role"] == "system"


def test_http_extra_headers_are_merged_and_can_override_authorization(monkeypatch):
    session = FakeSession(http_json("你好"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(
        make_settings(extra_headers={"Authorization": "Custom xyz", "X-Custom": "1"})
    )
    assert translator.translate("Hello", target_language="zh", is_partial=True) == "你好"
    headers = session.posts[0]["headers"]
    assert headers["Authorization"] == "Custom xyz"
    assert headers["X-Custom"] == "1"
    assert headers["Content-Type"] == "application/json"


def test_http_default_request_carries_no_provider_specific_fields(monkeypatch):
    session = FakeSession(http_json("你好"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    assert translator.translate("Hello", target_language="zh", is_partial=True) == "你好"
    assert set(session.posts[0]["json"]) == {
        "model",
        "messages",
        "temperature",
        "max_tokens",
        "stream",
    }


@pytest.mark.parametrize(
    ("status", "expected_posts"),
    [
        (400, 1),
        (401, 1),
        (404, 1),
        (408, 2),
        (429, 2),
        (500, 2),
        (502, 2),
        (503, 2),
    ],
)
def test_http_status_retry_policy(monkeypatch, status, expected_posts):
    session = FakeSession(*[FakeResponse(status_code=status, text="upstream error") for _ in range(4)])
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    with pytest.raises(DraftTranslationError, match=f"HTTP {status}"):
        translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert len(session.posts) == expected_posts
    assert translator.previous_source == ""
    assert translator.previous_translation == ""


def test_http_transport_error_is_retried_then_raises(monkeypatch):
    session = FakeSession(ConnectionError("offline-1"), ConnectionError("offline-2"), ConnectionError("offline-3"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    with pytest.raises(DraftTranslationError, match="offline-2"):
        translator.translate("Hello everyone", target_language="zh", is_partial=True)
    assert len(session.posts) == 2
    assert translator.previous_source == ""


def test_http_transport_error_then_success(monkeypatch):
    session = FakeSession(ConnectionError("offline"), http_json("大家好"))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    assert translator.translate("Hello everyone", target_language="zh", is_partial=True) == "大家好"
    assert len(session.posts) == 2
    assert translator.previous_translation == "大家好"
    assert translator.last_rescue_attempted is False


def test_http_non_json_2xx_raises_after_retry_and_preserves_draft(monkeypatch):
    session = FakeSession(
        http_json("大家好"),
        FakeResponse(status_code=200, text="<html>gateway</html>"),
        FakeResponse(status_code=200, text="not json either"),
        http_json("大家好，欢迎来到直播间。"),
    )
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    with pytest.raises(DraftTranslationError, match="non-JSON"):
        translator.translate(
            "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
        )
    assert len(session.posts) == 3  # success + two failed primary attempts
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    assert translator.last_rescue_attempted is False
    result = translator.translate(
        "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
    )
    assert result == "大家好，欢迎来到直播间。"
    assert len(session.posts) == 4
    assert "Provisional translation: 大家好" in session.posts[3]["json"]["messages"][1]["content"]


def test_http_empty_content_retried_then_raises_and_preserves_draft(monkeypatch):
    session = FakeSession(
        http_json("大家好"),
        http_json("   "),
        http_json(""),
        http_json("大家好，欢迎来到直播间。"),
    )
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    with pytest.raises(DraftTranslationError, match="empty translation"):
        translator.translate(
            "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
        )
    assert len(session.posts) == 3
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    result = translator.translate(
        "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
    )
    assert result == "大家好，欢迎来到直播间。"
    assert "Provisional translation: 大家好" in session.posts[3]["json"]["messages"][1]["content"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": "nope"},
        {"choices": [{"message": {"content": ["x"]}}]},
        [1, 2],
        "plain text",
    ],
)
def test_http_unexpected_response_shapes_raise(monkeypatch, body):
    raw = json.dumps(body)
    session = FakeSession(FakeResponse(200, raw), FakeResponse(200, raw))
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    with pytest.raises(DraftTranslationError):
        translator.translate("Hello", target_language="zh", is_partial=True)
    assert len(session.posts) == 2
    assert translator.previous_source == ""
    assert translator.previous_translation == ""


def test_http_finish_reason_length_triggers_rescue_without_previous_state(monkeypatch):
    primary_usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    rescue_usage = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
    session = FakeSession(
        http_json("Hello", finish_reason="length", usage=primary_usage),
        http_json("Hello, welcome to the live stream.", finish_reason="stop", usage=rescue_usage),
    )
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    result = translator.translate(
        "大家好，欢迎来到直播间",
        source_language="zh",
        target_language="en",
        is_partial=False,
    )
    assert result == "Hello, welcome to the live stream."
    assert len(session.posts) == 2
    primary_user = session.posts[0]["json"]["messages"][1]["content"]
    rescue_user = session.posts[1]["json"]["messages"][1]["content"]
    assert "Provisional translation" not in primary_user
    assert "Provisional translation" not in rescue_user
    assert "Final transcript: 大家好，欢迎来到直播间" in primary_user
    assert "Final transcript: 大家好，欢迎来到直播间" in rescue_user
    assert session.posts[1]["json"]["messages"][0] == session.posts[0]["json"]["messages"][0]
    assert translator.last_rescue_attempted is True
    assert translator.last_rescue_error is None
    assert translator.last_usage == rescue_usage  # usage of the most recent response
    assert translator.last_finish_reason == "stop"
    assert translator.previous_source == "大家好，欢迎来到直播间"
    assert translator.previous_translation == "Hello, welcome to the live stream."


def test_http_rescue_failure_returns_primary_and_keeps_last_usage(monkeypatch):
    primary_usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    session = FakeSession(
        http_json("Hello everyone", usage=primary_usage),  # first partial
        http_json("Hello everyone", usage=primary_usage),  # final primary, unchanged
        FakeResponse(503, "rescue unavailable"),
        FakeResponse(503, "rescue unavailable again"),
    )
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    translator.translate(
        "大家好", source_language="zh", target_language="en", is_partial=True
    )
    result = translator.translate(
        "大家好，欢迎来到直播间，今天和大家聊聊天",
        source_language="zh",
        target_language="en",
        is_partial=False,
    )
    assert result == "Hello everyone"
    assert len(session.posts) == 4  # partial + final primary + two failed rescue attempts
    assert "Provisional translation: Hello everyone" in session.posts[1]["json"]["messages"][1]["content"]
    assert "Provisional translation" not in session.posts[2]["json"]["messages"][1]["content"]
    assert translator.last_rescue_attempted is True
    assert isinstance(translator.last_rescue_error, DraftTranslationError)
    assert "503" in str(translator.last_rescue_error)
    assert translator.last_usage == primary_usage
    assert translator.previous_source == "大家好，欢迎来到直播间，今天和大家聊聊天"
    assert translator.previous_translation == "Hello everyone"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"base_url": "  "}, "base_url"),
        ({"api_key": "  "}, "api_key"),
        ({"model": ""}, "model"),
    ],
)
def test_http_missing_configuration_raises_without_network(monkeypatch, overrides, match):
    session = FakeSession()
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings(**overrides))
    with pytest.raises(DraftTranslationError, match=match):
        translator.translate("Hello", target_language="zh", is_partial=True)
    assert session.posts == []
    assert translator.previous_source == ""


def test_default_transport_without_requests_raises_cleanly(monkeypatch):
    monkeypatch.setattr(dt, "requests", None)
    translator = DeepSeekDraftTranslator(make_settings())
    with pytest.raises(DraftTranslationError, match="requests is not installed"):
        translator.translate("Hello", target_language="zh", is_partial=True)
    assert translator.previous_source == ""


def test_http_retry_then_draft_is_sent_on_next_call(monkeypatch):
    """An HTTP failure after a previous success must keep the old draft usable."""

    session = FakeSession(
        http_json("大家好"),
        FakeResponse(500, "temporary outage"),
        FakeResponse(500, "temporary outage"),
        http_json("大家好，欢迎来到直播间。"),
    )
    install_fake_session(monkeypatch, session)
    translator = DeepSeekDraftTranslator(make_settings())
    translator.translate("Hello everyone", target_language="zh", is_partial=True)
    with pytest.raises(DraftTranslationError, match="HTTP 500"):
        translator.translate(
            "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
        )
    assert len(session.posts) == 3
    assert translator.previous_source == "Hello everyone"
    assert translator.previous_translation == "大家好"
    result = translator.translate(
        "Hello everyone, welcome to the stream", target_language="zh", is_partial=False
    )
    assert result == "大家好，欢迎来到直播间。"
    assert len(session.posts) == 4
    assert "Provisional translation: 大家好" in session.posts[3]["json"]["messages"][1]["content"]
    assert session.posts[3]["url"] == "https://api.example.test/v1/chat/completions"
    assert session.posts[3]["headers"]["Authorization"] == "Bearer test-key"


# ---------------------------------------------------------------------------
# Integration with LocalSubtitlePipeline (real caller contract)
# ---------------------------------------------------------------------------


def test_local_subtitle_pipeline_drives_drafts_final_rescue_and_close():
    """A real LocalSubtitlePipeline drives the translator through one row.

    The pipeline calls ``translate(source, source_language=..., target_language=...,
    is_partial=not final, context_pairs=context)`` from its worker thread and
    ``close()`` when the row is done. This test pins that call contract end to end.
    """

    completion = ThreadSafeScriptedCompletion(
        "大家好",  # partial revision 1
        "大家好，欢迎",  # partial revision 2 (draft used)
        "大家好，欢迎",  # final primary: unchanged although the source grew
        "大家好，欢迎今天来到直播间。",  # rescue without draft, extends the primary
    )
    translators = []

    def factory():
        translator = DeepSeekDraftTranslator(make_settings(), completion)
        translators.append(translator)
        return translator

    lock = threading.Lock()
    updates, finals, errors = [], [], []

    def publish(payload):
        with lock:
            updates.append(payload)

    def on_final(payload):
        with lock:
            finals.append(payload)

    def on_error(error):
        with lock:
            errors.append(error)

    def rows():
        with lock:
            return [
                row for update in updates for row in update.get("local_segments", [])
            ]

    def wait_until(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        assert predicate(), "timed out waiting for pipeline translation"

    pipeline = LocalSubtitlePipeline(factory, publish, on_final, on_error)
    try:
        pipeline.update("Hello everyone", False, "en", "zh")
        wait_until(lambda: any(row["translation"] == "大家好" for row in rows()))

        pipeline.update("Hello everyone welcome", False, "en", "zh")
        wait_until(lambda: any(row["translation"] == "大家好，欢迎" for row in rows()))

        pipeline.update("Hello everyone welcome to the stream today", True, "en", "zh")
        wait_until(lambda: len(finals) == 1)

        with lock:
            assert errors == []
            final = finals[0]
            assert final["source"] == "Hello everyone welcome to the stream today"
            assert final["translation"] == "大家好，欢迎今天来到直播间。"
        assert len(completion.calls) == 4
        first_user = user_text(completion.calls[0][0])
        second_user = user_text(completion.calls[1][0])
        third_user = user_text(completion.calls[2][0])
        rescue_user = user_text(completion.calls[3][0])
        assert "Partial transcript (unfinished): Hello everyone" in first_user
        assert "Provisional translation" not in first_user
        assert "Partial transcript (unfinished): Hello everyone welcome" in second_user
        assert "Provisional translation: 大家好" in second_user
        assert "Final transcript: Hello everyone welcome to the stream today" in third_user
        assert "Provisional translation: 大家好，欢迎" in third_user
        assert "Final transcript: Hello everyone welcome to the stream today" in rescue_user
        assert "Provisional translation" not in rescue_user
        assert len(translators) == 1
        assert translators[0].previous_translation == "大家好，欢迎今天来到直播间。"
        assert translators[0].last_rescue_attempted is True
    finally:
        pipeline.close()
    assert not errors
