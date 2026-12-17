"""Settings API contract for the pure-cloud qwen provider (no network)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import realtime_subtitle.web.web_server as web_server
import realtime_subtitle.core.config as config


def _instance():
    instance = web_server.WebServer.__new__(web_server.WebServer)
    instance.provider_manager = SimpleNamespace(
        provider="soniox",
        mode="direct",
        relay_token="",
        boot_id="boot-test",
        setup_required=False,
        translation_mode="one_way",
        apply_provider=AsyncMock(return_value={
            "started": True, "setup_required": False, "error": None, "downgraded_two_way": False,
        }),
    )
    return instance


def _request(payload):
    return SimpleNamespace(remote="127.0.0.1", json=AsyncMock(return_value=payload))


def test_qwen_setup_rejects_missing_workspace(monkeypatch):
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", False)
    monkeypatch.setattr(web_server, "web", SimpleNamespace(json_response=lambda data, status=200: (data, status)))
    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "")
    instance = _instance()
    data, status = asyncio.run(instance.setup_handler(_request({
        "provider": "qwen", "mode": "direct", "api_key": "dash-test",
        "qwen_config": {"workspace_id": "", "deepseek_api_key": "ds-test"},
    })))
    assert status == 400
    assert data["message"] == "QWEN_WORKSPACE_REQUIRED"
    instance.provider_manager.apply_provider.assert_not_awaited()


def test_qwen_setup_rejects_missing_deepseek_key(monkeypatch):
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", False)
    monkeypatch.setattr(web_server, "web", SimpleNamespace(json_response=lambda data, status=200: (data, status)))
    monkeypatch.setattr(config, "_LLM_API_KEYS", [])
    instance = _instance()
    data, status = asyncio.run(instance.setup_handler(_request({
        "provider": "qwen", "mode": "direct", "api_key": "dash-test",
        "qwen_config": {"workspace_id": "ws-1", "deepseek_api_key": ""},
    })))
    assert status == 400
    assert data["message"] == "DEEPSEEK_KEY_REQUIRED"
    instance.provider_manager.apply_provider.assert_not_awaited()


def test_qwen_setup_forces_direct_and_forwards_qwen_config(monkeypatch):
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", False)
    monkeypatch.setattr(web_server, "web", SimpleNamespace(json_response=lambda data, status=200: (data, status)))
    qcfg = {
        "workspace_id": "ws-1",
        "region": "ap-southeast-1",
        "model": "qwen3-asr-flash-realtime",
        "deepseek_api_key": "ds-test",
        "deepseek_model": "deepseek-flash",
        "deepseek_base_url": "https://api.deepseek.com",
        "language": "ja",
    }
    instance = _instance()
    data, status = asyncio.run(instance.setup_handler(_request({
        "provider": "qwen", "mode": "relay", "api_key": "dash-test", "qwen_config": qcfg,
    })))
    assert status == 200 and data["status"] == "ok"
    call = instance.provider_manager.apply_provider.await_args
    assert call.args[0] == "qwen"
    assert call.kwargs["mode"] == "direct"
    assert call.kwargs["api_key"] == "dash-test"
    assert call.kwargs["qwen_config"] == qcfg


def test_qwen_setup_rejects_unknown_recognition_language(monkeypatch):
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", False)
    monkeypatch.setattr(web_server, "web", SimpleNamespace(json_response=lambda data, status=200: (data, status)))
    instance = _instance()
    data, status = asyncio.run(instance.setup_handler(_request({
        "provider": "qwen", "mode": "direct", "api_key": "dash-test",
        "qwen_config": {
            "workspace_id": "ws-1", "deepseek_api_key": "ds-test", "language": "xx-bad",
        },
    })))
    assert status == 400
    assert "Unsupported Qwen realtime ASR language" in data["message"]
    instance.provider_manager.apply_provider.assert_not_awaited()


def test_qwen_config_payload_has_no_secret_material(monkeypatch):
    monkeypatch.setattr(config, "QWEN_REALTIME_WORKSPACE_ID", "ws-1")
    monkeypatch.setattr(config, "QWEN_REALTIME_REGION", "cn-beijing")
    monkeypatch.setattr(config, "QWEN_REALTIME_MODEL", "qwen3-asr-flash-realtime")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(config, "LLM_MODEL", "deepseek-flash")
    monkeypatch.setattr(config, "LLM_API_KEY", "top-secret-value")
    monkeypatch.setattr(config, "_LLM_API_KEYS", ["top-secret-value"])
    monkeypatch.setattr(config, "QWEN_REALTIME_LANGUAGE", "ja")
    payload = web_server.WebServer._qwen_config_payload()
    assert payload["workspace_id"] == "ws-1"
    assert payload["language"] == "ja"
    assert payload["deepseek_key_present"] is True
    assert "top-secret-value" not in repr(payload)
    assert "deepseek_api_key" not in payload


def test_qwen_config_payload_repairs_inherited_openrouter_default(monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(config, "LLM_MODEL", "openai/gpt-oss-120b:google-vertex")
    payload = web_server.WebServer._qwen_config_payload()
    assert payload["deepseek_model"] == "deepseek-flash"
    assert payload["deepseek_base_url"] == "https://api.deepseek.com"

    monkeypatch.setattr(config, "QWEN_REALTIME_LANGUAGE", None)
    assert web_server.WebServer._qwen_config_payload()["language"] == "auto"


def test_qwen_translation_mode_cross_provider_sets_only_streaming_or_off(monkeypatch):
    monkeypatch.setattr(config, "TRANSLATION_PROVIDER", "soniox")
    monkeypatch.setattr(web_server, "web", SimpleNamespace(json_response=lambda data, status=200: (data, status)))
    instance = _instance()
    instance.session = SimpleNamespace()
    instance.offline_mode = False
    for sent, expected in (("hybrid", "accurate"), ("fast", "accurate"), ("off", "off"), ("accurate", "accurate")):
        data, status = asyncio.run(instance.translation_mode_set_handler(_request({
            "provider": "qwen", "mode": sent,
        })))
        assert status == 200 and data["mode"] == expected
        assert instance.provider_manager.ui_translation_mode == expected


def _qwen_language_instance(monkeypatch, *, paused=False):
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", False)
    monkeypatch.setattr(
        web_server, "web",
        SimpleNamespace(json_response=lambda data, status=200: (data, status)),
    )
    monkeypatch.setattr(config, "TRANSLATION_PROVIDER", "qwen")
    instance = _instance()
    instance.session = SimpleNamespace(is_paused=paused)
    instance.provider_manager.apply_provider = AsyncMock(return_value={
        "started": not paused, "setup_required": False, "error": None,
        "downgraded_two_way": False,
    })
    return instance


def test_qwen_language_endpoint_reconnects_with_only_the_new_language(monkeypatch):
    instance = _qwen_language_instance(monkeypatch)
    data, status = asyncio.run(instance.qwen_language_set_handler(_request({"language": "ja"})))
    assert status == 200
    assert data["status"] == "ok"
    assert data["language"] == "ja"
    assert data["started"] is True
    assert data["paused"] is False
    instance.provider_manager.apply_provider.assert_awaited_once_with(
        "qwen", qwen_config={"language": "ja"}, start_paused=False,
    )


@pytest.mark.parametrize("payload", [{"language": "auto"}, {"language": ""}, {}])
def test_qwen_language_endpoint_maps_empty_or_auto_to_auto(monkeypatch, payload):
    instance = _qwen_language_instance(monkeypatch)
    data, status = asyncio.run(instance.qwen_language_set_handler(_request(payload)))
    assert status == 200
    assert data["language"] == "auto"
    assert instance.provider_manager.apply_provider.await_args.kwargs["qwen_config"] == {
        "language": "auto",
    }


def test_qwen_language_endpoint_preserves_a_paused_session(monkeypatch):
    instance = _qwen_language_instance(monkeypatch, paused=True)
    data, status = asyncio.run(instance.qwen_language_set_handler(_request({"language": "ko"})))
    assert status == 200
    assert data["paused"] is True
    assert data["started"] is False
    instance.provider_manager.apply_provider.assert_awaited_once_with(
        "qwen", qwen_config={"language": "ko"}, start_paused=True,
    )


def test_qwen_language_endpoint_rejects_unknown_language_without_reconnecting(monkeypatch):
    instance = _qwen_language_instance(monkeypatch)
    data, status = asyncio.run(instance.qwen_language_set_handler(_request({"language": "xx-bad"})))
    assert status == 400
    assert "Unsupported Qwen realtime ASR language" in data["message"]
    instance.provider_manager.apply_provider.assert_not_awaited()


def test_qwen_language_endpoint_requires_the_qwen_provider(monkeypatch):
    instance = _qwen_language_instance(monkeypatch)
    monkeypatch.setattr(config, "TRANSLATION_PROVIDER", "soniox")
    data, status = asyncio.run(instance.qwen_language_set_handler(_request({"language": "ja"})))
    assert status == 400
    assert data["message"] == "Qwen recognition is not active"
    instance.provider_manager.apply_provider.assert_not_awaited()


def test_qwen_language_endpoint_honours_locked_manual_controls(monkeypatch):
    instance = _qwen_language_instance(monkeypatch)
    monkeypatch.setattr(web_server, "LOCK_MANUAL_CONTROLS", True)
    data, status = asyncio.run(instance.qwen_language_set_handler(_request({"language": "ja"})))
    assert status == 403
    instance.provider_manager.apply_provider.assert_not_awaited()
