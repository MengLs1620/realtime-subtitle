# Qwen + DeepSeek feature — verification record

Date: 2026-12-15 (Asia/Shanghai). Working copy: `E:\DSH TEST\realtime-subtitle-qwen`, local branch `feature/qwen-deepseek-streaming` based on `825c4657ec4d53b153b281a2cecf662fa8d5fa44`.

## What was verified

- Python 3.12.14 in the workspace `.venv` (PyInstaller, pytest, runtime dependencies installed inside the workspace).
- New backend tests: `tests/test_qwen_realtime_client.py` (76), `tests/test_llm_draft_translate.py` (142), `tests/test_qwen_session.py` (9), `tests/test_qwen_web_setup.py` (7) — **234 passed** in total.
- Full backend suite: **1716 passed, 2 skipped, 8 failed**. The same 8 failures reproduce on an unmodified archive of the base commit in `git archive HEAD` (Linux-only path/encoding and platform-mocked tests; see list below). They are not caused by this feature.
- Full frontend suite with the workspace Node 24 binary on PATH: **100 test files / 1088 tests passed**.
- `node scripts/check-i18n.js`: passed — 7 languages, 603 keys each.
- `python server.py --help`: provider choices include `qwen`.
- Local loopback websocket self-check of the real client transport (by qwen-client agent, no external API): handshake, base64 audio frames, partial/final events, finish/finished and clean shutdown passed.
- Edge headless static-layout check at 350 px (by frontend agent): four provider choices in 2×2 layout and Qwen section fit without overflow.
- Final Windows build: `dist/RealtimeSubtitle.exe`, version 5.6.2, 88 MB, built 2026-12-16 23:32 (+08:00) with the recognition-language option.
  - SHA-256 `d2ebea10b3c1a7fcfca9850722418e0de53a8d615f6727ba371282816edb00e2`
  - `RealtimeSubtitle.exe --help` exposes `--provider {soniox,gemini,local,qwen}`.
  - Inspected the built archive: `static/index.html` contains `qwenSection` and `providerQwen`; `static/i18n.js` contains `qwen_workspace_id`; `PYZ` contains `realtime_subtitle.sessions.qwen_session`, `qwen_realtime_client`, `realtime_subtitle.llm.draft_translate`, and `websockets.asyncio.client`.

## Known pre-existing failures (also fail on unmodified HEAD)

- `tests/test_local_model_download.py::test_linux_runtime_downloads_official_tarball`
- `tests/test_timed_notifications.py::test_separate_app_processes_share_one_cooldown_slot`
- `tests/test_vr_overlay.py::test_config_frame_switches_mode_and_persists`
- `tests/test_vr_overlay.py::test_scroll_events_push_the_grabbed_panel[down-up]`
- `tests/test_vr_overlay.py::test_scroll_events_push_the_grabbed_panel[grip_down-grip_up]`
- `tests/test_vr_overlay.py::test_horizontal_scroll_scales_the_grabbed_panel[down-up]`
- `tests/test_vr_overlay.py::test_horizontal_scroll_scales_the_grabbed_panel[grip_down-grip_up]`
- `tests/test_window_audio_linux.py::test_process_recorder_linux_reads_parec_stream`

The one frontend failure seen when Node is not on PATH is the existing `.githooks/pre-commit` integration test (`exec: node: not found`). Putting the workspace Node directory on PATH makes all 1088 frontend tests pass.

## 5.6.1 hotfix (real user test on 2026-12-16)

- User reported speech recognition worked but no translation showed, plus flashing errors.
- Inspected the running app via its local `/ui-config`: `translation_ui_mode=accurate` and Qwen ASR was active, but `qwen_config.deepseek_model` was the inherited old generic default `openai/gpt-oss-120b:google-vertex` while `deepseek_base_url` was `https://api.deepseek.com`. DeepSeek therefore rejects every draft as an invalid model.
- The UI was also in display mode `original` ("仅显示原文"), which hides translations by design.
- Fix: backend `/ui-config` no longer advertises the generic OpenRouter slug for the DeepSeek route; pushed/configured settings are sanitized on the backend too; frontend normalization migrates already-saved bad preferences to `deepseek-flash`; custom non-DeepSeek gateways keep their own slug.
- Regression coverage added on backend config/payload and frontend settings policy. Version bumped to 5.6.1 and executable rebuilt.

## User live verification (2026-12-16)

- After replacing the old executable with v5.6.1 and correcting the inherited DeepSeek model default, the user ran it with their own API keys and reported: **“这版暂时没问题”**.
- This is the user's live confirmation of basic recognition/translation/display behavior. It is not a controlled benchmark: no latency, accuracy rate, long-run stability, or cost measurements were collected by the assistant.

## 5.6.2 recognition-language option (2026-12-16)

- Qwen settings now expose **Recognition language** with default `auto`, followed by the 27 official realtime ASR language codes (Japanese and Korean first).
- `qwen_config.language` is saved, restored, validated and sanitized server-side. `auto` maps to omitting `session.input_audio_transcription.language`; a fixed code (for example `ja`/`ko`) is passed to the Qwen realtime client. Saving a changed language rebuilds the session; no restart is needed.
- Older saved configs without a language inherit an environment-provided `QWEN_REALTIME_LANGUAGE` rather than overwriting it with auto. Environment variable also remains an alternative to the UI.
- Backend tests cover config normalization, round-trip, rejection of unsupported codes, `/ui-config` payload and client handoff; frontend tests cover picker options, auto default, saved Japanese, body/restore with language and env fallback.
- Built executable v5.6.2 was smoke-tested in an isolated profile (no user config/keys): `/ui-config` returned `language: "auto"` and the embedded frontend contains the new recognition-language picker. Real recognition-quality tests are still the user's to run.

## 5.6.3 main-window recognition-language selector (2026-12-18)

- Added a Qwen-only **识别语言 / Recognition language** button (`#qwenLanguageButton`, `audio-lines` icon) to the main window's right-side control bar, directly above the translation-language button. It uses the same pattern: icon → popover → select → Apply/Cancel, with the existing 28 choices (Auto detect + 27 fixed codes). It is hidden for other providers, when manual controls are locked, when setup is required, or in offline mode.
- New endpoint `POST /qwen-language` accepts `{"language": "ja" | "auto" | ...}`, validates it with the same server-side allowlist, and updates only `QWEN_REALTIME_LANGUAGE`. It rebuilds the active Qwen session through `ProviderManager.apply_provider("qwen", qwen_config={"language": ...})` and preserves the paused state. Workspace, DashScope key, DeepSeek key/model/base URL and other settings are not resent or changed. Invalid codes return 400; non-Qwen providers return 400; locked controls and non-loopback requests return 403.
- The main-window choice is persisted to the same `providerSettings.qwenConfig.language` used by the Qwen settings form, so the settings picker and the sidebar selector stay in sync and a cold start restores the choice. The settings-form field remains available.
- Frontend: new `static/js/recognition-language-ui.js` (audio-lines sprite symbol in `static/icons/lucide-sprite.svg`), wiring in `static/app.js`, markup/styles in `static/index.html` / `static/styles.css`. Reused existing i18n keys, so `check-i18n` still reports 7 languages / 603 keys.
- Tests: Qwen-related backend files **242 passed** (the 8 new endpoint tests are in `tests/test_qwen_web_setup.py`); full backend **1724 passed, 2 skipped, 8 failed** — the same eight pre-existing environment failures listed above (the 1716→1724 increase is exactly the 8 new tests). Full frontend **102 files / 1096 tests passed** (new `recognition-language-ui.test.js` 5 tests, `qwen-recognition-language-page.test.js` 3 tests).
- Visual check at 350×600 (Edge via Playwright): right-sidebar waveform button is visible next to the translation-language button; hover tooltip reads “识别语言”; popover reads “识别语言 / 自动检测 / hint / 取消 / 应用”; the native-style menu lists 28 options in the right order (Auto, Japanese, Korean, English, Chinese, Cantonese, German, …); selecting Japanese and clicking 应用 closes the popover.
- Live exe check with dummy keys and `QWEN_REALTIME_URL=ws://127.0.0.1:1` (closed local port; no real Qwen or DeepSeek request): `/ui-config` returned version 5.6.3, provider qwen, `setup_required: false`, language `auto`; Playwright opened the real exe UI at 350×600, clicked the real sidebar button, selected Japanese, applied it, and then `/ui-config` returned `language: "ja"`, localStorage had `qwenConfig.language: "ja"`, reopening the popover showed “Japanese - 日本語”, and there were no page errors. The expected local connection-refused toast (from the dummy URL) appeared; no real API was called.
- Isolated no-key smoke of the built exe: `/ui-config` returned `client_version: 5.6.3`, provider qwen, language auto, `setup_required: true`; the served index contained `qwenLanguageButton` and `recognition-language-ui.js`; the route was present; `POST /qwen-language {"language":"ja"}` returned 200 and changed the next `/ui-config` to `ja`; an unknown code returned 400; `auto` restored auto.
- Final Windows build: `dist/RealtimeSubtitle.exe`, version 5.6.3 (FileVersion/ProductVersion), 91,705,212 bytes, built 2026-12-18 03:15:44 (+08:00).
  - SHA-256 `f5090ca4e2b2a44c1220e567e7f6db8f7924c4f52bffbb0d2f36f01af2ca4c69`
  - Archive listing confirms `static/js/recognition-language-ui.js`, updated `static/app.js`, `static/index.html`, and `static/icons/lucide-sprite.svg` are embedded.

## Not verified (must be tested with the user's own keys)

- **No real Qwen or DeepSeek API call was made** in this task; keys were not requested or read. The implemented URL, headers, session.update and event handling follow the official docs checked 2026-12-15 and the author's Yakutan reference, but live account permissions, billing, region/WorkspaceId, rate limits and exact server responses remain to be confirmed on first run.
- The sidebar selector was exercised against the real backend/session rebuild path using dummy keys and a closed localhost WebSocket URL. Switching language against a **real working Qwen stream** (and hearing the resulting recognition change) remains for the user's own live test.
- No real microphone/system-audio capture was run through the new provider (audio-device access intentionally untouched).
- No real VRChat session was run; translation latency under VRChat noise, draft churn, and cost per hour are not measured.
- No live browser click-through against the running backend was done. UI was exercised via jsdom tests, static Edge preview, and backend contract tests; the next step is opening the built app and entering the two API keys/Workspace ID in Settings.
- The built executable is unsigned; Windows SmartScreen may warn as with any unsigned local build. Do not distribute binaries/keys publicly.
