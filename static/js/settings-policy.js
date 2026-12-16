(function (root) {
    'use strict';

    const SONIOX_REGIONS = Object.freeze(['us', 'eu', 'jp']);
    // Providers whose recognition model the user can pick.
    const MODEL_PROVIDERS = Object.freeze(['soniox', 'gemini']);
    // Qwen realtime ASR + DeepSeek draft translation: direct-only provider.
    const QWEN_REGIONS = Object.freeze(['cn-beijing', 'ap-southeast-1']);
    const QWEN_DEFAULT_REGION = 'cn-beijing';
    const QWEN_DEFAULT_MODEL = 'qwen3-asr-flash-realtime';
    const QWEN_DEFAULT_DEEPSEEK_MODEL = 'deepseek-flash';
    const QWEN_DEFAULT_DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
    // Qwen3-ASR-Flash-Realtime accepts one source language per session.
    // Keep 日语/韩语/英语 near the front for the VRChat use case; the rest are
    // the full official list documented for session.input_audio_transcription.language.
    const QWEN_REALTIME_LANGUAGE_CODES = Object.freeze([
        'ja', 'ko', 'en', 'zh', 'yue', 'de', 'fr', 'es', 'ru', 'pt', 'it', 'ar',
        'hi', 'th', 'vi', 'id', 'tr', 'uk', 'pl', 'cs', 'da', 'fil', 'fi', 'is',
        'ms', 'no', 'sv',
    ]);
    const QWEN_DEFAULT_LANGUAGE = 'auto';

    function providerModelInfo(providerModels, provider) {
        const info = providerModels && typeof providerModels === 'object'
            ? providerModels[provider]
            : null;
        return info && typeof info === 'object' ? info : null;
    }

    function providerModelOptions(providerModels, provider) {
        const info = providerModelInfo(providerModels, provider);
        return info && Array.isArray(info.options)
            ? info.options.filter((option) => option && typeof option.id === 'string' && option.id)
            : [];
    }

    function backendProviderModel(providerModels, provider) {
        const info = providerModelInfo(providerModels, provider);
        return info && typeof info.current === 'string' ? info.current : null;
    }

    // The model saved for `provider`, if the user picked one and the backend
    // still offers it. No saved pick means "follow the newest model".
    function savedProviderModel(providerSettings, provider, providerModels = null) {
        const models = providerSettings && providerSettings.models;
        const saved = models && typeof models === 'object' ? models[provider] : null;
        if (typeof saved !== 'string' || !saved) return null;
        if (providerModels) {
            const options = providerModelOptions(providerModels, provider);
            if (options.length && !options.some((option) => option.id === saved)) return null;
        }
        return saved;
    }

    function latestProviderModel(providerModels, provider) {
        const options = providerModelOptions(providerModels, provider);
        const latest = options.find((option) => option.latest) || options[0];
        return latest ? latest.id : null;
    }

    function hasExplicitConnectionMode(settings) {
        if (!settings || typeof settings !== 'object') {
            return false;
        }
        if (settings.modeChosen === true) {
            return true;
        }
        // Preserve the legacy migration rules from app.js: direct mode was an
        // explicit choice even before modeChosen existed, as was a logged-in
        // relay mode with a saved token.
        if (settings.mode === 'direct') {
            return true;
        }
        return settings.mode === 'relay' && !!settings.token;
    }

    function resolveConnectionMode({ relayAvailable, serverSettings, providerSettings } = {}) {
        // Qwen is direct-only: it never signs in to the hosted relay.
        if (providerSettings && providerSettings.providerOverride === 'qwen') {
            return 'direct';
        }
        if (!relayAvailable) {
            return 'direct';
        }
        const settings = serverSettings || {};
        if (
            (settings.mode === 'relay' || settings.mode === 'direct')
            && hasExplicitConnectionMode(settings)
        ) {
            return settings.mode;
        }
        return null;
    }

    function normalizeSonioxRegion(region, supportedRegions = SONIOX_REGIONS) {
        const normalized = String(region || '').trim().toLowerCase();
        return supportedRegions.includes(normalized) ? normalized : 'us';
    }

    function normalizeQwenRegion(region) {
        const normalized = String(region || '').trim().toLowerCase();
        return QWEN_REGIONS.includes(normalized) ? normalized : QWEN_DEFAULT_REGION;
    }

    function normalizeQwenLanguage(language) {
        const normalized = String(language || '').trim().toLowerCase();
        return QWEN_REALTIME_LANGUAGE_CODES.includes(normalized)
            ? normalized
            : QWEN_DEFAULT_LANGUAGE;
    }

    function normalizeQwenDeepseekBaseUrl(value) {
        const raw = String(value || '').trim().replace(/\/+$/, '');
        return raw || QWEN_DEFAULT_DEEPSEEK_BASE_URL;
    }

    // The shared LLM default used to be an OpenRouter model slug. Never let
    // that inherited value reach the official DeepSeek endpoint: its model
    // IDs (deepseek-flash, deepseek-v4-pro, ...) have no "/" or ":".
    function normalizeQwenDeepseekModel(model, baseUrl) {
        const raw = String(model === undefined || model === null ? '' : model).trim();
        if (!raw) return QWEN_DEFAULT_DEEPSEEK_MODEL;
        const official = /^https?:\/\/api\.deepseek\.com(?::\d+)?(?:\/|$)/i.test(
            normalizeQwenDeepseekBaseUrl(baseUrl),
        );
        if (official && /[\/:]/.test(raw)) return QWEN_DEFAULT_DEEPSEEK_MODEL;
        return raw;
    }

    // Persisted shape (providerSettings.qwenConfig). Accepts the backend's
    // snake_case names too so one normalizer covers saved, backend and draft
    // values. The DeepSeek key is separate from keys.qwen (DashScope key).
    function normalizeQwenConfig(config) {
        const source = config && typeof config === 'object' ? config : {};
        const pick = (camel, snake) => {
            const value = source[camel] !== undefined ? source[camel] : source[snake];
            return value === undefined || value === null ? '' : String(value).trim();
        };
        const deepseekBaseUrl = normalizeQwenDeepseekBaseUrl(pick('deepseekBaseUrl', 'deepseek_base_url'));
        return {
            workspaceId: pick('workspaceId', 'workspace_id'),
            region: normalizeQwenRegion(pick('region', 'region')),
            deepseekApiKey: pick('deepseekApiKey', 'deepseek_api_key'),
            deepseekModel: normalizeQwenDeepseekModel(
                pick('deepseekModel', 'deepseek_model'), deepseekBaseUrl,
            ),
            deepseekBaseUrl,
            language: normalizeQwenLanguage(pick('language', 'language')),
            model: pick('model', 'model') || QWEN_DEFAULT_MODEL,
        };
    }

    // Saved local values win over the environment defaults reported by
    // /ui-config; the backend never sends the DeepSeek secret to the browser.
    function resolveQwenConfig(savedConfig, backendQwenConfig = null) {
        const saved = savedConfig && typeof savedConfig === 'object' ? savedConfig : {};
        const backend = backendQwenConfig && typeof backendQwenConfig === 'object'
            ? backendQwenConfig
            : {};
        const pick = (camel, snake) => {
            const local = saved[camel] !== undefined ? saved[camel] : saved[snake];
            if (local !== undefined && local !== null && String(local).trim() !== '') {
                return String(local).trim();
            }
            const remote = backend[snake] !== undefined ? backend[snake] : backend[camel];
            if (remote !== undefined && remote !== null && String(remote).trim() !== '') {
                return String(remote).trim();
            }
            return '';
        };
        const apiKey = saved.deepseekApiKey !== undefined
            ? saved.deepseekApiKey
            : saved.deepseek_api_key;
        const deepseekBaseUrl = normalizeQwenDeepseekBaseUrl(pick('deepseekBaseUrl', 'deepseek_base_url'));
        return {
            workspaceId: pick('workspaceId', 'workspace_id'),
            region: normalizeQwenRegion(pick('region', 'region')),
            deepseekApiKey: apiKey === undefined || apiKey === null ? '' : String(apiKey).trim(),
            deepseekModel: normalizeQwenDeepseekModel(
                pick('deepseekModel', 'deepseek_model'), deepseekBaseUrl,
            ),
            deepseekBaseUrl,
            language: normalizeQwenLanguage(pick('language', 'language')),
            model: pick('model', 'model') || QWEN_DEFAULT_MODEL,
        };
    }

    function buildQwenSetupConfig(config) {
        const normalized = normalizeQwenConfig(config);
        return {
            workspace_id: normalized.workspaceId,
            region: normalized.region,
            model: normalized.model,
            deepseek_api_key: normalized.deepseekApiKey,
            deepseek_model: normalized.deepseekModel,
            deepseek_base_url: normalized.deepseekBaseUrl,
            language: normalized.language,
        };
    }

    // Whether the saved DeepSeek/workspace settings still have to be pushed.
    // The backend only reports whether *some* DeepSeek key is present, so a
    // changed saved key always needs a push; an unchanged saved key does not.
    function qwenConfigNeedsSetup({
        qwenConfig = null,
        previousQwenConfig = null,
        backendQwenConfig = null,
    } = {}) {
        const backend = backendQwenConfig && typeof backendQwenConfig === 'object'
            ? backendQwenConfig
            : null;
        if (!backend) return true;
        const saved = qwenConfig && typeof qwenConfig === 'object' ? qwenConfig : {};
        const desired = normalizeQwenConfig(saved);
        if (desired.workspaceId !== String(backend.workspace_id || '').trim()) return true;
        if (desired.region !== normalizeQwenRegion(backend.region)) return true;
        // Language is a later addition: an older saved config without this
        // key should inherit an environment-provided QWEN_REALTIME_LANGUAGE
        // instead of silently overwriting it with "auto". Once the UI saves a
        // choice it is explicit and is compared normally.
        const desiredLanguage = Object.prototype.hasOwnProperty.call(saved, 'language')
            ? desired.language
            : normalizeQwenLanguage(backend.language);
        if (desiredLanguage !== normalizeQwenLanguage(backend.language)) return true;
        const backendDeepseekModel = String(backend.deepseek_model || '').trim()
            || QWEN_DEFAULT_DEEPSEEK_MODEL;
        if (desired.deepseekModel !== backendDeepseekModel) return true;
        if (desired.deepseekBaseUrl !== normalizeQwenDeepseekBaseUrl(backend.deepseek_base_url)) {
            return true;
        }
        if (desired.deepseekApiKey) {
            const previous = previousQwenConfig ? normalizeQwenConfig(previousQwenConfig) : null;
            if (!previous || previous.deepseekApiKey !== desired.deepseekApiKey) return true;
            if (backend.deepseek_key_present !== true) return true;
        }
        return false;
    }

    function buildSetupBody(provider, apiKey, {
        region = null,
        mode = null,
        token = null,
        sleepOnSilence = null,
        localConfig = null,
        model = null,
        qwenConfig = null,
    } = {}) {
        const body = { provider };
        if (mode) {
            body.mode = mode;
        }
        if (mode === 'relay') {
            if (token) {
                body.token = token;
            }
        } else if (apiKey) {
            body.api_key = apiKey;
        }
        if (provider === 'soniox' && region) {
            body.soniox_region = region;
        }
        if (model && MODEL_PROVIDERS.includes(provider)) {
            body.model = model;
        }
        if (provider === 'local' && localConfig && typeof localConfig === 'object') {
            body.local_config = localConfig;
        }
        if (provider === 'qwen') {
            // Qwen is direct-only: never forward relay credentials, and always
            // send the full Qwen/DeepSeek settings block.
            body.mode = 'direct';
            delete body.token;
            if (apiKey) body.api_key = apiKey;
            body.qwen_config = buildQwenSetupConfig(qwenConfig);
        }
        if (typeof sleepOnSilence === 'boolean') {
            body.sleep_on_silence = sleepOnSilence;
        }
        return body;
    }

    function directSettingsNeedSetup({
        provider,
        region,
        apiKeyToPush,
        previousKey,
        translationProvider,
        backendMode,
        backendSonioxCustomUrl,
        backendSonioxRegion,
        backendKeySource,
        setupRequired,
        model = null,
        providerModels = null,
        qwenConfig = null,
        previousQwenConfig = null,
        backendQwenConfig = null,
    } = {}) {
        const desiredKeySource = apiKeyToPush ? 'localstorage' : 'env';
        const keyChanged = String(previousKey || '') !== String(apiKeyToPush || '');
        const providerMismatch = provider !== translationProvider;
        const modeMismatch = backendMode !== 'direct';
        const regionMismatch = !backendSonioxCustomUrl
            && provider === 'soniox'
            && region
            && normalizeSonioxRegion(region) !== backendSonioxRegion;
        const keySourceMismatch = backendKeySource !== desiredKeySource;
        const modelMismatch = !!model && model !== backendProviderModel(providerModels, provider);
        const qwenMismatch = provider === 'qwen' && qwenConfigNeedsSetup({
            qwenConfig,
            previousQwenConfig,
            backendQwenConfig,
        });

        return !!(
            setupRequired
            || providerMismatch
            || modeMismatch
            || regionMismatch
            || keyChanged
            || keySourceMismatch
            || modelMismatch
            || qwenMismatch
        );
    }

    function relaySettingsNeedSetup({
        provider,
        token,
        translationProvider,
        backendMode,
        backendLoggedIn,
        setupRequired,
        model = null,
        providerModels = null,
    } = {}) {
        const providerMismatch = provider !== translationProvider;
        const modeMismatch = backendMode !== 'relay';
        const needsLoginPush = !!token && !backendLoggedIn;
        const modelMismatch = !!model && model !== backendProviderModel(providerModels, provider);

        return !!(setupRequired || providerMismatch || modeMismatch || needsLoginPush || modelMismatch);
    }

    // Return the exact pushSetup invocation needed by syncProviderFromStorage,
    // or null when the current backend already matches persisted preferences.
    function buildProviderSyncPlan({
        lockManualControls,
        providerSettings,
        translationProvider,
        backendSonioxCustomUrl,
        backendSonioxRegion,
        connectionMode,
        serverSettings,
        backendMode,
        backendLoggedIn,
        backendKeySource,
        pushedOverrideBootId,
        backendBootId,
        providerModels = null,
        backendQwenConfig = null,
    } = {}) {
        if (lockManualControls) {
            return null;
        }

        const settings = providerSettings || {};
        const desiredProvider = settings.providerOverride || translationProvider || 'soniox';
        if (desiredProvider === 'qwen') {
            // Qwen is direct-only, and its DeepSeek key / workspace / region
            // are runtime state on the backend (the DeepSeek key never touches
            // .env). Restore the whole saved block once per backend boot.
            if (backendBootId && pushedOverrideBootId === backendBootId) {
                return null;
            }
            return {
                provider: 'qwen',
                apiKey: (settings.keys && settings.keys.qwen) || null,
                options: {
                    silent: true,
                    mode: 'direct',
                    region: null,
                    qwenConfig: resolveQwenConfig(settings.qwenConfig, backendQwenConfig),
                },
            };
        }
        const desiredRegion = backendSonioxCustomUrl
            ? null
            : normalizeSonioxRegion(settings.sonioxRegion || backendSonioxRegion || 'us');
        const providerMismatch = settings.providerOverride
            && desiredProvider !== translationProvider;
        const desiredModel = savedProviderModel(settings, desiredProvider, providerModels);
        const modelMismatch = !!desiredModel
            && desiredModel !== backendProviderModel(providerModels, desiredProvider);

        if (connectionMode === 'relay') {
            const server = serverSettings || {};
            const token = server.token || '';
            if (!token) {
                return null;
            }
            const modeMismatch = backendMode !== 'relay';
            const needTokenPush = token && !backendLoggedIn;
            const needLocalPush = desiredProvider === 'local' && settings.localConfig;
            if (!providerMismatch && !modeMismatch && !needTokenPush && !needLocalPush && !modelMismatch) {
                return null;
            }
            if (pushedOverrideBootId === backendBootId) {
                return null;
            }
            return {
                provider: desiredProvider,
                apiKey: null,
                options: {
                    silent: true,
                    mode: 'relay',
                    token,
                    region: desiredRegion,
                    ...(desiredModel ? { model: desiredModel } : {}),
                    ...(needLocalPush ? { localConfig: settings.localConfig } : {}),
                },
            };
        }

        if (connectionMode === 'direct') {
            const overrideKey = settings.keys && settings.keys[desiredProvider];
            const needKeyPush = overrideKey && backendKeySource !== 'localstorage';
            const regionMismatch = !backendSonioxCustomUrl
                && desiredProvider === 'soniox'
                && settings.sonioxRegion
                && desiredRegion !== backendSonioxRegion;
            const modeMismatch = backendMode !== 'direct';
            const needLocalPush = desiredProvider === 'local' && settings.localConfig;
            if (!providerMismatch && !needKeyPush && !regionMismatch && !modeMismatch && !needLocalPush
                && !modelMismatch) {
                return null;
            }
            if (pushedOverrideBootId === backendBootId) {
                return null;
            }
            return {
                provider: desiredProvider,
                apiKey: overrideKey || null,
                options: {
                    silent: true,
                    mode: 'direct',
                    region: desiredRegion,
                    ...(desiredModel ? { model: desiredModel } : {}),
                    ...(desiredProvider === 'local' && settings.localConfig
                        ? { localConfig: settings.localConfig } : {}),
                },
            };
        }

        return null;
    }

    function resolveForceOpenAction({
        lockManualControls,
        connectionMode,
        serverSettings,
        setupRequired,
    } = {}) {
        if (lockManualControls) {
            return null;
        }
        if (connectionMode === 'relay') {
            const hasToken = !!(serverSettings && serverSettings.token);
            return (!hasToken || setupRequired) ? 'login' : null;
        }
        if (connectionMode === 'direct' && setupRequired) {
            return 'settings';
        }
        return null;
    }

    function shouldPreopenHostedLogin({
        lockManualControls,
        relayAvailable,
        relayServerUrl,
        serverSettings,
        providerSettings,
    } = {}) {
        if (lockManualControls || !relayAvailable || !relayServerUrl) {
            return false;
        }
        // Qwen is direct-only: never push the user into hosted login for it.
        if (providerSettings && providerSettings.providerOverride === 'qwen') {
            return false;
        }
        const server = serverSettings || {};
        if (server.token) {
            return false;
        }
        if (server.mode === 'direct' && hasExplicitConnectionMode(server)) {
            return false;
        }
        return server.mode === 'relay' || !hasExplicitConnectionMode(server);
    }

    const api = {
        SONIOX_REGIONS,
        MODEL_PROVIDERS,
        QWEN_REGIONS,
        QWEN_DEFAULT_REGION,
        QWEN_DEFAULT_MODEL,
        QWEN_DEFAULT_DEEPSEEK_MODEL,
        QWEN_DEFAULT_DEEPSEEK_BASE_URL,
        providerModelOptions,
        backendProviderModel,
        savedProviderModel,
        latestProviderModel,
        hasExplicitConnectionMode,
        resolveConnectionMode,
        normalizeSonioxRegion,
        normalizeQwenRegion,
        normalizeQwenLanguage,
        normalizeQwenDeepseekBaseUrl,
        normalizeQwenDeepseekModel,
        normalizeQwenConfig,
        resolveQwenConfig,
        buildQwenSetupConfig,
        qwenConfigNeedsSetup,
        buildSetupBody,
        directSettingsNeedSetup,
        relaySettingsNeedSetup,
        buildProviderSyncPlan,
        resolveForceOpenAction,
        shouldPreopenHostedLogin,
        QWEN_REALTIME_LANGUAGE_CODES,
        QWEN_DEFAULT_LANGUAGE,
    };

    root.SettingsPolicy = api;
    if (typeof module !== 'undefined') module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
