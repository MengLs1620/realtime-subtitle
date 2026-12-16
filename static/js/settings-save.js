(function (root) {
    'use strict';

    function create(options = {}) {
        const runtime = options.runtime;
        const setup = options.setup;
        if (!runtime) throw new TypeError('SettingsSave.create requires SettingsRuntime');
        if (!setup) throw new TypeError('SettingsSave.create requires SettingsSetup');
        const policy = options.policy || root.SettingsPolicy || null;
        const t = typeof options.t === 'function' ? options.t : (key) => key;
        const localizeBackendMessage = typeof options.localizeBackendMessage === 'function'
            ? options.localizeBackendMessage
            : (message) => String(message || '');
        const getDraft = typeof options.getDraft === 'function' ? options.getDraft : () => ({});
        const getState = typeof options.getState === 'function' ? options.getState : () => ({});
        const loadProviderSettings = options.loadProviderSettings || (() => ({}));
        const saveProviderSettings = options.saveProviderSettings || (() => {});
        const loadServerSettings = options.loadServerSettings || (() => ({}));
        const saveServerSettings = options.saveServerSettings || (() => {});
        const ensureHostedVersionAllowed = options.ensureHostedVersionAllowed || (async () => true);
        const actions = options.actions || {};

        function state() {
            const value = getState();
            return value && typeof value === 'object' ? value : {};
        }

        function call(name, ...args) {
            return typeof actions[name] === 'function' ? actions[name](...args) : undefined;
        }

        function setSaving(saving) {
            call('setSaving', !!saving);
        }

        function setError(message) {
            call('setError', message || '');
        }

        function normalizeQwenConfig(raw) {
            if (policy && typeof policy.normalizeQwenConfig === 'function') {
                return policy.normalizeQwenConfig(raw);
            }
            const source = raw && typeof raw === 'object' ? raw : {};
            const region = String(source.region || '').trim().toLowerCase() === 'ap-southeast-1'
                ? 'ap-southeast-1'
                : 'cn-beijing';
            return {
                workspaceId: String(source.workspaceId ?? source.workspace_id ?? '').trim(),
                region,
                deepseekApiKey: String(source.deepseekApiKey ?? source.deepseek_api_key ?? '').trim(),
                deepseekModel: String(source.deepseekModel ?? source.deepseek_model ?? '').trim()
                    || 'deepseek-flash',
                deepseekBaseUrl: String(source.deepseekBaseUrl ?? source.deepseek_base_url ?? '')
                    .trim().replace(/\/+$/, '') || 'https://api.deepseek.com',
                language: String(source.language ?? '').trim().toLowerCase() || 'auto',
                model: String(source.model ?? '').trim() || 'qwen3-asr-flash-realtime',
            };
        }

        function qwenBackendErrorKey(message) {
            if (message === 'QWEN_WORKSPACE_REQUIRED') return 'qwen_workspace_required';
            if (message === 'DEEPSEEK_KEY_REQUIRED') return 'qwen_deepseek_key_required';
            return '';
        }

        async function handleSubmit(event) {
            if (event) event.preventDefault();
            runtime.applyBundledCjkFontDraft();
            const draft = getDraft() || {};
            const provider = draft.provider || 'soniox';
            const region = draft.region || null;
            // Qwen is direct-only: it never uses the hosted relay.
            const mode = provider === 'qwen' ? 'direct' : (draft.mode === 'relay' ? 'relay' : 'direct');
            const settings = loadProviderSettings();
            const previousProviderKey = settings.keys && settings.keys[provider]
                ? String(settings.keys[provider])
                : '';
            const previousQwenConfig = settings.qwenConfig && typeof settings.qwenConfig === 'object'
                ? { ...settings.qwenConfig }
                : null;
            let qwenConfig = null;
            if (provider === 'qwen') {
                qwenConfig = normalizeQwenConfig(draft.qwenConfig || settings.qwenConfig);
                settings.qwenConfig = { ...qwenConfig };
            }
            settings.providerOverride = provider;
            if (provider === 'local' && draft.localConfig) {
                settings.localConfig = { ...(settings.localConfig || {}), ...draft.localConfig };
            }
            if (region) settings.sonioxRegion = region;
            // Picking the newest model saves nothing, so the user keeps
            // following the newest one when a later version adds another.
            const model = draft.model || null;
            if (model) {
                const models = { ...(settings.models || {}) };
                if (draft.modelIsLatest) delete models[provider];
                else models[provider] = model;
                settings.models = models;
            }
            settings.keys = settings.keys || {};
            runtime.writeProviderSettingsDraft(settings, provider);

            if (mode === 'relay') {
                const allowed = await ensureHostedVersionAllowed({ candidateMode: 'relay' });
                if (!allowed) {
                    call('refreshProviderFields', provider);
                    return { status: 'version_blocked', mode, provider };
                }
            }

            let effectiveLocalConfig = draft.localConfig ? { ...draft.localConfig } : null;
            const localBackend = String(
                (effectiveLocalConfig && effectiveLocalConfig.backend)
                || (settings.localConfig && settings.localConfig.backend)
                || 'local',
            ).toLowerCase();
            if (provider === 'local' && localBackend !== 'remote'
                && typeof actions.confirmLocalProvider === 'function') {
                const confirmResult = await actions.confirmLocalProvider();
                if (!confirmResult || !confirmResult.ok) {
                    return { status: 'local_models_cancelled', mode, provider };
                }
                if (confirmResult.remoteServerUrl) {
                    effectiveLocalConfig = {
                        ...(effectiveLocalConfig || {}),
                        backend: 'remote',
                        server_url: confirmResult.remoteServerUrl,
                    };
                    settings.localConfig = {
                        ...(settings.localConfig || {}),
                        ...effectiveLocalConfig,
                    };
                    call('applyRemoteServerSelection', {
                        serverUrl: confirmResult.remoteServerUrl,
                        remoteStatus: confirmResult.remoteStatus || null,
                    });
                } else {
                    call('refreshLocalInferenceStatus');
                }
            }

            const server = loadServerSettings();
            server.mode = mode;
            server.modeChosen = true;
            saveServerSettings(server);

            const runtimeResult = await runtime.applyRuntimeControlSettings();
            if (!runtimeResult.ok) {
                setError(runtimeResult.message || t('backend_segment_mode_disabled'));
                return { status: 'runtime_error', mode, provider };
            }

            if (mode === 'relay') {
                return saveRelay({
                    provider, region, model, settings, server, localConfig: effectiveLocalConfig,
                });
            }
            return saveDirect({
                provider,
                region,
                model,
                settings,
                previousProviderKey,
                apiKey: String(draft.apiKey || '').trim(),
                localConfig: effectiveLocalConfig,
                qwenConfig,
                previousQwenConfig,
            });
        }

        async function saveRelay({ provider, region, model = null, settings, server, localConfig = null }) {
            if (!server.token) {
                saveProviderSettings(settings);
                call('hideSettingsPanel');
                call('openLogin', { forced: false });
                return { status: 'login_required', mode: 'relay', provider };
            }

            setSaving(true);
            setError('');
            const microphoneResult = await runtime.saveMicrophoneDeviceSelection();
            if (!microphoneResult.ok) {
                setSaving(false);
                setError(microphoneResult.message || t('validation_error'));
                return { status: 'microphone_error', mode: 'relay', provider };
            }

            saveProviderSettings(settings);
            // Local settings (backend, devices) apply only through a setup push.
            if (provider !== 'local' && !setup.relayNeedsSetup({ provider, token: server.token, model })) {
                setSaving(false);
                call('finishHotSettingsSave');
                return { status: 'hot_saved', mode: 'relay', provider };
            }

            const result = await setup.push(provider, null, {
                silent: false,
                mode: 'relay',
                token: server.token,
                region,
                model,
                ...(provider === 'local' && localConfig ? { localConfig } : {}),
            });
            setSaving(false);
            if (!result.ok) {
                const message = result.data && result.data.message;
                const fallbackKey = provider === 'local' ? 'local_model_missing' : 'validation_api_key';
                setError(localizeBackendMessage(message || t(fallbackKey)));
                return { status: 'setup_error', mode: 'relay', provider };
            }
            if (result.data && result.data.setup_required) {
                call('hideSettingsPanel');
                call('openLogin', { forced: true });
                return { status: 'login_required', mode: 'relay', provider, forced: true };
            }
            call('hideSettingsPanel');
            call('clearSubtitleState');
            return { status: 'saved', mode: 'relay', provider };
        }

        async function saveDirect({
            provider,
            region,
            model = null,
            settings,
            previousProviderKey,
            apiKey,
            localConfig,
            qwenConfig = null,
            previousQwenConfig = null,
        }) {
            if (apiKey) {
                settings.keys[provider] = apiKey;
            } else {
                delete settings.keys[provider];
            }
            const hasOverride = !!settings.keys[provider];
            const envKeyPresent = state().envKeyPresent || {};
            if (provider !== 'local' && !hasOverride && !envKeyPresent[provider]) {
                setError(t('api_key_required'));
                return { status: 'api_key_required', mode: 'direct', provider };
            }

            if (provider === 'qwen') {
                const config = qwenConfig || normalizeQwenConfig(settings.qwenConfig);
                if (!config.workspaceId) {
                    setError(t('qwen_workspace_required'));
                    return { status: 'qwen_workspace_required', mode: 'direct', provider };
                }
                const backendQwen = state().backendQwenConfig || {};
                if (!config.deepseekApiKey && !backendQwen.deepseek_key_present) {
                    setError(t('qwen_deepseek_key_required'));
                    return { status: 'qwen_deepseek_key_required', mode: 'direct', provider };
                }
            }

            saveProviderSettings(settings);
            setSaving(true);
            setError('');
            const microphoneResult = await runtime.saveMicrophoneDeviceSelection();
            if (!microphoneResult.ok) {
                setSaving(false);
                setError(microphoneResult.message || t('validation_error'));
                return { status: 'microphone_error', mode: 'direct', provider };
            }

            const apiKeyToPush = settings.keys[provider] || null;
            if (provider === 'local') {
                const result = await setup.push('local', null, {
                    silent: false,
                    mode: 'direct',
                    localConfig,
                });
                setSaving(false);
                if (!result.ok) {
                    const message = result.data && result.data.message;
                    setError(localizeBackendMessage(message || t('local_model_missing')));
                    return { status: 'setup_error', mode: 'direct', provider };
                }
                call('hideSettingsPanel');
                call('clearSubtitleState');
                return { status: 'saved', mode: 'direct', provider };
            }
            if (!setup.directNeedsSetup({
                provider,
                region,
                model,
                apiKeyToPush,
                previousKey: previousProviderKey,
                ...(provider === 'qwen' ? { qwenConfig, previousQwenConfig } : {}),
            })) {
                setSaving(false);
                call('finishHotSettingsSave');
                return { status: 'hot_saved', mode: 'direct', provider };
            }

            const result = await setup.push(provider, apiKeyToPush, {
                silent: false,
                region,
                model,
                mode: 'direct',
                ...(provider === 'qwen' ? { qwenConfig } : {}),
            });
            setSaving(false);
            if (!result.ok) {
                const message = result.data && result.data.message;
                const qwenKey = provider === 'qwen' ? qwenBackendErrorKey(message) : '';
                setError(qwenKey
                    ? t(qwenKey)
                    : localizeBackendMessage(message || t('validation_api_key')));
                return { status: 'setup_error', mode: 'direct', provider };
            }
            if (result.data && result.data.setup_required) {
                setError(t('setup_required_hint'));
                call('populateSettingsForm');
                return { status: 'setup_required', mode: 'direct', provider };
            }
            call('hideSettingsPanel');
            call('clearSubtitleState');
            return { status: 'saved', mode: 'direct', provider };
        }

        return {
            handleSubmit,
            saveDirect,
            saveRelay,
        };
    }

    const api = { create };
    root.SettingsSave = api;
    if (typeof module !== 'undefined') module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
