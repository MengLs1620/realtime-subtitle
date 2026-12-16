const SettingsPolicy = require('../../static/js/settings-policy');

const {
    hasExplicitConnectionMode,
    resolveConnectionMode,
    normalizeSonioxRegion,
    buildSetupBody,
    directSettingsNeedSetup,
    relaySettingsNeedSetup,
    buildProviderSyncPlan,
    resolveForceOpenAction,
    shouldPreopenHostedLogin,
} = SettingsPolicy;

const PROVIDER_MODELS = {
    soniox: {
        current: 'stt-rt-v6',
        options: [
            { id: 'stt-rt-v6', label: 'Soniox STT v6', latest: true },
            { id: 'stt-rt-v5', label: 'Soniox STT v5', latest: false },
        ],
    },
    gemini: {
        current: 'gemini-4-live-translate',
        options: [
            { id: 'gemini-4-live-translate', label: 'Gemini 4 Live Translate', latest: true },
            { id: 'gemini-3.5-live-translate-preview', label: 'Gemini 3.5 Live Translate', latest: false },
        ],
    },
};

describe('SettingsPolicy recognition models', () => {
    it('adds the model to the setup body only for providers that have models', () => {
        expect(SettingsPolicy.buildSetupBody('gemini', null, { model: 'gemini-4-live-translate' }))
            .toMatchObject({ provider: 'gemini', model: 'gemini-4-live-translate' });
        expect(SettingsPolicy.buildSetupBody('local', null, { model: 'stt-rt-v6' }))
            .not.toHaveProperty('model');
        expect(SettingsPolicy.buildSetupBody('soniox', 'key', {})).not.toHaveProperty('model');
    });

    it('ignores a saved model the backend no longer offers', () => {
        const settings = { models: { soniox: 'stt-rt-v4', gemini: 'gemini-3.5-live-translate-preview' } };
        expect(SettingsPolicy.savedProviderModel(settings, 'soniox', PROVIDER_MODELS)).toBeNull();
        expect(SettingsPolicy.savedProviderModel(settings, 'gemini', PROVIDER_MODELS))
            .toBe('gemini-3.5-live-translate-preview');
        expect(SettingsPolicy.latestProviderModel(PROVIDER_MODELS, 'gemini')).toBe('gemini-4-live-translate');
    });

    it('restores a saved older model at startup and leaves the newest default alone', () => {
        const base = {
            translationProvider: 'soniox',
            connectionMode: 'direct',
            backendMode: 'direct',
            backendKeySource: 'env',
            backendSonioxRegion: 'us',
            providerModels: PROVIDER_MODELS,
            backendBootId: 'boot-1',
        };
        expect(SettingsPolicy.buildProviderSyncPlan({
            ...base, providerSettings: { providerOverride: 'soniox' },
        })).toBeNull();
        expect(SettingsPolicy.buildProviderSyncPlan({
            ...base, providerSettings: { providerOverride: 'soniox', models: { soniox: 'stt-rt-v5' } },
        })).toMatchObject({ provider: 'soniox', options: { mode: 'direct', model: 'stt-rt-v5' } });
        expect(SettingsPolicy.buildProviderSyncPlan({
            ...base,
            connectionMode: 'relay',
            backendMode: 'relay',
            backendLoggedIn: true,
            serverSettings: { token: 'ss_token' },
            providerSettings: { providerOverride: 'soniox', models: { soniox: 'stt-rt-v5' } },
        })).toMatchObject({ provider: 'soniox', options: { mode: 'relay', model: 'stt-rt-v5' } });
    });

    it('needs a setup push when the chosen model differs from the running one', () => {
        const direct = {
            provider: 'soniox', region: 'us', apiKeyToPush: null, previousKey: '',
            translationProvider: 'soniox', backendMode: 'direct', backendSonioxRegion: 'us',
            backendKeySource: 'env', providerModels: PROVIDER_MODELS,
        };
        expect(SettingsPolicy.directSettingsNeedSetup({ ...direct, model: 'stt-rt-v6' })).toBe(false);
        expect(SettingsPolicy.directSettingsNeedSetup({ ...direct, model: 'stt-rt-v5' })).toBe(true);
        const relay = {
            provider: 'gemini', token: 't', translationProvider: 'gemini', backendMode: 'relay',
            backendLoggedIn: true, providerModels: PROVIDER_MODELS,
        };
        expect(SettingsPolicy.relaySettingsNeedSetup({ ...relay, model: 'gemini-4-live-translate' })).toBe(false);
        expect(SettingsPolicy.relaySettingsNeedSetup({ ...relay, model: 'gemini-3.5-live-translate-preview' }))
            .toBe(true);
    });
});

describe('settings policy connection mode', () => {
    it.each([
        ['missing settings', null, false],
        ['modeChosen true', { mode: null, modeChosen: true }, true],
        ['legacy direct', { mode: 'direct', modeChosen: false }, true],
        ['legacy logged-in relay', { mode: 'relay', token: 'saved' }, true],
        ['implicit relay', { mode: 'relay', modeChosen: false, token: '' }, false],
        ['unrelated token', { mode: null, token: 'saved' }, false],
    ])('%s explicit=%s', (_label, settings, expected) => {
        expect(hasExplicitConnectionMode(settings)).toBe(expected);
    });

    it.each([
        ['relay unavailable', false, { mode: null }, 'direct'],
        ['explicit relay', true, { mode: 'relay', modeChosen: true }, 'relay'],
        ['legacy relay token', true, { mode: 'relay', token: 'saved' }, 'relay'],
        ['explicit direct', true, { mode: 'direct' }, 'direct'],
        ['implicit relay', true, { mode: 'relay' }, null],
        ['invalid chosen mode', true, { mode: 'other', modeChosen: true }, null],
    ])('%s resolves to %s', (_label, relayAvailable, serverSettings, expected) => {
        expect(resolveConnectionMode({ relayAvailable, serverSettings })).toBe(expected);
    });
});

describe('settings policy setup payload', () => {
    it.each([
        ['provider only', ['soniox', null, {}], { provider: 'soniox' }],
        ['direct key and region', ['soniox', 'key', { mode: 'direct', region: 'eu' }], {
            provider: 'soniox', mode: 'direct', api_key: 'key', soniox_region: 'eu',
        }],
        ['relay token excludes provider key', ['soniox', 'key', { mode: 'relay', token: 'token', region: 'jp' }], {
            provider: 'soniox', mode: 'relay', token: 'token', soniox_region: 'jp',
        }],
        ['relay without token', ['soniox', 'key', { mode: 'relay' }], {
            provider: 'soniox', mode: 'relay',
        }],
        ['non-Soniox region ignored', ['gemini', 'key', { mode: 'direct', region: 'eu' }], {
            provider: 'gemini', mode: 'direct', api_key: 'key',
        }],
        ['key without explicit mode', ['gemini', 'key', {}], {
            provider: 'gemini', api_key: 'key',
        }],
        ['automatic sleep preference', ['gemini', 'key', { sleepOnSilence: false }], {
            provider: 'gemini', api_key: 'key', sleep_on_silence: false,
        }],
        ['local device allocation', ['local', null, {
            mode: 'direct',
            localConfig: {
                asr_device: 'vulkan:0', encoder_device: 'gpu', translation_device: 'cpu',
            },
        }], {
            provider: 'local', mode: 'direct',
            local_config: {
                asr_device: 'vulkan:0', encoder_device: 'gpu', translation_device: 'cpu',
            },
        }],
    ])('%s', (_label, args, expected) => {
        expect(buildSetupBody(...args)).toEqual(expected);
    });

    it.each([
        ['us', 'us'],
        [' EU ', 'eu'],
        ['JP', 'jp'],
        ['', 'us'],
        [null, 'us'],
        ['invalid', 'us'],
    ])('normalizes region %j to %s', (input, expected) => {
        expect(normalizeSonioxRegion(input)).toBe(expected);
    });
});

describe('settings policy save decisions', () => {
    const directBaseline = {
        provider: 'soniox',
        region: 'us',
        apiKeyToPush: null,
        previousKey: '',
        translationProvider: 'soniox',
        backendMode: 'direct',
        backendSonioxCustomUrl: false,
        backendSonioxRegion: 'us',
        backendKeySource: 'env',
        setupRequired: false,
    };

    it.each([
        ['already synchronized', {}, false],
        ['backend requests setup', { setupRequired: true }, true],
        ['provider changed', { provider: 'gemini' }, true],
        ['mode changed', { backendMode: 'relay' }, true],
        ['region changed', { region: 'eu' }, true],
        ['key changed', { apiKeyToPush: 'new-key', previousKey: 'old-key', backendKeySource: 'localstorage' }, true],
        ['key source changed', { apiKeyToPush: 'same', previousKey: 'same' }, true],
        ['region case only', { region: ' US ' }, false],
        ['custom endpoint pins region', { region: 'eu', backendSonioxCustomUrl: true }, false],
        ['Gemini ignores region', { provider: 'gemini', translationProvider: 'gemini', region: 'eu' }, false],
        ['empty region is ignored', { region: '' }, false],
    ])('direct: %s', (_label, patch, expected) => {
        expect(directSettingsNeedSetup({ ...directBaseline, ...patch })).toBe(expected);
    });

    const relayBaseline = {
        provider: 'soniox',
        token: 'token',
        translationProvider: 'soniox',
        backendMode: 'relay',
        backendLoggedIn: true,
        setupRequired: false,
    };

    it.each([
        ['already synchronized', {}, false],
        ['backend requests setup', { setupRequired: true }, true],
        ['provider changed', { provider: 'gemini' }, true],
        ['mode changed', { backendMode: 'direct' }, true],
        ['token must be pushed', { backendLoggedIn: false }, true],
        ['missing token does not itself require setup', { token: '', backendLoggedIn: false }, false],
    ])('relay: %s', (_label, patch, expected) => {
        expect(relaySettingsNeedSetup({ ...relayBaseline, ...patch })).toBe(expected);
    });
});

describe('settings policy provider synchronization', () => {
    it('restores saved remote inference config once per backend boot', () => {
        const localConfig = { backend: 'remote', server_url: 'ws://127.0.0.1:18775' };
        const state = { translationProvider: 'local', connectionMode: 'direct', backendMode: 'direct',
            providerSettings: { providerOverride: 'local', keys: {}, localConfig },
            backendBootId: 'new-boot', pushedOverrideBootId: 'old-boot' };
        expect(buildProviderSyncPlan(state)).toMatchObject({ provider: 'local', options: { localConfig } });
        expect(buildProviderSyncPlan({ ...state, pushedOverrideBootId: 'new-boot' })).toBeNull();
    });

    it('restores local recognition in hosted mode with its config and the account token', () => {
        const localConfig = { backend: 'local', asr_device: 'auto' };
        const state = { translationProvider: 'local', connectionMode: 'relay', backendMode: 'relay',
            backendLoggedIn: true, serverSettings: { token: 'ss_saved' },
            providerSettings: { providerOverride: 'local', keys: {}, localConfig },
            backendBootId: 'new-boot', pushedOverrideBootId: 'old-boot' };
        expect(buildProviderSyncPlan(state)).toMatchObject({
            provider: 'local',
            options: { mode: 'relay', token: 'ss_saved', localConfig },
        });
        expect(buildProviderSyncPlan({ ...state, pushedOverrideBootId: 'new-boot' })).toBeNull();
    });
    const directBaseline = {
        lockManualControls: false,
        providerSettings: { providerOverride: null, keys: {} },
        translationProvider: 'soniox',
        backendSonioxCustomUrl: false,
        backendSonioxRegion: 'us',
        connectionMode: 'direct',
        serverSettings: {},
        backendMode: 'direct',
        backendLoggedIn: false,
        backendKeySource: 'env',
        pushedOverrideBootId: null,
        backendBootId: 'boot-1',
    };

    it.each([
        ['manual controls locked', { lockManualControls: true }],
        ['connection undecided', { connectionMode: null }],
        ['direct already synchronized', {}],
        ['same boot already pushed', {
            backendMode: 'relay', pushedOverrideBootId: 'boot-1', backendBootId: 'boot-1',
        }],
        ['relay without token', {
            connectionMode: 'relay', backendMode: 'direct', serverSettings: { token: '' },
        }],
        ['relay already synchronized', {
            connectionMode: 'relay', backendMode: 'relay', backendLoggedIn: true,
            serverSettings: { token: 'token' },
        }],
    ])('%s produces no push', (_label, patch) => {
        expect(buildProviderSyncPlan({ ...directBaseline, ...patch })).toBeNull();
    });

    it('builds a relay push for a provider mismatch', () => {
        expect(buildProviderSyncPlan({
            ...directBaseline,
            providerSettings: { providerOverride: 'gemini', keys: {}, sonioxRegion: 'jp' },
            connectionMode: 'relay',
            backendMode: 'relay',
            backendLoggedIn: true,
            serverSettings: { token: 'relay-token' },
        })).toEqual({
            provider: 'gemini',
            apiKey: null,
            options: {
                silent: true, mode: 'relay', token: 'relay-token', region: 'jp',
            },
        });
    });

    it.each([
        ['override key source', {
            providerSettings: { providerOverride: null, keys: { soniox: 'local-key' } },
        }, {
            provider: 'soniox', apiKey: 'local-key',
            options: { silent: true, mode: 'direct', region: 'us' },
        }],
        ['saved region', {
            providerSettings: { providerOverride: null, keys: {}, sonioxRegion: 'EU' },
        }, {
            provider: 'soniox', apiKey: null,
            options: { silent: true, mode: 'direct', region: 'eu' },
        }],
        ['custom endpoint with provider mismatch', {
            providerSettings: { providerOverride: 'gemini', keys: {} },
            backendSonioxCustomUrl: true,
        }, {
            provider: 'gemini', apiKey: null,
            options: { silent: true, mode: 'direct', region: null },
        }],
    ])('builds a direct push for %s', (_label, patch, expected) => {
        expect(buildProviderSyncPlan({ ...directBaseline, ...patch })).toEqual(expected);
    });
});

describe('settings policy forced and preopened panels', () => {
    it.each([
        ['locked controls', { lockManualControls: true, connectionMode: 'relay' }, null],
        ['relay without token', { connectionMode: 'relay', serverSettings: {} }, 'login'],
        ['relay requiring setup', {
            connectionMode: 'relay', serverSettings: { token: 'token' }, setupRequired: true,
        }, 'login'],
        ['relay ready', {
            connectionMode: 'relay', serverSettings: { token: 'token' }, setupRequired: false,
        }, null],
        ['direct requiring setup', { connectionMode: 'direct', setupRequired: true }, 'settings'],
        ['direct ready', { connectionMode: 'direct', setupRequired: false }, null],
        ['undecided', { connectionMode: null, setupRequired: true }, null],
    ])('force-open: %s', (_label, input, expected) => {
        expect(resolveForceOpenAction(input)).toBe(expected);
    });

    it.each([
        ['first launch', {}, true],
        ['explicit relay without token', { serverSettings: { mode: 'relay', modeChosen: true } }, true],
        ['manual controls locked', { lockManualControls: true }, false],
        ['relay unavailable', { relayAvailable: false }, false],
        ['server URL missing', { relayServerUrl: '' }, false],
        ['already logged in', { serverSettings: { mode: 'relay', token: 'token' } }, false],
        ['explicit direct', { serverSettings: { mode: 'direct' } }, false],
        ['chosen invalid mode', { serverSettings: { mode: null, modeChosen: true } }, false],
    ])('preopen: %s', (_label, patch, expected) => {
        const input = {
            lockManualControls: false,
            relayAvailable: true,
            relayServerUrl: 'https://relay.example',
            serverSettings: { mode: null, modeChosen: false },
            ...patch,
        };
        expect(shouldPreopenHostedLogin(input)).toBe(expected);
    });
});

describe('settings policy exports', () => {
    it('publishes immutable current Soniox regions', () => {
        expect(SettingsPolicy.SONIOX_REGIONS).toEqual(['us', 'eu', 'jp']);
        expect(Object.isFrozen(SettingsPolicy.SONIOX_REGIONS)).toBe(true);
    });
});

describe('settings policy qwen provider', () => {
    const savedQwen = {
        workspaceId: 'ws-saved',
        region: 'ap-southeast-1',
        deepseekApiKey: 'ds-saved',
        deepseekModel: 'deepseek-chat',
        deepseekBaseUrl: 'https://ds.example/v1',
        language: 'auto',
        model: 'qwen3-asr-flash-realtime',
    };
    const backendQwen = {
        workspace_id: 'ws-env',
        region: 'cn-beijing',
        model: 'qwen3-asr-flash-realtime',
        deepseek_model: 'deepseek-flash',
        deepseek_base_url: 'https://api.deepseek.com',
        language: 'auto',
        deepseek_key_present: true,
    };
    const matchingBackend = {
        ...backendQwen,
        workspace_id: 'ws-saved',
        region: 'ap-southeast-1',
        deepseek_model: 'deepseek-chat',
        deepseek_base_url: 'https://ds.example/v1',
    };

    it('builds a direct-only qwen setup body with the full qwen_config block', () => {
        expect(SettingsPolicy.buildSetupBody('qwen', 'dash-key', {
            mode: 'relay',
            token: 'must-not-leak',
            region: 'eu',
            model: 'ignored-model',
            qwenConfig: savedQwen,
        })).toEqual({
            provider: 'qwen',
            mode: 'direct',
            api_key: 'dash-key',
            qwen_config: {
                workspace_id: 'ws-saved',
                region: 'ap-southeast-1',
                model: 'qwen3-asr-flash-realtime',
                deepseek_api_key: 'ds-saved',
                deepseek_model: 'deepseek-chat',
                deepseek_base_url: 'https://ds.example/v1',
                language: 'auto',
            },
        });
        expect(SettingsPolicy.buildSetupBody('qwen', null, {})).toEqual({
            provider: 'qwen',
            mode: 'direct',
            qwen_config: {
                workspace_id: '',
                region: 'cn-beijing',
                model: 'qwen3-asr-flash-realtime',
                deepseek_api_key: '',
                deepseek_model: 'deepseek-flash',
                deepseek_base_url: 'https://api.deepseek.com',
                language: 'auto',
            },
        });
    });

    it('resolves saved qwen values over backend env defaults and fills the gaps', () => {
        expect(SettingsPolicy.resolveQwenConfig(savedQwen, backendQwen)).toEqual(savedQwen);
        expect(SettingsPolicy.resolveQwenConfig({ workspaceId: 'ws-saved' }, backendQwen)).toEqual({
            workspaceId: 'ws-saved',
            region: 'cn-beijing',
            deepseekApiKey: '',
            deepseekModel: 'deepseek-flash',
            deepseekBaseUrl: 'https://api.deepseek.com',
            language: 'auto',
            model: 'qwen3-asr-flash-realtime',
        });
        // Normalizes a trailing slash and never takes a secret from the backend.
        expect(SettingsPolicy.resolveQwenConfig(
            { deepseekBaseUrl: 'https://ds.example/v1/' },
            { ...backendQwen, deepseek_api_key: 'must-not-be-read' },
        )).toMatchObject({ deepseekBaseUrl: 'https://ds.example/v1', deepseekApiKey: '' });
    });

    it('decides when qwen settings need a setup push', () => {
        const { qwenConfigNeedsSetup } = SettingsPolicy;
        expect(qwenConfigNeedsSetup({
            qwenConfig: savedQwen,
            previousQwenConfig: savedQwen,
            backendQwenConfig: matchingBackend,
        })).toBe(false);
        expect(qwenConfigNeedsSetup({
            qwenConfig: { ...savedQwen, workspaceId: 'ws-other' },
            previousQwenConfig: savedQwen,
            backendQwenConfig: matchingBackend,
        })).toBe(true);
        expect(qwenConfigNeedsSetup({
            qwenConfig: { ...savedQwen, deepseekApiKey: 'ds-new' },
            previousQwenConfig: savedQwen,
            backendQwenConfig: matchingBackend,
        })).toBe(true);
        expect(qwenConfigNeedsSetup({
            qwenConfig: savedQwen,
            previousQwenConfig: null,
            backendQwenConfig: matchingBackend,
        })).toBe(true);
        expect(qwenConfigNeedsSetup({
            qwenConfig: savedQwen,
            previousQwenConfig: savedQwen,
            backendQwenConfig: { ...matchingBackend, deepseek_key_present: false },
        })).toBe(true);
        expect(qwenConfigNeedsSetup({
            qwenConfig: savedQwen,
            previousQwenConfig: savedQwen,
            backendQwenConfig: null,
        })).toBe(true);
    });

    it('makes direct setup decisions from the qwen settings and saved key', () => {
        const direct = {
            provider: 'qwen',
            apiKeyToPush: 'dash-key',
            previousKey: 'dash-key',
            translationProvider: 'qwen',
            backendMode: 'direct',
            backendKeySource: 'localstorage',
            backendQwenConfig: matchingBackend,
            qwenConfig: savedQwen,
            previousQwenConfig: savedQwen,
        };
        expect(directSettingsNeedSetup(direct)).toBe(false);
        expect(directSettingsNeedSetup({
            ...direct, qwenConfig: { ...savedQwen, workspaceId: 'ws-other' },
        })).toBe(true);
        expect(directSettingsNeedSetup({
            ...direct, qwenConfig: { ...savedQwen, deepseekApiKey: 'ds-new' },
        })).toBe(true);
        expect(directSettingsNeedSetup({
            ...direct, qwenConfig: { ...savedQwen, deepseekModel: 'deepseek-flash' },
        })).toBe(true);
        expect(directSettingsNeedSetup({
            ...direct, qwenConfig: { ...savedQwen, language: 'ja' },
        })).toBe(true);
    });

    it('normalizes the Qwen recognition language and preserves a fixed single choice', () => {
        expect(SettingsPolicy.QWEN_DEFAULT_LANGUAGE).toBe('auto');
        expect(SettingsPolicy.normalizeQwenLanguage('')).toBe('auto');
        expect(SettingsPolicy.normalizeQwenLanguage('auto')).toBe('auto');
        expect(SettingsPolicy.normalizeQwenLanguage('JA')).toBe('ja');
        expect(SettingsPolicy.normalizeQwenLanguage('ko')).toBe('ko');
        expect(SettingsPolicy.normalizeQwenLanguage('yue')).toBe('yue');
        expect(SettingsPolicy.normalizeQwenLanguage('not-a-language')).toBe('auto');
        expect(SettingsPolicy.QWEN_REALTIME_LANGUAGE_CODES).toContain('ja');
        expect(SettingsPolicy.QWEN_REALTIME_LANGUAGE_CODES).toContain('ko');
        expect(SettingsPolicy.QWEN_REALTIME_LANGUAGE_CODES).not.toContain('auto');

        const saved = SettingsPolicy.normalizeQwenConfig({ workspaceId: 'ws', language: 'ja' });
        expect(saved.language).toBe('ja');
        expect(SettingsPolicy.buildQwenSetupConfig(saved).language).toBe('ja');
        expect(SettingsPolicy.resolveQwenConfig({}, { ...backendQwen, language: 'ko' }).language).toBe('ko');
        expect(SettingsPolicy.qwenConfigNeedsSetup({
            qwenConfig: saved,
            previousQwenConfig: { ...saved, language: 'auto' },
            backendQwenConfig: { ...matchingBackend, language: 'auto' },
        })).toBe(true);

        // Preferences saved before this option existed inherit a fixed env
        // language instead of forcing it back to auto on startup.
        const { language: omittedLanguage, ...legacySaved } = savedQwen;
        expect(omittedLanguage).toBeTruthy();
        expect(SettingsPolicy.resolveQwenConfig(
            legacySaved, { ...backendQwen, language: 'ja' },
        ).language).toBe('ja');
        expect(SettingsPolicy.qwenConfigNeedsSetup({
            qwenConfig: legacySaved,
            previousQwenConfig: legacySaved,
            backendQwenConfig: { ...matchingBackend, language: 'ja' },
        })).toBe(false);
    });

    it('drops the inherited OpenRouter model slug from the official DeepSeek route', () => {
        const bad = {
            ...savedQwen,
            deepseekBaseUrl: 'https://api.deepseek.com',
            deepseekModel: 'openai/gpt-oss-120b:google-vertex',
        };
        expect(SettingsPolicy.normalizeQwenConfig(bad)).toMatchObject({
            deepseekBaseUrl: 'https://api.deepseek.com',
            deepseekModel: 'deepseek-flash',
        });
        // Even already-saved bad prefs from the first build are migrated when
        // the form resolves them / the startup push builds the setup body.
        expect(SettingsPolicy.resolveQwenConfig(bad, backendQwen)).toMatchObject({
            deepseekModel: 'deepseek-flash',
        });
        expect(SettingsPolicy.buildQwenSetupConfig(bad).deepseek_model).toBe('deepseek-flash');
        // A custom gateway/model slug is left alone.
        expect(SettingsPolicy.normalizeQwenConfig({
            ...bad,
            deepseekBaseUrl: 'https://openrouter.ai/api/v1',
        }).deepseekModel).toBe('openai/gpt-oss-120b:google-vertex');
        expect(SettingsPolicy.normalizeQwenConfig({
            ...bad,
            deepseekModel: 'deepseek-v4-pro',
        }).deepseekModel).toBe('deepseek-v4-pro');
    });

    it('restores qwen as a direct push once per boot even when relay is the chosen mode', () => {
        const base = {
            lockManualControls: false,
            providerSettings: {
                providerOverride: 'qwen',
                keys: { qwen: 'dash-key' },
                qwenConfig: savedQwen,
            },
            translationProvider: 'soniox',
            backendSonioxCustomUrl: false,
            backendSonioxRegion: 'us',
            connectionMode: 'relay',
            serverSettings: { token: 'relay-token' },
            backendMode: 'relay',
            backendLoggedIn: true,
            backendKeySource: 'env',
            pushedOverrideBootId: null,
            backendBootId: 'boot-2',
            backendQwenConfig: backendQwen,
        };
        const plan = buildProviderSyncPlan(base);
        expect(plan).toEqual({
            provider: 'qwen',
            apiKey: 'dash-key',
            options: {
                silent: true,
                mode: 'direct',
                region: null,
                qwenConfig: savedQwen,
            },
        });
        expect(buildProviderSyncPlan({ ...base, pushedOverrideBootId: 'boot-2' })).toBeNull();
        expect(SettingsPolicy.resolveConnectionMode({
            relayAvailable: true,
            serverSettings: { mode: 'relay', modeChosen: true },
            providerSettings: { providerOverride: 'qwen' },
        })).toBe('direct');
        expect(SettingsPolicy.shouldPreopenHostedLogin({
            relayAvailable: true,
            relayServerUrl: 'https://relay.example',
            serverSettings: {},
            providerSettings: { providerOverride: 'qwen' },
        })).toBe(false);
    });
});
