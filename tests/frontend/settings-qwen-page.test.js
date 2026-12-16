const { createPageHarness } = require('./helpers/page-harness');

function pathOf(url) {
    return new URL(String(url), 'http://localhost/').pathname;
}

function selectRadio(page, name, value) {
    const radio = page.document.querySelector(`input[name="${name}"][value="${value}"]`);
    radio.checked = true;
    radio.dispatchEvent(new page.window.Event('change', { bubbles: true }));
    return radio;
}

const ENV_QWEN_CONFIG = {
    workspace_id: 'ws-env',
    region: 'cn-beijing',
    model: 'qwen3-asr-flash-realtime',
    deepseek_model: 'deepseek-flash',
    deepseek_base_url: 'https://api.deepseek.com',
    language: 'auto',
    deepseek_key_present: false,
};

describe('full-page Qwen + DeepSeek provider', () => {
    it('shows the fourth provider, its dedicated settings, and only accurate/off translation modes', async () => {
        const page = await createPageHarness({
            uiConfig: {
                provider: 'soniox',
                env_key_present: { soniox: true, gemini: false, qwen: false },
                qwen_config: { ...ENV_QWEN_CONFIG, deepseek_model: 'deepseek-chat', deepseek_key_present: true },
                llm_refine_available: true,
                translation_ui_mode: 'accurate',
                relay_available: true,
                server_url: 'https://relay.example',
                mode: 'direct',
                setup_required: false,
            },
        });
        try {
            const radios = [...page.document.querySelectorAll('input[name="provider"]')];
            expect(radios.map((radio) => radio.value)).toEqual(['soniox', 'gemini', 'local', 'qwen']);
            expect(page.document.getElementById('providerQwenLabel').textContent).toBe('Qwen + DeepSeek');

            page.document.getElementById('settingsButton').click();
            await page.flush(8);
            expect(page.document.getElementById('qwenSection').hidden).toBe(true);
            // Pick hosted first to prove qwen forces direct and hides the switch.
            selectRadio(page, 'connmode', 'relay');
            expect(page.document.getElementById('modeSection').hidden).toBe(false);
            expect(page.document.getElementById('accountSection').hidden).toBe(false);

            selectRadio(page, 'provider', 'qwen');
            await page.flush(4);
            expect(page.document.getElementById('qwenSection').hidden).toBe(false);
            expect(page.document.getElementById('modeSection').hidden).toBe(true);
            expect(page.document.getElementById('accountSection').hidden).toBe(true);
            expect(page.document.getElementById('apiKeySection').hidden).toBe(false);
            expect(page.document.getElementById('apiKeyLabel').textContent)
                .toBe('Qwen (DashScope) API Key');
            expect(page.document.getElementById('apiKeyInput').placeholder)
                .toBe('Enter Qwen (DashScope) API key');

            // Non-secret defaults come from GET /ui-config qwen_config; the
            // DeepSeek secret is never prefilled from the backend.
            expect(page.document.getElementById('qwenWorkspaceId').value).toBe('ws-env');
            expect(page.document.getElementById('qwenDeepseekKey').type).toBe('password');
            expect(page.document.getElementById('qwenDeepseekKey').value).toBe('');
            expect(page.document.getElementById('qwenDeepseekKey').placeholder)
                .toBe('Leave blank to use the key from the environment');
            expect(page.document.getElementById('qwenDeepseekModel').value).toBe('deepseek-chat');
            expect(page.document.getElementById('qwenDeepseekBaseUrl').value)
                .toBe('https://api.deepseek.com');
            expect(page.document.getElementById('qwenDeepseekKeyHint').textContent)
                .toBe('A DeepSeek key is already configured in the environment. Leave blank to keep using it.');

            page.document.querySelector('#qwenRegionPicker .custom-select-button').click();
            let options = [...page.document.querySelectorAll('body > .custom-select-menu .custom-select-option')];
            expect(options.map((option) => option.textContent)).toEqual([
                'Beijing, China (cn-beijing)',
                'Singapore (ap-southeast-1)',
            ]);
            options[0].click();

            // The translation picker exposes only DeepSeek streaming draft
            // translation and off; fast/hybrid are never offered.
            page.document.querySelector('#translationModePicker .custom-select-button').click();
            options = [...page.document.querySelectorAll('body > .custom-select-menu .custom-select-option')];
            expect(options.map((option) => option.textContent)).toEqual([
                'DeepSeek streaming draft translation (revised while listening)',
                'Off (original text only)',
            ]);
            options[0].click();
        } finally {
            page.close();
        }
    });

    it('saves qwenConfig + keys immediately and sends qwen_config in a direct-only setup body', async () => {
        const hostedConfig = {
            provider: 'soniox',
            env_key_present: { soniox: true, gemini: false, qwen: false },
            qwen_config: ENV_QWEN_CONFIG,
            llm_refine_available: true,
            translation_ui_mode: 'accurate',
            relay_available: true,
            server_url: 'https://relay.example',
            mode: 'relay',
            logged_in: true,
            setup_required: false,
        };
        const page = await createPageHarness({
            initialUiConfig: {
                relay_available: true,
                server_url: 'https://relay.example',
            },
            uiConfig: hostedConfig,
            localStorage: {
                translationUiMode: 'accurate',
                'subtitleServer.v1': JSON.stringify({
                    mode: 'relay', modeChosen: true, token: 'relay-token',
                }),
            },
        });
        try {
            page.document.getElementById('settingsButton').click();
            await page.flush(8);
            expect(page.document.getElementById('modeSection').hidden).toBe(false);

            selectRadio(page, 'provider', 'qwen');
            await page.flush(4);
            expect(page.document.getElementById('modeSection').hidden).toBe(true);

            page.document.getElementById('apiKeyInput').value = '  dash-key  ';
            page.document.getElementById('qwenWorkspaceId').value = 'ws-typed';
            page.document.getElementById('qwenDeepseekKey').value = ' ds-key ';
            page.document.getElementById('qwenDeepseekModel').value = 'deepseek-chat';
            page.document.getElementById('qwenDeepseekBaseUrl').value = 'https://ds.example/v1/';
            page.document.querySelector('#qwenRegionPicker .custom-select-button').click();
            const regionOptions = [...page.document.querySelectorAll(
                'body > .custom-select-menu .custom-select-option',
            )];
            regionOptions[1].click();
            page.document.querySelector('#qwenLanguagePicker .custom-select-button').click();
            const languageOptions = [...page.document.querySelectorAll(
                'body > .custom-select-menu .custom-select-option',
            )];
            // Option 0 is "auto"; option 1 is Japanese. Exercise a fixed source language.
            languageOptions[1].click();

            const beforeSave = page.fetchCalls.length;
            page.document.getElementById('settingsSaveButton').click();
            await page.flush(20);

            const setupCall = page.fetchCalls.slice(beforeSave).find(([url]) => pathOf(url) === '/setup');
            expect(setupCall).toBeDefined();
            const body = JSON.parse(setupCall[1].body);
            expect(body).toEqual({
                provider: 'qwen',
                mode: 'direct',
                api_key: 'dash-key',
                qwen_config: {
                    workspace_id: 'ws-typed',
                    region: 'ap-southeast-1',
                    model: 'qwen3-asr-flash-realtime',
                    deepseek_api_key: 'ds-key',
                    deepseek_model: 'deepseek-chat',
                    deepseek_base_url: 'https://ds.example/v1',
                    language: 'ja',
                },
                sleep_on_silence: true,
            });
            expect(body).not.toHaveProperty('token');

            const saved = JSON.parse(page.window.localStorage.getItem('providerSettings.v1'));
            expect(saved.providerOverride).toBe('qwen');
            expect(saved.keys).toEqual({ qwen: 'dash-key' });
            expect(saved.qwenConfig).toEqual({
                workspaceId: 'ws-typed',
                region: 'ap-southeast-1',
                deepseekApiKey: 'ds-key',
                deepseekModel: 'deepseek-chat',
                deepseekBaseUrl: 'https://ds.example/v1',
                language: 'ja',
                model: 'qwen3-asr-flash-realtime',
            });
            expect(JSON.parse(page.window.localStorage.getItem('subtitleServer.v1')))
                .toMatchObject({ mode: 'direct', modeChosen: true });
            expect(page.document.getElementById('settingsPanel').hidden).toBe(true);
        } finally {
            page.close();
        }
    });

    it('keeps the panel open with friendly errors when workspace or DeepSeek key is missing', async () => {
        const page = await createPageHarness({
            uiConfig: {
                provider: 'soniox',
                env_key_present: { soniox: true, gemini: false, qwen: true },
                qwen_config: ENV_QWEN_CONFIG,
                llm_refine_available: true,
                translation_ui_mode: 'accurate',
                relay_available: false,
                mode: 'direct',
                setup_required: false,
            },
        });
        try {
            page.document.getElementById('settingsButton').click();
            await page.flush(8);
            selectRadio(page, 'provider', 'qwen');
            await page.flush(4);

            // Workspace is prefilled from the env defaults; clearing it blocks save.
            page.document.getElementById('qwenWorkspaceId').value = '';
            const beforeWorkspaceSave = page.fetchCalls.length;
            page.document.getElementById('settingsSaveButton').click();
            await page.flush(16);
            expect(page.fetchCalls.slice(beforeWorkspaceSave).some(([url]) => pathOf(url) === '/setup'))
                .toBe(false);
            expect(page.document.getElementById('settingsPanel').hidden).toBe(false);
            expect(page.document.getElementById('settingsError').textContent)
                .toBe('Please enter the Qwen (Bailian) workspace ID.');
            expect(page.window.localStorage.getItem('providerSettings.v1')).toBeNull();

            // Restore the workspace; the empty DeepSeek key is rejected because
            // the backend reports deepseek_key_present=false.
            page.document.getElementById('qwenWorkspaceId').value = 'ws-env';
            const beforeKeySave = page.fetchCalls.length;
            page.document.getElementById('settingsSaveButton').click();
            await page.flush(16);
            expect(page.fetchCalls.slice(beforeKeySave).some(([url]) => pathOf(url) === '/setup'))
                .toBe(false);
            expect(page.document.getElementById('settingsPanel').hidden).toBe(false);
            expect(page.document.getElementById('settingsError').textContent)
                .toBe('Please enter a DeepSeek API key (or configure LLM_API_KEY in the environment).');
            expect(page.window.localStorage.getItem('providerSettings.v1')).toBeNull();
        } finally {
            page.close();
        }
    });

    it('restores saved qwen settings (provider, DashScope key, qwen_config) on startup, direct-only', async () => {
        const savedQwenConfig = {
            workspaceId: 'ws-saved',
            region: 'ap-southeast-1',
            deepseekApiKey: 'ds-saved',
            deepseekModel: 'deepseek-chat',
            deepseekBaseUrl: 'https://ds.example/v1',
            language: 'ja',
            model: 'qwen3-asr-flash-realtime',
        };
        const qwenConfig = {
            provider: 'qwen',
            env_key_present: { soniox: false, gemini: false, qwen: false },
            qwen_config: {
                ...ENV_QWEN_CONFIG,
                deepseek_key_present: true,
            },
            llm_refine_available: true,
            translation_ui_mode: 'accurate',
            relay_available: true,
            server_url: 'https://relay.example',
            mode: 'relay',
            logged_in: false,
            setup_required: false,
        };
        const page = await createPageHarness({
            initialUiConfig: {
                relay_available: true,
                server_url: 'https://relay.example',
            },
            uiConfig: qwenConfig,
            localStorage: {
                translationUiMode: 'hybrid',
                'providerSettings.v1': JSON.stringify({
                    providerOverride: 'qwen',
                    keys: { qwen: 'dash-saved' },
                    qwenConfig: savedQwenConfig,
                }),
                'subtitleServer.v1': JSON.stringify({ mode: 'direct', modeChosen: true }),
            },
        });
        try {
            // Qwen is direct-only: never preopen the hosted login.
            expect(page.document.getElementById('loginPanel').hidden).toBe(true);

            const setupCall = page.fetchCalls.find(([url, request = {}]) => (
                pathOf(url) === '/setup'
                && request.body
                && JSON.parse(request.body).provider === 'qwen'
            ));
            expect(setupCall).toBeDefined();
            const body = JSON.parse(setupCall[1].body);
            expect(body).toEqual({
                provider: 'qwen',
                mode: 'direct',
                api_key: 'dash-saved',
                qwen_config: {
                    workspace_id: 'ws-saved',
                    region: 'ap-southeast-1',
                    model: 'qwen3-asr-flash-realtime',
                    deepseek_api_key: 'ds-saved',
                    deepseek_model: 'deepseek-chat',
                    deepseek_base_url: 'https://ds.example/v1',
                    language: 'ja',
                },
                sleep_on_silence: true,
                startup: true,
            });
            expect(body).not.toHaveProperty('token');

            // The stored mode 'hybrid' was normalized to accurate for qwen and
            // persisted/synced immediately.
            expect(page.window.localStorage.getItem('translationUiMode')).toBe('accurate');
            expect(page.fetchCalls.some(([url, request = {}]) => (
                pathOf(url) === '/translation-mode'
                && request.body
                && JSON.parse(request.body).mode === 'accurate'
            ))).toBe(true);

            // Opening settings shows the saved values, which win over env defaults.
            page.document.getElementById('settingsButton').click();
            await page.flush(8);
            selectRadio(page, 'provider', 'qwen');
            await page.flush(4);
            expect(page.document.getElementById('qwenWorkspaceId').value).toBe('ws-saved');
            expect(page.document.getElementById('qwenDeepseekKey').value).toBe('ds-saved');
            expect(page.document.getElementById('qwenDeepseekModel').value).toBe('deepseek-chat');
            expect(page.document.getElementById('qwenDeepseekBaseUrl').value).toBe('https://ds.example/v1');
            expect(page.document.getElementById('qwenRegionPicker').textContent)
                .toContain('Singapore (ap-southeast-1)');
            expect(page.document.getElementById('modeSection').hidden).toBe(true);
        } finally {
            page.close();
        }
    });
});
