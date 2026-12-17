const { createPageHarness, defaultFetchResponse } = require('./helpers/page-harness');

function pathOf(url) {
    return new URL(String(url), 'http://localhost/').pathname;
}

function jsonResponse(data, status = 200) {
    return {
        ok: status >= 200 && status < 300,
        status,
        statusText: status === 200 ? 'OK' : 'Error',
        json: async () => data,
        text: async () => JSON.stringify(data),
    };
}

const BASE_QWEN_CONFIG = {
    workspace_id: 'ws-saved',
    region: 'cn-beijing',
    model: 'qwen3-asr-flash-realtime',
    deepseek_model: 'deepseek-flash',
    deepseek_base_url: 'https://api.deepseek.com',
    language: 'auto',
    deepseek_key_present: true,
};

const SAVED_QWEN_CONFIG = {
    workspaceId: 'ws-saved',
    region: 'cn-beijing',
    deepseekApiKey: 'ds-saved',
    deepseekModel: 'deepseek-flash',
    deepseekBaseUrl: 'https://api.deepseek.com',
    language: 'auto',
    model: 'qwen3-asr-flash-realtime',
};

function createQwenFetch(state, extraUiConfig = {}) {
    const uiConfig = () => ({
        provider: 'qwen',
        env_key_present: { soniox: false, gemini: false, qwen: true },
        qwen_config: { ...BASE_QWEN_CONFIG, language: state.language },
        llm_refine_available: true,
        llm_refine_default_mode: 'translate',
        translation_ui_mode: 'accurate',
        relay_available: false,
        mode: 'direct',
        setup_required: false,
        boot_id: 'boot-qwen',
        ...extraUiConfig,
    });
    return async (url, request = {}) => {
        const pathname = pathOf(url);
        if (pathname === '/qwen-language') {
            const body = JSON.parse(request.body || '{}');
            state.language = body.language;
            state.languageCalls = [...(state.languageCalls || []), body];
            return jsonResponse({
                status: 'ok',
                language: body.language,
                boot_id: 'boot-qwen',
                started: true,
                paused: false,
                setup_required: false,
                error: null,
            });
        }
        if (pathname === '/setup') {
            return jsonResponse({
                status: 'ok',
                boot_id: 'boot-qwen',
                provider: 'qwen',
                mode: 'direct',
                logged_in: null,
                translation_mode: 'one_way',
                setup_required: false,
                downgraded_two_way: false,
                soniox_region: 'us',
                soniox_custom_url: false,
                provider_models: {},
            });
        }
        if (pathname === '/ui-config') {
            return jsonResponse(uiConfig());
        }
        return defaultFetchResponse(url, {
            translationUiMode: 'accurate',
            uiConfig: uiConfig(),
        });
    };
}

function qwenStorage(language = 'auto') {
    return {
        translationUiMode: 'accurate',
        'providerSettings.v1': JSON.stringify({
            providerOverride: 'qwen',
            keys: { qwen: 'dash-saved' },
            qwenConfig: { ...SAVED_QWEN_CONFIG, language },
        }),
        'subtitleServer.v1': JSON.stringify({ mode: 'direct', modeChosen: true }),
    };
}

describe('main-window Qwen recognition language selector', () => {
    it('shows the right-sidebar button for Qwen and applies a fixed language from there', async () => {
        const state = { language: 'auto', languageCalls: [] };
        const page = await createPageHarness({
            fetch: createQwenFetch(state),
            localStorage: qwenStorage('auto'),
        });
        try {
            await page.flush(24);
            const button = page.document.getElementById('qwenLanguageButton');
            expect(button.hidden).toBe(false);
            expect(button.title).toBe('Recognition language');
            expect(button.getAttribute('aria-label')).toBe('Recognition language');

            button.click();
            expect(page.document.querySelector('.qwen-language-popover')).not.toBeNull();
            page.document.querySelector('.qwen-language-popover .custom-select-button').click();
            const options = [...page.document.querySelectorAll(
                'body > .custom-select-menu .custom-select-option',
            )];
            expect(options.length).toBe(28);
            expect(options[0].textContent).toBe('Auto detect');
            options.find((option) => option.textContent === 'Japanese - 日本語').click();
            page.document.querySelector('.qwen-language-popover .primary-button').click();
            await page.flush(24);

            expect(state.languageCalls).toEqual([{ language: 'ja' }]);
            expect(state.language).toBe('ja');
            expect(page.document.querySelector('.qwen-language-popover').style.display).toBe('none');
            expect(button.hidden).toBe(false);

            const saved = JSON.parse(page.window.localStorage.getItem('providerSettings.v1'));
            expect(saved.qwenConfig).toEqual({ ...SAVED_QWEN_CONFIG, language: 'ja' });
            expect(saved.keys).toEqual({ qwen: 'dash-saved' });

            // The settings form reads the same persisted choice.
            page.document.getElementById('settingsButton').click();
            await page.flush(8);
            const radio = page.document.querySelector('input[name="provider"][value="qwen"]');
            radio.checked = true;
            radio.dispatchEvent(new page.window.Event('change', { bubbles: true }));
            await page.flush(4);
            expect(page.document.getElementById('qwenLanguagePicker').textContent)
                .toContain('Japanese - 日本語');
        } finally {
            page.close();
        }
    });

    it('keeps the button hidden for other providers', async () => {
        const page = await createPageHarness({});
        try {
            await page.flush(24);
            expect(page.document.getElementById('qwenLanguageButton').hidden).toBe(true);
        } finally {
            page.close();
        }
    });

    it('hides the selector when manual controls are locked for Qwen', async () => {
        const state = { language: 'auto', languageCalls: [] };
        const page = await createPageHarness({
            fetch: createQwenFetch(state, { lock_manual_controls: true }),
            localStorage: qwenStorage('auto'),
        });
        try {
            await page.flush(24);
            expect(page.document.getElementById('qwenLanguageButton').hidden).toBe(true);
        } finally {
            page.close();
        }
    });
});
