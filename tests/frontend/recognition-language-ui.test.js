const { JSDOM } = require('jsdom');
const LanguageCatalog = require('../../static/js/language-catalog');
const RecognitionLanguageUI = require('../../static/js/recognition-language-ui');
const SettingsUI = require('../../static/js/settings-ui');

function setup(overrides = {}) {
    const dom = new JSDOM('<!doctype html><body><button id="qwenLanguage"></button></body>', {
        url: 'http://localhost/',
    });
    const button = dom.window.document.getElementById('qwenLanguage');
    const state = {
        translationProvider: 'qwen',
        lockManualControls: false,
        setupRequired: false,
        offlineMode: false,
        backendQwenConfig: { language: 'auto' },
        ...overrides,
    };
    const applyLanguage = vi.fn(async (language) => {
        state.backendQwenConfig = { ...state.backendQwenConfig, language };
        return true;
    });
    const controller = RecognitionLanguageUI.create({
        settingsUI: SettingsUI,
        document: dom.window.document,
        window: dom.window,
        storage: dom.window.localStorage,
        button,
        t: (key) => key,
        catalog: LanguageCatalog.create(['ja', 'ko', 'en', 'zh']),
        getState: () => state,
        applyLanguage,
    });
    return { dom, button, state, applyLanguage, controller };
}

function openPicker(dom) {
    dom.window.document.querySelector('.qwen-language-popover .custom-select-button').click();
    return [...dom.window.document.querySelectorAll('body > .custom-select-menu .custom-select-option')];
}

describe('RecognitionLanguageUI', () => {
    it('shows the right-sidebar button only for an unlocked, configured Qwen provider', () => {
        const { dom, button, state, controller } = setup();
        expect(controller.init()).toBe(true);
        expect(button.hidden).toBe(false);
        expect(button.title).toBe('qwen_language_label');
        expect(button.getAttribute('aria-label')).toBe('qwen_language_label');

        state.translationProvider = 'soniox';
        controller.updateAvailability();
        expect(button.hidden).toBe(true);

        state.translationProvider = 'qwen';
        state.lockManualControls = true;
        controller.updateAvailability();
        expect(button.hidden).toBe(true);
        button.click();
        expect(controller.isOpen()).toBe(false);

        state.lockManualControls = false;
        state.setupRequired = true;
        controller.updateAvailability();
        expect(button.hidden).toBe(true);

        state.setupRequired = false;
        state.offlineMode = true;
        controller.updateAvailability();
        expect(button.hidden).toBe(true);

        state.offlineMode = false;
        controller.updateAvailability();
        expect(button.hidden).toBe(false);
        dom.window.close();
    });

    it('opens with Auto detect first, applies the picked language, and closes', async () => {
        const { dom, state, applyLanguage, controller } = setup();
        controller.init();
        dom.window.document.getElementById('qwenLanguage').click();
        expect(controller.isOpen()).toBe(true);
        const popover = dom.window.document.querySelector('.qwen-language-popover');
        expect(popover.getAttribute('role')).toBe('dialog');
        expect(popover.querySelector('.lang-popover-title').textContent).toBe('qwen_language_label');
        expect(popover.querySelector('.qwen-language-hint').textContent).toBe('qwen_language_hint');

        const options = openPicker(dom);
        expect(options.map((option) => option.textContent)).toEqual([
            'qwen_language_auto',
            'Japanese - 日本語',
            'Korean - 한국어',
            'English - English',
            'Chinese - 中文',
        ]);
        options[1].click();
        expect(dom.window.document.querySelector('.qwen-language-popover .custom-select-label').textContent)
            .toBe('Japanese - 日本語');

        popover.querySelector('.primary-button').click();
        expect(controller.isOpen()).toBe(false);
        await vi.waitFor(() => expect(applyLanguage).toHaveBeenCalledWith('ja'));
        expect(state.backendQwenConfig.language).toBe('ja');
        expect(dom.window.document.querySelector('.custom-select-menu')).toBeNull();
        dom.window.close();
    });

    it('closes without reconnecting when the selected language is already active', async () => {
        const { dom, applyLanguage, controller } = setup({
            backendQwenConfig: { language: 'ko' },
        });
        controller.init();
        dom.window.document.getElementById('qwenLanguage').click();
        expect(dom.window.document.querySelector('.qwen-language-popover .custom-select-label').textContent)
            .toBe('Korean - 한국어');
        dom.window.document.querySelector('.qwen-language-popover .primary-button').click();
        await Promise.resolve();
        expect(controller.isOpen()).toBe(false);
        expect(applyLanguage).not.toHaveBeenCalled();
        dom.window.close();
    });

    it('cancels without applying and closes the picker before the popover on Escape', async () => {
        const { dom, applyLanguage, controller } = setup();
        controller.init();
        dom.window.document.getElementById('qwenLanguage').click();
        dom.window.document.querySelector('.qwen-language-popover .secondary-button').click();
        expect(controller.isOpen()).toBe(false);
        expect(applyLanguage).not.toHaveBeenCalled();

        dom.window.document.getElementById('qwenLanguage').click();
        openPicker(dom);
        dom.window.document.dispatchEvent(new dom.window.KeyboardEvent('keydown', { key: 'Escape' }));
        expect(dom.window.document.querySelector('.custom-select-menu')).toBeNull();
        expect(controller.isOpen()).toBe(true);
        dom.window.document.dispatchEvent(new dom.window.KeyboardEvent('keydown', { key: 'Escape' }));
        expect(controller.isOpen()).toBe(false);
        expect(applyLanguage).not.toHaveBeenCalled();
        dom.window.close();
    });

    it('closes when clicking outside the popover and menu', () => {
        const { dom, controller } = setup();
        controller.init();
        dom.window.document.getElementById('qwenLanguage').click();
        dom.window.document.body.dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true }));
        expect(controller.isOpen()).toBe(false);
        dom.window.close();
    });
});
