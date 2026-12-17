(function (root) {
    'use strict';

    // Main-window recognition-language selector for the Qwen provider. It
    // mirrors the translation-language button: an icon in the right-side
    // control bar opens a small popover with a picker and Apply/Cancel.
    function create(options = {}) {
        const documentRef = options.document || root.document;
        const windowRef = options.window || root;
        const storage = options.storage || root.localStorage;
        const settingsUIFactory = options.settingsUI || root.SettingsUI;
        if (!settingsUIFactory || typeof settingsUIFactory.create !== 'function') {
            throw new TypeError('RecognitionLanguageUI.create requires SettingsUI');
        }
        const ui = settingsUIFactory.create({ document: documentRef, window: windowRef, storage });
        const t = typeof options.t === 'function' ? options.t : (key) => key;
        const catalog = options.catalog;
        if (!catalog
            || typeof catalog.getLanguages !== 'function'
            || typeof catalog.displayName !== 'function') {
            throw new TypeError('RecognitionLanguageUI.create requires a language catalog');
        }
        const getState = typeof options.getState === 'function' ? options.getState : () => ({});
        const applyLanguage = typeof options.applyLanguage === 'function'
            ? options.applyLanguage
            : async () => false;
        const button = options.button || null;
        let popover = null;
        let popoverOpen = false;
        let popoverCleanup = null;
        let picker = null;
        let applying = false;
        let initialized = false;
        let buttonHandler = null;

        function normalizeLanguage(value) {
            const raw = String(value === undefined || value === null ? '' : value).trim().toLowerCase();
            if (!raw || raw === 'auto') return 'auto';
            const match = catalog.getLanguages().find(
                (language) => String(language.code || '').toLowerCase() === raw,
            );
            return match ? match.code : 'auto';
        }

        function currentLanguage() {
            const config = getState().backendQwenConfig;
            return normalizeLanguage(config && typeof config === 'object' ? config.language : 'auto');
        }

        function buildOptions() {
            const options = [{ value: 'auto', label: t('qwen_language_auto') }];
            catalog.getLanguages().forEach((language) => {
                options.push({
                    value: language.code,
                    label: catalog.displayName(language.code),
                });
            });
            return options;
        }

        function canShow() {
            const state = getState() || {};
            return state.translationProvider === 'qwen'
                && !state.lockManualControls
                && !state.setupRequired
                && !state.offlineMode;
        }

        function closePicker() {
            if (picker && typeof picker.close === 'function') picker.close();
        }

        function position() {
            if (!popoverOpen || !popover) return;
            ui.positionPopoverAtBaseline(popover, () => {});
        }

        function ensurePopover() {
            if (popover) return popover;
            popover = documentRef.createElement('div');
            popover.className = 'lang-popover qwen-language-popover';
            popover.setAttribute('role', 'dialog');
            popover.setAttribute('aria-label', t('qwen_language_label'));
            popover.style.display = 'none';

            const title = documentRef.createElement('h2');
            title.className = 'lang-popover-title';
            title.textContent = t('qwen_language_label');
            popover.appendChild(title);

            const field = documentRef.createElement('div');
            field.className = 'qwen-language-field';
            picker = ui.buildCustomSelect(buildOptions(), { value: currentLanguage() });
            const trigger = picker.querySelector('.custom-select-button');
            if (trigger) trigger.setAttribute('aria-label', t('qwen_language_label'));
            field.appendChild(picker);
            popover.appendChild(field);

            const hint = documentRef.createElement('p');
            hint.className = 'field-hint qwen-language-hint';
            hint.textContent = t('qwen_language_hint');
            popover.appendChild(hint);

            const actions = documentRef.createElement('div');
            actions.className = 'lang-popover-actions';
            const cancel = documentRef.createElement('button');
            cancel.type = 'button';
            cancel.className = 'secondary-button';
            cancel.textContent = t('cancel');
            cancel.addEventListener('click', () => hide());
            const apply = documentRef.createElement('button');
            apply.type = 'button';
            apply.className = 'primary-button';
            apply.textContent = t('apply');
            apply.addEventListener('click', () => { void applyDraft(); });
            actions.append(cancel, apply);
            popover.appendChild(actions);

            documentRef.body.appendChild(popover);
            return popover;
        }

        function show() {
            if (!button || applying || !canShow()) return false;
            if (popoverOpen) return true;
            const element = ensurePopover();
            if (picker) picker.value = currentLanguage();
            element.style.display = 'block';
            popoverOpen = true;
            position();
            const onMouseDown = (event) => {
                const target = event.target;
                if (!target) return;
                if (popover && popover.contains(target)) return;
                if (button.contains(target)) return;
                // The custom select menu is portaled to <body>, outside the popover.
                if (typeof target.closest === 'function' && target.closest('.custom-select-menu')) return;
                hide();
            };
            const onKeyDown = (event) => {
                if (event.key !== 'Escape') return;
                if (picker && picker.classList.contains('open')) {
                    closePicker();
                    return;
                }
                hide();
            };
            documentRef.addEventListener('mousedown', onMouseDown, true);
            documentRef.addEventListener('keydown', onKeyDown, true);
            windowRef.addEventListener('resize', position, true);
            popoverCleanup = () => {
                documentRef.removeEventListener('mousedown', onMouseDown, true);
                documentRef.removeEventListener('keydown', onKeyDown, true);
                windowRef.removeEventListener('resize', position, true);
            };
            return true;
        }

        function hide() {
            if (!popoverOpen) return false;
            popoverOpen = false;
            closePicker();
            if (popover) popover.style.display = 'none';
            if (popoverCleanup) popoverCleanup();
            popoverCleanup = null;
            return true;
        }

        async function applyDraft() {
            if (applying) return false;
            const selected = normalizeLanguage(picker ? picker.value : currentLanguage());
            const previous = currentLanguage();
            hide();
            if (selected === previous) return true;
            applying = true;
            if (button) button.disabled = true;
            try {
                const ok = await applyLanguage(selected);
                return ok !== false;
            } catch (error) {
                if (root.console) root.console.error('Failed to apply Qwen recognition language:', error);
                return false;
            } finally {
                applying = false;
                if (button) button.disabled = false;
                updateAvailability();
            }
        }

        function setDraft(value) {
            if (picker) picker.value = normalizeLanguage(value);
        }

        function updateAvailability() {
            if (!button) return;
            const visible = canShow();
            button.hidden = !visible;
            button.style.display = visible ? '' : 'none';
            button.disabled = applying;
            button.title = t('qwen_language_label');
            button.setAttribute('aria-label', t('qwen_language_label'));
            if (!visible) hide();
        }

        function init() {
            if (initialized || !button) return false;
            initialized = true;
            buttonHandler = () => {
                if (getState().lockManualControls || !canShow()) return;
                if (popoverOpen) hide();
                else show();
            };
            button.addEventListener('click', buttonHandler);
            updateAvailability();
            return true;
        }

        function invalidate() {
            hide();
            if (popover) popover.remove();
            popover = null;
            picker = null;
        }

        function destroy() {
            invalidate();
            if (button && buttonHandler) button.removeEventListener('click', buttonHandler);
            buttonHandler = null;
            initialized = false;
        }

        return {
            init,
            destroy,
            invalidate,
            show,
            hide,
            isOpen: () => popoverOpen,
            updateAvailability,
            applyDraft,
            setDraft,
            getDraft: () => (picker ? normalizeLanguage(picker.value) : currentLanguage()),
        };
    }

    const api = { create };
    root.RecognitionLanguageUI = api;
    if (typeof module !== 'undefined') module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
