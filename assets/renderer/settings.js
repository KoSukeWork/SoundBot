(function (global) {
    'use strict';

    const namespace = global.SoundBotRenderer = global.SoundBotRenderer || {};
    const unsupportedProviders = new Set(['azure', 'gemini', 'anthropic', 'kimi_coding']);
    const llmSecretInputs = Object.freeze({
        openai: 'openaiApiKey',
        azure: 'azureApiKey',
        gemini: 'geminiApiKey',
        kimi: 'kimiApiKey',
        kimi_coding: 'kimiCodingApiKey',
        anthropic: 'anthropicApiKey',
        deepseek: 'deepseekApiKey',
        siliconflow: 'siliconflowApiKey',
        custom: 'customApiKey',
        external: 'externalApiKey'
    });
    const embeddingSecretInputs = Object.freeze({ external: 'externalEmbeddingKey' });

    function setSecretInputState(inputId, config = {}, options = {}) {
        const doc = options.document || global.document;
        const translate = options.translate || (key => key);
        const input = doc?.getElementById(inputId);
        if (!input) return;
        if (!input.dataset.defaultPlaceholder) input.dataset.defaultPlaceholder = input.placeholder || '';

        const hasStoredSecret = Boolean(config.has_api_key);
        input.value = '';
        input.dataset.hasStoredSecret = hasStoredSecret ? 'true' : 'false';
        input.dataset.secretAction = 'keep';
        input.placeholder = hasStoredSecret ? translate('settings.ai.key.saved') : input.dataset.defaultPlaceholder;

        let clearButton = input.parentElement?.querySelector(`[data-secret-clear-for="${inputId}"]`);
        if (!clearButton && input.parentElement) {
            clearButton = doc.createElement('button');
            clearButton.type = 'button';
            clearButton.dataset.secretClearFor = inputId;
            clearButton.className = 'mt-1 text-xs text-red-400 hover:text-red-300';
            clearButton.addEventListener('click', () => {
                const clearing = input.dataset.secretAction !== 'clear';
                input.dataset.secretAction = clearing ? 'clear' : 'keep';
                input.value = '';
                input.placeholder = clearing
                    ? '保存后将清除密钥'
                    : (input.dataset.hasStoredSecret === 'true'
                        ? translate('settings.ai.key.saved')
                        : input.dataset.defaultPlaceholder);
                clearButton.textContent = clearing ? '撤销清除' : '清除已保存密钥';
            });
            input.parentElement.appendChild(clearButton);
        }
        if (clearButton) {
            clearButton.textContent = '清除已保存密钥';
            clearButton.classList.toggle('hidden', !hasStoredSecret);
        }
        if (!input.dataset.secretInputBound) {
            input.dataset.secretInputBound = 'true';
            input.addEventListener('input', () => {
                if (input.value.trim()) input.dataset.secretAction = 'set';
            });
        }
    }

    function secretIntent(input) {
        if (!input) return { action: 'keep' };
        if (input.dataset.secretAction === 'clear') return { action: 'clear' };
        const value = input.value.trim();
        return value ? { action: 'set', value } : { action: 'keep' };
    }

    function collectSecretUpdates(doc, llmProvider, embeddingProvider) {
        return {
            llm_secret: secretIntent(doc.getElementById(llmSecretInputs[llmProvider])),
            embedding_secret: secretIntent(doc.getElementById(embeddingSecretInputs[embeddingProvider]))
        };
    }

    function bindMcpSettings(i18n) {
        const byId = id => global.document.getElementById(id);
        const dialog = byId('mcpModal');
        const fields = byId('mcpFields');
        const http = byId('mcpHttpEnabled');
        const stdio = byId('mcpStdioEnabled');
        const port = byId('mcpPort');
        const url = byId('mcpUrl');
        const copy = byId('mcpCopy');
        const save = byId('mcpSave');
        const close = byId('mcpClose');
        const feedback = byId('mcpFeedback');
        const status = byId('mcpStatus');
        let current;

        function message(key, error = false) {
            feedback.textContent = key ? i18n.t(key) : '';
            feedback.classList.toggle('text-red-500', error);
        }

        function preview() {
            const value = port.valueAsNumber;
            const conflict = http.checked && value === current.backend_port;
            const valid = port.validity.valid && !conflict;
            url.textContent = valid ? `http://127.0.0.1:${value}/mcp` : '—';
            copy.disabled = !valid;
            const changed = http.checked !== current.http_enabled || stdio.checked !== current.stdio_enabled
                || value !== current.port || (http.checked && !current.running);
            save.disabled = !valid || !changed;
            message(conflict ? 'mcp.conflict' : !valid ? 'mcp.invalidPort' : changed ? 'mcp.unsaved' : '', !valid);
        }

        function render(settings) {
            current = settings;
            http.checked = settings.http_enabled;
            stdio.checked = settings.stdio_enabled;
            port.value = settings.port;
            fields.disabled = false;
            status.textContent = settings.running ? i18n.t('mcp.running', settings) : i18n.t('mcp.stopped');
            status.style.color = settings.running ? '#16a34a' : 'var(--text-secondary)';
            preview();
            if (settings.http_enabled && !settings.running) message('mcp.unavailable', true);
        }

        byId('openMcpSettingsBtn').addEventListener('click', async () => {
            const dropdown = byId('settingsDropdown');
            dropdown.classList.add('hidden');
            dropdown.classList.remove('visible');
            fields.disabled = save.disabled = true;
            status.textContent = i18n.t('loading');
            message('');
            dialog.showModal();
            try {
                render(await global.electronAPI.mcp.getSettings());
            } catch {
                status.textContent = '';
                message('mcp.loadError', true);
            }
        });
        fields.addEventListener('input', preview);
        copy.addEventListener('click', async () => {
            try {
                await global.navigator.clipboard.writeText(url.textContent);
                message('mcp.copied');
            } catch {
                message('mcp.copyError', true);
            }
        });
        close.addEventListener('click', () => dialog.close());
        dialog.addEventListener('cancel', event => {
            if (close.disabled) event.preventDefault();
        });
        dialog.addEventListener('keydown', event => event.stopPropagation());
        byId('mcpForm').addEventListener('submit', async event => {
            event.preventDefault();
            if (save.disabled) return;
            fields.disabled = save.disabled = close.disabled = true;
            message('loading');
            try {
                render(await global.electronAPI.mcp.saveSettings({
                    http_enabled: http.checked, port: port.valueAsNumber, stdio_enabled: stdio.checked
                }));
                message('mcp.saved');
            } catch {
                fields.disabled = save.disabled = false;
                message('mcp.saveError', true);
            } finally {
                close.disabled = false;
            }
        });
    }

    namespace.settings = Object.freeze({
        bindMcpSettings,
        unsupportedProviders,
        llmSecretInputs,
        embeddingSecretInputs,
        setSecretInputState,
        secretIntent,
        collectSecretUpdates,
        getApiKeyForRequest: () => undefined,
        isUnsupportedProvider: provider => unsupportedProviders.has(provider)
    });
})(typeof window !== 'undefined' ? window : globalThis);
