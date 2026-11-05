(function (global) {
    'use strict';

    const namespace = global.SoundBotRenderer = global.SoundBotRenderer || {};

    function fileUri(filePath) {
        const normalized = filePath.replace(/\\/g, '/');
        const encodeParts = value => value.split('/').map(encodeURIComponent).join('/');
        if (/^[A-Za-z]:\//.test(normalized)) {
            return 'file:///' + normalized.slice(0, 2) + encodeParts(normalized.slice(2));
        }
        if (normalized.startsWith('//')) return 'file://' + encodeParts(normalized.slice(2));
        return 'file://' + encodeParts(normalized);
    }

    function startFileDrag(event, filePath, options = {}) {
        const notifyFailure = options.notifyFailure || (() => {});
        if (!filePath) {
            event.preventDefault();
            notifyFailure();
            return false;
        }
        if (typeof options.startDrag === 'function') {
            event.preventDefault();
            try {
                Promise.resolve(options.startDrag(filePath))
                    .then(result => { if (!result?.success) notifyFailure(); })
                    .catch(notifyFailure);
            } catch (error) {
                notifyFailure();
            }
        } else {
            event.dataTransfer.setData('text/plain', filePath);
            event.dataTransfer.setData('text/uri-list', fileUri(filePath));
            event.dataTransfer.effectAllowed = 'copy';
        }
        return true;
    }

    function createClipController({ getSelection, generateClip, onState }) {
        let revision = 0;
        let ready = null;
        let request = null;

        function selectionKey(selection) {
            if (!selection?.filePath || !Number.isFinite(selection.start)
                || !Number.isFinite(selection.end) || selection.start >= selection.end) return null;
            return JSON.stringify([selection.filePath, selection.start, selection.end]);
        }

        function invalidate() {
            revision++;
            ready = null;
            request = null;
            onState('idle');
        }

        function getReadyPath() {
            return ready && ready.key === selectionKey(getSelection()) ? ready.path : null;
        }

        function prepare() {
            const selection = getSelection();
            const key = selectionKey(selection);
            if (!key) return Promise.resolve(false);
            if (getReadyPath()) return Promise.resolve(true);
            if (request?.key === key) return request.promise;

            const requestRevision = ++revision;
            ready = null;
            onState('generating');
            const promise = (async () => {
                try {
                    const result = await Promise.resolve().then(() => generateClip(selection));
                    if (requestRevision !== revision || key !== selectionKey(getSelection())) return false;
                    if (!result?.success || !result.output_path) {
                        onState('failed', result);
                        return false;
                    }
                    ready = { key, path: result.output_path };
                    onState('ready');
                    return true;
                } catch (error) {
                    if (requestRevision === revision && key === selectionKey(getSelection())) {
                        onState('failed', error);
                    }
                    return false;
                } finally {
                    if (requestRevision === revision) request = null;
                }
            })();
            request = { key, promise };
            return promise;
        }

        return { invalidate, getReadyPath, prepare };
    }

    namespace.drag = { fileUri, startFileDrag, createClipController };
})(typeof window !== 'undefined' ? window : globalThis);
