const assert = require('node:assert/strict');
const { test } = require('node:test');

require('../../assets/renderer/drag.js');
const { fileUri, startFileDrag, createClipController } = globalThis.SoundBotRenderer.drag;

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

test('new selections supersede in-flight clips and retain only their own result', async () => {
  let selection = { filePath: 'C:\\audio\\one.wav', start: 1, end: 2 };
  const first = deferred();
  const second = deferred();
  const states = [];
  const generated = [];
  const controller = createClipController({
    getSelection: () => selection,
    generateClip: value => { generated.push(value); return generated.length === 1 ? first.promise : second.promise; },
    onState: state => states.push(state)
  });
  const firstRequest = controller.prepare();
  await Promise.resolve();
  selection = { filePath: 'C:\\audio\\one.wav', start: 3, end: 4 };
  controller.invalidate();
  const secondRequest = controller.prepare();
  await Promise.resolve();
  first.resolve({ success: true, output_path: 'old.wav' });
  assert.equal(await firstRequest, false);
  assert.equal(controller.getReadyPath(), null);
  second.resolve({ success: true, output_path: 'new.wav' });
  assert.equal(await secondRequest, true);
  assert.equal(controller.getReadyPath(), 'new.wav');
  selection = { filePath: 'C:\\audio\\two.wav', start: 3, end: 4 };
  assert.equal(controller.getReadyPath(), null);
  assert.deepEqual(states, ['generating', 'idle', 'generating', 'ready']);
});

test('clip generation coalesces requests and permits retry after failure', async () => {
  const selection = { filePath: '/audio/source.wav', start: 1, end: 2 };
  const pending = deferred();
  let attempts = 0;
  const states = [];
  const controller = createClipController({
    getSelection: () => selection,
    generateClip: () => { attempts++; return attempts === 1 ? pending.promise : { success: true, output_path: 'clip.wav' }; },
    onState: state => states.push(state)
  });
  const a = controller.prepare();
  const b = controller.prepare();
  assert.equal(a, b);
  pending.resolve({ success: false, error: 'private detail' });
  assert.equal(await a, false);
  assert.equal(await controller.prepare(), true);
  assert.equal(attempts, 2);
  assert.equal(controller.getReadyPath(), 'clip.wav');
  assert.deepEqual(states, ['generating', 'failed', 'generating', 'ready']);
});

test('synchronous generation exceptions do not prevent retries', async () => {
  let attempts = 0;
  const controller = createClipController({
    getSelection: () => ({ filePath: '/source.wav', start: 0, end: 1 }),
    generateClip: () => { if (++attempts === 1) throw new Error('failed'); return { success: true, output_path: '/clip.wav' }; },
    onState: () => {}
  });
  assert.equal(await controller.prepare(), false);
  assert.equal(await controller.prepare(), true);
});

test('browser fallback encodes local, Windows and network file paths', () => {
  assert.equal(fileUri('C:\\Audio Files\\声音 #1%.wav'), 'file:///C:/Audio%20Files/%E5%A3%B0%E9%9F%B3%20%231%25.wav');
  assert.equal(fileUri('/audio/a #1.wav'), 'file:///audio/a%20%231.wav');
  assert.equal(fileUri('\\\\server\\share\\a b.wav'), 'file://server/share/a%20b.wav');
  const data = {};
  const event = { preventDefault: () => assert.fail('fallback should allow the drag'), dataTransfer: { setData: (type, value) => { data[type] = value; } } };
  assert.equal(startFileDrag(event, 'C:\\Audio Files\\x.wav'), true);
  assert.equal(data['text/uri-list'], 'file:///C:/Audio%20Files/x.wav');
  assert.equal(event.dataTransfer.effectAllowed, 'copy');
});

test('native drag reports failures and prevents browser fallback', async () => {
  let prevented = 0;
  let notified = 0;
  const event = { preventDefault: () => { prevented++; } };
  startFileDrag(event, '/missing.wav', { startDrag: async () => ({ success: false }), notifyFailure: () => { notified++; } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(prevented, 1);
  assert.equal(notified, 1);
  startFileDrag(event, '/missing.wav', { startDrag: () => { throw new Error('failed'); }, notifyFailure: () => { notified++; } });
  startFileDrag(event, '', { notifyFailure: () => { notified++; } });
  assert.equal(notified, 3);
});
