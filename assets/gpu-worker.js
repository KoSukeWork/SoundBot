const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');

function createGpuWorker({ packaged, resources, appRoot, token, profile }) {
  const interpreter = process.env.SOUNDBOT_GPU_PYTHON;
  const executable = packaged
    ? path.join(resources, 'gpu-backend', 'soundbot-backend', process.platform === 'win32' ? 'soundbot-backend.exe' : 'soundbot-backend')
    : interpreter;
  const entry = path.join(appRoot, 'gpu', 'backend', 'worker_entry.py');
  const configured = () => Boolean(executable && path.isAbsolute(executable) && fs.existsSync(executable));
  let child = null;
  let port = null;
  let failure = null;
  let stopped = Promise.resolve();

  function start(nativePort) {
    if (!configured() || child) return;
    port = null;
    failure = null;
    const args = packaged ? ['--native-gpu'] : [entry, '--native-gpu'];
    const worker = spawn(executable, args, {
      cwd: packaged ? path.dirname(executable) : path.dirname(entry),
      env: {
        ...process.env,
        SOUNDBOT_USER_DATA_DIR: profile(),
        SOUNDBOT_NATIVE_BACKEND_PORT: String(nativePort),
        SOUNDBOT_IPC_TOKEN: token,
        PYTHONUNBUFFERED: '1',
        PYTHONIOENCODING: 'utf-8'
      },
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe']
    });
    child = worker;
    let errorDetails = '';
    worker.stdin.on('error', () => {});
    stopped = new Promise(resolve => {
      worker.once('close', code => {
        const expected = worker.stdin.writableEnded;
        if (worker === child) {
          child = null;
          port = null;
          if (!expected) failure ||= errorDetails || 'GPU 后端已退出 (' + code + ')';
        }
        resolve();
      });
    });
    worker.once('error', error => { failure = error.message; });
    createInterface({ input: worker.stdout }).on('line', line => {
      const match = /^BOUND_PORT=(\d{1,5})$/.exec(line);
      if (child === worker && match && Number(match[1]) <= 65535) port = Number(match[1]);
      else if (line) console.log('[GPU]', line);
    });
    worker.stderr.on('data', data => {
      errorDetails = data.toString().trim().slice(-512);
      console.error('[GPU]', data.toString().trim());
    });
  }

  async function stop({ force = true } = {}) {
    const worker = child;
    if (!worker) return;
    worker.stdin.end();
    let timeout;
    try {
      await Promise.race([stopped, new Promise((_, reject) => {
        timeout = setTimeout(() => {
          if (force) worker.kill();
          else reject(new Error('GPU 后端还在退出，请稍后再试'));
        }, 30000);
      })]);
    } finally {
      clearTimeout(timeout);
    }
  }

  function storageTool(args) {
    if (!configured()) throw new Error('缺少数据目录迁移工具');
    const command = [...(packaged ? [] : [entry]), '--native-storage', ...args];
    return new Promise((resolve, reject) => {
      const utility = spawn(executable, command, {
        env: { ...process.env, SOUNDBOT_USER_DATA_DIR: profile(), PYTHONIOENCODING: 'utf-8' },
        cwd: packaged ? path.dirname(executable) : path.dirname(entry),
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe']
      });
      let output = '', errors = '';
      utility.stdout.setEncoding('utf8').on('data', data => { output += data; });
      utility.stderr.setEncoding('utf8').on('data', data => { errors += data; });
      utility.once('error', reject);
      utility.once('close', code => {
        try {
          const result = JSON.parse(output.trim());
          if (code || result.error) reject(new Error(result.error || errors));
          else resolve(result);
        } catch (error) {
          reject(new Error(errors.trim() || error.message));
        }
      });
    });
  }

  async function request(action, payload) {
    if (action === 'status' && !port) {
      return { available: configured(), loading: Boolean(child) && !failure, error: failure };
    }
    const routes = { status: '/status', search: '/search', pause: '/pause', rebuild: '/rebuild', mcp: '/mcp' };
    if (!Object.hasOwn(routes, action) || !port) throw new Error('GPU 后端未就绪');
    const url = new URL(routes[action], 'http://127.0.0.1:' + port);
    if (action === 'status' && payload?.project_id) url.searchParams.set('project_id', payload.project_id);
    let response;
    try {
      response = await fetch(url, {
        method: action === 'status' ? 'GET' : 'POST',
        headers: { 'Content-Type': 'application/json', 'X-SoundBot-IPC': token },
        body: action === 'status' ? undefined : JSON.stringify(payload),
        redirect: 'error',
        signal: AbortSignal.timeout(action === 'search' ? 60000 : 5000)
      });
    } catch (error) {
      if (action === 'status' && child) return { available: true, loading: true };
      throw error;
    }
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'GPU 请求失败');
    return result;
  }

  return { start, stop, request, configured, storageTool };
}

module.exports = { createGpuWorker };
