import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');

const PORT = Number(process.env.BRAGI_PORT || 3880);
const HOST = process.env.BRAGI_HOST || '127.0.0.1';
const COLAB_BIN = process.env.COLAB_BIN || path.join(process.env.HOME || '', '.local/bin/colab');

let runtimeConfig = {
  apiBaseUrl: (process.env.BRAGI_API_BASE || 'http://127.0.0.1:18000/v1').replace(/\/+$/, ''),
  apiKey: process.env.BRAGI_API_KEY || 'EMPTY',
  colabSession: process.env.BRAGI_COLAB_SESSION || 'bragi',
};

let cachedColabMeta = {
  fetchedAt: 0,
  session: null,
  hardware: null,
  endpoint: null,
  statusText: null,
};

let colabRefreshInFlight = false;

function triggerColabStatusRefresh() {
  if (colabRefreshInFlight || !fs.existsSync(COLAB_BIN)) return;
  colabRefreshInFlight = true;
  execFile(COLAB_BIN, ['status'], { timeout: 5000 }, (err, stdout) => {
    colabRefreshInFlight = false;
    cachedColabMeta.fetchedAt = Date.now();
    if (!err && stdout) {
      const lines = stdout.trim().split('\n');
      const matchLine =
        lines.find((l) => l.includes(`[${runtimeConfig.colabSession}]`)) ||
        lines.find((l) => l.startsWith('['));
      if (matchLine) {
        const nameMatch = matchLine.match(/^\[([^\]]+)\]\s+(\S+)/);
        const hwMatch = matchLine.match(/Hardware:\s*([^|]+)/);
        const statusMatch = matchLine.match(/Status:\s*([^|]+)/);
        cachedColabMeta = {
          fetchedAt: Date.now(),
          session: nameMatch ? nameMatch[1].trim() : runtimeConfig.colabSession,
          endpoint: nameMatch ? nameMatch[2].trim() : null,
          hardware: hwMatch ? hwMatch[1].trim() : null,
          statusText: statusMatch ? statusMatch[1].trim() : 'ACTIVE',
        };
      }
    }
  });
}

// Warm up Colab metadata on server boot
triggerColabStatusRefresh();

function readColabStatus() {
  const now = Date.now();
  if (now - cachedColabMeta.fetchedAt > 20_000) {
    triggerColabStatusRefresh();
  }
  return cachedColabMeta;
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > 2 * 1024 * 1024) {
        reject(new Error('Request payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch (e) {
        reject(new Error('Invalid JSON payload'));
      }
    });
    req.on('error', reject);
  });
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ico': 'image/x-icon',
};

function serveStatic(req, res, pathname) {
  if (!fs.existsSync(DIST_DIR)) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Frontend dist/ not built yet. Run `npm run build` or access Vite dev server.');
    return;
  }
  const safePath = pathname === '/' ? '/index.html' : pathname;
  let filePath = path.join(DIST_DIR, path.normalize(safePath).replace(/^(\.\.[/\\])+/, ''));
  if (!filePath.startsWith(DIST_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer(async (req, res) => {
  const urlObj = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  const pathname = urlObj.pathname;

  if (pathname === '/api/config' && req.method === 'GET') {
    return sendJson(res, 200, {
      apiBaseUrl: runtimeConfig.apiBaseUrl,
      colabSession: runtimeConfig.colabSession,
    });
  }

  if (pathname === '/api/config' && req.method === 'POST') {
    try {
      const body = await readJsonBody(req);
      if (typeof body.apiBaseUrl === 'string' && body.apiBaseUrl.trim()) {
        const normalized = body.apiBaseUrl.trim().replace(/\/+$/, '');
        if (!/^https?:\/\//i.test(normalized)) {
          return sendJson(res, 400, { error: 'API 地址必须以 http:// 或 https:// 开头' });
        }
        runtimeConfig.apiBaseUrl = normalized;
      }
      if (typeof body.apiKey === 'string') {
        runtimeConfig.apiKey = body.apiKey.trim() || 'EMPTY';
      }
      if (typeof body.colabSession === 'string' && body.colabSession.trim()) {
        runtimeConfig.colabSession = body.colabSession.trim();
        cachedColabMeta.fetchedAt = 0;
      }
      return sendJson(res, 200, {
        ok: true,
        apiBaseUrl: runtimeConfig.apiBaseUrl,
        colabSession: runtimeConfig.colabSession,
      });
    } catch (err) {
      return sendJson(res, 400, { error: err.message });
    }
  }

  if (pathname === '/api/health' && req.method === 'GET') {
    const colabMeta = readColabStatus();
    const start = Date.now();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const upstreamRes = await fetch(`${runtimeConfig.apiBaseUrl}/models`, {
        headers: {
          Authorization: `Bearer ${runtimeConfig.apiKey}`,
        },
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (!upstreamRes.ok) {
        const text = await upstreamRes.text().catch(() => '');
        return sendJson(res, 200, {
          connected: false,
          latencyMs: Date.now() - start,
          apiBaseUrl: runtimeConfig.apiBaseUrl,
          models: [],
          colab: colabMeta,
          error: `上游推理服务返回 HTTP ${upstreamRes.status}${text ? `: ${text.slice(0, 140)}` : ''}`,
        });
      }
      const data = await upstreamRes.json();
      const models = Array.isArray(data?.data)
        ? data.data.map((m) => ({
            id: m.id,
            ownedBy: m.owned_by || 'vllm',
            parent: m.parent || null,
            maxModelLen: m.max_model_len || null,
          }))
        : [];
      return sendJson(res, 200, {
        connected: true,
        latencyMs: Date.now() - start,
        apiBaseUrl: runtimeConfig.apiBaseUrl,
        models,
        colab: colabMeta,
        error: null,
      });
    } catch (err) {
      clearTimeout(timer);
      return sendJson(res, 200, {
        connected: false,
        latencyMs: Date.now() - start,
        apiBaseUrl: runtimeConfig.apiBaseUrl,
        models: [],
        colab: colabMeta,
        error:
          err.name === 'AbortError'
            ? '连接 Colab 推理隧道超时（5s），请确认模型服务与 SSH 隧道是否在线'
            : `无法连接到推理服务 (${runtimeConfig.apiBaseUrl})：${err.message}`,
      });
    }
  }

  if (pathname === '/api/chat/stream' && req.method === 'POST') {
    let payload;
    try {
      payload = await readJsonBody(req);
    } catch (err) {
      return sendJson(res, 400, { error: err.message });
    }

    const upstreamController = new AbortController();
    req.on('close', () => {
      if (!res.writableEnded) {
        upstreamController.abort();
      }
    });

    try {
      const upstreamBody = {
        model: payload.model || 'Qwen/Qwen3-8B',
        messages: Array.isArray(payload.messages) ? payload.messages : [],
        stream: true,
        temperature: typeof payload.temperature === 'number' ? payload.temperature : 0.8,
        top_p: typeof payload.top_p === 'number' ? payload.top_p : 0.9,
        max_tokens: typeof payload.max_tokens === 'number' ? payload.max_tokens : 2048,
      };
      if (typeof payload.repetition_penalty === 'number') {
        upstreamBody.repetition_penalty = payload.repetition_penalty;
      }
      if (typeof payload.enable_thinking === 'boolean') {
        upstreamBody.chat_template_kwargs = {
          enable_thinking: payload.enable_thinking,
        };
      }

      const upstreamRes = await fetch(`${runtimeConfig.apiBaseUrl}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${runtimeConfig.apiKey}`,
        },
        body: JSON.stringify(upstreamBody),
        signal: upstreamController.signal,
      });

      if (!upstreamRes.ok || !upstreamRes.body) {
        const errText = await upstreamRes.text().catch(() => '');
        return sendJson(res, upstreamRes.status || 502, {
          error: `模型推理请求失败 (HTTP ${upstreamRes.status})：${errText.slice(0, 300)}`,
        });
      }

      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no',
      });

      const reader = upstreamRes.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!res.writableEnded) {
            res.write(Buffer.from(value));
          }
        }
      } catch (streamErr) {
        if (streamErr?.name !== 'AbortError' && !res.writableEnded) {
          res.write(`data: ${JSON.stringify({ error: streamErr.message })}\n\n`);
        }
      } finally {
        if (!res.writableEnded) {
          res.end();
        }
      }
      return;
    } catch (err) {
      if (err?.name === 'AbortError') {
        if (!res.writableEnded) res.end();
        return;
      }
      return sendJson(res, 502, {
        error: `上游模型连接异常：${err.message}`,
      });
    }
  }

  return serveStatic(req, res, pathname);
});

server.listen(PORT, HOST, () => {
  console.log(`[Bragi] Server ready at http://${HOST}:${PORT}`);
  console.log(`[Bragi] Upstream OpenAI API: ${runtimeConfig.apiBaseUrl}`);
});
