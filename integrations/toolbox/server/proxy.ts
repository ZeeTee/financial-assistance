/**
 * 反向代理：把工具箱子路径下的请求转发到本机 Python 看板(uvicorn)。
 *
 * 挂在 `/tools/sequoia-x/app/*` → `http://127.0.0.1:8787/*`。
 * 好处：看板与门户同源（CSP / Cookie / 相对路径都成立），也不必把 8787 暴露到公网。
 * 只做流式转发，不改写响应体（看板页面已改为相对路径）。
 */

import { request as httpRequest } from 'node:http';
import { request as httpsRequest } from 'node:https';
import type { IncomingMessage, ServerResponse } from 'node:http';

export const PROXY_PREFIX = '/tools/sequoia-x/app';

/** 该路径是否需要转发（前缀精确匹配或带子路径）。 */
export function isProxiedPath(pathname: string): boolean {
  return pathname === PROXY_PREFIX || pathname.startsWith(`${PROXY_PREFIX}/`);
}

/** 逐跳头不能透传。 */
const HOP_BY_HOP = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
]);

function filterHeaders(headers: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(headers)) {
    if (!HOP_BY_HOP.has(key.toLowerCase()) && value !== undefined) out[key] = value;
  }
  return out;
}

export function createProxy(target: string) {
  const base = new URL(target);
  const doRequest = base.protocol === 'https:' ? httpsRequest : httpRequest;

  return function proxy(req: IncomingMessage, res: ServerResponse, url: URL): Promise<void> {
    const rest = url.pathname.slice(PROXY_PREFIX.length) || '/';
    const path = (rest.startsWith('/') ? rest : `/${rest}`) + url.search;

    return new Promise<void>((resolve) => {
      const upstream = doRequest(
        {
          protocol: base.protocol,
          hostname: base.hostname,
          port: base.port || (base.protocol === 'https:' ? 443 : 80),
          method: req.method,
          path,
          headers: { ...filterHeaders(req.headers as Record<string, unknown>), host: base.host },
        },
        (up) => {
          res.writeHead(up.statusCode ?? 502, filterHeaders(up.headers as Record<string, unknown>));
          up.pipe(res);
          up.on('end', resolve);
          up.on('error', () => {
            res.destroy();
            resolve();
          });
        },
      );

      upstream.on('error', (error: NodeJS.ErrnoException) => {
        if (!res.headersSent) {
          res.writeHead(502, { 'Content-Type': 'text/html; charset=utf-8' });
          res.end(
            '<!doctype html><meta charset="utf-8"><title>看板未启动</title>' +
              '<body style="font:15px/1.7 system-ui;padding:40px;background:#0f1115;color:#e6e9ef">' +
              '<h2>看板服务未启动</h2><p>先启动它：</p>' +
              '<pre style="background:#161a22;padding:12px;border-radius:8px;overflow:auto">' +
              'cd /root/Financial-assistant/Sequoia-X\n' +
              '.venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787</pre>' +
              `<p style="color:#8b93a7">错误：${error.code ?? error.message}</p></body>`,
          );
        } else {
          res.destroy();
        }
        resolve();
      });

      req.pipe(upstream);
    });
  };
}
