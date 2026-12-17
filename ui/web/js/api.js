// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Requests to the qml-chat server (/api/*) and, through its relay, to the engine (/v1/*).
import { t, lang } from './lang.js';

export const S = {
  token: localStorage.getItem('qc.token') || '',
  user: localStorage.getItem('qc.user') || '',
  engines: [],      // cards from /api/engines
  defaults: {},     // default engine per scope (chat / task / agent)
  onLogout: null,
};

// in: path, {method, json, body, engine, agent, headers, kind}; agent = owner agent of the chat the call is about.
// out: fetch Response (401 logs out)
export async function raw(path, o = {}) {
  const headers = { Authorization: 'Bearer ' + S.token, ...(o.headers || {}) };
  if (o.engine) headers['X-QML-Engine'] = o.engine;
  if (o.agent) headers['X-QML-Agent'] = o.agent;
  if (o.kind) headers['X-QML-UI-Kind'] = o.kind;
  headers['X-QML-UI-Lang'] = lang();
  let body = o.body;
  if (o.json !== undefined) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(o.json); }
  const r = await fetch(path, { method: o.method || (body ? 'POST' : 'GET'), headers, body, signal: o.signal });
  if (r.status === 401 && S.onLogout) S.onLogout();
  return r;
}

// in: same as raw. out: parsed JSON; throws Error(message) on a non-2xx status
export async function api(path, o = {}) {
  const r = await raw(path, o);
  let d = null;
  try { d = await r.json(); } catch (e) { d = null; }
  if (!r.ok) {
    const er = d && d.error;
    const err = new Error((er && (er.message || er.code)) || ('HTTP ' + r.status));
    err.status = r.status;
    err.code = er && er.code;
    throw err;
  }
  return d || {};
}

export async function loadEngines() {
  const d = await api('/api/engines');
  S.engines = d.engines || [];
  S.defaults = d.default || {};
  return S.engines;
}
// in: scope (chat / task / agent). out: id of the default engine for it
export function defaultEngine(scope = 'chat') {
  const id = S.defaults[scope] || S.defaults.chat;
  return (S.engines.find(e => e.id === id) || S.engines[0] || {}).id || '';
}
export const engineOf = id => S.engines.find(e => e.id === id) || { id, title: id, state: 'down' };
export const engineLabel = id => { const e = engineOf(id); return e.title + (e.model ? ' · ' + e.model : ''); };

// in: engine id, attachment id, file name, open in a new tab instead of saving. out: none
export async function fetchFile(engine, id, name, open) {
  const r = await raw(`/v1/qml/attachments/${encodeURIComponent(id)}/content`, { engine });
  if (!r.ok) throw new Error(t('파일을 불러오지 못했습니다 (HTTP ') + r.status + ')');
  const url = URL.createObjectURL(await r.blob());
  if (open) window.open(url, '_blank', 'noopener');
  else { const a = document.createElement('a'); a.href = url; a.download = name || id; a.click(); }
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// in: engine id, File, chat id. out: the engine's Attachment object
export async function upload(engine, file, chatId) {
  const q = new URLSearchParams({ name: file.name });
  if (chatId) q.set('chat_id', chatId);
  return api('/v1/qml/attachments?' + q, { method: 'POST', engine, body: file,
    headers: { 'Content-Type': file.type || 'application/octet-stream' } });
}

// Server tool providers the engine reports for this user, with Korean labels for common ones.
const TOOL_LABEL = [[/search|web|brave|tavily/i, t('웹 검색'), 'globe'], [/weather/i, t('날씨'), 'sun'],
  [/rss|news/i, t('뉴스'), 'rss'], [/ocr/i, 'OCR', 'file'], [/image|draw|paint/i, t('그림 만들기'), 'image'],
  [/doc|slide|pptx|office/i, t('문서 만들기'), 'slides']];
// in: engine id. out: [{provider, label, icon}] without the engine's own qml tools
export async function toolProviders(engine) {
  let me;
  try { me = await api('/v1/qml/me', { engine }); } catch (e) { return []; }
  const seen = new Map();
  for (const tx of me.tools || []) {
    const p = tx.provider || String(tx.name || '').split('__')[0];
    if (!p || p === 'qml' || seen.has(p)) continue;
    const m = TOOL_LABEL.find(x => x[0].test(p));
    seen.set(p, { provider: p, label: m ? m[1] : p, icon: m ? m[2] : 'tool' });
  }
  return [...seen.values()];
}
