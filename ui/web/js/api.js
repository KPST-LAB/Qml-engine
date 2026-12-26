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
  const blob = await r.blob();
  const kind = open ? viewKind(name, blob.type) : '';
  if (kind && kind !== 'tab') return showFile(engine, id, name, blob, kind);
  const url = URL.createObjectURL(blob);
  if (open) window.open(url, '_blank', 'noopener');
  else { const a = document.createElement('a'); a.href = url; a.download = name || id; a.click(); }
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// files the browser shows by itself in a tab; text kinds by the file name or the type the engine gave
const TAB_TYPES = /^(image|video|audio)\/|^application\/pdf\b/;
const TEXT_EXT = /\.(txt|log|ini|cfg|conf|toml|ya?ml|xml|sql|sh|py|js|mjs|ts|tsx|jsx|c|cc|cpp|h|hpp|cu|cuh|java|go|rs|rb|php|css|scss|tex|srt|vtt)$/i;
//Func how a file is opened in the browser
//  in: file name, MIME type of the content. out: 'tab' (the browser shows it), 'html', 'md', 'csv', 'json', 'text' or
//  'doc' (the engine's text of the file: Office, HWP and other documents)
function viewKind(name, type) {
  const n = (name || '').toLowerCase(), ty = (type || '').toLowerCase();
  if (TAB_TYPES.test(ty) || /\.(png|jpe?g|gif|webp|bmp|svg|pdf|mp4|webm|mov|mp3|wav|ogg|m4a)$/.test(n)) return 'tab';
  if (/\.html?$/.test(n) || ty.startsWith('text/html')) return 'html';
  if (/\.(md|markdown)$/.test(n) || ty.startsWith('text/markdown')) return 'md';
  if (/\.(csv|tsv)$/.test(n) || ty.startsWith('text/csv') || ty.startsWith('text/tab-separated-values')) return 'csv';
  if (/\.json$/.test(n) || ty.startsWith('application/json')) return 'json';
  if (TEXT_EXT.test(n) || ty.startsWith('text/')) return 'text';
  return 'doc';
}

//Func rows of a CSV / TSV text (quoted fields with commas, quotes and line breaks)
//  in: text, separator, row limit. out: [[cell]] (at most limit + 1 rows: one more tells there are more)
function csvRows(tx, sep, limit) {
  const rows = []; let row = [], cell = '', q = false;
  for (let i = 0; i < tx.length && rows.length <= limit; i++) {
    const ch = tx[i];
    if (q) { if (ch === '"') { if (tx[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += ch; }
    else if (ch === '"' && cell === '') q = true;
    else if (ch === sep) { row.push(cell); cell = ''; }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && tx[i + 1] === '\n') i++; row.push(cell); rows.push(row); row = []; cell = ''; }
    else cell += ch;
  }
  if ((cell !== '' || row.length) && rows.length <= limit) { row.push(cell); rows.push(row); }
  return rows;
}

//Func a file shown in a dialog of this page: HTML in a sandboxed frame (its scripts run without this page's origin, so
//  they cannot read the user's key), Markdown drawn, CSV as a table, JSON indented, text as it is (read as UTF-8), and
//  other documents by the text the engine read from them; the file can be downloaded from the dialog
//  in: engine, attachment id, file name, the file content (Blob), kind of viewKind. out: none
async function showFile(engine, id, name, blob, kind) {
  const { h, md, dialog } = await import('./ui.js');
  const dl = () => { const u = URL.createObjectURL(blob); const a = document.createElement('a'); a.href = u; a.download = name || id; a.click(); setTimeout(() => URL.revokeObjectURL(u), 60000); };
  const pre = tx => h('pre', { class: 'fv-text' }, tx);
  let body, note = '';
  if (kind === 'doc') {
    // the engine reads the text of a new file off the request (202 until then): ask a few times before giving up
    let r;
    for (let k = 0; k < 6; k++) {
      r = await raw(`/v1/qml/attachments/${encodeURIComponent(id)}/text?limit=200000`, { engine });
      if (r.status !== 202) break;
      await new Promise(ok => setTimeout(ok, 1500));
    }
    const d = r.status === 200 ? await r.json().catch(() => null) : null;
    if (d && d.text) { body = pre(d.text); if (d.next_offset) note = t('앞부분만 보입니다. 전체는 다운로드하세요.'); }
    else if (r.status === 202) body = h('p', { class: 'muted' }, t('엔진이 이 파일의 글을 읽는 중입니다. 잠시 뒤 다시 여세요.'));
    else body = h('p', { class: 'muted' }, t('이 형식은 화면에서 볼 수 없습니다. 다운로드해서 여세요.'));
  } else {
    const tx = new TextDecoder('utf-8').decode(await blob.arrayBuffer());
    if (kind === 'html') body = h('iframe', { class: 'fv-frame', sandbox: 'allow-scripts allow-popups', srcdoc: tx, title: name || id });
    else if (kind === 'md') body = md(tx);
    else if (kind === 'json') { let s = tx; try { s = JSON.stringify(JSON.parse(tx), null, 2); } catch (e) { /* as written */ } body = pre(s); }
    else if (kind === 'csv') {
      const LIM = 500, rows = csvRows(tx, /\.tsv$/i.test(name || '') || /\t/.test(tx.split('\n')[0]) && !/,/.test(tx.split('\n')[0]) ? '\t' : ',', LIM);
      if (rows.length > LIM) { rows.length = LIM; note = t('처음 {0}행만 보입니다. 전체는 다운로드하세요.', LIM); }
      body = h('div', { class: 'md fv-table' }, h('table', {}, h('thead', {}, h('tr', {}, (rows[0] || []).map(c => h('th', {}, c)))),
        h('tbody', {}, rows.slice(1).map(r => h('tr', {}, r.map(c => h('td', {}, c)))))));
    } else body = pre(tx);
  }
  const d = dialog(name || id, h('div', { class: 'col' }, note ? h('p', { class: 'muted small' }, note) : null, body),
    [{ label: t('다운로드'), run: () => { dl(); return false; } }, { label: t('닫기'), primary: true }]);
  const box = [...document.querySelectorAll('.dlg')].pop();
  if (box) box.classList.add('fv');
  return d;
}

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
// in: engine id. out: [{provider, label, icon, tools: [name]}] without the engine's own qml tools
export async function toolProviders(engine) {
  let me;
  try { me = await api('/v1/qml/me', { engine }); } catch (e) { return []; }
  const seen = new Map();
  for (const tx of me.tools || []) {
    const p = tx.provider || String(tx.name || '').split('__')[0];
    if (!p || p === 'qml') continue;
    if (seen.has(p)) { seen.get(p).tools.push(tx.name); continue; }
    const m = TOOL_LABEL.find(x => x[0].test(p));
    seen.set(p, { provider: p, label: m ? m[1] : p, icon: m ? m[2] : 'tool', tools: [tx.name] });
  }
  return [...seen.values()];
}
