// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Small DOM helpers, icons, formatters, dialog, toast and a safe markdown renderer.
import { t, lang } from './lang.js';

// in: tag, attributes ({class, onclick, ...}), children (nodes, strings, arrays, null). out: element
export function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'class') e.className = v;
    else if (k === 'value') e.value = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  add(e, kids);
  return e;
}
function add(e, kids) {
  for (const k of kids) {
    if (k == null || k === false) continue;
    if (Array.isArray(k)) add(e, k);
    else e.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
}
// in: parent, new children. out: parent with only those children
export function set(e, ...kids) { e.replaceChildren(); add(e, kids); return e; }

const P = {
  plus: 'M5 12h14M12 5v14',
  search: 'm21 21-4.3-4.3M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16Z',
  folder: 'M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z',
  clock: 'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20ZM12 6v6l4 2',
  bot: 'M12 8V4H8M6 8h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2ZM2 14h2M20 14h2M15 13v2M9 13v2',
  chart: 'M3 3v18h18M7 16v-5M12 16V8M17 16v-3',
  cpu: 'M6 4h12a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM9 9h6v6H9ZM9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3',
  lock: 'M5 11h14a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2ZM7 11V7a5 5 0 0 1 10 0v4',
  up: 'm5 12 7-7 7 7M12 19V5',
  stop: 'M7 7h10v10H7Z',
  file: 'M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7ZM14 2v4a2 2 0 0 0 2 2h4',
  image: 'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM9 11a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM21 15l-3.1-3.1a2 2 0 0 0-2.8 0L6 21',
  video: 'm16 13 5.2 3.5a.5.5 0 0 0 .8-.4V7.9a.5.5 0 0 0-.8-.4L16 10.5M4 6h10a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2Z',
  db: 'M12 8c5 0 9-1.3 9-3s-4-3-9-3-9 1.3-9 3 4 3 9 3ZM3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5M3 12c0 1.7 4 3 9 3s9-1.3 9-3',
  globe: 'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20ZM12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20M2 12h20',
  sun: 'M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M6.3 17.7l-1.4 1.4M19.1 4.9l-1.4 1.4',
  rss: 'M4 11a9 9 0 0 1 9 9M4 4a16 16 0 0 1 16 16M5 20a1 1 0 1 0 0-2 1 1 0 0 0 0 2Z',
  tool: 'M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9Z',
  check: 'M20 6 9 17l-5-5',
  down: 'm6 9 6 6 6-6',
  copy: 'M10 8h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H10a2 2 0 0 1-2-2V10a2 2 0 0 1 2-2ZM4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2',
  menu: 'M4 6h16M4 12h16M4 18h16',
  edit: 'M12 20h9M16.4 3.6a2 2 0 0 1 2.9 2.9L7 18.8 3 20l1.2-4Z',
  x: 'M18 6 6 18M6 6l12 12',
  download: 'M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3',
  trash: 'M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2',
  play: 'm6 3 14 9-14 9Z',
  bell: 'M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9M10.3 21a1.9 1.9 0 0 0 3.4 0',
  logout: 'M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9',
  panel: 'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM15 3v18',
  slides: 'M2 3h20M21 3v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V3M7 21l5-5 5 5',
  box: 'M21 8a2 2 0 0 0-1-1.7l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.7l7 4a2 2 0 0 0 2 0l7-4a2 2 0 0 0 1-1.7ZM3.3 7 12 12l8.7-5M12 22V12',
  radio: 'M4.9 19.1a10 10 0 0 1 0-14.2M7.8 16.2a6 6 0 0 1 0-8.4M12 14a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM16.2 7.8a6 6 0 0 1 0 8.4M19.1 4.9a10 10 0 0 1 0 14.2',
};
// in: icon name, pixel size, stroke width. out: svg element (Lucide-style line icon)
export function icon(name, size = 18, sw = 1.6) {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [k, v] of Object.entries({ width: size, height: size, viewBox: '0 0 24 24', fill: 'none',
    stroke: 'currentColor', 'stroke-width': sw, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' })) s.setAttribute(k, v);
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  p.setAttribute('d', P[name] || P.file);
  s.append(p);
  return s;
}

export const fmtNum = n => (Number(n) || 0).toLocaleString(lang() === 'ko' ? 'ko-KR' : 'en-US');
export function fmtBytes(n) {
  n = Number(n) || 0;
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
  if (n < 1073741824) return (n / 1048576).toFixed(1) + ' MB';
  return (n / 1073741824).toFixed(2) + ' GB';
}
// in: unix time in seconds, milliseconds or microseconds. out: "MM-DD HH:MM" local time
export function fmtTime(tx) {
  tx = Number(tx) || 0;
  if (!tx) return '-';
  if (tx > 1e14) tx /= 1000;
  if (tx < 1e11) tx *= 1000;
  const d = new Date(tx), z = x => String(x).padStart(2, '0');
  return `${z(d.getMonth() + 1)}-${z(d.getDate())} ${z(d.getHours())}:${z(d.getMinutes())}`;
}
// in: file name or MIME type. out: icon name
export function fileIcon(name, type) {
  const s = ((type || '') + ' ' + (name || '')).toLowerCase();
  if (/image|\.(png|jpe?g|gif|webp|bmp)\b/.test(s)) return 'image';
  if (/video|\.(mp4|mov|webm|mkv)\b/.test(s)) return 'video';
  if (/presentation|\.pptx?\b/.test(s)) return 'slides';
  return 'file';
}

export function toast(msg, bad) {
  const tx = h('div', { class: 'toast' + (bad ? ' bad' : '') }, msg);
  document.getElementById('toasts').append(tx);
  setTimeout(() => tx.remove(), bad ? 6000 : 3000);
}

//Func text to the clipboard. navigator.clipboard exists only on HTTPS or localhost; on plain http (a server reached
//  by its address) the text goes through a hidden text box and the browser's copy command instead
//  in: text. out: Promise, resolved when copied, rejected when the browser refused
export function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
  return new Promise((ok, no) => {
    const ta = document.createElement('textarea');
    ta.value = text; ta.setAttribute('readonly', ''); ta.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0';
    document.body.append(ta); ta.select(); ta.setSelectionRange(0, text.length);
    let done = false;
    try { done = document.execCommand('copy'); } catch (e) { done = false; }
    ta.remove();
    done ? ok() : no(new Error('copy refused'));
  });
}
// in: text, label of the button. out: a small copy button that tells the result
export function copyBtn(text, label) {
  return h('button', { class: 'ib s', 'aria-label': label, title: t('복사'),
    onclick: () => copyText(text).then(() => toast(t('복사했습니다')), () => toast(t('복사하지 못했습니다'), true)) }, icon('copy'));
}

// in: title, body node, buttons [{label, primary, danger, run}] (run returning false keeps it open).
// out: {close}
export function dialog(title, body, buttons = []) {
  const close = () => ov.remove();
  const ov = h('div', { class: 'ov', onclick: e => { if (e.target === ov) close(); } },
    h('div', { class: 'dlg', role: 'dialog', 'aria-modal': 'true', 'aria-label': title },
      h('div', { class: 'row' }, h('h2', { class: 'grow' }, title),
        h('button', { class: 'ib s', 'aria-label': t('닫기'), onclick: close }, icon('x'))),
      body,
      buttons.length ? h('div', { class: 'row', style: 'justify-content:flex-end' }, buttons.map(b =>
        h('button', { class: 'btn' + (b.primary ? ' p' : '') + (b.danger ? ' d' : ''), onclick: async () => {
          if (!b.run || (await b.run()) !== false) close();
        } }, b.label))) : null));
  document.body.append(ov);
  return { close };
}
export function confirmDo(text, label, run) {
  dialog(t('확인'), h('p', {}, text), [{ label: t('취소') }, { label, danger: true, run }]);
}
// in: aria label, initial state, change handler. out: switch button
export function toggle(label, on, change, disabled) {
  const b = h('button', { class: 'switch', role: 'switch', 'aria-checked': String(!!on), 'aria-label': label,
    disabled, onclick: () => { const v = b.getAttribute('aria-checked') !== 'true'; b.setAttribute('aria-checked', String(v)); change(v); } },
    h('span'));
  return b;
}

const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
// LaTeX symbols of the short formulas a model writes in plain text ("$\rightarrow$", "$4.0^\circ\text{C}$", "$30\%$")
const TEX = { rightarrow: '→', to: '→', leftarrow: '←', gets: '←', Rightarrow: '⇒', Leftarrow: '⇐', leftrightarrow: '↔',
  Leftrightarrow: '⇔', uparrow: '↑', downarrow: '↓', times: '×', div: '÷', cdot: '·', le: '≤', leq: '≤', ge: '≥', geq: '≥',
  ne: '≠', neq: '≠', approx: '≈', pm: '±', infty: '∞', sim: '∼', circ: '°', degree: '°', mu: 'μ', alpha: 'α', beta: 'β',
  Delta: 'Δ', delta: 'δ', sigma: 'σ', lambda: 'λ', pi: 'π', checkmark: '✓', bullet: '•', ldots: '…', cdots: '⋯', quad: ' ', ',': ' ' };
// in: f — the inside of $...$, already HTML-escaped
// out: the formula as text (sup / sub tags), or null when it has a command not known here (then it stays as written)
function texText(f) {
  let tx = f.replace(/\\(?:text|mathrm|mathbf|textbf|mbox|operatorname)\s*\{([^{}]*)\}/g, '$1')
    .replace(/\^\s*\{?\s*\\circ\s*\}?/g, '°')
    .replace(/\\([%$#&_{}])/g, '$1')
    .replace(/\\([A-Za-z]+|,)/g, (all, n) => TEX[n] !== undefined ? TEX[n] : '\u0000');
  if (tx.includes('\u0000') || tx.includes('\\')) return null;
  tx = tx.replace(/\^\{([^{}]*)\}/g, '<sup>$1</sup>').replace(/_\{([^{}]*)\}/g, '<sub>$1</sub>')
    .replace(/\^([\w.+-])/g, '<sup>$1</sup>').replace(/_(\w)/g, '<sub>$1</sub>');
  return /[{}^]/.test(tx) ? null : tx.replace(/\s+/g, ' ').trim();
}
// in: s — one line of markdown; made — ids of the files this answer made (null: not known yet, while the answer streams)
// out: HTML of the line
function inline(s, made) {
  return esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    // a short formula with a LaTeX command or a power / index; "$5 and $10" (no command) stays as written
    .replace(/\$([^$\n]{1,120})\$/g, (all, f) => /[\\^_]/.test(f) ? ((tx => tx === null ? all : tx)(texText(f))) : all)
    // a file link of the engine, whatever the model put before the path ("https://some.host", "sandbox:"): a file of
    // this chat opens on a click; any other id is no file of this chat
    // ("https://v1.qml.attachments/ID/content": the path written as a host name, by Gemma)
    .replace(/!?\[([^\]]+)\]\((?:[A-Za-z][\w+.-]*:(?:\/\/[^\s)\/]*)?)?\/v1\/qml\/attachments\/([\w-]+)[^\s)]*\)/g,
      (all, tx, id) => !made ? tx : made.has(id) ? `<a href="#" data-att="${id}">${tx}</a>` : tx + t(' <span class="muted small">(파일 없음)</span>'))
    .replace(/!?\[([^\]]+)\]\((?:[A-Za-z][\w+.-]*:)?\/\/v1\.qml\.attachments\/([\w-]+)[^\s)]*\)/g,
      (all, tx, id) => !made ? tx : made.has(id) ? `<a href="#" data-att="${id}">${tx}</a>` : tx + t(' <span class="muted small">(파일 없음)</span>'))
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
// in: markdown text from the model; made — ids of the files of the chat (optional, see inline); open — called with a
// file id when its link is clicked
// out: div.md (text is escaped before any tag is added)
export function md(text, made, open) {
  const out = [];
  const lines = (text || '').split('\n');
  let i = 0, para = [];
  const flush = () => { if (para.length) { out.push('<p>' + para.map(l => inline(l, made)).join('<br>') + '</p>'); para = []; } };
  // in: a line. out: {ind, ord, num, text} of a list item, or null
  const item = l => {
    const m = /^(\s*)([-*]|(\d{1,9})\.)\s+(.*)$/.exec(l);
    return m && { ind: m[1].replace(/\t/g, '    ').length, ord: m[3] !== undefined, num: +m[3], text: m[4] };
  };
  // in: none (the item at line i). out: its list: blank lines between items keep one list, deeper items are lists inside
  // the item above, an indented line goes on with its item, a numbered list starts with its first number
  const list = () => {
    const first = item(lines[i]), li = [];
    while (i < lines.length) {
      let k = i;
      while (k < lines.length && !lines[k].trim()) k++;
      const it = k < lines.length ? item(lines[k]) : null;
      if (it && li.length && it.ind >= first.ind + 2) { i = k; li[li.length - 1] += list(); }
      else if (it && it.ord === first.ord && it.ind > first.ind - 2) { i = k + 1; li.push(inline(it.text, made)); }
      else if (!it && k === i && li.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*(```|\|)/.test(lines[i])) li[li.length - 1] += '<br>' + inline(lines[i++].trim(), made);
      else break;
    }
    const tag = first.ord ? 'ol' : 'ul';
    return '<' + tag + (first.ord && first.num !== 1 ? ' start="' + first.num + '"' : '') + '>' + li.map(x => '<li>' + x + '</li>').join('') + '</' + tag + '>';
  };
  while (i < lines.length) {
    const ln = lines[i];
    if (/^```/.test(ln)) {
      flush();
      const buf = [];
      for (i++; i < lines.length && !/^```/.test(lines[i]); i++) buf.push(lines[i]);
      i++;
      out.push('<pre><code>' + esc(buf.join('\n')) + '</code></pre>');
    } else if (/^#{1,4}\s/.test(ln)) {
      flush();
      out.push('<h3>' + inline(ln.replace(/^#+\s/, ''), made) + '</h3>');
      i++;
    } else if (/^ {0,3}([-*_])( *\1){2,}\s*$/.test(ln)) {
      flush();
      out.push('<hr>');
      i++;
    } else if (/^ {0,3}>/.test(ln)) {
      flush();
      const buf = [];
      for (; i < lines.length && /^ {0,3}>/.test(lines[i]); i++) buf.push(inline(lines[i].replace(/^ {0,3}> ?/, ''), made));
      out.push('<blockquote>' + buf.join('<br>') + '</blockquote>');
    } else if (item(ln)) {
      flush();
      out.push(list());
    } else if (/^\s*\|.*\|\s*$/.test(ln) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      flush();
      const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => inline(c.trim(), made));
      let tx = '<table><thead><tr>' + cells(ln).map(c => '<th>' + c + '</th>').join('') + '</tr></thead><tbody>';
      for (i += 2; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++) tx += '<tr>' + cells(lines[i]).map(c => '<td>' + c + '</td>').join('') + '</tr>';
      out.push(tx + '</tbody></table>');
    } else if (!ln.trim()) { flush(); i++; } else { para.push(ln); i++; }
  }
  flush();
  const d = h('div', { class: 'md' });
  d.innerHTML = out.join('');
  if (open) d.addEventListener('click', e => {
    const a = e.target.closest('a[data-att]');
    if (a) { e.preventDefault(); open(a.dataset.att); }
  });
  return d;
}
