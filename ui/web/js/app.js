// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Entry: login / sign-up (account.js), the shell with the left menu, and the hash router.
import { t, lang, setLang } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, fmtTime } from './ui.js';
import { S, api, loadEngines, defaultEngine, engineLabel } from './api.js';
import { chatView } from './chat.js';
import { libraryView } from './library.js';
import { tasksView } from './tasks.js';
import { skillsView } from './skills.js';
import { usageView } from './usage.js';
import { monitorView } from './monitor.js';
import { enginesView } from './engines.js';
import { loginBox, accountView, adminUsersView, adminMcpView, adminToolsView } from './account.js';

const root = document.getElementById('app');
let shell = null, sessions = [], filter = '';

S.onLogout = () => { localStorage.removeItem('qc.token'); S.token = ''; shell = null; route(); };

// in: {token, user, role} of /api/login. out: none
function loggedIn(d) {
  S.token = d.token; S.user = d.user; S.admin = d.role === 'admin';
  localStorage.setItem('qc.token', d.token); localStorage.setItem('qc.user', d.user);
  location.hash = '#/';
  route();
}

// in: account id. out: short text of the round account mark
const avatarOf = u => (u || '?').slice(0, 2).toUpperCase();

function loginView() { set(root, loginBox(loggedIn)); }

// in: none. out: none; reloads the recent chat list in the left menu
export async function refreshSessions() {
  try { sessions = (await api('/api/sessions')).sessions || []; } catch (e) { sessions = []; }
  drawRecent();
}
// An agent's runs are chats of that agent: the engine numbers them per owner, so the agent id is part of the key.
export const sessionInfo = (engine, id, agent = '') => sessions.find(s => s.engine === engine && String(s.id) === String(id) && (s.agent || '') === agent);
// in: engine id, session id, owner agent id ('' = the user's own chat). out: hash of the chat screen
export const chatHref = (engine, id, agent = '') => `#/c/${encodeURIComponent(engine)}/${encodeURIComponent(id)}` + (agent ? '/' + encodeURIComponent(agent) : '');

function drawRecent() {
  if (!shell) return;
  const cur = location.hash;
  const list = sessions.filter(s => !filter || (s.title || '').toLowerCase().includes(filter.toLowerCase()));
  set(shell.recent, list.length ? list.map(s => {
    const href = chatHref(s.engine, s.id, s.agent || '');
    return h('a', { class: 'nav' + (cur === href ? ' on' : ''), href, title: s.title || '' },
      s.encrypted ? icon('lock', 14) : null,
      h('span', { class: 'ell grow' }, s.title || t('제목 없는 대화')),
      h('button', { class: 'ib s del', 'aria-label': t('대화 삭제'), onclick: e => { e.preventDefault(); delSession(s); } }, icon('trash', 15)));
  }) : h('div', { class: 'muted small', style: 'padding:8px 12px' }, filter ? t('찾는 대화가 없습니다') : t('아직 대화가 없습니다')));
}

function delSession(s) {
  confirmDo(t('"{0}" 대화를 삭제합니다. 되돌릴 수 없습니다.', s.title || t('제목 없는 대화')), t('삭제'), async () => {
    try {
      await api(`/v1/qml/sessions/${encodeURIComponent(s.id)}`, { method: 'DELETE', engine: s.engine, agent: s.agent || '' });
      if (location.hash === chatHref(s.engine, s.id, s.agent || '')) location.hash = '#/';
      setTimeout(refreshSessions, 600);
    } catch (e) { toast(e.message, true); }
  });
}

async function showNotices() {
  const d = await api('/api/notices');
  const body = h('div', { class: 'col', style: 'gap:10px' }, d.notices.length ? d.notices.map(n =>
    h('div', { class: 'card', style: 'padding:14px' },
      h('div', { class: 'row' }, h('span', { class: 'tag blue' }, t(n.source)), h('b', { class: 'grow ell' }, n.title),
        h('span', { class: 'muted small' }, fmtTime(n.at))),
      h('p', { style: 'margin-top:8px;white-space:pre-wrap;max-height:180px;overflow:auto' }, n.text || t('(내용 없음)'))))
    : h('div', { class: 'empty' }, t('받은 알림이 없습니다')));
  dialog(t('알림 · 보고'), body, [{ label: t('닫기'), primary: true }]);
  await api('/api/notices/read', { method: 'POST' });
  drawNoticeCount();
}
export async function drawNoticeCount() {
  if (!shell) return;
  try {
    const n = (await api('/api/notices')).unread;
    set(shell.bell, icon('bell'), t('알림 · 보고'), n ? h('span', { class: 'cnt' }, n) : null);
  } catch (e) { /* the menu stays as it is */ }
}

function buildShell() {
  const nav = (key, ic, label, href) => h('a', { class: 'nav', href, 'data-k': key }, icon(ic), label);
  const recent = h('div', { class: 'recent' });
  const search = h('input', { class: 'in', placeholder: t('대화 제목으로 검색'), hidden: true, 'aria-label': t('대화 검색'),
    oninput: e => { filter = e.target.value; drawRecent(); } });
  const bell = h('button', { class: 'nav', onclick: showNotices });
  const engine = h('a', { class: 'nav', href: '#/engines', 'data-k': 'engines' });
  const side = h('nav', { class: 'side', 'aria-label': t('메뉴') },
    h('div', { class: 'brand' }, h('span', { class: 'mark' }, 'Q'), 'QML-ENGINE'),
    h('a', { class: 'btn p', href: '#/', style: 'margin-bottom:6px' }, icon('edit'), t('새 대화')),
    h('button', { class: 'nav', onclick: () => { search.hidden = !search.hidden; if (!search.hidden) search.focus(); } }, icon('search'), t('대화 검색')),
    search,
    nav('lib', 'folder', t('내 자료'), '#/lib'),
    nav('tasks', 'clock', t('예약 작업'), '#/tasks'),
    nav('skills', 'box', t('스킬'), '#/skills'),
    nav('usage', 'chart', t('사용량'), '#/usage'),
    nav('monitor', 'radio', t('모니터'), '#/monitor'),
    nav('account', 'lock', t('계정 · API key'), '#/account'),
    S.admin ? nav('admin', 'panel', t('사용자 관리'), '#/admin/users') : null,
    S.admin ? nav('mcp', 'tool', t('MCP 연결'), '#/admin/mcp') : null,
    S.admin ? nav('tools', 'lock', t('도구 권한'), '#/admin/tools') : null,
    h('div', { class: 'lab' }, t('최근 대화')),
    recent,
    h('div', { class: 'foot' }, bell, engine,
      h('button', { class: 'nav', onclick: () => setLang(lang() === 'en' ? 'ko' : 'en') }, icon('globe'), lang() === 'en' ? '한국어' : 'English'),
      h('div', { class: 'nav', style: 'cursor:default' }, h('span', { class: 'avatar' }, avatarOf(S.user)),
        h('span', { class: 'grow ell' }, S.user),
        h('button', { class: 'ib s', 'aria-label': t('다른 계정으로 바꾸기'), title: t('다른 계정으로 바꾸기'), onclick: async () => {
          try { await api('/api/logout', { method: 'POST' }); } catch (e) { /* token is dropped below anyway */ }
          S.onLogout();
        } }, icon('logout')))));
  const title = h('h1', { class: 'ell' }, 'QML-ENGINE');
  const view = h('div', { class: 'view' });
  const el = h('div', { class: 'shell' }, side,
    h('div', { class: 'scrim', onclick: () => el.classList.remove('open') }),
    h('div', { class: 'main' },
      h('header', { class: 'topbar' },
        h('button', { class: 'ib', 'aria-label': t('메뉴 열기'), onclick: () => el.classList.add('open') }, icon('menu', 22)),
        title,
        h('a', { class: 'ib', 'aria-label': t('내 자료'), href: '#/lib' }, icon('folder', 20)),
        h('a', { class: 'ib', 'aria-label': t('새 대화'), href: '#/', style: 'color:var(--blue)' }, icon('edit', 22))),
      view));
  side.addEventListener('click', e => { if (e.target.closest('a')) el.classList.remove('open'); });
  return { el, side, recent, view, title, bell, engine };
}

// in: text for the phone top bar. out: none
export function setTitle(tx) { if (shell) shell.title.textContent = tx; document.title = tx + ' · QML-ENGINE'; }

const ROUTES = [
  [/^#\/?$/, 'chat', () => chatView(null, null)],
  [/^#\/c\/([^/]+)\/([^/]+)(?:\/([^/]+))?$/, 'chat', m => chatView(decodeURIComponent(m[1]), decodeURIComponent(m[2]), m[3] ? decodeURIComponent(m[3]) : '')],
  [/^#\/lib$/, 'lib', () => libraryView()],
  [/^#\/tasks$/, 'tasks', () => tasksView()],
  [/^#\/skills$/, 'skills', () => skillsView()],
  [/^#\/usage$/, 'usage', () => usageView()],
  [/^#\/monitor$/, 'monitor', () => monitorView()],
  [/^#\/engines$/, 'engines', () => enginesView()],
  [/^#\/account$/, 'account', () => accountView()],
  [/^#\/admin\/users$/, 'admin', () => adminUsersView()],
  [/^#\/admin\/mcp$/, 'mcp', () => adminMcpView()],
  [/^#\/admin\/tools$/, 'tools', () => adminToolsView()],
];
let leave = null;   // cleanup of the current view (stop a stream, a timer)

let ready = null;   // first load of the engine list after login; every route call waits for it
let routeNo = 0;    // only the newest route call draws its view

async function route() {
  if (!S.token) { ready = null; return loginView(); }
  const no = ++routeNo;
  if (!shell) {
    try { S.admin = !!(await api('/api/me')).admin; } catch (e) { if (!S.token) return loginView(); }
    if (no !== routeNo || !S.token) return;
    shell = buildShell();
    set(root, shell.el);
    ready = loadEngines().catch(e => { if (S.token) toast(t('엔진 목록을 불러오지 못했습니다: ') + e.message, true); })
      .then(() => { if (S.token) { refreshSessions(); drawNoticeCount(); } });
  }
  await ready;
  if (no !== routeNo || !S.token) return;
  set(shell.engine, icon('cpu'), h('span', { class: 'ell' }, S.engines.length ? engineLabel(defaultEngine()) : t('엔진 · 모델')));
  const hash = location.hash || '#/';
  const hit = ROUTES.map(r => [r, hash.match(r[0])]).find(x => x[1]);
  if (!hit) { location.hash = '#/'; return; }
  if (leave) { try { leave(); } catch (e) { /* view already gone */ } leave = null; }
  shell.side.querySelectorAll('[data-k]').forEach(a => a.classList.toggle('on', a.dataset.k === hit[0][1] && hit[0][1] !== 'chat'));
  drawRecent();
  try {
    const v = await hit[0][2](hit[1]);
    if (no !== routeNo) { if (v.leave) v.leave(); return; }
    set(shell.view, v.el);
    leave = v.leave || null;
    setTitle(v.title || 'QML-ENGINE');
    if (v.shown) v.shown();
  } catch (e) {
    set(shell.view, h('div', { class: 'page' }, h('div', { class: 'note' }, t('화면을 열지 못했습니다: ') + e.message)));
  }
}

window.addEventListener('hashchange', route);
setInterval(drawNoticeCount, 30000);
route();
