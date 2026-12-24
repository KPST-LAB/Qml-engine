// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Accounts: the login / sign-up screen, my account (password, personal API keys for OpenAI clients) and the
// administrator's account list (approve, stop, role, password reset, delete) and the engines' MCP connections.
import { t, lang, setLang } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, fmtTime, copyText } from './ui.js';
import { S, api } from './api.js';

// in: called with {token, user, role} after a login. out: the login screen element
export function loginBox(done) {
  let mode = 'login', signup = 'off';
  const id = h('input', { class: 'in', placeholder: t('아이디'), autocomplete: 'username', 'aria-label': t('아이디') });
  const pw = h('input', { class: 'in', type: 'password', placeholder: t('비밀번호'), autocomplete: 'current-password', 'aria-label': t('비밀번호') });
  const pw2 = h('input', { class: 'in', type: 'password', placeholder: t('비밀번호 확인'), autocomplete: 'new-password', 'aria-label': t('비밀번호 확인'), hidden: true });
  const msg = h('p', { class: 'muted small' });
  const go = h('button', { class: 'btn p', type: 'submit' }, t('로그인'));
  const swap = h('button', { class: 'btn g', type: 'button', hidden: true, onclick: () => { mode = mode === 'login' ? 'signup' : 'login'; draw(); } });
  const draw = () => {
    const su = mode === 'signup';
    pw2.hidden = !su;
    pw.autocomplete = su ? 'new-password' : 'current-password';
    go.textContent = su ? t('가입 신청') : t('로그인');
    swap.hidden = signup === 'off';
    swap.textContent = su ? t('로그인으로') : t('계정 만들기');
    msg.textContent = su ? (signup === 'approve' ? t('가입하면 관리자가 승인한 뒤 로그인할 수 있습니다.') : t('가입하면 바로 로그인할 수 있습니다.'))
      : signup === 'off' ? t('계정은 관리자에게 요청하십시오.') : '';
    msg.hidden = !msg.textContent;
  };
  const submit = async e => {
    e.preventDefault();
    const user = id.value.trim(), password = pw.value;
    try {
      if (mode === 'signup') {
        if (password !== pw2.value) return toast(t('비밀번호 확인이 다릅니다'), true);
        const d = await api('/api/signup', { json: { user, password } });
        if (d.state !== 'active') { toast(t('가입을 신청했습니다. 관리자가 승인하면 로그인할 수 있습니다')); mode = 'login'; pw.value = pw2.value = ''; return draw(); }
      }
      done(await api('/api/login', { json: { user, password } }));
    } catch (er) { toast(er.message, true); }
  };
  api('/api/config').then(d => { signup = d.signup || 'off'; draw(); }).catch(() => toast(t('서버에 연결하지 못했습니다'), true));
  draw();
  return h('div', { class: 'login' }, h('form', { class: 'box', onsubmit: submit },
    h('div', { class: 'col' }, h('h1', {}, h('span', { class: 'mark' }, 'Q'), 'QML-ENGINE'), msg), id, pw, pw2, go, swap,
    h('button', { class: 'btn g lang', type: 'button', onclick: () => setLang(lang() === 'en' ? 'ko' : 'en') }, icon('globe', 16), lang() === 'en' ? '한국어' : 'English')));
}

// in: none. out: {el, title}: my account (password change, API keys)
export async function accountView() {
  const keys = h('div', { class: 'col', style: 'gap:10px' });
  const drawKeys = async () => {
    const d = await api('/api/keys');
    set(keys, d.keys.length ? h('table', { class: 't' },
      h('thead', {}, h('tr', {}, h('th', {}, t('이름')), h('th', {}, t('만든 때')), h('th', {}, t('마지막 사용')), h('th', {}, ''))),
      h('tbody', {}, d.keys.map(k => h('tr', {}, h('td', {}, k.name || t('(이름 없음)')), h('td', {}, fmtTime(k.created_at)),
        h('td', {}, k.last_used ? fmtTime(k.last_used) : '-'),
        h('td', { class: 'n' }, h('button', { class: 'btn s d', onclick: () => confirmDo(t('"{0}" key를 폐기합니다. 이 key를 쓰는 프로그램은 바로 거부됩니다.', k.name || k.id), t('폐기'),
          async () => { await api('/api/keys/' + encodeURIComponent(k.id), { method: 'DELETE' }); drawKeys(); }) }, t('폐기')))))))
      : h('div', { class: 'muted' }, t('만든 key가 없습니다')));
  };
  const name = h('input', { class: 'in', placeholder: t('key 이름 (예: 노트북 VS Code)'), 'aria-label': t('key 이름') });
  const make = async () => {
    try {
      const d = await api('/api/keys', { json: { name: name.value.trim() } });
      name.value = '';
      const box = h('input', { class: 'in', readonly: true, value: d.key, onfocus: e => e.target.select() });
      dialog(t('새 API key'), h('div', { class: 'col', style: 'gap:10px' },
        h('p', {}, t('이 key는 지금 한 번만 보입니다. 복사해 두십시오.')), box,
        h('p', { class: 'muted small' }, t('OpenAI client 설정: base_url = ') + location.origin + t('/v1, api_key = 위 key'))),
        [{ label: t('복사'), primary: true, run: () => copyText(d.key).then(() => toast(t('복사했습니다')), () => toast(t('복사하지 못했습니다'), true)).then(() => false) }, { label: t('닫기') }]);
      drawKeys();
    } catch (er) { toast(er.message, true); }
  };
  const old = h('input', { class: 'in', type: 'password', placeholder: t('지금 비밀번호'), autocomplete: 'current-password' });
  const nw = h('input', { class: 'in', type: 'password', placeholder: t('새 비밀번호 (8자 이상)'), autocomplete: 'new-password' });
  const change = async () => {
    try {
      await api('/api/password', { json: { old: old.value, new: nw.value } });
      toast(t('비밀번호를 바꿨습니다. 다시 로그인하십시오'));
      S.onLogout();
    } catch (er) { toast(er.message, true); }
  };
  await drawKeys();
  return { title: t('계정'), el: h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('h2', {}, t('계정 · ') + S.user),
    h('div', { class: 'card col', style: 'gap:12px' }, h('b', {}, 'API key'),
      h('p', { class: 'muted small' }, t('OpenAI 호환 프로그램(VS Code, Open WebUI, Python openai 등)에서 이 서버를 쓸 때 넣는 key입니다. 대화와 기억은 이 계정으로 남습니다.')),
      h('div', { class: 'row', style: 'gap:8px' }, name, h('button', { class: 'btn p', onclick: make }, icon('plus'), t('만들기'))), keys),
    h('div', { class: 'card col', style: 'gap:12px' }, h('b', {}, t('비밀번호 바꾸기')), old, nw,
      h('div', {}, h('button', { class: 'btn', onclick: change }, t('바꾸기')))))) };
}

// in: none. out: {el, title}: every account for the administrator
export async function adminUsersView() {
  const list = h('div');
  const STATE = { pending: [t('승인 대기'), 'warn'], active: [t('사용 중'), 'ok'], disabled: [t('정지'), 'bad'] };
  const act = async (u, body, done) => {
    try { await api('/api/admin/users/' + encodeURIComponent(u), { method: 'PATCH', json: body }); toast(done); draw(); }
    catch (er) { toast(er.message, true); }
  };
  const reset = u => {
    const pw = h('input', { class: 'in', type: 'password', placeholder: t('새 비밀번호 (8자 이상)'), autocomplete: 'new-password' });
    dialog(u + t(' 비밀번호 다시 정하기'), pw, [{ label: t('정하기'), primary: true, run: () => act(u, { password: pw.value }, t('비밀번호를 정했습니다')) }, { label: t('취소') }]);
  };
  const draw = async () => {
    const d = await api('/api/admin/users');
    set(list, h('p', { class: 'muted small' }, t('가입 방식: ') + ({ approve: t('관리자 승인'), open: t('누구나'), off: t('가입 받지 않음') }[d.signup] || d.signup) + ' (config.json signup)'),
      h('table', { class: 't' },
        h('thead', {}, h('tr', {}, h('th', {}, t('아이디')), h('th', {}, t('상태')), h('th', {}, t('역할')), h('th', {}, t('가입')), h('th', {}, t('마지막 로그인')),
          h('th', { class: 'n' }, 'key'), h('th', {}, ''))),
        h('tbody', {}, d.users.map(u => h('tr', {},
          h('td', {}, u.user), h('td', {}, h('span', { class: 'tag ' + (STATE[u.state] || ['', ''])[1] }, (STATE[u.state] || [u.state])[0])),
          h('td', {}, u.role === 'admin' ? t('관리자') : t('사용자')), h('td', {}, fmtTime(u.created_at)),
          h('td', {}, u.last_login ? fmtTime(u.last_login) : '-'), h('td', { class: 'n' }, u.keys),
          h('td', { class: 'n' }, h('div', { class: 'row', style: 'gap:6px;justify-content:flex-end' },
            u.state !== 'active' ? h('button', { class: 'btn s p', onclick: () => act(u.user, { state: 'active' }, u.state === 'pending' ? t('승인했습니다') : t('다시 쓰게 했습니다')) }, u.state === 'pending' ? t('승인') : t('정지 풀기')) : null,
            u.state === 'active' && u.user !== S.user ? h('button', { class: 'btn s', onclick: () => act(u.user, { state: 'disabled' }, t('정지했습니다')) }, t('정지')) : null,
            u.user !== S.user ? h('button', { class: 'btn s', onclick: () => act(u.user, { role: u.role === 'admin' ? 'user' : 'admin' }, t('역할을 바꿨습니다')) }, u.role === 'admin' ? t('사용자로') : t('관리자로')) : null,
            h('button', { class: 'btn s', onclick: () => reset(u.user) }, t('비밀번호')),
            u.user !== S.user ? h('button', { class: 'btn s d', onclick: () => confirmDo(t('{0} 계정과 그 key를 지웁니다. 엔진의 대화 기록은 남습니다.', u.user), t('삭제'), async () => {
              try { await api('/api/admin/users/' + encodeURIComponent(u.user), { method: 'DELETE' }); toast(t('지웠습니다')); draw(); } catch (er) { toast(er.message, true); }
            }) }, t('삭제')) : null)))))));
  };
  await draw();
  return { title: t('사용자 관리'), el: h('div', { class: 'page' }, h('div', { class: 'inner' }, h('h2', {}, t('사용자 관리')), list)) };
}

// in: none. out: {el, title}: the remote MCP servers an engine's users may use (engine API /v1/qml/mcp-connections, each
// OpenAI's MCP tool object with access), per chat engine
export async function adminMcpView() {
  const engines = S.engines.filter(e => e.state === 'up');
  let eng = engines.length ? engines[0].id : (S.engines[0] || {}).id;
  const list = h('div');
  const path = l => '/v1/qml/mcp-connections' + (l ? '/' + encodeURIComponent(l) : '');
  const csv = v => v.split(',').map(x => x.trim()).filter(Boolean);
  const form = (c, run) => {
    const f = c || {};
    const label = h('input', { class: 'in', value: f.server_label || '', placeholder: 'server_label', disabled: !!c, 'aria-label': t('이름') });
    const url = h('input', { class: 'in', value: f.server_url || '', placeholder: 'https://example.com/mcp', 'aria-label': t('MCP 서버 주소') });
    const desc = h('input', { class: 'in', value: f.server_description || '', 'aria-label': t('설명') });
    const key = h('input', { class: 'in', type: 'password', autocomplete: 'off', placeholder: f.authorization ? t('바꾸지 않으려면 비워 두세요') : '',
      'aria-label': t('인증 key (Bearer)') });
    const tools = h('input', { class: 'in', value: (f.allowed_tools || []).join(', '), 'aria-label': t('쓸 도구 (쉼표로 구분, 비우면 전부)') });
    const all = f.access === undefined || f.access === 'tenant';
    const who = h('select', { class: 'in', 'aria-label': t('쓸 수 있는 사람') },
      h('option', { value: 'tenant', selected: all }, t('모든 사용자')), h('option', { value: 'list', selected: !all }, t('지정한 사용자 (쉼표로 구분)')));
    const users = h('input', { class: 'in', value: all ? '' : (f.access || []).join(', '), hidden: all, 'aria-label': t('사용자') });
    who.onchange = () => { users.hidden = who.value !== 'list'; };
    const appr = h('select', { class: 'in', 'aria-label': t('호출 승인') },
      h('option', { value: 'never', selected: f.require_approval !== 'always' }, t('필요 없음')),
      h('option', { value: 'always', selected: f.require_approval === 'always' }, t('항상 필요')));
    const row = (lab, el) => h('label', { class: 'col', style: 'gap:4px' }, h('span', { class: 'muted small' }, lab), el);
    const body = h('div', { class: 'col', style: 'gap:10px;min-width:min(440px,80vw)' },
      row(t('이름'), label), row(t('MCP 서버 주소'), url), row(t('설명'), desc), row(t('인증 key (Bearer)'), key),
      row(t('쓸 도구 (쉼표로 구분, 비우면 전부)'), tools), row(t('쓸 수 있는 사람'), who), users, row(t('호출 승인'), appr));
    dialog(c ? t('연결 수정') : t('연결 추가'), body, [{ label: t('취소') }, { label: t('저장'), primary: true, run: async () => {
      const o = { type: 'mcp', server_url: url.value.trim(), server_description: desc.value.trim(),
        allowed_tools: csv(tools.value).length ? csv(tools.value) : null, require_approval: appr.value,
        access: who.value === 'tenant' ? 'tenant' : csv(users.value) };
      if (!c) o.server_label = label.value.trim();
      if (key.value) o.authorization = key.value;
      try { await run(o); toast(t('저장했습니다')); draw(); } catch (er) { toast(er.message, true); return false; }
    } }]);
  };
  const check = async l => {
    try {
      const d = await api(path(l) + '/verify', { method: 'POST', json: {}, engine: eng });
      if (d.ok) toast(t('연결되었습니다: 도구 {0}개', (d.tools || []).length));
      else toast(t('연결하지 못했습니다: {0}', d.error || ''), true);
    } catch (er) { toast(er.message, true); }
  };
  const draw = async () => {
    if (!eng) return set(list, h('div', { class: 'note' }, t('엔진 목록을 불러오지 못했습니다: ')));
    let d;
    try { d = await api(path(), { engine: eng }); } catch (er) { return set(list, h('div', { class: 'note' }, er.message)); }
    const rows = d.data || [];
    set(list,
      h('div', { class: 'row', style: 'gap:8px;margin-bottom:12px' },
        engines.length > 1 ? h('select', { class: 'in', style: 'width:auto', 'aria-label': t('엔진'), onchange: e => { eng = e.target.value; draw(); } },
          engines.map(e => h('option', { value: e.id, selected: e.id === eng }, e.title))) : null,
        h('div', { class: 'grow' }),
        h('button', { class: 'btn p', onclick: () => form(null, o => api(path(), { method: 'POST', json: o, engine: eng })) }, icon('plus'), t('연결 추가'))),
      rows.length ? h('table', { class: 't' },
        h('thead', {}, h('tr', {}, h('th', {}, t('이름')), h('th', {}, t('MCP 서버 주소')), h('th', {}, t('쓸 수 있는 사람')), h('th', {}, t('도구')), h('th', {}, ''))),
        h('tbody', {}, rows.map(c => h('tr', {},
          h('td', {}, h('b', {}, c.server_label), c.server_description ? h('div', { class: 'muted small' }, c.server_description) : null),
          h('td', {}, h('span', { class: 'ell', style: 'max-width:280px;display:inline-block' }, c.server_url),
            c.authorization ? h('span', { class: 'tag', style: 'margin-left:6px' }, 'key') : null),
          h('td', {}, c.access === 'tenant' ? t('모든 사용자') : (c.access || []).join(', ')),
          h('td', {}, c.allowed_tools ? c.allowed_tools.join(', ') : t('전부'),
            c.require_approval === 'always' ? h('span', { class: 'tag warn', style: 'margin-left:6px' }, t('승인')) : null),
          h('td', { class: 'n' }, h('div', { class: 'row', style: 'gap:6px;justify-content:flex-end' },
            h('button', { class: 'btn s', onclick: () => check(c.server_label) }, t('연결 확인')),
            h('button', { class: 'btn s', onclick: () => form(c, o => api(path(c.server_label), { method: 'PATCH', json: o, engine: eng })) }, t('수정')),
            h('button', { class: 'btn s d', onclick: () => confirmDo(t('{0} 연결을 지웁니다.', c.server_label), t('삭제'), async () => {
              try { await api(path(c.server_label), { method: 'DELETE', engine: eng }); toast(t('지웠습니다')); draw(); } catch (er) { toast(er.message, true); }
            }) }, t('삭제')))))))) : h('div', { class: 'note' }, t('연결한 MCP 서버가 없습니다')));
  };
  await draw();
  return { title: t('MCP 연결'), el: h('div', { class: 'page' }, h('div', { class: 'inner' }, h('h2', {}, t('MCP 연결')), list)) };
}

// tool groups (providers) the screen names in words; any other provider is shown by its own name
const TOOL_GROUP = [[/^web$|search|brave|tavily/i, '웹 검색 · 페이지 읽기'], [/weather/i, '날씨'], [/news|rss/i, '뉴스'],
  [/^image$|draw|paint/i, '그림 만들기'], [/^ocr$/i, 'OCR (그림 속 글 읽기)'], [/^document$/i, '문서 만들기 (PDF · Word)'],
  [/^slide$/i, '슬라이드 만들기'], [/^diagram$/i, '도표 만들기']];
// providers of the engine itself and of the client: not set on this screen
const SYS_PROVIDERS = new Set(['qml', 'client']);
// a rule that covers a whole provider for everyone (the only rules this screen writes)
const wideRule = r => r && r.role === '*' && r.agent === '*' && (r.tool === '*' || !r.tool);

//Func the administrator's tool permissions of an engine: per tool group (provider) whether it is allowed, allowed after
//  the user's approval, or blocked, and whether a chat that names no tools offers it to the model (the tenant's default
//  tools). Reads and writes the tenant tool policy of the engine API (/v1/qml/tenants/{tenant}/tools); rules for one
//  role, agent or tool are kept as they are
//  in: none. out: {el, title}
export async function adminToolsView() {
  const engines = S.engines.filter(e => e.state === 'up');
  let eng = engines.length ? engines[0].id : (S.engines[0] || {}).id;
  const list = h('div');
  const draw = async () => {
    if (!eng) return set(list, h('div', { class: 'note' }, t('엔진 목록을 불러오지 못했습니다: ')));
    set(list, h('div', { class: 'muted' }, t('불러오는 중…')));
    let me, doc;
    try {
      me = await api('/v1/qml/me', { engine: eng });
      doc = await api('/v1/qml/tenants/' + encodeURIComponent(me.tenant) + '/tools', { engine: eng });
    } catch (er) { return set(list, h('div', { class: 'note' }, er.message)); }
    const pol = doc.policy || {};
    const rules = pol.rules || [], def = new Set(pol.server_tools || []);
    // the tool groups: those the engine offers this user, those the policy names, those in the default list
    const names = new Map();
    for (const x of me.tools || []) {
      const p = x.provider || String(x.name || '').split('__')[0];
      if (p && !SYS_PROVIDERS.has(p)) { if (!names.has(p)) names.set(p, []); names.get(p).push(String(x.name || '').split('__').slice(1).join('__')); }
    }
    for (const r of rules) if (r.provider && r.provider !== '*' && !SYS_PROVIDERS.has(r.provider) && !names.has(r.provider)) names.set(r.provider, []);
    // and the connected tool servers that no rule names yet (an engine before "providers" does not give them)
    for (const p of [...def, ...(doc.providers || [])]) if (!SYS_PROVIDERS.has(p) && !names.has(p)) names.set(p, []);
    const state = p => {
      const rs = rules.filter(r => r.provider === p && wideRule(r));
      if (rs.some(r => r.effect === 'deny')) return 'deny';
      if (rs.some(r => r.effect === 'approve')) return 'approve';
      if (rs.some(r => r.effect === 'allow')) return 'allow';
      return 'deny';
    };
    const rows = [...names.keys()].sort().map(p => {
      const m = TOOL_GROUP.find(x => x[0].test(p));
      const sel = h('select', { class: 'in', style: 'width:auto', 'aria-label': p + ' ' + t('사용') },
        h('option', { value: 'allow', selected: state(p) === 'allow' }, t('허용')),
        h('option', { value: 'approve', selected: state(p) === 'approve' }, t('승인 후 실행')),
        h('option', { value: 'deny', selected: state(p) === 'deny' }, t('차단')));
      const on = h('input', { type: 'checkbox', checked: def.has(p), 'aria-label': p + ' ' + t('기본 제공') });
      const narrow = rules.filter(r => r.provider === p && !wideRule(r)).length;
      sel.onchange = () => { on.disabled = sel.value === 'deny'; if (on.disabled) on.checked = false; };
      on.disabled = state(p) === 'deny';
      return { p, sel, on, was: state(p), tr: h('tr', {},
        h('td', {}, h('b', {}, m ? t(m[1]) : p), h('div', { class: 'muted small' }, p + (names.get(p).length ? ' · ' + names.get(p).join(', ') : ''))),
        h('td', {}, sel), h('td', {}, h('label', { class: 'row', style: 'gap:6px' }, on, t('채팅에 기본으로'))),
        h('td', { class: 'muted small' }, narrow ? t('세부 규칙 {0}개 유지', narrow) : '')) };
    });
    const save = async () => {
      const keep = rules.filter(r => !(names.has(r.provider) && wideRule(r)));
      // "blocked" is written as a deny rule, so the group stays on this screen. A group that no wide rule names was blocked
      // for lack of a rule: left without one, or a deny would also stop the narrow rules that allow it to some
      const denied = p => rules.some(r => r.provider === p && wideRule(r) && r.effect === 'deny');
      const add = rows.filter(x => x.sel.value !== 'deny' || x.was !== 'deny' || denied(x.p))
        .map(x => ({ effect: x.sel.value, role: '*', agent: '*', provider: x.p, tool: '*', max_risk: 3 }));
      const st = rows.filter(x => x.sel.value !== 'deny' && x.on.checked).map(x => x.p);
      const next = { ...pol, rules: [...keep, ...add],
        server_tools: [...(pol.server_tools || []).filter(p => !names.has(p)), ...st] };
      // "after approval" works only when the engine shows such tools and waits for the user's answer
      // (approver "user"); a policy that already waits keeps its approver
      if (add.some(r => r.effect === 'approve') && pol.approval !== 'wait') { next.approval = 'wait'; next.approver = 'user'; }
      try {
        await api('/v1/qml/tenants/' + encodeURIComponent(me.tenant) + '/tools', { method: 'PUT', json: next, engine: eng });
        toast(t('저장했습니다')); draw();
      } catch (er) { toast(er.message, true); }
    };
    set(list,
      h('div', { class: 'row', style: 'gap:8px;margin-bottom:12px' },
        engines.length > 1 ? h('select', { class: 'in', style: 'width:auto', 'aria-label': t('엔진'), onchange: e => { eng = e.target.value; draw(); } },
          engines.map(e => h('option', { value: e.id, selected: e.id === eng }, e.title))) : null,
        h('span', { class: 'tag' }, 'tenant ' + me.tenant),
        doc.stored === false ? h('span', { class: 'tag warn' }, t('저장된 정책 없음')) : null,
        h('div', { class: 'grow' }),
        h('button', { class: 'btn p', onclick: save }, t('저장'))),
      h('p', { class: 'muted small', style: 'margin:0 0 10px' }, t('허용: 모델이 바로 씁니다. 승인 후 실행: 사용자가 대화에서 허용해야 실행됩니다. 기본으로: 도구를 따로 고르지 않은 채팅에서 모델에게 보입니다. 이 화면의 설정은 이 tenant의 모든 사용자에게 적용됩니다.')),
      rows.length ? h('table', { class: 't' },
        h('thead', {}, h('tr', {}, h('th', {}, t('도구')), h('th', {}, t('사용')), h('th', {}, t('기본 제공')), h('th', {}, ''))),
        h('tbody', {}, rows.map(x => x.tr))) : h('div', { class: 'note' }, t('이 엔진에 등록된 도구가 없습니다')));
  };
  await draw();
  return { title: t('도구 권한'), el: h('div', { class: 'page' }, h('div', { class: 'inner' }, h('h2', {}, t('도구 권한')), list)) };
}
