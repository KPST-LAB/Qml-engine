// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Usage screen: tokens and processing time this server counted from the answers it relayed.
import { t, lang } from './lang.js';
import { h, set, fmtNum } from './ui.js';
import { api, engineLabel } from './api.js';

const KIND = { chat: t('대화'), task: t('예약 작업'), agent: 'agent', external: t('외부 API') };
const ERRORS = { engine_down: t('엔진 연결 실패'), http_4xx: t('엔진 거부 (4xx)'), http_5xx: t('엔진 오류 (5xx)'), cut: t('답변 중 끊김'), finish_error: t('답변 중 오류 종료') };
const zero = () => ({ requests: 0, input: 0, output: 0, computed: 0, ms: 0, errors: {} });
// in: counts a, counts b. out: a plus b (errors added per kind)
const plus = (a, b) => {
  for (const k of Object.keys(a)) if (k !== 'errors') a[k] += Number(b[k]) || 0;
  for (const [k, n] of Object.entries(b.errors || {})) a.errors[k] = (a.errors[k] || 0) + (Number(n) || 0);
  return a;
};
// in: {kind: count}. out: the sum
const errSum = e => Object.values(e || {}).reduce((tx, n) => tx + (Number(n) || 0), 0);
// in: {kind: count}. out: one line per kind with a count ('' when none)
const errText = e => Object.entries(e || {}).filter(([, n]) => n).map(([k, n]) => `${ERRORS[k] || k} ${fmtNum(n)}`).join(', ');
// in: counts. out: the share of failed requests (requests without an answer are not in requests: only the answer-less kinds are added)
const errRate = c => { const n = errSum(c.errors), all = c.requests + n - (Number((c.errors || {}).finish_error) || 0); return all ? `${(100 * n / all).toFixed(1)}%` : '0%'; };
// in: {engine: {kind: counts}}. out: one total
const sumDay = engines => Object.values(engines || {}).reduce((tx, kinds) => Object.values(kinds).reduce(plus, tx), zero());
// in: a token count. out: it in millions ("1.41M"; three decimals below 0.1M so small counts stay visible, "0M" for none)
const mtok = n => { const m = (Number(n) || 0) / 1e6; return m === 0 ? '0M' : `${m.toFixed(m < 0.1 ? 3 : 2)}M`; };
const secs = ms => (ms >= 60000 ? t('{0}분', (ms / 60000).toFixed(1)) : t('{0}초', (ms / 1000).toFixed(1)));

// in: GET /api/admin/usage reply. out: every request per engine: the web UI's (all users) and the external API's (the engine's
// tenant counters kept per day since 2026-11-25), over the chosen days and this month
const allSection = a => {
  const ext = (e, part) => ((e.tenant_days || {})[part] || {}).external || { requests: 0 };
  const row = (label, part, wpart) => {
    const w = a.engines.reduce((tx, e) => tx + (e.web[wpart].requests || 0), 0), x = a.engines.reduce((tx, e) => tx + (ext(e, part).requests || 0), 0);
    return [label, w, x];
  };
  const line = (label, w, x, bold) => h('tr', { style: bold ? 'font-weight:600' : '' }, h('td', {}, label), [w, x, w + x].map(n => h('td', { class: 'n' }, fmtNum(n))));
  return h('div', { class: 'sec' }, h('h2', {}, t('전체 요청 (web UI + 외부 API)')),
    h('div', { class: 'card', style: 'padding:6px 8px;overflow-x:auto' },
      h('table', { class: 't' },
        h('thead', {}, h('tr', {}, h('th', {}, t('엔진 · 기간')), [t('web UI (전체 사용자)'), t('외부 API'), t('합계')].map(tx => h('th', { class: 'n' }, tx)))),
        h('tbody', {}, a.engines.flatMap(e => [[t('최근 {0}일', a.days), 'days'], [t('이번 달'), 'month']].map(([l, p]) =>
          line(`${engineLabel(e.id)} · ${l}`, e.web[p].requests || 0, ext(e, p).requests || 0))),
          [[t('최근 {0}일', a.days), 'days'], [t('이번 달'), 'month']].map(([l, p]) => { const [, w, x] = row(l, p, p); return line(t('전체 · {0}', l), w, x, true); })))),
    h('p', { class: 'muted small', style: 'margin:6px 4px' }, t('외부 API 요청은 엔진의 external tenant 집계를 60초마다 날짜별로 기록한 값으로, 2026-11-25부터 있습니다 (그 전 기록은 엔진에 남아 있지 않습니다).')));
};

// in: GET /api/admin/usage reply. out: the admin's section: per server, the engine's tenant counters since it started (every
// client: this screen and the external API) and this screen's usage of every user
const adminSection = a => h('div', { class: 'sec' },
  a.engines.map(e => h('div', { class: 'card', style: 'padding:6px 8px;overflow-x:auto;margin-top:12px' },
    h('h3', { style: 'margin:6px 4px' }, engineLabel(e.id)),
    h('table', { class: 't' },
      h('thead', {}, h('tr', {}, h('th', {}, t('엔진 tenant (시작 이후)')), [t('요청'), t('새 입력 토큰'), t('재사용 토큰'), t('출력 토큰'), t('평균 첫 토큰')].map(tx => h('th', { class: 'n' }, tx)))),
      h('tbody', {}, e.tenants.map(tx => (tx.error !== undefined
        ? h('tr', {}, h('td', {}, tx.tenant), h('td', { class: 'n', colspan: '5' }, t('읽지 못함 ({0})', tx.error)))
        : h('tr', {}, h('td', {}, tx.tenant), [fmtNum(tx.requests), mtok(tx.tokens_in), mtok(tx.tokens_reused), mtok(tx.tokens_out),
          `${Math.round(tx.ttft_mean_ms || 0)} ms`].map(x => h('td', { class: 'n' }, x))))))),
    h('table', { class: 't', style: 'margin-top:8px' },
      h('thead', {}, h('tr', {}, h('th', {}, t('이 화면 전체 사용자')), [t('요청'), t('입력 토큰'), t('출력 토큰'), t('실제 계산 토큰'), t('오류')].map(tx => h('th', { class: 'n' }, tx)))),
      h('tbody', {}, [[t('최근 {0}일', a.days), e.web.days], [t('이번 달'), e.web.month]].map(([l, c]) =>
        h('tr', {}, h('td', {}, l), [fmtNum(c.requests), mtok(c.input), mtok(c.output), mtok(c.computed)].map(x => h('td', { class: 'n' }, x)),
          h('td', { class: 'n', title: errText(c.errors) || t('오류 없음') }, fmtNum(errSum(c.errors))))))),
    e.users ? userTable(e) : null, e.users && e.users.length ? costTable(e) : null)));

// in: one engine of GET /api/admin/usage with users. out: the per-user table (every session the engine's store holds a cost
// record of; deleted sessions have user "")
// in: user rows of an engine. out: the same rows, the most recent request first (last_at, Unix seconds; rows without it last)
const byRecent = users => [...users].sort((a, b) => (b.last_at || 0) - (a.last_at || 0));
// in: Unix seconds. out: local date and time text ('-' for none)
const when = tx => tx ? new Date(tx * 1000).toLocaleString(lang() === 'ko' ? 'ko-KR' : 'en-US', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }) : '-';

const userTable = e => h('div', { style: 'margin-top:8px' },
  h('p', { class: 'muted small', style: 'margin:6px 4px' }, e.users_error ? t('사용자 id별 사용량을 읽지 못함 ({0})', e.users_error)
    : t('사용자 id별 사용량 (엔진 저장소 기준, 세션 시작부터 누적, 최근 요청 순, {0} 집계)', e.users_at ? new Date(e.users_at * 1000).toLocaleString(lang() === 'ko' ? 'ko-KR' : 'en-US') : '-')),
  e.users.length ? h('table', { class: 't' },
    h('thead', {}, h('tr', {}, ['tenant', t('사용자 id')].map(tx => h('th', {}, tx)), [t('마지막 요청'), t('세션'), t('새 입력 토큰'), t('입력 토큰'), t('재사용 토큰'), t('출력 토큰'), t('GPU 시간')].map(tx => h('th', { class: 'n' }, tx)))),
    h('tbody', {}, byRecent(e.users).map(u => h('tr', {}, h('td', {}, u.tenant), h('td', {}, u.user || t('(삭제된 세션)')),
      [when(u.last_at), fmtNum(u.sessions), u.tokens_in == null ? '-' : mtok(u.tokens_in), mtok(u.prompt_tokens), mtok(u.cached_tokens), mtok(u.tokens_out), secs(1000 * (u.gpu_seconds || 0))].map(x => h('td', { class: 'n' }, x)))))) : null);

// billing comparison (the 2026-11-12 cost method): the same requests billed three ways, each engine at its model's market price
// per 1M tokens (2026-11-25): Gemma 4 31B by the chosen base (Google API, Amazon Bedrock, OpenRouter's lowest provider), Qwen3-Coder
// 30B-A3B at OpenRouter's price for every base; another model at the reference price of the 2026-11-12 comparisons. Cached input at
// 0.1x (OpenAI, Anthropic, Gemini context caching)
const BASES = [['google', t('Google API (상용 기준)')], ['bedrock', 'Amazon Bedrock'], ['openrouter', t('OpenRouter (공급사 최저)')]];
const MODEL_PRICES = [
  { match: /gemma\s*4\s*31b/i, name: 'Gemma 4 31B', by: { google: [0.20, 0.40], bedrock: [0.14, 0.40], openrouter: [0.10, 0.34] } },
  { match: /qwen3[-\s]?coder/i, name: 'Qwen3-Coder 30B-A3B', all: [0.07, 0.28], src: 'OpenRouter' },
];
const REF_PRICE = { in: 0.12, out: 0.50, name: t('참고 단가 (Qwen3-30B-A3B 판매가)') };
const CACHED = 0.1;
let priceBase = 'google';   // the chosen base of the token cost tab (kept while the page is open)

// in: an engine of GET /api/admin/usage (its title names the model). out: {in, out, name, src} per 1M tokens at priceBase
const priceOf = e => {
  const m = MODEL_PRICES.find(x => x.match.test(e.title || e.id || ''));
  if (!m) return { in: REF_PRICE.in, out: REF_PRICE.out, name: REF_PRICE.name, src: t('참고') };
  const [i, o] = m.all || m.by[priceBase];
  return { in: i, out: o, name: m.name, src: m.src || BASES.find(b => b[0] === priceBase)[1] };
};

// in: one user row (or a sum of rows); price. out: {full, cache, qml} in dollars; qml null without tokens_in
const costOf = (u, pr) => {
  const p = u.prompt_tokens || 0, c = Math.min(u.cached_tokens || 0, p), o = u.tokens_out || 0, m = 1e6;
  const out = o / m * pr.out;
  return {
    full: p / m * pr.in + out,                                         // the whole conversation sent and billed every request
    cache: (p - c) / m * pr.in + c / m * pr.in * CACHED + out,         // the same with a cached-input discount
    qml: u.tokens_in == null ? null : u.tokens_in / m * pr.in + out,   // qml session: only the new message sent and billed
  };
};

// in: dollars. out: text ($0.0012 below a cent)
const usd = x => x == null ? '-' : '$' + (x < 0.01 ? x.toFixed(4) : x < 100 ? x.toFixed(2) : Math.round(x).toLocaleString('en-US'));

// in: part, whole. out: how much lower part is than whole, as a percent text
const saved = (part, whole) => part == null || !whole ? '-' : `${Math.round(100 * (1 - part / whole))}%`;

// in: user rows. out: their token sums (tokens_in null when a row has none)
const sumUsers = users => {
  const tx = users.reduce((tx, u) => {
    for (const k of ['tokens_in', 'prompt_tokens', 'cached_tokens', 'tokens_out']) tx[k] = (tx[k] || 0) + (u[k] || 0);
    if (u.tokens_in == null) tx.no_in = true;
    return tx;
  }, {});
  if (tx.no_in) tx.tokens_in = null;
  return tx;
};

// in: label; costs {full, cache, qml}; bold; the price text (or ''). out: one row of the cost comparison
const costRow = (label, c, bold, price) => {
  const st = bold ? 'font-weight:600' : '';
  const td = x => h('td', { class: 'n', style: st }, x);
  return h('tr', {}, h('td', { style: st }, label),
    td(price || ''), td(usd(c.full)), td(usd(c.cache)), td(saved(c.cache, c.full)), td(usd(c.qml)), td(saved(c.qml, c.full)));
};

// in: the first column's title; rows. out: the cost comparison table
const costHead = first => h('thead', {}, h('tr', {}, h('th', {}, first),
  [t('단가 (입력 / 출력)'), t('전체 계산 (정가)'), t('캐시 할인 적용'), t('절감'), t('qml (새 입력만)'), t('절감')].map(tx => h('th', { class: 'n' }, tx))));

// in: dollars per 1M tokens. out: "$0.20"
const per1m = x => '$' + Number(x).toFixed(2);

// in: price. out: its text
const priceText = pr => `${per1m(pr.in)} / ${per1m(pr.out)}`;

// out: how the three are billed and at which prices (shown under the tables)
const costNote = () => h('p', { class: 'muted small', style: 'margin:6px 4px' },
  t('토큰 과금만 (GPU 비용 제외), 단가는 1M 토큰당 입력 / 출력. Gemma 4 31B: {0} 기준 ', BASES.find(b => b[0] === priceBase)[1]) +
  `${per1m(MODEL_PRICES[0].by[priceBase][0])} / ${per1m(MODEL_PRICES[0].by[priceBase][1])} (Google API $0.20 / $0.40, Amazon Bedrock $0.14 / $0.40, OpenRouter $0.10 ~ $0.14 / $0.34 ~ $0.40), ` +
  t('Qwen3-Coder 30B-A3B: OpenRouter $0.07 / $0.28, 그 밖의 모델: {0} {1} / {2}. 캐시된 입력은 {3}배. ', REF_PRICE.name, per1m(REF_PRICE.in), per1m(REF_PRICE.out), CACHED) +
  t('전체 계산 = 매 요청에 대화 전체(입력 토큰)를 보내 정가로 과금, 캐시 할인 = 그중 재사용 토큰을 할인, qml = 세션 id로 새 메시지만 보내 과금. ') +
  t('입력 · 재사용 토큰은 2026-11-18 이후 요청분, 새 입력 토큰은 세션 시작부터라 그 전에 시작한 세션은 qml 쪽이 크게 잡힙니다.'));

// in: one engine of GET /api/admin/usage with users. out: the cost comparison per user and the engine's total
const costTable = e => {
  const pr = priceOf(e), pt = priceText(pr);
  return h('div', { style: 'margin-top:12px' },
    h('p', { class: 'muted small', style: 'margin:6px 4px' }, t('사용자 id별 토큰 비용 ({0}, {1} 단가; 절감 = 전체 계산 대비; 최근 요청 순)', pr.name, pr.src)),
    h('table', { class: 't' }, costHead(t('사용자 id')),
      h('tbody', {}, byRecent(e.users).map(u => costRow(`${u.tenant} / ${u.user || t('(삭제된 세션)')}`, costOf(u, pr), false, pt)),
        costRow(t('합계'), costOf(sumUsers(e.users), pr), true, pt))));
};

// in: GET /api/admin/usage reply; redraw — called after another price base is picked. out: the price base chips and each
// engine's total at its model's price, then the sum of the engines' costs (engines whose per-user usage could not be read are
// left out and named)
const costSection = (a, redraw) => {
  const ok = a.engines.filter(e => e.users && e.users.length);
  const per = ok.map(e => ({ e, pr: priceOf(e), c: costOf(sumUsers(e.users), priceOf(e)) }));
  const all = per.reduce((tx, x) => ({ full: tx.full + x.c.full, cache: tx.cache + x.c.cache,
    qml: tx.qml == null || x.c.qml == null ? null : tx.qml + x.c.qml }), { full: 0, cache: 0, qml: 0 });
  const missing = a.engines.filter(e => !(e.users && e.users.length)).map(e => engineLabel(e.id));
  return h('div', { class: 'sec' }, h('h2', {}, t('엔진별 토큰 비용')),
    h('div', { class: 'row', style: 'gap:6px;flex-wrap:wrap' }, h('span', { class: 'muted small' }, t('Gemma 4 31B 가격 기준')),
      BASES.map(([k, tx]) => h('button', { class: 'chip', 'aria-pressed': String(priceBase === k), onclick: () => { priceBase = k; redraw(); } }, tx))),
    ok.length ? h('div', { class: 'card', style: 'padding:6px 8px;overflow-x:auto' },
      h('table', { class: 't' }, costHead(t('엔진 · 모델')),
        h('tbody', {}, per.map(x => costRow(engineLabel(x.e.id), x.c, false, priceText(x.pr))), ok.length > 1 ? costRow(t('전체'), all, true) : null)),
      costNote(),
      h('p', { class: 'muted small', style: 'margin:6px 4px' }, t('사용자 id별 비용은 "서버별 사용량" 탭에 있습니다.')),
      missing.length ? h('p', { class: 'muted small', style: 'margin:6px 4px' }, t('기록을 읽지 못한 엔진: {0}', missing.join(', '))) : null)
      : h('div', { class: 'empty' }, t('엔진의 사용자별 기록을 읽지 못했습니다')));
};

// in: none. out: {el, title}
export async function usageView() {
  let days = 7, tab = 'mine', d = null, a = null, err = '';
  const body = h('div', { class: 'col', style: 'gap:24px' });
  const range = h('div', { class: 'row' });
  const intro = h('p', {});
  const tabs = h('div', { class: 'tabs', role: 'tablist', hidden: true });
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('사용량')), range, intro), tabs, body));
  // the tabs: this screen's usage for everyone; the token cost comparison and every server's usage for the admin account
  const TABS = [['mine', t('사용량'), t('이 화면을 거친 요청만 집계합니다. 오류는 엔진 연결 실패, 엔진의 4xx / 5xx 응답, 답변 중 끊김, 답변 중 오류 종료이며 사용자가 멈추거나 창을 닫은 요청은 넣지 않습니다. 계산 토큰은 엔진이 실제로 계산한 양(prefill + 출력)이고, 처리 시간은 첫 토큰까지의 시간과 출력 시간의 합입니다.')],
    ['cost', t('토큰 비용'), t('엔진 저장소의 세션별 기록(외부 API 포함)으로 같은 요청을 세 방식으로 과금했을 때의 토큰 비용을 비교합니다.')],
    ['servers', t('서버별 사용량'), t('엔진 tenant 집계는 엔진이 시작된 뒤 모든 연동(이 화면과 외부 API)의 값이고, 화면 집계는 이 화면을 거친 전체 사용자의 값입니다. 사용자 id별 사용량과 토큰 비용이 서버마다 있습니다.')]];

  // in: none. out: the usage of the chosen period (and, for the admin account, every server's), then the chosen tab drawn
  async function load() {
    err = '';
    try { d = await api('/api/usage?days=' + days); } catch (e) { d = null; err = e.message; }
    try { a = await api('/api/admin/usage?days=' + days); } catch (e) { a = null; }   // 403 for the other accounts
    if (!(a && a.engines)) a = null;
    if (!a) tab = 'mine';
    draw();
  }

  // in: none. out: the period chips, the tabs and the chosen tab's content
  function draw() {
    set(range, [7, 30].map(n => h('button', { class: 'chip', 'aria-pressed': String(days === n), onclick: () => { days = n; load(); } }, t('{0}일', n))));
    tabs.hidden = !a;
    set(tabs, a ? TABS.map(([k, tx]) => h('button', { role: 'tab', 'aria-selected': String(tab === k), onclick: () => { tab = k; draw(); } }, tx)) : []);
    set(intro, tab === 'mine' && a ? t('관리자 계정은 서비스 전체를 집계합니다: web UI 모든 사용자의 요청과 외부 API 요청(엔진의 external tenant 집계를 60초마다 날짜별로 기록, 2026-11-25부터). 외부 API는 처리 시간과 오류를 따로 세지 않습니다.') : TABS.find(x => x[0] === tab)[2]);
    if (tab === 'cost' && a) return set(body, costSection(a, draw));
    if (tab === 'servers' && a) return set(body, adminSection(a));
    if (!d) return set(body, h('div', { class: 'note' }, err || t('사용량을 읽지 못했습니다')));
    const month = Object.values(d.month || {}).reduce((tx, e) => plus(tx, sumDay(e)), zero());
    const per = d.days.map(x => ({ day: x.day, ...sumDay(x.engines) }));
    const total = per.reduce(plus, zero());
    const top = Math.max(1, ...per.map(x => x.input + x.output));
    const rows = {};   // engine|kind -> counts over the period
    for (const x of d.days) for (const [e, kinds] of Object.entries(x.engines || {})) for (const [k, c] of Object.entries(kinds)) plus(rows[e + '|' + k] || (rows[e + '|' + k] = zero()), c);
    const tile = (label, val, sub) => h('div', { class: 'tile' }, h('span', { class: 'muted small' }, label), h('b', {}, val), sub ? h('span', { class: 'muted small' }, sub) : null);
    const used = month.input + month.output;
    set(body, a ? allSection(a) : null,
      h('div', { class: 'sec' }, h('h2', {}, a ? t('이번 달 (web UI 전체 사용자 + 외부 API)') : t('이번 달')),
        h('div', { class: 'tiles' }, tile(t('요청'), fmtNum(month.requests), t('건')), tile(t('입력 토큰'), mtok(month.input), t('모델이 본 입력 전체')), tile(t('출력 토큰'), mtok(month.output)),
          tile(t('실제 계산 토큰'), mtok(month.computed), month.input + month.output ? t('입력 + 출력의 {0}%', Math.round(100 * month.computed / used)) : ''),
          tile(t('처리 시간'), secs(month.ms)),
          tile(t('오류'), fmtNum(errSum(month.errors)), t('요청의 {0}', errRate(month)))),
        errSum(month.errors) ? h('p', { class: 'muted small' }, errText(month.errors)) : null,
        d.limit ? h('div', { class: 'col' }, h('div', { class: 'row' }, h('span', { class: 'grow muted small' }, t('월 한도 {0} 토큰 중 {1} 사용', mtok(d.limit), mtok(used))),
          h('span', { class: 'small' }, `${Math.min(100, Math.round(100 * used / d.limit))}%`)),
        h('div', { class: 'meter', role: 'progressbar', 'aria-valuenow': Math.min(100, Math.round(100 * used / d.limit)), 'aria-valuemin': 0, 'aria-valuemax': 100 },
          h('i', { style: `width:${Math.min(100, 100 * used / d.limit)}%` }))) : null),
      h('div', { class: 'sec' }, h('h2', {}, t('최근 {0}일 토큰 (입력 + 출력 {1})', days, mtok(total.input + total.output))),
        h('div', { class: 'card' },
          h('div', { class: 'bars', role: 'img', 'aria-label': t('최근 {0}일 날짜별 토큰', days) }, per.map(x => h('div', { class: 'b', title: t('{0}: 입력 {1}, 출력 {2}', x.day, mtok(x.input), mtok(x.output)) },
            h('div', { class: 'st' }, h('div', { class: 'i', style: `height:${100 * x.input / top}%` }), h('div', { class: 'o', style: `height:${100 * x.output / top}%` })),
            days <= 7 ? h('span', { class: 'muted small' }, x.day.slice(5)) : null))),
          h('div', { class: 'row small muted', style: 'margin-top:10px;gap:16px' },
            h('span', { class: 'row' }, h('i', { style: 'width:12px;height:12px;border-radius:3px;background:#9cc2ff' }), t('입력')),
            h('span', { class: 'row' }, h('i', { style: 'width:12px;height:12px;border-radius:3px;background:var(--blue)' }), t('출력'))))),
      h('div', { class: 'sec' }, h('h2', {}, t('엔진 · 기능별')),
        Object.keys(rows).length ? h('div', { class: 'card', style: 'padding:6px 8px;overflow-x:auto' }, h('table', { class: 't' },
          h('thead', {}, h('tr', {}, [t('엔진 · 모델'), t('기능')].map(tx => h('th', {}, tx)), [t('요청'), t('입력 토큰'), t('출력 토큰'), t('실제 계산 토큰'), t('처리 시간'), t('오류')].map(tx => h('th', { class: 'n' }, tx)))),
          h('tbody', {}, Object.entries(rows).map(([key, c]) => {
            const [e, k] = key.split('|');
            return h('tr', {}, h('td', {}, engineLabel(e)), h('td', {}, KIND[k] || k),
              [fmtNum(c.requests), mtok(c.input), mtok(c.output), mtok(c.computed), secs(c.ms)].map(tx => h('td', { class: 'n' }, tx)),
              h('td', { class: 'n', title: errText(c.errors) || t('오류 없음') }, fmtNum(errSum(c.errors))));
          })))) : h('div', { class: 'empty' }, t('이 기간에 사용 기록이 없습니다'))));
  }
  await load();
  return { el, title: t('사용량') };
}
