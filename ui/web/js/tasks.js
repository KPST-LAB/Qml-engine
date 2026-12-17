// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Scheduled work: a prompt the server sends to the engine at set times; the answer arrives as a notice.
import { t } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, fmtTime, toggle, md } from './ui.js';
import { S, api, defaultEngine, engineLabel, toolProviders } from './api.js';
import { drawNoticeCount, refreshSessions, chatHref } from './app.js';

const DAYS = [t('월'), t('화'), t('수'), t('목'), t('금'), t('토'), t('일')];
// in: {repeat, time, weekday}. out: Korean text of the schedule
export function whenText(tx) {
  const at = tx.time || '09:00';
  return { once: t('한 번 {0}', at), daily: t('매일 {0}', at), weekdays: t('평일 {0}', at), weekly: t('매주 {0}요일 {1}', DAYS[tx.weekday || 0], at) }[tx.repeat || 'daily'];
}
// in: item with repeat / time / weekday (edited in place). out: form row elements
export function whenFields(it) {
  const day = h('select', { class: 'in', 'aria-label': t('요일'), hidden: it.repeat !== 'weekly', onchange: e => { it.weekday = Number(e.target.value); } },
    DAYS.map((d, i) => h('option', { value: i, selected: i === (it.weekday || 0) }, t('{0}요일', d))));
  return h('div', { class: 'row wrap' },
    h('select', { class: 'in', style: 'width:auto', 'aria-label': t('반복'), onchange: e => { it.repeat = e.target.value; day.hidden = it.repeat !== 'weekly'; } },
      [['daily', t('매일')], ['weekdays', t('평일')], ['weekly', t('매주')], ['once', t('한 번')]].map(([k, tx]) => h('option', { value: k, selected: k === it.repeat }, tx))),
    day, h('input', { class: 'in', style: 'width:auto', type: 'time', value: it.time, 'aria-label': t('시각'), onchange: e => { it.time = e.target.value; } }));
}
// in: item with engine / tools (edited in place), scope for the default engine. out: form elements
export function engineToolFields(it, scope) {
  const tools = h('div', { class: 'row wrap' });
  async function drawTools() {
    const list = await toolProviders(it.engine || defaultEngine(scope));
    it.tools = (it.tools || []).filter(p => list.some(x => x.provider === p));
    const paint = () => set(tools, list.length ? list.map(p => h('button', { class: 'chip', type: 'button', 'aria-pressed': String(it.tools.includes(p.provider)),
      onclick: () => { it.tools = it.tools.includes(p.provider) ? it.tools.filter(x => x !== p.provider) : it.tools.concat(p.provider); paint(); } },
    icon(p.icon, 16), p.label)) : h('span', { class: 'muted small' }, t('이 엔진에 쓸 수 있는 server tool이 없습니다')));
    paint();
  }
  drawTools();
  return [h('div', { class: 'field' }, h('label', {}, t('엔진 · 모델')),
    h('select', { class: 'in', 'aria-label': t('엔진 · 모델'), onchange: e => { it.engine = e.target.value; drawTools(); } },
      h('option', { value: '', selected: !it.engine }, t('기본 엔진 ({0})', engineLabel(defaultEngine(scope)))),
      S.engines.map(g => h('option', { value: g.id, selected: g.id === it.engine }, g.title + (g.model ? ' · ' + g.model : ''))))),
  h('div', { class: 'field' }, h('span', { class: 'lab' }, t('쓸 tool')), tools)];
}
// in: run record. out: element with the result, tool steps and files
export function runCard(r) {
  return h('div', { class: 'card', style: 'padding:14px' },
    h('div', { class: 'row' }, h('span', { class: 'tag ' + (r.ok ? 'ok' : 'bad') }, r.ok ? t('완료') : t('실패')), h('b', { class: 'grow ell' }, r.title),
      h('span', { class: 'muted small' }, `${fmtTime(r.at)} · ${engineLabel(r.engine)}`)),
    r.data ? h('p', { class: 'muted small', style: 'margin-top:8px;white-space:pre-wrap' }, t('받은 데이터: ') + r.data) : null,
    (r.steps || []).length ? h('p', { class: 'muted small', style: 'margin-top:8px' }, t('tool 실행: ') + r.steps.map(s => s.name + (s.error ? t('(실패)') : '')).join(' → ')) : null,
    (r.gate || []).length ? h('div', { class: 'note', style: 'margin-top:8px' }, t('승인이 필요한 tool이 있어 그 실행은 빠졌습니다: ') + r.gate.map(g => g.name).join(', ')) : null,
    h('div', { style: 'margin-top:8px;max-height:260px;overflow:auto' }, r.ok ? md(r.text || t('(빈 답)')) : h('div', { class: 'note' }, r.error || t('실패'))),
    r.session_id ? h('a', { class: 'btn s', style: 'margin-top:8px', href: chatHref(r.engine, r.session_id, r.kind === 'agent' ? r.of || '' : '') }, t('대화로 열기')) : null);
}

// in: none. out: {el, title}
export async function tasksView() {
  const list = h('div', { class: 'col', style: 'gap:10px' });
  const runs = h('div', { class: 'col', style: 'gap:10px' });
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('예약 작업')),
      h('button', { class: 'btn p', onclick: () => edit(null) }, icon('plus'), t('새 예약 작업')),
      h('p', {}, t('정한 시각에 요청을 엔진에 보내고, 답을 알림 · 보고로 전합니다. 이 서버가 켜져 있는 동안만 실행됩니다.'))),
    h('div', { class: 'sec' }, h('h2', {}, t('작업')), list),
    h('div', { class: 'sec' }, h('h2', {}, t('최근 실행')), runs)));

  function edit(tx) {
    const it = tx ? { ...tx, tools: [...(tx.tools || [])] } : { title: '', prompt: '', repeat: 'daily', time: '09:00', weekday: 0, tools: [], engine: '' };
    const title = h('input', { class: 'in', value: it.title, 'aria-label': t('이름'), placeholder: t('예: 아침 날씨와 뉴스') });
    const prompt = h('textarea', { class: 'in', rows: 4, 'aria-label': t('요청 내용'), placeholder: t('예: 오늘 서울 날씨와 주요 뉴스 다섯 건을 요약해 주세요.') });
    prompt.value = it.prompt;
    dialog(tx ? t('예약 작업 수정') : t('새 예약 작업'), h('div', { class: 'col', style: 'gap:14px' },
      h('div', { class: 'field' }, h('label', {}, t('이름')), title),
      h('div', { class: 'field' }, h('label', {}, t('요청 내용')), prompt),
      h('div', { class: 'field' }, h('span', { class: 'lab' }, t('실행 시각')), whenFields(it)),
      engineToolFields(it, 'task')),
    [{ label: t('취소') }, { label: t('저장'), primary: true, run: async () => {
      it.title = title.value.trim(); it.prompt = prompt.value.trim();
      if (!it.title || !it.prompt) { toast(t('이름과 요청 내용을 입력하십시오'), true); return false; }
      const body = { title: it.title, prompt: it.prompt, repeat: it.repeat, time: it.time, weekday: it.weekday, tools: it.tools, engine: it.engine };
      try { await api(tx ? `/api/tasks/${tx.id}` : '/api/tasks', { method: tx ? 'PUT' : 'POST', json: body }); draw(); } catch (e) { toast(e.message, true); return false; }
    } }]);
  }
  async function runNow(tx, btn) {
    btn.disabled = true; set(btn, t('실행 중'));
    try {
      const r = await api(`/api/tasks/${tx.id}/run`, { method: 'POST' });
      toast(r.ok ? t('실행을 마쳤습니다') : t('실행에 실패했습니다: ') + (r.error || ''), !r.ok);
    } catch (e) { toast(e.message, true); }
    draw(); drawNoticeCount(); refreshSessions();
  }
  async function draw() {
    try {
      const [d, r] = await Promise.all([api('/api/tasks'), api('/api/runs?limit=30')]);
      set(list, d.tasks.length ? d.tasks.map(tx => {
        const run = h('button', { class: 'btn s', onclick: () => runNow(tx, run) }, icon('play', 16), t('지금 실행'));
        return h('div', { class: 'lrow' }, h('span', { class: 'ic' }, icon('clock')),
          h('div', { class: 'grow' }, h('div', { class: 'tt ell' }, tx.title),
            h('div', { class: 'muted small ell' }, [whenText(tx), tx.on && tx.next_at ? t('다음 ') + fmtTime(tx.next_at) : t('사용 안 함'),
              tx.last ? t('지난 실행 {0} {1}', fmtTime(tx.last.at), tx.last.ok ? t('완료') : t('실패')) : t('아직 실행 없음')].join(' · '))),
          toggle(tx.title + t(' 사용'), tx.on, async on => { try { await api(`/api/tasks/${tx.id}`, { method: 'PATCH', json: { on } }); } catch (e) { toast(e.message, true); } draw(); }),
          run,
          h('button', { class: 'ib s', 'aria-label': tx.title + t(' 수정'), onclick: () => edit(tx) }, icon('edit')),
          h('button', { class: 'ib s', 'aria-label': tx.title + t(' 삭제'), onclick: () => confirmDo(t('"{0}" 예약 작업을 삭제합니다.', tx.title), t('삭제'), async () => {
            try { await api(`/api/tasks/${tx.id}`, { method: 'DELETE' }); draw(); } catch (e) { toast(e.message, true); }
          }) }, icon('trash')));
      }) : h('div', { class: 'empty' }, t('예약 작업이 없습니다. 날씨, 뉴스, 정기 보고처럼 반복 요청을 등록할 수 있습니다.')));
      const mine = r.runs.filter(x => x.kind === 'task');
      set(runs, mine.length ? mine.slice(0, 10).map(runCard) : h('div', { class: 'empty' }, t('실행 기록이 없습니다')));
    } catch (e) { set(list, h('div', { class: 'note' }, e.message)); }
  }
  draw();
  return { el, title: t('예약 작업') };
}
