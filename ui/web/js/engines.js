// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Engines screen: state and model of every configured engine, and the default engine per feature.
import { t } from './lang.js';
import { h, set, icon, toast, fmtNum } from './ui.js';
import { S, api, loadEngines, defaultEngine } from './api.js';

// in: none. out: {el, title, leave}
export async function enginesView() {
  const cards = h('div', { class: 'grid3' });
  const prefs = h('div', { class: 'card col', style: 'gap:14px' });
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('엔진 · 모델')),
      h('button', { class: 'btn', onclick: () => draw(true) }, t('새로 고침')),
      h('p', {}, t('연결된 엔진의 상태와 모델을 보고, 기능마다 기본으로 쓸 엔진을 선택합니다. 엔진 목록은 서버의 config.json에서 정합니다.'))),
    h('div', { class: 'sec' }, h('h2', {}, t('엔진')), cards),
    h('div', { class: 'sec' }, h('h2', {}, t('기본 엔진')), prefs)));

  const cap = (on, label) => h('span', { class: 'tag ' + (on ? 'blue' : '') , style: on ? '' : 'opacity:.55' }, on ? icon('check', 13, 2) : null, label);
  function card(e) {
    const up = e.state === 'up';
    const kv = (k, v) => h('div', { class: 'row' }, h('span', { class: 'muted grow' }, k), h('b', { style: 'color:var(--t1)' }, v));
    return h('div', { class: 'card col', style: 'gap:12px' },
      h('div', { class: 'row' }, h('span', { style: 'color:var(--blue)' }, icon('cpu', 22)), h('b', { class: 'grow ell', style: 'font-size:17px;color:var(--t1)' }, e.title),
        h('span', { class: 'tag ' + (up ? 'ok' : 'bad') }, up ? t('동작 중') : t('응답 없음'))),
      up ? [h('div', { class: 'ell', title: e.model || '' }, e.model || t('모델 이름 없음')),
        kv(t('context 길이'), e.ctx ? fmtNum(e.ctx) + t(' 토큰') : '-'), kv('slot', e.slots != null ? fmtNum(e.slots) : '-'),
        e.busy != null ? kv(t('처리 중 / 대기'), `${fmtNum(e.busy)} / ${fmtNum(e.queued || 0)}`) : null,
        h('div', { class: 'row wrap' }, cap(e.vision, t('사진 · 영상')), cap(e.knowledge, t('지식 DB')), cap(e.encryption, t('비공개 대화')), cap(e.ocr, 'OCR'), cap(e.embedding, t('기억 검색')))]
        : h('div', { class: 'note' }, e.error || t('엔진이 응답하지 않습니다')));
  }
  function drawPrefs() {
    const row = (scope, label, hint) => h('div', { class: 'row wrap' },
      h('div', { class: 'grow', style: 'min-width:180px' }, h('b', { style: 'color:var(--t1)' }, label), h('div', { class: 'muted small' }, hint)),
      h('select', { class: 'in', style: 'width:auto;min-width:240px', 'aria-label': label + t(' 기본 엔진'), onchange: async ev => {
        try {
          await api('/api/prefs', { method: 'PUT', json: { engine: { ...S.defaults, [scope]: ev.target.value } } });
          await loadEngines(); toast(t('기본 엔진을 바꿨습니다')); drawPrefs();
        } catch (e) { toast(e.message, true); }
      } }, S.engines.map(g => h('option', { value: g.id, selected: g.id === defaultEngine(scope) }, g.title + (g.model ? ' · ' + g.model : '') + (g.state !== 'up' ? t(' (응답 없음)') : '')))));
    set(prefs, row('chat', t('대화'), t('새 대화를 시작할 때 선택하는 엔진의 기본값')), row('task', t('예약 작업'), t('엔진을 따로 선택하지 않은 예약 작업')));
  }
  async function draw(say) {
    try { await loadEngines(); } catch (e) { return toast(e.message, true); }
    set(cards, S.engines.length ? S.engines.map(card) : h('div', { class: 'empty' }, t('config.json에 엔진이 없습니다')));
    drawPrefs();
    if (say) toast(t('엔진 상태를 새로 고쳤습니다'));
  }
  await draw();
  const timer = setInterval(() => draw(), 15000);
  return { el, title: t('엔진 · 모델'), leave: () => clearInterval(timer) };
}
