// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Library screen: the user's files, files the model made, shared files of the tenant, knowledge DBs.
import { t } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, fmtBytes, fmtNum, fmtTime, fileIcon } from './ui.js';
import { S, api, defaultEngine, fetchFile, upload } from './api.js';
import { startWith } from './chat.js';

// in: none. out: {el, title}
export async function libraryView() {
  const v = { engine: defaultEngine('chat'), tab: 'files', q: '', made: new Set() };
  const body = h('div', { class: 'col', style: 'gap:10px' });
  const tabs = h('div', { class: 'tabs', role: 'tablist' });
  const pick = h('input', { type: 'file', multiple: true, hidden: true, onchange: async () => {
    for (const f of pick.files) {
      try { await upload(v.engine, f, ''); } catch (e) { toast(`${f.name}: ${e.message}`, true); }
    }
    pick.value = ''; draw();
  } });
  const engineSel = h('select', { class: 'in', style: 'width:auto', 'aria-label': t('엔진'),
    onchange: e => { v.engine = e.target.value; draw(); } },
  S.engines.map(g => h('option', { value: g.id, selected: g.id === v.engine }, g.title)));
  const search = h('input', { class: 'in', style: 'max-width:280px', placeholder: t('파일 이름으로 검색'), 'aria-label': t('파일 검색'),
    onkeydown: e => { if (e.key === 'Enter') { v.q = e.target.value.trim(); draw(); } } });
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('내 자료')), search, S.engines.length > 1 ? engineSel : null,
      h('button', { class: 'btn p', onclick: () => pick.click() }, icon('up'), t('파일 업로드')), pick,
      h('p', {}, t('업로드한 파일과 모델이 만든 파일은 엔진의 사용자별 저장소에 보관되며, 새 대화에서 다시 쓸 수 있습니다.'))),
    tabs, body));

  const TABS = [['files', t('내 파일')], ['made', t('만든 결과물')], ['shared', t('공유 자료')], ['kdb', t('지식 DB')]];
  function drawTabs() {
    set(tabs, TABS.map(([k, tx]) => h('button', { role: 'tab', 'aria-selected': String(v.tab === k), onclick: () => { v.tab = k; draw(); } }, tx)));
  }

  function fileRow(a, shared) {
    const act = (label, ic, run) => h('button', { class: 'ib s', 'aria-label': `${a.name} ${label}`, title: label, onclick: run }, icon(ic));
    const guard = p => p.catch(e => toast(e.message, true));
    return h('div', { class: 'lrow' },
      h('span', { class: 'ic' }, icon(fileIcon(a.name, a.type))),
      h('div', { class: 'grow' }, h('div', { class: 'tt ell' }, a.name || a.id),
        h('div', { class: 'muted small ell' }, [fmtBytes(a.bytes), fmtTime(a.created), a.encrypted ? t('암호화') : '',
          v.made.has(a.id) ? t('모델이 만듦') : '', a.description || ''].filter(Boolean).join(' · '))),
      h('button', { class: 'btn s', onclick: () => startWith({ text: '', files: [a], engine: v.engine }) }, t('새 대화에서 쓰기')),
      act(t('열기'), 'panel', () => guard(fetchFile(v.engine, a.id, a.name, true))),
      act(t('다운로드'), 'download', () => guard(fetchFile(v.engine, a.id, a.name))),
      shared ? act(t('내 파일로 복사'), 'copy', () => guard(api(`/v1/qml/attachments/${encodeURIComponent(a.id)}/copy`, { engine: v.engine, json: { scope: 'user' } })
        .then(() => toast(t('내 파일로 복사했습니다')))))
        : act(t('공유 자료로 복사'), 'up', () => guard(api(`/v1/qml/attachments/${encodeURIComponent(a.id)}/copy`, { engine: v.engine, json: { scope: 'tenant' } })
          .then(() => toast(t('공유 자료로 복사했습니다'))))),
      shared ? null : act(t('이름 바꾸기'), 'edit', () => renameFile(a)),
      shared ? null : act(t('삭제'), 'trash', () => confirmDo(t('"{0}" 파일을 삭제합니다. 되돌릴 수 없습니다.', a.name), t('삭제'), async () => {
        try { await api(`/v1/qml/attachments/${encodeURIComponent(a.id)}`, { method: 'DELETE', engine: v.engine }); draw(); } catch (e) { toast(e.message, true); }
      })));
  }
  function renameFile(a) {
    const name = h('input', { class: 'in', value: a.name || '', 'aria-label': t('파일 이름') });
    const desc = h('input', { class: 'in', value: a.description || '', 'aria-label': t('설명'), placeholder: t('설명 (선택)') });
    dialog(t('파일 정보 바꾸기'), h('div', { class: 'col' }, h('div', { class: 'field' }, h('label', {}, t('이름')), name),
      h('div', { class: 'field' }, h('label', {}, t('설명')), desc)),
    [{ label: t('취소') }, { label: t('저장'), primary: true, run: async () => {
      try {
        await api(`/v1/qml/attachments/${encodeURIComponent(a.id)}`, { method: 'PATCH', engine: v.engine, json: { name: name.value.trim(), description: desc.value.trim() } });
        draw();
      } catch (e) { toast(e.message, true); return false; }
    } }]);
  }

  async function drawFiles() {
    const q = new URLSearchParams({ limit: '100', scope: v.tab === 'shared' ? 'tenant' : 'user' });
    if (v.q) q.set('q', v.q);
    const [list, out] = await Promise.all([api('/v1/qml/attachments?' + q, { engine: v.engine }), api('/api/outputs')]);
    v.made = new Set(out.ids || []);
    let rows = list.attachments || [];
    if (v.tab === 'made') rows = rows.filter(a => v.made.has(a.id));
    const none = { files: t('보관된 파일이 없습니다. 파일을 업로드하거나 대화에 첨부하면 여기에 표시됩니다.'),
      made: t('모델이 만든 파일이 아직 없습니다. 대화에서 문서나 그림을 만들면 여기에 표시됩니다.'),
      shared: t('공유 자료가 없습니다. 내 파일에서 공유 자료로 복사할 수 있습니다.') }[v.tab];
    set(body, rows.length ? rows.map(a => fileRow(a, v.tab === 'shared')) : h('div', { class: 'empty' }, v.q ? t('찾는 파일이 없습니다') : none));
  }

  async function drawKdb() {
    const d = await api('/v1/qml/knowledge/collections', { engine: v.engine });
    const rows = d.collections || [];
    const add = h('button', { class: 'btn', onclick: newKdb }, icon('plus'), t('지식 DB 만들기'));
    set(body, h('div', { class: 'row' }, h('span', { class: 'grow muted' }, t('지식 DB에 추가한 문서는 대화에서 연결하면 질문에 맞는 부분만 찾아 답에 씁니다.')), add),
      rows.length ? rows.map(k => {
        const up = h('input', { type: 'file', multiple: true, hidden: true, onchange: async () => {
          for (const f of up.files) {
            try {
              await api(`/v1/qml/knowledge/collections/${encodeURIComponent(k.id)}/files?` + new URLSearchParams({ source: f.name, title: f.name }),
                { method: 'POST', engine: v.engine, body: f, headers: { 'Content-Type': f.type || 'application/octet-stream' } });
            } catch (e) { toast(`${f.name}: ${e.message}`, true); }
          }
          up.value = ''; draw();
        } });
        return h('div', { class: 'lrow' }, h('span', { class: 'ic' }, icon('db')),
          h('div', { class: 'grow', style: 'cursor:pointer', onclick: () => guardDraw(drawKdbDocs(k)) },
            h('div', { class: 'tt ell' }, k.name || k.id),
            h('div', { class: 'muted small ell' }, [k.layer, t('레코드 {0}개', k.records || 0), k.description].filter(Boolean).join(' · '))),
          h('button', { class: 'btn s', onclick: () => guardDraw(drawKdbDocs(k)) }, icon('file', 16), t('내용 보기')),
          k.can_write === false ? h('span', { class: 'tag' }, t('읽기 전용'))
            : h('button', { class: 'btn s', onclick: () => up.click() }, icon('up', 16), t('문서 추가')), up);
      }) : h('div', { class: 'empty' }, t('지식 DB가 없습니다')));
  }
  // in: promise of a view draw. out: none; a failed load shows its reason in the body
  function guardDraw(p) {
    p.catch(e => set(body, h('div', { class: 'note' }, t('지식 DB를 불러오지 못했습니다: ') + e.message)));
  }
  // in: a knowledge DB. out: its records (id, source, title, chars), every page of the engine's list
  async function kdbRecords(k) {
    const all = [];
    for (let after = 0; ;) {
      const d = await api(`/v1/qml/knowledge/collections/${encodeURIComponent(k.id)}/records?` +
        new URLSearchParams({ after: String(after), limit: '500' }), { engine: v.engine });
      const got = d.records || [];
      all.push(...got);
      if (got.length < 500) return all;
      after = got[got.length - 1].id;
    }
  }
  // in: a knowledge DB. out: none; its documents (records of one source = one document) with open and delete
  async function drawKdbDocs(k) {
    set(body, h('div', { class: 'muted' }, t('불러오는 중입니다')));
    const docs = new Map();
    for (const r of await kdbRecords(k)) {
      const d = docs.get(r.source) || { source: r.source, title: r.title, ids: [], chars: 0 };
      d.ids.push(r.id);
      d.chars += r.chars || 0;
      docs.set(r.source, d);
    }
    const list = [...docs.values()];
    set(body, h('div', { class: 'row' }, h('button', { class: 'btn s', onclick: () => draw() }, t('지식 DB 목록')),
      h('span', { class: 'grow tt ell' }, k.name || k.id),
      h('span', { class: 'muted small' }, t('문서 {0}개 · 조각 {1}개', list.length, list.reduce((n, d) => n + d.ids.length, 0)))),
    list.length ? list.map(d => h('div', { class: 'lrow' }, h('span', { class: 'ic' }, icon(fileIcon(d.source, ''))),
      h('div', { class: 'grow', style: 'cursor:pointer', onclick: () => guardDraw(drawKdbDoc(k, d)) },
        h('div', { class: 'tt ell' }, d.title || d.source || t('(이름 없음)')),
        h('div', { class: 'muted small ell' }, t('조각 {0}개 · {1}자', d.ids.length, fmtNum(d.chars)))),
      h('button', { class: 'btn s', onclick: () => guardDraw(drawKdbDoc(k, d)) }, icon('file', 16), t('보기')),
      k.can_write === false ? null : h('button', { class: 'ib s', 'aria-label': t('{0} 삭제', d.source), title: t('문서 삭제'),
        onclick: () => confirmDo(t('"{0}" 문서를 지식 DB에서 삭제합니다(조각 {1}개). 되돌릴 수 없습니다.', d.source, d.ids.length), t('삭제'), async () => {
          try {
            await api(`/v1/qml/knowledge/collections/${encodeURIComponent(k.id)}/records?` + new URLSearchParams({ source: d.source }),
              { method: 'DELETE', engine: v.engine });
            guardDraw(drawKdbDocs(k));
          } catch (e) { toast(e.message, true); }
        }) }, icon('trash'))))
      : h('div', { class: 'empty' }, t('이 지식 DB에 문서가 없습니다')));
  }
  // in: a knowledge DB, one of its documents. out: none; the document's pieces in order, 10 more at a time
  async function drawKdbDoc(k, d) {
    const pieces = h('div', { class: 'col', style: 'gap:10px' });
    const more = h('button', { class: 'btn s', style: 'align-self:center' }, t('더 보기'));
    let shown = 0;
    async function next() {
      more.disabled = true;
      const ids = d.ids.slice(shown, shown + 10);
      const got = await Promise.all(ids.map(id =>
        api(`/v1/qml/knowledge/collections/${encodeURIComponent(k.id)}/records/${id}`, { engine: v.engine }).catch(e => ({ id, error: e.message }))));
      got.forEach((r, i) => pieces.append(h('div', { class: 'card', style: 'padding:10px 14px' },
        h('div', { class: 'muted small' }, t('조각 {0} / {1}', shown + i + 1, d.ids.length)),
        r.error ? h('div', { class: 'note' }, t('불러오지 못했습니다: ') + r.error)
          : h('div', { style: 'white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;margin-top:6px' }, r.text || ''))));
      shown += ids.length;
      more.disabled = false;
      more.hidden = shown >= d.ids.length;
    }
    more.onclick = () => next().catch(e => toast(e.message, true));
    set(body, h('div', { class: 'row' }, h('button', { class: 'btn s', onclick: () => guardDraw(drawKdbDocs(k)) }, t('문서 목록')),
      h('span', { class: 'grow tt ell' }, d.title || d.source),
      h('span', { class: 'muted small' }, t('조각 {0}개 · {1}자', d.ids.length, fmtNum(d.chars)))), pieces, more);
    await next();
  }
  function newKdb() {
    const name = h('input', { class: 'in', 'aria-label': t('이름'), placeholder: t('예: 제품 설명서') });
    const desc = h('input', { class: 'in', 'aria-label': t('설명'), placeholder: t('설명 (선택)') });
    dialog(t('지식 DB 만들기'), h('div', { class: 'col' }, h('div', { class: 'field' }, h('label', {}, t('이름')), name),
      h('div', { class: 'field' }, h('label', {}, t('설명')), desc),
      h('p', { class: 'muted small' }, t('내 계정만 쓰는 지식 DB로 만듭니다.'))),
    [{ label: t('취소') }, { label: t('만들기'), primary: true, run: async () => {
      if (!name.value.trim()) { toast(t('이름을 입력하십시오'), true); return false; }
      try {
        await api('/v1/qml/knowledge/collections', { engine: v.engine, json: { id: 'kb-' + Date.now().toString(36), layer: 'user', name: name.value.trim(), description: desc.value.trim() } });
        draw();
      } catch (e) { toast(e.message, true); return false; }
    } }]);
  }

  async function draw() {
    drawTabs();
    search.hidden = v.tab === 'kdb';
    set(body, h('div', { class: 'muted' }, t('불러오는 중입니다')));
    try { await (v.tab === 'kdb' ? drawKdb() : drawFiles()); } catch (e) {
      set(body, h('div', { class: 'note' }, (e.code === 'engine_down' ? t('엔진이 응답하지 않아 자료를 불러오지 못했습니다. ') : t('자료를 불러오지 못했습니다: ')) + e.message));
    }
  }
  draw();
  return { el, title: t('내 자료') };
}
