// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Chat screen: new chat (private option, suggestions), streaming answers with the agent's steps,
// made files, tool approval, attachments and knowledge DB choice.
import { t, lang } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, md, fmtBytes, fmtTime, fileIcon, toggle, copyBtn } from './ui.js';
import { S, api, raw, defaultEngine, engineOf, engineLabel, fetchFile, upload, toolProviders } from './api.js';
import { refreshSessions, sessionInfo, setTitle, chatHref } from './app.js';
import { loadSkills, skillText } from './skills.js';

let handoff = null;   // {text, files: [Attachment], engine} passed from the library screen
// in: {text, files, engine}. out: none; opens a new chat that starts with them
export function startWith(x) { handoff = x; location.hash = '#/'; }

const rid = () => Math.random().toString(16).slice(2, 12);
//Func the files a server tool made, read from its result text (the "[made ...]" line of API.md)
//  in: the tool result text. out: [{id, name, mime, size}] (size as the engine wrote it, e.g. "12 KB")
function madeFiles(tx) {
  const re = /\[made [^:\]\n]+: (.*?), ([\w.+-]+\/[\w.+-]+), ([\d.]+ [KM]B)\] the user downloads it from \/v1\/qml\/attachments\/([^/\s]+)\/content/g;
  return [...tx.matchAll(re)].map(m => ({ id: m[4], name: m[1], mime: m[2], size: m[3] }));
}
// sampling of the chat requests, kept in this browser (qml.sampling): temperature 0 by default (the same answer to the
// same question); an empty value is left out of the request, so the engine uses the model file's recommended value
const SAMP_KEYS = ['temperature', 'top_p', 'top_k', 'max_tokens'];
// in: none. out: {temperature, top_p, top_k, max_tokens}, each a number or null
function loadSampling() {
  const d = { temperature: 0, top_p: null, top_k: null, max_tokens: null };
  try { const v = JSON.parse(localStorage.getItem('qml.sampling') || 'null'); if (v) for (const k of SAMP_KEYS) if (k in v) d[k] = v[k]; } catch (e) { /* default */ }
  return d;
}
// in: sampling object. out: none; kept for the next chats in this browser
function saveSampling(v) { localStorage.setItem('qml.sampling', JSON.stringify(v)); }
// in: text of an input, integer or not, limits. out: number, null for empty, undefined when out of range
function sampNum(tx, int, lo, hi) {
  tx = String(tx).trim(); if (!tx) return null;
  const n = Number(tx); if (!Number.isFinite(n) || (int && !Number.isInteger(n)) || n < lo || n > hi) return undefined;
  return n;
}
const SAMP_RULE = { temperature: [false, 0, 2], top_p: [false, 0, 1], top_k: [true, 0, 1000], max_tokens: [true, 1, 1000000] };

const dataUrl = f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); });

// in: engine id and session id of an existing chat, or nulls for a new chat. out: {el, title, leave, shown}
export async function chatView(engineId, sessionId, agent = '') {
  let info = sessionId ? sessionInfo(engineId, sessionId, agent) : null;
  // a page opened at a chat's address draws before the session list arrives: wait for it once, so the chat keeps its
  // chat id (its files, its knowledge settings) instead of getting a new one
  if (sessionId && !info) { await refreshSessions(); info = sessionInfo(engineId, sessionId, agent); }
  const c = { engine: engineId || defaultEngine('chat'), session: sessionId, agent, chatId: (info && info.chat_id) || 'c-' + rid() + rid(),
    title: (info && info.title) || '', msgs: [], priv: !!(info && info.encrypted), tools: new Set(), toolsOn: true, pdfImage: false, think: false,
    colls: [], rig: true, files: [], busy: false, ctrl: null, reqId: '', allow: new Set(), older: null, providers: [], samp: loadSampling(),
    // skills: on = the skills on for this account (a new chat), chosen = ids whose SKILL.md body goes in too, used = the
    // [[id, version]] the chat started with (kept with the chat; the engine keeps the system text of the first request)
    cast: [], skillsOn: [], skillsChosen: new Set(), skillsUsed: (info && info.skills) || [] };
  if (!sessionId && handoff) {
    if (handoff.engine) c.engine = handoff.engine;
    c.files = (handoff.files || []).map(a => ({ att: a, name: a.name }));
  }

  const msgsIn = h('div', { class: 'inner' });
  const msgs = h('div', { class: 'msgs' }, msgsIn);
  const ta = h('textarea', { rows: 1, placeholder: t('질문을 입력하거나 파일을 첨부하세요 (/ 를 치면 명령 목록)'), 'aria-label': t('메시지'),
    oninput: () => { grow(); drawCmds(); },
    onkeydown: e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } else if (e.key === 'Escape') hideCmds(); } });
  if (!sessionId && handoff) { ta.value = handoff.text || ''; handoff = null; }
  const pend = h('div', { class: 'row wrap' });
  const chips = h('div', { class: 'row wrap chips grow' });
  const sendBtn = h('button', { class: 'send', 'aria-label': t('보내기'), onclick: () => (c.busy ? stop() : send()) }, icon('up', 20, 2));
  const pick = h('input', { type: 'file', multiple: true, hidden: true, onchange: () => { addFiles(pick.files); pick.value = ''; } });
  const plus = h('button', { class: 'plus', 'aria-label': t('파일, 사진, 영상, 내 자료 추가'), 'aria-haspopup': 'menu', onclick: plusMenu }, icon('plus'));
  const composer = h('div', { class: 'composer' }, pend, ta, h('div', { class: 'row' }, plus, chips, sendBtn), pick);
  composer.addEventListener('dragover', e => e.preventDefault());
  composer.addEventListener('drop', e => { e.preventDefault(); addFiles(e.dataTransfer.files); });
  const privCard = h('div', { class: 'priv' });
  const hero = h('div', { class: 'hero' });
  const wrap = h('div', { class: 'composer-wrap' }, h('div', { class: 'inner' }));
  const col = h('div', { class: 'chat-col' });
  const panelBody = h('div', { class: 'pb' });
  const panel = h('aside', { class: 'panel', hidden: true, 'aria-label': t('결과물') },
    h('div', { class: 'ph' }, h('span', { class: 'grow' }, t('이 대화의 파일')),
      h('button', { class: 'ib s', 'aria-label': t('닫기'), onclick: () => { panel.hidden = true; } }, icon('x'))), panelBody);
  const head = h('header', { class: 'chat-h' });
  const el = h('div', { class: 'view' }, head, h('div', { class: 'chat-body' }, col, panel));

  function grow() { ta.style.height = 'auto'; ta.style.height = Math.min(ta.scrollHeight, 200) + 'px'; }
  // pictures of made files, read once per chat: id -> Promise of an object URL (null when the file is not there)
  const pics = new Map();
  function picUrl(id) {
    if (!pics.has(id)) pics.set(id, raw(`/v1/qml/attachments/${encodeURIComponent(id)}/content`, { engine: c.engine })
      .then(r => r.ok ? r.blob() : null).then(b => b ? URL.createObjectURL(b) : null).catch(() => null));
    return pics.get(id);
  }

  // ---- header
  function drawHead() {
    const sel = c.session
      ? h('span', { class: 'tag' }, icon('cpu', 14), engineLabel(c.engine))
      : h('select', { class: 'in', style: 'width:auto;min-height:40px;padding:6px 12px', 'aria-label': t('엔진 · 모델'),
        onchange: async e => { c.engine = e.target.value; await loadTools(); layout(); } },
      S.engines.map(g => h('option', { value: g.id, selected: g.id === c.engine, disabled: g.state !== 'up' },
        g.title + (g.model ? ' · ' + g.model : '') + (g.state !== 'up' ? t(' (응답 없음)') : ''))));
    set(head,
      h('h1', { class: 'ell', style: c.session ? 'cursor:pointer' : '', title: c.session ? t('제목 바꾸기') : '', onclick: () => c.session && rename() },
        c.title || (c.session ? t('제목 없는 대화') : t('새 대화'))),
      c.priv ? h('span', { class: 'tag blue' }, icon('lock', 13), t('비공개 대화')) : null,
      h('span', { class: 'grow' }), sel,
      h('button', { class: 'ib', 'aria-label': t('이 대화의 파일 보기'), title: t('이 대화의 파일'), onclick: () => { panel.hidden = !panel.hidden; if (!panel.hidden) drawPanel(); } }, icon('panel')));
    setTitle(c.title || t('새 대화'));
  }
  function rename() {
    const inp = h('input', { class: 'in', value: c.title, 'aria-label': t('대화 제목') });
    dialog(t('대화 제목 바꾸기'), inp, [{ label: t('취소') }, { label: t('저장'), primary: true, run: async () => {
      try {
        await api(`/v1/qml/sessions/${encodeURIComponent(c.session)}`, { method: 'PUT', engine: c.engine, agent: c.agent, json: { title: inp.value.trim() } });
        c.title = inp.value.trim(); drawHead(); refreshSessions();
      } catch (e) { toast(e.message, true); return false; }
    } }]);
  }

  // ---- composer parts
  // in: none. out: none; the skills on for this account, for the chip of a new chat
  async function loadSkillsOn() {
    if (c.session) return;
    try { c.skillsOn = ((await loadSkills()).skills || []).filter(s => s.enabled); } catch (e) { c.skillsOn = []; }
    c.skillsChosen = new Set([...c.skillsChosen].filter(id => c.skillsOn.some(s => s.id === id)));
    drawChips();
  }
  // in: none. out: none; a dialog: the skills on, and which of them go in with their whole SKILL.md
  function pickSkills() {
    const chosen = new Set(c.skillsChosen);
    const d = dialog(t('스킬'), h('div', { class: 'col' },
      h('div', { class: 'muted small' }, t('켜진 스킬의 이름과 설명이 이 대화의 첫 요청에 들어갑니다. 고른 스킬은 SKILL.md 본문도 들어갑니다. 대화를 시작한 뒤에는 바뀌지 않습니다.')),
      c.skillsOn.map(s => h('label', { class: 'lrow', style: 'cursor:pointer' },
        h('input', { type: 'checkbox', checked: chosen.has(s.id), style: 'width:20px;height:20px',
          onchange: e => (e.target.checked ? chosen.add(s.id) : chosen.delete(s.id)) }),
        h('span', { class: 'grow', style: 'min-width:0' }, h('span', { class: 'tt' }, s.name), h('div', { class: 'muted small', style: 'overflow-wrap:anywhere' }, s.description)))),
      h('a', { href: '#/skills', class: 'btn s', style: 'align-self:flex-start;text-decoration:none', onclick: () => d.close() }, icon('box', 15), t('스킬 관리'))),
    [{ label: t('취소') }, { label: t('적용'), primary: true, run: () => { c.skillsChosen = chosen; drawChips(); } }]);
  }
  // in: none. out: the system message for the first request of a new chat, or null when no skill is on
  async function skillsSystem() {
    if (c.session || !c.skillsOn.length) return null;
    const bodies = {};
    for (const id of c.skillsChosen) {
      try { bodies[id] = (await api(`/api/skills/${encodeURIComponent(id)}`)).body || ''; } catch (e) { bodies[id] = ''; }
    }
    c.skillsUsed = c.skillsOn.map(s => [s.id, s.version]);
    return { role: 'system', content: skillText(c.skillsOn, c.skillsChosen, bodies) };
  }
  async function loadTools() {
    c.providers = await toolProviders(c.engine);
    c.tools = new Set([...c.tools].filter(p => c.providers.some(x => x.provider === p)));
    drawChips();
  }
  function drawChips() {
    // one switch: on = the engine's tools (weather, news, search, documents ...) are there for the model to call,
    // off = the model answers by itself. Shown only when the engine has tools
    set(chips, c.providers.length ? h('button', { class: 'chip', 'aria-pressed': String(c.toolsOn), title: c.toolsOn ? t('외부 도구를 사용합니다') : t('모델만으로 답합니다'),
      onclick: () => { c.toolsOn = !c.toolsOn; drawChips(); } }, icon('tool', 16), c.toolsOn ? t('도구 켬') : t('도구 끔')) : null,
    // a model with image input: a PDF's pages go as pictures (tables and figures as they look), not as extracted text
    engineOf(c.engine).vision ? h('button', { class: 'chip', 'aria-pressed': String(c.pdfImage), title: t('PDF 쪽을 그림으로 보내 모델이 직접 읽습니다 (앞 8쪽)'),
      onclick: () => { c.pdfImage = !c.pdfImage; drawChips(); } }, icon('image', 16), t('문서를 그림으로')) : null,
    c.toolsOn && hasTool('image__list_characters') ? h('button', { class: 'chip', 'aria-pressed': String(!!c.cast.length), onclick: pickCast,
      title: c.cast.length ? c.cast.map(x => x.name).join(', ') : t('그림에 나올 캐릭터를 고릅니다') }, icon('image', 16),
      c.cast.length ? t('캐릭터 {0}명', c.cast.length) : t('캐릭터')) : null,
    c.colls.length ? h('button', { class: 'chip', 'aria-pressed': 'true', onclick: pickKnowledge }, icon('db', 16), t('지식 DB {0}개', c.colls.length)) : null,
    c.shared ? h('button', { class: 'chip', 'aria-pressed': 'true', title: t('공유 세션 기록을 질문에 넣습니다 (/shared off: 해제)'),
      onclick: () => { c.shared = null; drawChips(); } }, t('공유: {0}', c.shared.name || c.shared.id)) : null,
    !c.session && c.skillsOn.length ? h('button', { class: 'chip', 'aria-pressed': 'true', onclick: pickSkills,
      title: t('켜진 스킬이 이 대화의 첫 요청에 들어갑니다') }, icon('box', 16), t('스킬 {0}', c.skillsOn.length) + (c.skillsChosen.size ? ' · ' + t('본문 {0}', c.skillsChosen.size) : '')) : null,
    c.session && c.skillsUsed.length ? h('a', { class: 'chip', href: '#/skills', style: 'text-decoration:none', title: t('이 대화가 시작할 때 켜져 있던 스킬') },
      icon('box', 16), t('스킬 {0}', c.skillsUsed.length)) : null,
    c.effort ? h('button', { class: 'chip', 'aria-pressed': 'true', title: t('추론 강도 (/effort off: 해제)'),
      onclick: () => { c.effort = ''; drawChips(); } }, t('추론 {0}', c.effort)) : null,
    h('span', { class: 'grow' }),
    h('button', { class: 'chip', 'aria-pressed': 'false', title: t('생성 설정: temperature, top_p, top_k, 최대 token (/temp, /max)'), onclick: pickSampling },
      t('temp {0}', (c.samp.temperature == null ? t('기본') : c.samp.temperature)), c.samp.max_tokens ? ' · ' + t('최대 {0}', c.samp.max_tokens) : ''),
    h('button', { class: 'chip', 'aria-pressed': String(c.think), style: 'border-color:transparent',
      onclick: () => { c.think = !c.think; drawChips(); } }, t('깊이 생각하기')));
  }
  // in: tool name. out: true when the engine offers it to this account
  const hasTool = name => c.providers.some(p => (p.tools || []).includes(name));
  // in: file name. out: the name of the character on a picture image__create_character made, null for another file
  const castName = f => { const m = /^character-(.+)-\d{6}\.png$/.exec(f || ''); return m ? m[1].replace(/_/g, ' ') : null; };
  // in: none. out: the user's own characters, newest first [{id, label, name}]
  async function ownCast() {
    const r = await api('/v1/qml/attachments?limit=100&scope=user&q=character-', { engine: c.engine });
    return (r.attachments || []).map(a => ({ id: a.id, label: a.label || a.id, name: castName(a.name) })).filter(a => a.name);
  }
  // in: none. out: none; a dialog with the user's own characters and the examples; the chosen ones go with the next message
  async function pickCast() {
    let d, own;
    try {
      const [r, mine] = await Promise.all([
        api('/v1/qml/tools/image__list_characters/call', { engine: c.engine, json: { arguments: { pictures: true } } }), ownCast()]);
      if (r.is_error) throw new Error(r.content || '');
      d = JSON.parse(r.content); own = mine;
    } catch (e) { return toast(t('캐릭터 목록을 불러오지 못했습니다: ') + e.message, true); }
    const chosen = new Map(c.cast.map(x => [x.key, x])), marks = new Map();
    const mark = () => marks.forEach((b, key) => b.setAttribute('aria-pressed', String(chosen.has(key))));
    // x: {key, name, id} (id: example number or file label)
    const item = (x, face, title) => {
      const b = h('button', { class: 'castitem', 'aria-pressed': String(chosen.has(x.key)), title, onclick: () => {
        if (!chosen.delete(x.key)) {
          for (const [k, y] of chosen) if (y.name === x.name) chosen.delete(k);     // the prompt names them: one of each name
          chosen.set(x.key, x);
        }
        mark();
      } }, face, h('span', { class: 'small ell' }, x.name));
      marks.set(x.key, b);
      return b;
    };
    const { columns: n, side, url } = d.sheet;
    const dlg = dialog(t('캐릭터 선택'), h('div', { class: 'col castlist' },
      h('div', { class: 'muted small' }, t('고른 캐릭터가 다음 메시지의 그림에 같은 얼굴로 나옵니다. 많이 고를수록 오래 걸리고 배치가 어긋나기 쉽습니다.')),
      h('b', { class: 'small' }, t('내 캐릭터')),
      h('div', { class: 'castgrid' },
        hasTool('image__create_character') ? h('button', { class: 'castitem', onclick: () => { dlg.close(); newCast(); } },
          h('span', { class: 'castpic castnew' }, icon('plus', 24)), h('span', { class: 'small' }, t('새로 만들기'))) : null,
        own.map(a => {
          const face = h('span', { class: 'castpic castown' });     // the first of the six views on the picture
          picUrl(a.id).then(u => { if (u) face.style.backgroundImage = `url(${u})`; });
          return item({ key: a.id, name: a.name, id: a.label }, face, a.label);
        })),
      h('b', { class: 'small' }, t('예시')),
      h('div', { class: 'castgrid' }, d.characters.map((x, i) => item({ key: x.number, name: x.name, id: x.number },
        h('span', { class: 'castpic', style: `width:${side}px;height:${side}px;background-image:url(${url});background-position:-${i % n * side}px -${Math.floor(i / n) * side}px` }), x.look)))),
    [{ label: t('취소') }, { label: t('적용'), primary: true, run: () => { c.cast = [...chosen.values()]; drawChips(); ta.focus(); } }]);
  }
  // in: none. out: none; a dialog for name and look; the model writes the look in English and calls image__create_character
  function newCast() {
    const name = h('input', { class: 'in', maxlength: 30, 'aria-label': t('캐릭터 이름'), placeholder: t('예: 민지') });
    const look = h('textarea', { class: 'in', rows: 3, maxlength: 300, 'aria-label': t('생김새'), placeholder: t('예: 단발머리 20대 여자, 둥근 얼굴, 노란 원피스') });
    dialog(t('새 캐릭터'), h('div', { class: 'col' },
      h('label', { class: 'col', style: 'gap:4px' }, h('span', { class: 'small' }, t('캐릭터 이름')), name),
      h('label', { class: 'col', style: 'gap:4px' }, h('span', { class: 'small' }, t('생김새')), look),
      h('div', { class: 'muted small' }, t('나이, 머리 모양, 얼굴 특징, 옷을 적습니다. 만든 캐릭터는 내 자료에 보관되고 본인만 쓸 수 있습니다.'))),
    [{ label: t('취소') }, { label: t('만들기'), primary: true, run: () => {
      const a = name.value.trim(), b = look.value.trim();
      if (!/^[\p{L}\p{N} _-]+$/u.test(a) || /^\d+$/.test(a)) { toast(t('이름은 글자, 숫자, 빈칸으로 적어 주세요. 숫자만으로는 쓸 수 없습니다'), true); return false; }
      if (!b) { toast(t('생김새를 적어 주세요'), true); return false; }
      if (c.busy) { toast(t('답이 끝난 뒤에 만들 수 있습니다'), true); return false; }
      c.cast = []; ta.value = t('캐릭터를 만들어 주세요. 이름: {0}. 생김새: {1}', a, b); send();
    } }]);
    name.focus();
  }
  // in: a made character picture. out: none; the character goes with the next message
  async function useCast(o) {
    try {
      const a = (await ownCast()).find(x => x.id === o.id);
      if (!a) return toast(t('내 자료에 이 캐릭터가 없습니다'), true);
      c.cast = [...c.cast.filter(x => x.name !== a.name), { key: a.id, name: a.name, id: a.label }];
      drawChips(); ta.focus();
    } catch (e) { toast(e.message, true); }
  }
  function drawPend() {
    set(pend, c.files.map((f, i) => h('span', { class: 'filechip' }, icon(fileIcon(f.name, f.file && f.file.type), 14),
      h('span', { class: 'ell' }, f.name),
      h('button', { 'aria-label': f.name + t(' 제거'), onclick: () => { c.files.splice(i, 1); drawPend(); } }, icon('x', 14)))));
    pend.hidden = !c.files.length;
  }
  function addFiles(list) { for (const f of list) c.files.push({ file: f, name: f.name }); drawPend(); }
  function drawSend() {
    sendBtn.classList.toggle('stop', c.busy);
    sendBtn.setAttribute('aria-label', c.busy ? t('중지') : t('보내기'));
    set(sendBtn, c.busy ? icon('stop', 18, 2) : icon('up', 20, 2));
  }
  function plusMenu(e) {
    e.stopPropagation();
    const old = composer.querySelector('.menu');
    if (old) return old.remove();
    const item = (ic, label, run) => h('button', { role: 'menuitem', onclick: () => { m.remove(); run(); } }, icon(ic), label);
    const open = accept => { pick.accept = accept; pick.click(); };
    const m = h('div', { class: 'menu', role: 'menu', style: 'left:10px;bottom:62px' },
      item('file', t('파일 업로드'), () => open('')), item('image', t('사진'), () => open('image/*')), item('video', t('영상'), () => open('video/*')),
      item('folder', t('내 자료에서 선택'), pickLibrary), item('db', t('지식 DB 연결'), pickKnowledge),
      item('file', t('대화 파일 불러오기'), () => importChat()));
    composer.append(m);
    setTimeout(() => document.addEventListener('click', () => m.remove(), { once: true }));
  }
  async function pickLibrary() {
    let list = [];
    try { list = (await api('/v1/qml/attachments?limit=100', { engine: c.engine })).attachments || []; } catch (e) { return toast(e.message, true); }
    const d = dialog(t('내 자료에서 선택'), h('div', { class: 'col' }, list.length ? list.map(a =>
      h('button', { class: 'lrow', style: 'cursor:pointer;text-align:left', onclick: () => { c.files.push({ att: a, name: a.name }); drawPend(); d.close(); } },
        h('span', { class: 'ic' }, icon(fileIcon(a.name, a.type))), h('span', { class: 'grow ell tt' }, a.name),
        h('span', { class: 'muted small' }, fmtBytes(a.bytes)))) : h('div', { class: 'empty' }, t('이 엔진에 보관된 자료가 없습니다'))));
  }
  // in: none. out: none; a dialog with the four sampling values, kept in this browser for the next chats
  function pickSampling() {
    const label = { temperature: t('temperature (0 - 2, 0: 같은 질문에 같은 답)'), top_p: t('top_p (0 - 1)'), top_k: t('top_k (0 - 1000)'), max_tokens: t('최대 token (답의 길이)') };
    const inp = {};
    const rows = SAMP_KEYS.map(k => h('label', { class: 'col', style: 'gap:4px' }, h('span', { class: 'small' }, label[k]),
      inp[k] = h('input', { type: 'number', step: SAMP_RULE[k][0] ? '1' : '0.05', value: c.samp[k] == null ? '' : c.samp[k], placeholder: t('모델 기본값') })));
    dialog(t('생성 설정'), h('div', { class: 'col' }, ...rows, h('div', { class: 'muted small' }, t('비워 두면 모델 파일의 권장값을 씁니다. 이 브라우저의 다음 대화에도 적용됩니다.'))),
      [{ label: t('취소') }, { label: t('기본으로') , run: () => { c.samp = { temperature: 0, top_p: null, top_k: null, max_tokens: null }; saveSampling(c.samp); drawChips(); } },
       { label: t('적용'), primary: true, run: () => {
        const v = {};
        for (const k of SAMP_KEYS) { const [int, lo, hi] = SAMP_RULE[k]; v[k] = sampNum(inp[k].value, int, lo, hi);
          if (v[k] === undefined) { toast(t('{0} 값이 범위 밖입니다 ({1} - {2}).', k, lo, hi), true); return false; } }
        c.samp = v; saveSampling(v); drawChips();
      } }]);
  }
  async function pickKnowledge() {
    let list = [];
    try { list = (await api('/v1/qml/knowledge/collections', { engine: c.engine })).collections || []; } catch (e) { return toast(t('지식 DB 목록을 불러오지 못했습니다: ') + e.message, true); }
    const chosen = new Set(c.colls);
    dialog(t('지식 DB 연결'), h('div', { class: 'col' }, list.length ? list.map(k =>
      h('label', { class: 'lrow', style: 'cursor:pointer' },
        h('input', { type: 'checkbox', checked: chosen.has(k.id), style: 'width:20px;height:20px',
          onchange: e => (e.target.checked ? chosen.add(k.id) : chosen.delete(k.id)) }),
        h('span', { class: 'grow' }, h('span', { class: 'tt' }, k.name || k.id), h('div', { class: 'muted small' }, t('{0} · 레코드 {1}개', k.layer || '', k.records || 0)))))
      : h('div', { class: 'empty' }, t('쓸 수 있는 지식 DB가 없습니다. 내 자료의 지식 DB 탭에서 만들 수 있습니다.'))),
    [{ label: t('취소') }, { label: t('적용'), primary: true, run: async () => {
      c.colls = [...chosen];
      if (c.session) await saveKnowledge();
      drawChips();
    } }]);
  }
  // in: none. out: none; an opened chat's knowledge DBs and memory switch as the engine keeps them for its chat id
  async function loadSettings() {
    try {
      const d = await api('/v1/qml/knowledge/settings?' + new URLSearchParams({ chat_id: c.chatId }), { engine: c.engine });
      c.colls = d.collections || [];
      c.rig = d.rig !== false;
      drawChips();
    } catch (e) { /* the chat keeps the screen's defaults */ }
  }
  async function saveKnowledge() {
    try {
      await api('/v1/qml/knowledge/settings', { method: 'PUT', engine: c.engine, json: { chat_id: c.chatId, collections: c.colls, rig: c.rig } });
    } catch (e) { toast(t('지식 DB 설정을 저장하지 못했습니다: ') + e.message, true); }
  }

  // ---- messages
  function userEl(m) {
    return h('div', { class: 'm-user' },
      (m.files || []).map(f => f.id
        ? h('button', { class: 'filechip', title: f.name + t(' 열기'), onclick: () => fetchFile(c.engine, f.id, f.name, true).catch(e => toast(e.message, true)) },
          icon(fileIcon(f.name), 14), h('span', { class: 'ell' }, f.name))
        : h('span', { class: 'filechip' }, icon(fileIcon(f.name), 14), h('span', { class: 'ell' }, f.name))),
      m.text ? h('div', { class: 'bubble' }, m.text) : null,
      m.text ? h('div', { class: 'row m-user-act' }, copyBtn(m.text, t('질문 복사'))) : null);
  }
  // in: o — a made file {id, name, mime}. out: the image itself in a line of its own (loaded from the engine with the user's key), or null
  function outPic(o) {
    if (!o.mime || !o.mime.startsWith('image/')) return null;
    const img = h('img', { class: 'outpic', alt: o.name || t('만든 그림'), title: t('크게 보기') });
    img.onclick = () => fetchFile(c.engine, o.id, o.name, true).catch(e => toast(e.message, true));
    const row = h('div', { class: 'outpicrow' }, img);         // a line of its own: the name and buttons go below it
    picUrl(o.id).then(u => { if (u) img.src = u; else row.remove(); });
    return row;
  }
  // in: o — a made file. out: a player in a line of its own for a sound file, or null
  function outSound(o) {
    if (!o.mime || !o.mime.startsWith('audio/')) return null;
    const au = h('audio', { class: 'outsound', controls: '' });
    const row = h('div', { class: 'outpicrow' }, au);
    picUrl(o.id).then(u => { if (u) au.src = u; else row.remove(); });
    return row;
  }
  // in: a made picture. out: none; asks the model for the same scene (or character) from another starting noise
  function redraw(o) {
    if (c.busy) return;
    ta.value = castName(o.name) ? t('{0} 캐릭터를 같은 이름과 생김새로, seed를 빼고 다시 만들어 주세요.', castName(o.name))
      : t('{0} 그림과 같은 장면을 seed를 빼고 다시 그려 주세요.', o.name || o.id);
    send();
  }
  // in: o — a made sound file; au — its player; more — true: the piece longer, false: some of its seconds new. out: none; a dialog, then the
  // request goes to the model as a message (it writes the words and calls music__edit); the earlier file stays
  async function songDlg(o, au, more) {
    if (c.busy) return toast(t('답이 끝난 뒤에 만들 수 있습니다'), true);
    const len = Math.round(au.duration);
    if (!len) return toast(t('노래를 아직 읽는 중입니다. 잠시 뒤에 다시 누르세요'), true);
    let f;
    try {
      const r = await api('/v1/qml/attachments?limit=100&scope=user&q=' + encodeURIComponent(o.name || ''), { engine: c.engine });
      f = (r.attachments || []).find(a => a.id === o.id);
    } catch (e) { return toast(e.message, true); }
    if (!f) return toast(t('내 자료에 이 노래가 없습니다'), true);
    const num = (v, lo, hi, label) => h('input', { class: 'in', type: 'number', min: lo, max: hi, step: 1, value: v, 'aria-label': label, style: 'width:110px' });
    const at = Math.min(Math.floor(au.currentTime || 0), Math.max(0, len - 3));
    const add = num(30, 3, 80, t('더할 길이(초)')), lo = num(at, 0, len - 3, t('시작(초)')), hi = num(Math.min(len, at + 15), 3, len, t('끝(초)'));
    const wish = h('textarea', { class: 'in', rows: 4, maxlength: 2000, 'aria-label': t('원하는 내용'),
      placeholder: more ? t('예: 더 힘차게 마지막 후렴으로 끝나게 (비워 두면 모델이 정합니다)') : t('예: 이 부분 가사를 "다시 만날 그날까지"로') });
    const field = (label, el) => h('label', { class: 'col', style: 'gap:4px' }, h('span', { class: 'small' }, label), el);
    dialog(more ? t('이어 만들기') : t('일부 고치기'), h('div', { class: 'col' },
      h('div', { class: 'muted small' }, t('{0} · {1}초', o.name || o.id, len)),
      more ? field(t('더할 길이(초)'), add) : h('div', { class: 'row' }, field(t('시작(초)'), lo), field(t('끝(초)'), hi)),
      field(t('원하는 내용'), wish),
      h('div', { class: 'muted small' }, more ? t('지금 끝부분 10초쯤은 새 부분과 이어지도록 다시 만듭니다. 원래 파일은 그대로 남습니다.')
        : t('고른 구간만 새로 만들고 나머지는 그대로 둡니다. 한 번에 3~90초입니다. 원래 파일은 그대로 남습니다.'))),
    [{ label: t('취소') }, { label: t('만들기'), primary: true, run: () => {
      const w = wish.value.trim(), a = Number(lo.value), b = Number(hi.value), n = Number(add.value);
      if (more ? !(n >= 3 && n <= 80 && len + n <= 600) : !(a >= 0 && b <= len && b - a >= 3 && b - a <= 90)) {
        toast(more ? t('3~80초를 더할 수 있고, 전체는 600초까지입니다') : t('노래 안에서 3~90초 구간을 고르세요'), true); return false;
      }
      if (!more && !w) { toast(t('원하는 내용을 적어 주세요'), true); return false; }
      const id = f.label || f.id;
      ta.value = (more ? t('노래 {0} ({1}, {2}초)를 {3}초까지 이어 만들어 주세요.', o.name || id, id, len, len + n)
        : t('노래 {0} ({1}, {2}초)에서 {3}초부터 {4}초까지만 고쳐 주세요.', o.name || id, id, len, a, b)) + (w ? ' ' + w : '');
      send();
    } }]);
  }
  function outCard(o) {
    const sound = outSound(o), au = sound && sound.querySelector('audio'), song = au && c.toolsOn && hasTool('music__edit');
    return h('div', { class: 'outcard' }, outPic(o), sound, h('span', { class: 'ic' }, icon(fileIcon(o.name, o.mime), 20)),
      h('div', { class: 'grow' }, h('div', { class: 'tt ell', style: 'font-weight:700' }, o.name || o.id),
        h('div', { class: 'muted small' }, t('만든 파일 · {0} · 내 자료에 보관됨', o.bytes != null ? fmtBytes(o.bytes) : o.size || ''))),
      h('button', { class: 'btn p s', onclick: () => fetchFile(c.engine, o.id, o.name, true).catch(e => toast(e.message, true)) }, t('열기')),
      castName(o.name) && c.toolsOn && hasTool('image__create_character') ? h('button', { class: 'btn s', onclick: () => useCast(o) }, t('장면에 쓰기')) : null,
      o.mime && o.mime.startsWith('image/') && c.toolsOn && hasTool('image__create') ? h('button', { class: 'btn s', onclick: () => redraw(o) }, t('다시 그리기')) : null,
      song ? h('button', { class: 'btn s', onclick: () => songDlg(o, au, true) }, t('이어 만들기')) : null,
      song ? h('button', { class: 'btn s', onclick: () => songDlg(o, au, false) }, t('일부 고치기')) : null,
      h('button', { class: 'btn s', onclick: () => fetchFile(c.engine, o.id, o.name).catch(e => toast(e.message, true)) }, t('다운로드')));
  }
  function gateCard(m, g) {
    const call = m.calls.find(x => x.id === g.id) || {};
    const args = (call.function && call.function.arguments) || '';
    // no call id: the engine did not show this tool to the model (tool policy), so there is no call to decide
    // a refused call (no id) carries the engine's reason; only "not shown to the model (tool policy)" is the policy
    const policy = !g.reason || /tool policy/.test(g.reason);
    if (!g.id) return h('div', { class: 'muted small' }, g.decision !== 'deny' ? t('tool {0}: 승인이 필요한 tool이라 이 답에서는 사용하지 않았습니다', g.name)
      : policy ? t('tool {0}: 정책으로 사용할 수 없습니다', g.name) : t('tool {0} 호출이 실행되지 않았습니다: {1}', g.name, g.reason));
    if (g.decision === 'deny') return h('div', { class: 'note' }, t('tool {0} 실행이 정책으로 막혔습니다. {1}', g.name, g.reason || ''));
    if (g.decision === 'allow') return h('div', { class: 'muted small' }, `tool ${g.name}: ${t('허용함')}`);
    if (m.gateRes[g.id]) return h('div', { class: 'muted small' }, `tool ${g.name}: ${m.gateRes[g.id].ok ? t('허용함') : t('거부함')}`);
    return h('div', { class: 'gate', role: 'group', 'aria-label': t('tool 실행 승인') },
      h('div', { class: 'row' }, icon('tool'), h('b', { class: 'grow' }, t('{0} 실행을 허용할까요?', g.name))),
      g.reason ? h('p', { class: 'muted small' }, g.reason) : null,
      args ? h('pre', {}, args) : null,
      h('div', { class: 'row wrap' },
        h('button', { class: 'btn p s', onclick: () => decide(m, g, true) }, t('허용')),
        h('button', { class: 'btn s', onclick: () => { c.allow.add(g.name); decide(m, g, true); } }, t('이 대화에서 계속 허용')),
        h('button', { class: 'btn s d', onclick: () => decide(m, g, false) }, t('거부'))));
  }
  // in: an answer in flight. out: what it is doing now and for how long (qml.wait of the engine's stream)
  function busyText(m) {
    const sec = Math.floor((Date.now() - (m.t0 || Date.now())) / 1000);
    const what = m.wait && m.wait.state === 'tool' ? t('{0} 실행 중', m.wait.tool || 'tool')
      : m.wait ? t('답을 쓰고 있습니다') : m.text ? '' : m.steps.length ? t('tool 결과로 답을 쓰고 있습니다') : t('답을 준비하고 있습니다');
    return what ? t('{0} · {1}초', what, sec) : t('진행 중 · {0}초', sec);
  }
  // in: a message. out: a key that changes when its drawing would change (draw keeps the element otherwise)
  function msgKey(m) {
    if (m.role === 'user') return 'u';
    const n = m.busy ? Math.floor((Date.now() - (m.t0 || 0)) / 1000) : -1;
    return [m.text.length, m.think.length, m.steps.length, m.outputs.map(o => o.id).join(','), m.gate.length,
      Object.keys(m.gateRes).join(','), !!m.busy, m.error || '', m.cut || '', !!m.open, m.wait ? m.wait.state + (m.wait.tool || '') : '', m.stat ? m.stat.at || 1 : 0, n,
      c.msgs.length].join('|');
  }
  // in: {at (s), sec, ttft_ms, decode_ms, output} of a finished answer, any of them may be missing. out: its line under the answer
  function statEl(s) {
    const n = x => x < 10 ? x.toFixed(2) : x.toFixed(1);
    return h('div', { class: 'muted small', title: t('답이 끝난 시각 · 첫 토큰까지의 시간 (TTFT) · 만든 토큰 수 · 생성 속도 · 요청부터 끝까지의 시간') }, [
      s.at ? fmtTime(s.at) : '', s.ttft_ms != null ? t('첫 토큰 {0}초', n(s.ttft_ms / 1000)) : '',
      s.output ? t('{0} 토큰', s.output) : '', s.output > 1 && s.decode_ms > 0 ? `${Math.round(s.output * 1000 / s.decode_ms)} tok/s` : '',
      s.sec != null ? t('전체 {0}초', n(s.sec)) : ''].filter(Boolean).join(' · '));
  }
  function asstEl(m) {
    const kids = [];
    if (m.steps.length) {
      const list = h('ol', { hidden: !m.open }, m.steps.map(s => h('li', {},
        h('span', { style: `color:${s.error ? 'var(--bad)' : 'var(--ok)'}` }, icon(s.error ? 'x' : 'check', 15, 2)),
        h('span', { class: 'grow' }, `${s.round != null ? s.round + t('회차 · ') : ''}${s.name}`),
        h('span', { class: 'muted small' }, s.ms != null ? Math.round(s.ms) + ' ms' : ''))));
      kids.push(h('div', { class: 'steps' },
        h('button', { 'aria-expanded': String(!!m.open), onclick: () => { m.open = !m.open; draw(); } },
          h('span', { style: 'color:var(--ok)' }, icon(m.busy ? 'clock' : 'check', 16, 2)),
          h('span', { class: 'grow' }, t('작업 {0}단계 {1}', m.steps.length, m.busy ? t('진행 중') : t('완료'))), icon('down', 16)), list));
    }
    if (m.think) kids.push(h('details', {}, h('summary', { class: 'muted small', style: 'cursor:pointer' }, t('생각 과정')), h('div', { class: 'think' }, m.think)));
    // files of this chat (made by tools or sent by the user): a file link to anything else is marked (md)
    // files of this chat (made by tools or sent by the user): a file link to anything else is marked (md)
    const files = c.msgs.flatMap(x => [...(x.outputs || []), ...(x.files || [])]);
    if (m.text) kids.push(md(m.text, m.busy ? null : new Set(files.map(o => o.id)),
      id => fetchFile(c.engine, id, (files.find(o => o.id === id) || {}).name, true).catch(e => toast(e.message, true))));
    if (m.links) kids.push(h('div', { class: 'col', style: 'gap:4px' }, m.links.map(l => h('a', { class: 'nav', href: l.href }, l.title || t('제목 없는 대화')))));
    if (m.busy) kids.push(h('div', { class: 'muted dots' }, busyText(m)));
    m.outputs.forEach(o => kids.push(outCard(o)));
    m.gate.forEach(g => kids.push(gateCard(m, g)));
    if (m.error) kids.push(h('div', { class: 'note' }, m.error));
    if (m.cut && !m.error) kids.push(h('div', { class: 'note' }, m.cut));
    if (!m.busy && (m.text || m.stat))
      kids.push(h('div', { class: 'row wrap' }, m.text ? copyBtn(m.text, t('답 복사')) : null, m.stat ? statEl(m.stat) : null));
    return h('div', { class: 'm-asst' }, kids);
  }
  let raf = 0;
  function draw() {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      const stick = msgs.scrollHeight - msgs.scrollTop - msgs.clientHeight < 80;
      // a message is drawn again only when it changed (msgKey): the others keep their elements, pictures and state
      set(msgsIn, c.older ? h('button', { class: 'btn s', style: 'align-self:center', onclick: () => loadPage(c.older) }, t('이전 메시지 더 보기')) : null,
        c.msgs.map(m => {
          const k = msgKey(m);
          if (!m.el || m.key !== k) { m.el = m.role === 'user' ? userEl(m) : asstEl(m); m.key = k; }
          return m.el;
        }));
      if (stick) msgs.scrollTop = msgs.scrollHeight;
    });
  }

  // ---- layout: hero for an empty new chat, message list otherwise
  function drawPriv() {
    const can = !!engineOf(c.engine).encryption;
    set(privCard, h('span', { class: 'ic', 'aria-hidden': 'true' }, icon('lock')),
      h('div', { class: 'grow col', style: 'gap:2px' }, h('b', { id: 'privlabel', style: 'color:var(--t1)' }, t('비공개 대화')),
        h('span', { class: 'muted', style: 'font-size:14px' }, can ? t('대화 내용을 암호화해 저장합니다. 대화를 시작한 뒤에는 바꿀 수 없습니다.')
          : t('이 엔진은 암호화 저장을 켜지 않아 선택할 수 없습니다.'))),
      toggle(t('비공개 대화'), c.priv && can, v => { c.priv = v; drawHead(); }, !can));
  }
  function layout() {
    drawHead();
    if (!c.msgs.length && !c.session) {
      drawPriv();
      const sugg = (ic, tx, d, run) => h('button', { class: 'sugg', onclick: run }, icon(ic, 20),
        h('span', { class: 'col', style: 'gap:2px' }, h('b', { style: 'color:var(--t1)' }, tx), h('span', { class: 'muted', style: 'font-size:14px' }, d)));
      const fill = (tx, accept) => { ta.value = tx; grow(); ta.focus(); if (accept != null) { pick.accept = accept; pick.click(); } };
      set(hero, h('div', { class: 'inner' }, h('h1', {}, t('무엇을 도와드릴까요?')), composer, privCard,
        h('div', { class: 'grid2' },
          sugg('file', t('문서 읽고 요약하기'), t('PDF, 문서, 스캔한 종이도 읽습니다'), () => fill(t('첨부한 문서를 요약해 주세요.'), '')),
          sugg('video', t('사진과 영상 분석하기'), t('업로드한 사진이나 영상의 내용을 설명합니다'), () => fill(t('첨부한 사진이나 영상의 내용을 설명해 주세요.'), 'image/*,video/*')),
          sugg('slides', t('문서, 그림, slide 만들기'), t('만든 파일은 내 자료에 보관됩니다'), () => fill(t('다음 내용으로 발표용 slide를 만들어 주세요.\n'))),
          sugg('rss', t('오늘 날씨와 뉴스 보기'), t('매일 받아 보도록 예약할 수 있습니다'), () => {
            c.toolsOn = true;
            drawChips(); fill(t('오늘 날씨와 주요 뉴스를 알려 주세요.'));
          }),
          // only on an engine whose tools include image making (the image tool server)
          c.providers.some(p => p.icon === 'image') ? sugg('image', t('그림 만들기'), t('설명대로 그림을 그립니다. 그림은 내 자료에 보관됩니다'), () => {
            c.toolsOn = true;
            drawChips(); fill(t('다음 설명으로 그림을 그려 주세요.\n'));
          }) : null)));
      set(col, hero);
    } else {
      set(wrap.firstChild, composer);
      set(col, msgs, wrap);
      draw();
    }
  }

  async function drawPanel() {
    set(panelBody, h('div', { class: 'muted small' }, t('불러오는 중입니다')));
    try {
      const mine = (await api('/v1/qml/attachments?' + new URLSearchParams({ chat_id: c.chatId, limit: '100' }), { engine: c.engine })).attachments || [];
      set(panelBody, mine.length ? mine.map(a => h('div', { class: 'lrow', style: 'padding:10px' },
        h('span', { class: 'ic' }, icon(fileIcon(a.name, a.type))),
        h('div', { class: 'grow' }, h('div', { class: 'tt ell' }, a.name), h('div', { class: 'muted small' }, fmtBytes(a.bytes))),
        h('button', { class: 'ib s', 'aria-label': a.name + t(' 열기'), onclick: () => fetchFile(c.engine, a.id, a.name, true).catch(e => toast(e.message, true)) }, icon('panel')),
        h('button', { class: 'ib s', 'aria-label': a.name + t(' 다운로드'), onclick: () => fetchFile(c.engine, a.id, a.name).catch(e => toast(e.message, true)) }, icon('download'))))
        : h('div', { class: 'empty small' }, t('이 대화에서 업로드하거나 만든 파일이 없습니다')));
    } catch (e) { set(panelBody, h('div', { class: 'note' }, e.message)); }
  }

  // ---- requests
  function setSession(id) {
    if (!id || String(c.session) === String(id)) return;
    c.session = String(id);
    const rec = { chat_id: c.chatId };
    if (c.skillsUsed.length) rec.skills = c.skillsUsed;
    api(`/api/chats/${encodeURIComponent(c.engine + ':' + c.session)}`, { method: 'PUT', json: rec }).catch(() => {});
    history.replaceState(null, '', chatHref(c.engine, c.session, c.agent));
    drawHead(); drawChips();
  }
  function onChunk(o, m) {
    if (o.error) m.error = o.error.message || String(o.error);
    const ch = (o.choices || [])[0];
    const d = ch && (ch.delta || ch.message);
    if (d) {
      if (d.content) { m.text += d.content; m.wait = null; }
      if (d.reasoning_content) m.think += d.reasoning_content;
      for (const tx of d.tool_calls || []) {
        const i = tx.index != null ? tx.index : m.calls.length;
        const cur = m.calls[i] || (m.calls[i] = { id: '', function: { name: '', arguments: '' } });
        if (tx.id) cur.id = tx.id;
        if (tx.function && tx.function.name) cur.function.name = tx.function.name;
        if (tx.function && tx.function.arguments) cur.function.arguments += tx.function.arguments;
      }
    }
    if (ch && ch.finish_reason === 'error' && !m.error) m.error = t('엔진이 답을 끝내지 못했습니다(finish_reason error).');
    // the answer stopped at its length limit (max_tokens, or the conversation filled the model's context): said, as the
    // text alone looks like an answer that ended
    if (ch && ch.finish_reason === 'length')
      m.cut = m.text ? t('길이 제한으로 답이 여기서 끝났습니다. "계속"이라고 보내면 이어서 답합니다.')
        : t('길이 제한으로 생각 과정 중에 끝나 답이 없습니다. 질문을 나누거나 새 대화에서 다시 물어 주세요.');
    if (o.usage && m.stat) m.stat.output = o.usage.completion_tokens;
    const q = o.qml;
    if (q) {
      if (q.ttft_ms != null) m.stat = { ttft_ms: q.ttft_ms, decode_ms: q.decode_ms, output: o.usage ? o.usage.completion_tokens : 0 };
      if (q.session_id) setSession(q.session_id);
      if (q.wait) m.wait = q.wait;
      if (q.tool_runs) m.wait = null;
      for (const s of q.tool_runs || []) {
        const key = `${s.round}|${s.name}|${s.ms}`;
        if (!m.seen.has(key)) { m.seen.add(key); m.steps.push(s); }
      }
      for (const f of q.outputs || []) if (!m.outputs.some(x => x.id === f.id)) m.outputs.push(f);
      if (q.tool_gate) m.gate = q.tool_gate;
    }
    draw();
  }
  // in: chat request body, the assistant message that shows the answer. out: none
  async function run(body, m) {
    c.busy = true; drawSend();
    c.ctrl = new AbortController();
    c.reqId = 'ui-' + rid();
    const first = !c.session;
    // a new chat: the skills on go in as a system message in front (the engine keeps it for the whole session)
    if (first) { const sm = await skillsSystem(); if (sm) body = { ...body, messages: [sm, ...body.messages] }; }
    m.t0 = m.t0 || Date.now();
    let ended = false;
    try {
      const r = await raw('/v1/chat/completions', { json: body, engine: c.engine, agent: c.agent, signal: c.ctrl.signal, headers: { 'X-Request-Id': c.reqId } });
      if (!r.ok) {
        let er = null;
        try { er = (await r.json()).error; } catch (e) { er = null; }
        m.error = (er && (er.message || er.code)) || t('요청이 실패했습니다 (HTTP {0})', r.status);
      } else {
        setSession(r.headers.get('X-QML-Session'));
        const rd = r.body.getReader(), dec = new TextDecoder();
        let buf = '';
        for (;;) {
          const { done, value } = await rd.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf('\n')) >= 0) {
            const ln = buf.slice(0, i).trim();
            buf = buf.slice(i + 1);
            if (!ln.startsWith('data:')) continue;
            const p = ln.slice(5).trim();
            if (p === '[DONE]') { ended = true; continue; }
            try { onChunk(JSON.parse(p), m); } catch (e) { /* not a JSON line */ }
          }
        }
      }
    } catch (e) {
      if (e.name !== 'AbortError' || c.stale) ended = false;
      else ended = true;                                      // the stop button
    }
    if (!ended && c.session && !c.left && !m.error) {
      // the stream ended before its end (the connection was cut, or the page slept): the engine finishes the turn and
      // keeps it in the session, so the chat waits for the request to end and reads the session again
      c.stale = false;
      m.wait = null;
      await waitDone(c.reqId);
      m.busy = false; c.busy = false; c.ctrl = null;
      drawSend();
      return loadPage(null);
    }
    if (m.stat) { m.stat.at = Date.now() / 1000; m.stat.sec = (Date.now() - m.t0) / 1000; }
    if (!ended && !m.error) m.error = t('엔진과 연결이 끊겼습니다');   // no session yet: nothing to read again
    c.stale = false;
    m.busy = false; c.busy = false; c.ctrl = null;
    drawSend(); draw();
    if (m.outputs.length) {
      api('/api/outputs', { json: { ids: m.outputs.map(o => o.id) } }).catch(() => {});
      if (!panel.hidden) drawPanel();
    }
    if (first) { if (!c.title) c.title = body.messages[0] && typeof body.title === 'string' ? body.title : c.title; setTimeout(async () => { await refreshSessions(); const s = sessionInfo(c.engine, c.session, c.agent); if (s && s.title) { c.title = s.title; drawHead(); } }, 500); }
    for (const g of m.gate) if (g.id && g.decision === 'approve' && c.allow.has(g.name) && !m.gateRes[g.id]) decide(m, g, true);
  }
  function base() {
    const b = { stream: true, stream_options: { include_usage: true }, chat_id: c.chatId,
      chat_template_kwargs: { enable_thinking: c.think } };
    if (c.session) b.session_id = c.session;
    else if (c.priv) b.encrypt = true;
    // tools on: server_tools left out, so the tenant's default tools apply. Tools off: only the engine's own reader of
    // the chat's attachments stays (the model answers by itself)
    if (!c.toolsOn) b.server_tools = ['qml__read_attachment'];
    if (c.shared) b.shared_session_id = c.shared.id;   // /shared: the other members' records go in front of each question
    if (c.effort) b.reasoning_effort = c.effort;        // /effort: only models whose template reads it use it
    for (const k of SAMP_KEYS) if (c.samp[k] != null) b[k] = c.samp[k];   // sampling: empty = the model's own value
    return b;
  }
  function stop() {
    if (c.ctrl) c.ctrl.abort();
    if (c.reqId) raw(`/v1/qml/requests/${c.reqId}/abort`, { method: 'POST', engine: c.engine, agent: c.agent }).catch(() => {});
  }
  // ---- slash commands: a message whose first word is one of these is a command; anything else (also "/other") is sent
  // as typed. Each command uses an engine API the screen already has, or sends a plain question that is shown as sent
  const CMDS = [
    ['/help', '', t('명령 목록')],
    ['/retry', '', t('마지막 질문과 답을 지우고 같은 질문을 다시 보냄')],
    ['/forget', '', t('마지막 질문과 답을 이 대화에서 지움')],
    ['/slide', t('내용'), t('슬라이드 도구로 PDF 슬라이드를 만듦')],
    ['/pdf', t('내용'), t('문서 도구로 PDF 문서를 만듦')],
    ['/image', t('설명'), t('그림을 바로 만듦 (모델을 거치지 않음)')],
    ['/kb', t('이름 | off'), t('지식 DB 연결 (이름 없이: 선택 창, off: 해제)')],
    ['/read', t('FILE-번호 [질문]'), t('첨부 파일 전체를 읽고 답함')],
    ['/rename', t('새 이름'), t('대화방 이름 바꾸기 (이름 없이: 입력 창)')],
    ['/new', '', t('새 대화')],
    ['/delete', '', t('이 대화 삭제 (확인 창)')],
    ['/export', '', t('이 대화를 Markdown 파일로 내려받기')],
    ['/cost', '', t('이 대화의 token과 비용')],
    ['/memory', 'on | off', t('이 대화의 예전 기록 검색 켜기 · 끄기')],
    ['/search', t('단어'), t('제목에 단어가 있는 내 대화 찾기')],
    ['/think', 'on | off', t('깊이 생각하기 켜기 · 끄기')],
    ['/tools', 'on | off', t('도구 켜기 · 끄기')],
    ['/model', t('이름'), t('새 대화의 엔진(모델) 바꾸기 (이름 없이: 목록)')],
    ['/import', '', t('대화 파일(JSON 또는 /export 의 Markdown)을 새 대화로 불러오기')],
    ['/attach', t('대화 [첫-끝]'), t('내 다른 대화의 질문과 답을 이 대화 끝에 이어 붙이기 (범위 없이: 전체)')],
    ['/share', t('new 이름 | add 공유 사용자 | post 공유 글 | delete 공유'), t('공유 세션 만들기 · 참여자 추가 · 기록 게시 · 삭제 (인자 없이: 목록)')],
    ['/shared', t('공유 | off'), t('공유 세션의 다른 참여자 기록을 이후 질문에 넣기')],
    ['/range', t('시작 끝 질문'), t('이 대화에서 그 시간 사이의 질문과 답을 원문 그대로 넣고 질문 (시각: HH:MM 또는 YYYY-MM-DD HH:MM)')],
    ['/temp', t('값 | off'), t('temperature (0: 같은 질문에 같은 답, off: 모델 기본값)')],
    ['/max', t('token 수 | off'), t('답의 최대 token 수 (off: 엔진 기본값)')],
    ['/effort', 'low | medium | high | off', t('추론 강도 (지원하는 모델만)')],
    ['/tool', t('도구 질문'), t('그 도구만 열고 질문 (도구 없이: 목록)')],
    ['/background', t('질문'), t('낮은 우선순위로 질문 (다른 사용자의 요청을 먼저 처리)')],
  ];
  let cmdMenu = null;
  function hideCmds() { if (cmdMenu) { cmdMenu.remove(); cmdMenu = null; } }
  // in: none (the text box). out: none; the commands that start with what is typed, while only the command word is typed
  function drawCmds() {
    hideCmds();
    const v = ta.value;
    if (!v.startsWith('/') || /\s/.test(v)) return;
    const hits = CMDS.filter(([k]) => k.startsWith(v.toLowerCase()));
    if (!hits.length) return;
    cmdMenu = h('div', { class: 'menu', role: 'menu', style: 'left:10px;bottom:62px;max-width:520px' },
      hits.map(([k, a, d]) => h('button', { role: 'menuitem', onclick: () => { ta.value = k + ' '; hideCmds(); grow(); ta.focus(); } },
        h('b', {}, k), a ? h('span', { class: 'muted' }, ' ' + a) : null, h('span', { class: 'muted small', style: 'margin-left:8px' }, d))));
    composer.append(cmdMenu);
  }
  // in: text shown and sent as the user's message, extra request fields. out: none; one question as send() sends it
  async function ask(text, extra = {}) {
    const first = !c.session && !c.msgs.some(x => !x.local);
    const am = { role: 'assistant', text: '', think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true };
    c.msgs.push({ role: 'user', text, files: [] }, am);
    if (first && !c.title) c.title = text.slice(0, 40);
    layout();
    msgs.scrollTop = msgs.scrollHeight;
    if (first && c.colls.length) await saveKnowledge();
    await run({ ...base(), ...extra, messages: [{ role: 'user', content: text }] }, am);
  }
  // in: text typed. out: true when it was a command (done here), false when it is to be sent as a message
  async function command(text) {
    const m = /^\/(\w+)(?:\s+([\s\S]*))?$/.exec(text);
    if (!m || !CMDS.some(([k]) => k === '/' + m[1].toLowerCase())) return false;
    const name = m[1].toLowerCase(), arg = (m[2] || '').trim();
    ta.value = ''; grow(); hideCmds();
    // a line of the screen only (not sent, not kept in the chat)
    const note = tx => {
      c.msgs.push({ role: 'user', text, files: [], local: true },
        { role: 'assistant', text: tx, think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], local: true });
      layout();
      msgs.scrollTop = msgs.scrollHeight;
    };
    const sp = () => encodeURIComponent(c.session);
    if (name === 'help') {
      note(t('쓸 수 있는 명령\n\n') + CMDS.map(([k, a, d]) => `- \`${k}${a ? ' ' + a : ''}\`: ${d}`).join('\n'));
    } else if (name === 'forget' || name === 'retry') {
      if (!c.session) { note(t('이 대화에는 아직 지울 질문이 없습니다.')); return true; }
      let ms = [];
      try { ms = (await api(`/v1/qml/sessions/${sp()}/messages?limit=20`, { engine: c.engine, agent: c.agent })).messages || []; }
      catch (e) { note(t('대화를 읽지 못했습니다: ') + e.message); return true; }
      let k = ms.length - 1;
      while (k >= 0 && ms[k].role !== 'user') k--;
      if (k < 0) { note(t('지울 질문을 찾지 못했습니다.')); return true; }
      const q = ms[k];
      try { await api(`/v1/qml/sessions/${sp()}/forget`, { engine: c.engine, agent: c.agent, json: { messages: ms.slice(k).map(x => x.id) } }); }
      catch (e) { note(t('지우지 못했습니다: ') + e.message); return true; }
      await loadPage(null);
      if (name === 'retry') {
        const parts = Array.isArray(q.content) ? q.content : null;
        const files = parts ? parts.filter(p => p.type === 'file') : [];
        if (!files.length) await ask(q.text || '');
        else {
          // the question's files go again by their ids
          const am = { role: 'assistant', text: '', think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true };
          c.msgs.push({ role: 'user', text: q.text || '', files: files.map(p => ({ id: p.file.file_id, name: p.file.filename || t('첨부 파일') })) }, am);
          layout();
          await run({ ...base(), messages: [{ role: 'user', content: [{ type: 'text', text: q.text || '' }, ...files.map(p => ({ type: 'file', file: { file_id: p.file.file_id } }))] }] }, am);
        }
      }
    } else if (name === 'slide' || name === 'pdf') {
      if (!arg) { note(t('`/{0} 내용` 처럼 만들 내용을 함께 적으십시오.', name)); return true; }
      const tool = name === 'slide' ? 'slide__create' : 'document__create';
      await ask(name === 'slide' ? t('다음 내용으로 슬라이드를 만들어 PDF로 저장하라 (slide__create 도구 사용).\n\n{0}', arg)
                                 : t('다음 내용으로 PDF 문서를 만들어라 (document__create 도구 사용).\n\n{0}', arg),
                { server_tools: [tool, 'qml__read_attachment'] });
    } else if (name === 'image') {
      if (!arg) { note(t('`/image 설명` 처럼 그릴 내용을 함께 적으십시오.')); return true; }
      const am = { role: 'assistant', text: '', think: '', steps: [{ name: 'image__create' }], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true, local: true, t0: Date.now(),
        wait: { state: 'tool', tool: 'image__create' } };
      c.msgs.push({ role: 'user', text, files: [], local: true }, am);
      layout();
      try {
        const r = await api('/v1/qml/tools/image__create/call', { engine: c.engine, json: { arguments: { prompt: arg } } });
        am.outputs = (r.outputs || []).map(o => ({ id: o.id, name: o.name, mime: o.mime, bytes: o.bytes }));
        am.text = r.is_error ? t('그림을 만들지 못했습니다: ') + (r.content || '') : t('그림을 만들었습니다. 내 자료의 만든 결과물에 보관됩니다.');
        if (am.outputs.length) api('/api/outputs', { json: { ids: am.outputs.map(o => o.id) } }).catch(() => {});
      } catch (e) { am.error = t('그림을 만들지 못했습니다: ') + e.message; }
      am.busy = false;
      am.stat = { at: Date.now() / 1000, sec: (Date.now() - am.t0) / 1000 };
      draw();
    } else if (name === 'kb') {
      if (!arg) { await pickKnowledge(); return true; }
      if (arg.toLowerCase() === 'off') {
        c.colls = [];
        if (c.session) await saveKnowledge();
        drawChips();
        note(t('지식 DB 연결을 해제했습니다.'));
        return true;
      }
      let list = [];
      try { list = (await api('/v1/qml/knowledge/collections', { engine: c.engine })).collections || []; }
      catch (e) { note(t('지식 DB 목록을 불러오지 못했습니다: ') + e.message); return true; }
      const hit = list.filter(k => k.id === arg || (k.name || '').includes(arg));
      if (!hit.length) { note(t('"{0}" 이름의 지식 DB가 없습니다. `/kb` 로 목록에서 고르십시오.', arg)); return true; }
      c.colls = [...new Set([...c.colls, ...hit.map(k => k.id)])];
      if (c.session) await saveKnowledge();
      drawChips();
      note(t('지식 DB를 연결했습니다: ') + hit.map(k => k.name || k.id).join(', '));
    } else if (name === 'read') {
      const f = /^(FILE-\d+)\s*([\s\S]*)$/i.exec(arg);
      if (!f) { note(t('`/read FILE-번호 질문` 처럼 적으십시오. 파일 번호는 첨부 표시(FILE-…)에 있습니다.')); return true; }
      await ask(t('{0} 파일 전체를 qml__read_attachment 도구로 끝까지 읽고 답하라: {1}', f[1].toUpperCase(), f[2] || t('전체 내용을 정리하라.')),
                { server_tools: ['qml__read_attachment'] });
    } else if (name === 'rename') {
      if (!c.session) { note(t('아직 저장된 대화가 아닙니다. 첫 질문 뒤에 이름을 바꿀 수 있습니다.')); return true; }
      if (!arg) { rename(); return true; }
      try {
        await api(`/v1/qml/sessions/${sp()}`, { method: 'PUT', engine: c.engine, agent: c.agent, json: { title: arg } });
        c.title = arg; drawHead(); refreshSessions();
        note(t('대화방 이름을 "{0}"(으)로 바꿨습니다.', arg));
      } catch (e) { note(t('이름을 바꾸지 못했습니다: ') + e.message); }
    } else if (name === 'new') {
      if (location.hash === '' || location.hash === '#/') { c.msgs = []; c.session = null; c.title = ''; layout(); }
      else location.hash = '#/';
    } else if (name === 'delete') {
      if (!c.session) { note(t('아직 저장된 대화가 아닙니다.')); return true; }
      confirmDo(t('"{0}" 대화를 삭제합니다. 되돌릴 수 없습니다.', c.title || t('제목 없는 대화')), t('삭제'), async () => {
        try {
          await api(`/v1/qml/sessions/${sp()}`, { method: 'DELETE', engine: c.engine, agent: c.agent });
          await refreshSessions();
          location.hash = '#/';
        } catch (e) { toast(e.message, true); }
      });
    } else if (name === 'export') {
      if (!c.session) { note(t('아직 저장된 대화가 아닙니다.')); return true; }
      try {
        const d = await api(`/v1/qml/sessions/${sp()}/export`, { engine: c.engine, agent: c.agent });
        const who = { user: t('질문'), assistant: t('답') };
        const body = (d.turns || []).filter(tx => who[tx.role] && (tx.text || '').trim())
          .map(tx => `**${who[tx.role]}**\n\n${tx.text.trim()}`).join('\n\n---\n\n');
        const name2 = (c.title || t('대화')).replace(/[\\/:*?"<>|]+/g, ' ').trim().slice(0, 60) || t('대화');
        const a = h('a', { href: URL.createObjectURL(new Blob([`# ${c.title || t('대화')}\n\n${body}\n`], { type: 'text/markdown' })), download: name2 + '.md' });
        document.body.append(a); a.click(); a.remove();
        note(t('대화를 "{0}.md" 파일로 내려받았습니다 (질문과 답 {1}개).', name2, (d.turns || []).filter(tx => who[tx.role]).length));
      } catch (e) { note(t('내보내지 못했습니다: ') + e.message); }
    } else if (name === 'cost') {
      if (!c.session) { note(t('아직 저장된 대화가 아닙니다.')); return true; }
      try {
        const d = await api(`/v1/qml/sessions/${sp()}/cost`, { engine: c.engine, agent: c.agent });
        const n = v => (Number(v) || 0).toLocaleString(lang() === 'ko' ? 'ko-KR' : 'en-US');
        note(t('이 대화의 사용량\n\n| 항목 | 값 |\n|---|---|\n| 모델이 본 입력 | {0} token |\n| 그중 재사용 | {1} token |\n', n(d.prompt_tokens), n(d.cached_tokens)) +
             t('| 실제 계산 입력 | {0} token |\n| 출력 | {1} token |\n| GPU 시간 | {2} 초 |', n((d.prompt_tokens || 0) - (d.cached_tokens || 0)), n(d.tokens_out), (Number(d.gpu_seconds) || 0).toFixed(1)) +
             (d.cost != null ? t('\n| 비용 | {0} |', Number(d.cost).toFixed(4)) : ''));
      } catch (e) { note(t('사용량을 읽지 못했습니다: ') + e.message); }
    } else if (name === 'memory') {
      if (!arg) { note(t('이 대화의 예전 기록 검색: {0}', c.rig ? t('켜짐') : t('꺼짐'))); return true; }
      if (arg !== 'on' && arg !== 'off') { note(t('`/memory on` 또는 `/memory off` 로 적으십시오.')); return true; }
      c.rig = arg === 'on';
      await saveKnowledge();
      note(c.rig ? t('이 대화의 예전 기록 검색을 켰습니다.') : t('이 대화의 예전 기록 검색을 껐습니다. 대화 안에 남아 있는 내용은 그대로 봅니다.'));
    } else if (name === 'search') {
      if (!arg) { note(t('`/search 단어` 처럼 찾을 단어를 함께 적으십시오.')); return true; }
      let list = [];
      try { list = (await api('/api/sessions')).sessions || []; } catch (e) { note(t('대화 목록을 읽지 못했습니다: ') + e.message); return true; }
      const hits = list.filter(s => (s.title || '').toLowerCase().includes(arg.toLowerCase())).slice(0, 20);
      if (!hits.length) { note(t('제목에 "{0}" 가 있는 대화가 없습니다.', arg)); return true; }
      note(t('제목에 "{0}" 가 있는 대화 {1}개', arg, hits.length));
      c.msgs[c.msgs.length - 1].links = hits.map(s => ({ href: chatHref(s.engine, s.id, s.agent || ''), title: s.title }));
      draw();
    } else if (name === 'think' || name === 'tools') {
      const key = name === 'think' ? 'think' : 'toolsOn', label = name === 'think' ? t('깊이 생각하기') : t('도구');
      if (arg && arg !== 'on' && arg !== 'off') { note(t('`/{0} on` 또는 `/{1} off` 로 적으십시오.', name, name)); return true; }
      c[key] = arg ? arg === 'on' : !c[key];
      drawChips();
      note(`${label}: ${c[key] ? t('켬') : t('끔')}`);
    } else if (name === 'model') {
      const up = S.engines.filter(g => g.state === 'up');
      if (!arg) { note(t('쓸 수 있는 엔진\n\n') + up.map(g => `- ${g.title}${g.model ? ' · ' + g.model : ''}`).join('\n')); return true; }
      if (c.session) { note(t('대화 중에는 엔진을 바꿀 수 없습니다. `/new` 로 새 대화를 연 뒤 바꾸십시오.')); return true; }
      const hit = up.filter(g => [g.id, g.title, g.model].some(x => (x || '').toLowerCase().includes(arg.toLowerCase())));
      if (hit.length !== 1) { note(hit.length ? t('"{0}" 에 맞는 엔진이 여럿입니다: ', arg) + hit.map(g => g.title).join(', ') : t('"{0}" 에 맞는 엔진이 없습니다. `/model` 로 목록을 보십시오.', arg)); return true; }
      c.engine = hit[0].id;
      await loadTools();
      layout();
      note(t('새 대화의 엔진: {0}{1}', hit[0].title, hit[0].model ? ' · ' + hit[0].model : ''));
    } else if (name === 'import') {
      await importChat(note);
    } else if (name === 'attach') {
      if (!c.session) { note(t('이어 붙일 대화가 아직 저장되지 않았습니다. 첫 질문 뒤에 쓰십시오.')); return true; }
      const a = /^(.+?)(?:\s+(\d+)(?:\s*-\s*(\d+))?)?$/.exec(arg);
      if (!a) { note(t('`/attach 대화 [첫-끝]` 처럼 적으십시오. 대화는 제목의 단어나 번호, 범위는 질문 순서(1부터)입니다.')); return true; }
      let list = [];
      try { list = ((await api('/api/sessions')).sessions || []).filter(s => s.engine === c.engine && !s.agent && String(s.id) !== String(c.session)); }
      catch (e) { note(t('대화 목록을 읽지 못했습니다: ') + e.message); return true; }
      const hit = list.filter(s => String(s.id) === a[1] || (s.title || '').toLowerCase().includes(a[1].toLowerCase()));
      if (hit.length !== 1) { note(hit.length ? t('"{0}" 에 맞는 대화가 여럿입니다: ', a[1]) + hit.slice(0, 8).map(s => `${s.title || t('제목 없음')} (${s.id})`).join(', ') + t('. 번호로 적으십시오.')
                                            : t('같은 엔진의 내 대화 중 "{0}" 에 맞는 것이 없습니다.', a[1])); return true; }
      const src = hit[0];
      let ms = [];
      try { ms = (await api(`/v1/qml/sessions/${encodeURIComponent(src.id)}/messages?limit=200`, { engine: c.engine })).messages || []; }
      catch (e) { note(t('원본 대화를 읽지 못했습니다: ') + e.message); return true; }
      const qs = ms.filter(x => x.role === 'user' && x.turn != null);
      if (!qs.length) { note(t('원본 대화에 질문이 없습니다.')); return true; }
      const first = a[2] ? Number(a[2]) : 1, last = a[3] ? Number(a[3]) : (a[2] ? first : qs.length);
      if (first < 1 || last < first || last > qs.length) { note(t('범위는 1 ~ {0} 사이로 적으십시오 (원본 대화의 질문 {1}개).', qs.length, qs.length)); return true; }
      const endTurn = last < qs.length ? qs[last].turn - 1 : Math.max(...ms.map(x => x.turn || 0));
      const body = { from: String(src.id), turns: [qs[first - 1].turn, endTurn] };
      let r = null, mode = 'kv';
      try { r = await api(`/v1/qml/sessions/${sp()}/kv-import`, { engine: c.engine, json: { ...body, mode } }); }
      catch (e) {   // models with sliding-window or recurrent layers take only the recomputed form
        mode = 'tokens';
        try { r = await api(`/v1/qml/sessions/${sp()}/kv-import`, { engine: c.engine, json: { ...body, mode } }); }
        catch (e2) { note(t('이어 붙이지 못했습니다: ') + e2.message); return true; }
      }
      await loadPage(null);
      note(t('"{0}" 의 질문 {1}~{2} 을(를) 이 대화 끝에 이어 붙였습니다 ({3} token, {4}).', src.title || src.id, first, last, (r && r.rows) || 0, mode === 'kv' ? t('계산 결과 복사') : t('다시 계산')));
    } else if (name === 'share') {
      const [sub, ...rest] = arg.split(/\s+/);
      const findShare = async key => {
        const l = (await api('/v1/qml/shared-sessions', { engine: c.engine })).shared_sessions || [];
        return l.filter(x => x.id === key || (x.name || '').includes(key));
      };
      try {
        if (!sub) {
          const l = (await api('/v1/qml/shared-sessions', { engine: c.engine })).shared_sessions || [];
          note(l.length ? t('내 공유 세션\n\n') + l.map(x => `- ${x.name || t('(이름 없음)')} \`${x.id}\` · ${x.kind}`).join('\n')
                        : t('참여 중인 공유 세션이 없습니다. `/share new 이름` 으로 만드십시오.'));
        } else if (sub === 'new') {
          if (!rest.length) { note(t('`/share new 이름` 처럼 이름을 적으십시오.')); return true; }
          const x = await api('/v1/qml/shared-sessions', { engine: c.engine, json: { kind: 'agents', name: rest.join(' ') } });
          note(t('공유 세션 "{0}" 을(를) 만들었습니다 (`{1}`). `/share add {2} 사용자` 로 참여자를 넣고, `/shared {3}` 로 질문에 연결합니다.', x.name || rest.join(' '), x.id, x.id, x.id));
        } else if (sub === 'add' || sub === 'post' || sub === 'delete') {
          if (!rest.length) { note(t('`/share {0} 공유 ...` 처럼 공유 세션 이름이나 id를 적으십시오.', sub)); return true; }
          const hit = await findShare(rest[0]);
          if (hit.length !== 1) { note(hit.length ? t('"{0}" 에 맞는 공유 세션이 여럿입니다. id로 적으십시오.', rest[0]) : t('"{0}" 공유 세션이 없습니다.', rest[0])); return true; }
          const id = encodeURIComponent(hit[0].id);
          if (sub === 'add') {
            if (!rest[1]) { note(t('`/share add 공유 사용자` 처럼 사용자 id를 적으십시오.')); return true; }
            await api(`/v1/qml/shared-sessions/${id}/members/${encodeURIComponent(rest[1])}`, { method: 'PUT', engine: c.engine, json: { role: 'member' } });
            note(t('{0} 을(를) "{1}" 에 참여자로 넣었습니다.', rest[1], hit[0].name || hit[0].id));
          } else if (sub === 'post') {
            const tx = rest.slice(1).join(' ');
            if (!tx) { note(t('`/share post 공유 글` 처럼 게시할 글을 적으십시오.')); return true; }
            await api(`/v1/qml/shared-sessions/${id}/records`, { engine: c.engine, json: { text: tx } });
            note(t('"{0}" 에 기록을 게시했습니다.', hit[0].name || hit[0].id));
          } else {
            confirmDo(t('공유 세션 "{0}" 을(를) 삭제합니다. 되돌릴 수 없습니다.', hit[0].name || hit[0].id), t('삭제'), async () => {
              try { await api(`/v1/qml/shared-sessions/${id}`, { method: 'DELETE', engine: c.engine }); if (c.shared && c.shared.id === hit[0].id) { c.shared = null; drawChips(); } toast(t('삭제했습니다')); }
              catch (e) { toast(e.message, true); }
            });
          }
        } else note(t('`/share`, `/share new 이름`, `/share add 공유 사용자`, `/share post 공유 글`, `/share delete 공유` 중 하나로 적으십시오.'));
      } catch (e) { note(t('공유 세션 요청이 실패했습니다: ') + e.message); }
    } else if (name === 'shared') {
      if (!arg) { note(c.shared ? t('연결된 공유 세션: {0}', c.shared.name || c.shared.id) : t('연결된 공유 세션이 없습니다. `/shared 공유` 로 연결합니다.')); return true; }
      if (arg.toLowerCase() === 'off') { c.shared = null; drawChips(); note(t('공유 세션 연결을 해제했습니다.')); return true; }
      let l = [];
      try { l = (await api('/v1/qml/shared-sessions', { engine: c.engine })).shared_sessions || []; } catch (e) { note(t('공유 세션 목록을 읽지 못했습니다: ') + e.message); return true; }
      const hit = l.filter(x => x.id === arg || (x.name || '').includes(arg));
      if (hit.length !== 1) { note(hit.length ? t('"{0}" 에 맞는 공유 세션이 여럿입니다. id로 적으십시오.', arg) : t('참여 중인 공유 세션 중 "{0}" 이(가) 없습니다.', arg)); return true; }
      c.shared = { id: hit[0].id, name: hit[0].name };
      drawChips();
      note(t('이후 질문에 공유 세션 "{0}" 의 다른 참여자 기록을 넣습니다.', hit[0].name || hit[0].id));
    } else if (name === 'range') {
      if (!c.session) { note(t('이 대화에 아직 기록이 없습니다.')); return true; }
      const tx = '(\\d{4}-\\d{2}-\\d{2}\\s+)?(\\d{1,2}):(\\d{2})';
      const r = new RegExp(`^${tx}\\s+${tx}\\s+([\\s\\S]+)$`).exec(arg);
      if (!r) { note(t('`/range 09:00 10:30 질문` 또는 `/range 2026-11-24 09:00 2026-11-24 18:00 질문` 처럼 적으십시오.')); return true; }
      const at = (d, hh, mm) => { const x = d ? new Date(d.trim() + 'T00:00:00') : new Date(); x.setHours(Number(hh), Number(mm), 0, 0); return x.getTime(); };
      const from = at(r[1], r[2], r[3]), to = at(r[4], r[5], r[6]);
      if (!(to > from)) { note(t('끝 시각이 시작 시각보다 뒤여야 합니다.')); return true; }
      await ask(r[7], { recall_range: { from_ms: from, to_ms: to } });
    } else if (name === 'temp' || name === 'max') {
      const k = name === 'temp' ? 'temperature' : 'max_tokens', [int, lo, hi] = SAMP_RULE[k];
      if (!arg) { note(t('{0}: {1}', k, (c.samp[k] == null ? t('모델 기본값') : c.samp[k]))); return true; }
      const v = arg === 'off' ? null : sampNum(arg, int, lo, hi);
      if (v === undefined) { note(t('{0} 값은 {1} - {2} 또는 off 로 적으십시오.', k, lo, hi)); return true; }
      c.samp = { ...c.samp, [k]: v }; saveSampling(c.samp); drawChips();
      note(t('{0}: {1}', k, (v == null ? t('모델 기본값') : v)));
    } else if (name === 'effort') {
      if (!arg) { note(t('추론 강도: {0}', c.effort || t('모델 기본값'))); return true; }
      if (!['low', 'medium', 'high', 'off'].includes(arg)) { note(t('`/effort low`, `medium`, `high`, `off` 중 하나로 적으십시오.')); return true; }
      c.effort = arg === 'off' ? '' : arg;
      drawChips();
      note(c.effort ? t('추론 강도: {0}. 이 값을 읽는 모델(gpt-oss 등)에만 적용되고, 다른 모델은 그대로 답합니다.', c.effort) : t('추론 강도를 모델 기본값으로 되돌렸습니다.'));
    } else if (name === 'tool') {
      let names = [];
      try { names = ((await api('/v1/qml/me', { engine: c.engine })).tools || []).map(tx => tx.name).filter(x => x && !x.startsWith('qml__')); }
      catch (e) { note(t('도구 목록을 읽지 못했습니다: ') + e.message); return true; }
      const [tn, ...q] = arg.split(/\s+/);
      if (!tn) { note(names.length ? t('쓸 수 있는 도구\n\n') + names.map(x => `- \`${x}\``).join('\n') : t('이 엔진에서 쓸 수 있는 도구가 없습니다.')); return true; }
      const hit = names.filter(x => x === tn || x.startsWith(tn + '__') || x.includes(tn));
      if (!hit.length) { note(t('"{0}" 도구가 없습니다. `/tool` 로 목록을 보십시오.', tn)); return true; }
      if (!q.length) { note(t('`/tool {0} 질문` 처럼 질문을 함께 적으십시오.', tn)); return true; }
      await ask(q.join(' '), { server_tools: [...new Set([...hit, 'qml__read_attachment'])] });
    } else if (name === 'background') {
      if (!arg) { note(t('`/background 질문` 처럼 질문을 함께 적으십시오.')); return true; }
      await ask(arg, { priority: 'background' });
    }
    return true;
  }

  // in: the screen-note function of a command (or none from the + menu). out: none; a conversation file (qml-turns-1 JSON,
  // or the Markdown /export writes) becomes a new conversation of this engine, which is then opened
  function importChat(note) {
    const say = note || (tx => toast(tx, /못|없/.test(tx)));
    const inp = h('input', { type: 'file', accept: '.json,.md,application/json,text/markdown', style: 'display:none' });
    inp.onchange = async () => {
      const f = inp.files && inp.files[0];
      inp.remove();
      if (!f) return;
      let doc = null;
      try {
        const text = await f.text();
        if (/\.json$/i.test(f.name) || text.trim().startsWith('{')) doc = JSON.parse(text);
        else {   // "# title", then "**질문**" / "**답**" blocks split by "---" lines (the /export Markdown)
          const who = { '질문': 'user', '답': 'assistant', Question: 'user', Answer: 'assistant' };
          const turns = text.split(/\n-{3,}\n/).map(b => /^\s*(?:#[^\n]*\n+)?\*\*(질문|답|Question|Answer)\*\*\n+([\s\S]*)$/.exec(b))
            .filter(Boolean).map(m => ({ role: who[m[1]], text: m[2].trim() }));
          doc = { format: 'qml-turns-1', turns };
        }
      } catch (e) { return say(t('파일을 읽지 못했습니다: ') + e.message); }
      if (!doc || !Array.isArray(doc.turns) || !doc.turns.length) return say(t('대화 형식(qml-turns-1 JSON 또는 /export Markdown)이 아니거나 질문과 답이 없습니다.'));
      try {
        const r = await api('/v1/qml/import', { engine: c.engine, json: { format: 'qml-turns-1', ...doc } });
        const title = f.name.replace(/\.(json|md)$/i, '').slice(0, 60);
        await api(`/v1/qml/sessions/${encodeURIComponent(r.session_id)}`, { method: 'PUT', engine: c.engine, json: { title } }).catch(() => {});
        await refreshSessions();
        say(t('"{0}" 을(를) 새 대화로 불러왔습니다 (질문과 답 {1}개). 그 대화로 이동합니다.', f.name, r.turns || doc.turns.length));
        setTimeout(() => { location.hash = chatHref(c.engine, r.session_id, ''); }, note ? 1200 : 0);
      } catch (e) { say(t('불러오지 못했습니다: ') + e.message); }
    };
    document.body.append(inp);
    inp.click();
  }

  async function send() {
    let text = ta.value.trim();
    if (c.busy || (!text && !c.files.length)) return;
    if (engineOf(c.engine).state !== 'up') return toast(t('선택한 엔진이 응답하지 않습니다. 엔진 · 모델 화면에서 다른 엔진을 선택하십시오.'), true);
    if (text.startsWith('/') && !c.files.length && await command(text)) return;
    // the image tool knows this form of the characters (its input "characters")
    if (c.cast.length && text) { text += `\n[캐릭터: ${c.cast.map(x => typeof x.id === 'number' ? x.id + ' ' + x.name : x.name + ' ' + x.id).join(', ')}]`; c.cast = []; drawChips(); }
    const files = c.files;
    c.files = []; ta.value = ''; grow(); drawPend();
    const first = !c.session && !c.msgs.length;
    const am = { role: 'assistant', text: '', think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true,
      t0: Date.now() };                                       // the time runs from the send, the upload of the files included
    // busy from here on, so that no second question goes out while the files go up (no request id yet: nothing at the engine)
    const up = new AbortController();
    c.busy = true; c.ctrl = up; c.reqId = ''; drawSend();
    c.msgs.push({ role: 'user', text, files: files.map(f => ({ name: f.name })) }, am);
    if (first && !c.title) c.title = text.slice(0, 40);
    layout();
    msgs.scrollTop = msgs.scrollHeight;
    let body;
    try {
      const parts = text ? [{ type: 'text', text }] : [];
      for (const f of files) {
        if (f.att) parts.push({ type: 'file', file: { file_id: f.att.id } });
        // an image goes up as an attachment like any file, so the engine keeps its name (a data URL in the message has no
        // place for one, and the chat read again showed a picture without its file name)
        else if (f.file.type.startsWith('image/')) parts.push({ type: 'file', file: { file_id: (await upload(c.engine, f.file, c.chatId)).id } });
        else if (f.file.type.startsWith('video/')) parts.push({ type: 'video_url', video_url: { url: await dataUrl(f.file) } });
        else if (c.pdfImage && engineOf(c.engine).vision && (f.file.type === 'application/pdf' || /\.pdf$/i.test(f.name))) {
          // the option "문서를 그림으로": this server turns the first pages into pictures, the model reads them itself
          const d = await api('/api/pdf-pages?max=8', { method: 'POST', body: f.file, headers: { 'Content-Type': 'application/pdf' } });
          parts.push({ type: 'text', text: t('[문서 {0}: 전체 {1}쪽 가운데 앞 {2}쪽을 그림으로 첨부]', f.name, d.total, d.pages.length) });
          for (const u of d.pages) parts.push({ type: 'image_url', image_url: { url: u } });
        }
        else parts.push({ type: 'file', file: { file_id: (await upload(c.engine, f.file, c.chatId)).id } });
      }
      if (first && c.colls.length) await saveKnowledge();
      body = { ...base(), messages: [{ role: 'user', content: files.length ? parts : text }] };
    } catch (e) {
      am.busy = false; am.error = t('파일 업로드에 실패했습니다: ') + e.message;
      c.busy = false; c.ctrl = null; drawSend();
      return draw();
    }
    if (c.left) return;
    if (up.signal.aborted) {
      // the stop button during the upload: the question and its files go back to the text box
      c.msgs.splice(c.msgs.indexOf(am) - 1, 2);
      c.busy = false; c.ctrl = null; c.files = files; ta.value = text;
      if (first) c.title = '';
      drawSend(); drawPend(); layout(); draw();
      return grow();
    }
    await run(body, am);
  }
  // in: approval id of the engine. out: the approval once it is decided and its call has run (asked every second)
  async function approvalDone(id) {
    for (;;) {
      const a = await api('/v1/qml/approvals/' + encodeURIComponent(id), { engine: c.engine });
      if (a.state !== 'pending' && (a.state !== 'approved' || a.content != null)) return a;
      await new Promise(ok => setTimeout(ok, 1000));
    }
  }
  // in: assistant message, gate item, user's decision. out: none; when every approval of the answer
  // is decided, the tool results go back to the session and the answer continues.
  // A call with an approval_id waits in the engine (policy "approval": "wait"): the decision goes to its approval, asked
  // without the agent (an agent does not approve its own calls), and the engine puts the recorded result into the message
  async function decide(m, g, ok) {
    if (m.gateRes[g.id]) return;
    m.gateRes[g.id] = { ok, content: 'The user denied this tool call.' };
    draw();
    const made = tx => { for (const f of madeFiles(tx || '')) if (!m.outputs.some(x => x.id === f.id)) m.outputs.push(f); };
    if (g.approval_id) {
      try {
        const a = await api(`/v1/qml/approvals/${encodeURIComponent(g.approval_id)}/${ok ? 'approve' : 'reject'}`, { engine: c.engine, json: {} });
        if (ok) { m.gateRes[g.id].content = a.content || ''; made(a.content); }
      } catch (e) {
        // decided elsewhere (409; 403 where only an administrator decides, who may have done so by now) or no longer known
        // (404): the answer goes on with the recorded result; otherwise the user can press again
        let a = null;
        if (e.status === 403 || e.status === 409) a = await api('/v1/qml/approvals/' + encodeURIComponent(g.approval_id), { engine: c.engine }).catch(() => null);
        if (e.status !== 404 && (!a || a.state === 'pending')) {
          toast((ok ? t('tool을 실행하지 못했습니다: ') : '') + e.message, true);
          delete m.gateRes[g.id]; draw(); return;
        }
        if (a) m.gateRes[g.id].ok = a.state === 'approved';
      }
    } else if (ok) {
      const call = m.calls.find(x => x.id === g.id) || { function: {} };
      let args = {};
      try { args = JSON.parse(call.function.arguments || '{}'); } catch (e) { args = {}; }
      try {
        const r = await api(`/v1/qml/tools/${encodeURIComponent(g.name)}/call`, { engine: c.engine, agent: c.agent,
          json: { arguments: args, session_id: c.session, approved_by: S.user } });
        m.gateRes[g.id].content = typeof r.content === 'string' ? r.content : JSON.stringify(r.content);
        for (const f of r.outputs || []) if (!m.outputs.some(x => x.id === f.id)) m.outputs.push(f);
      } catch (e) { m.gateRes[g.id].content = 'Tool call failed: ' + e.message; toast(t('tool을 실행하지 못했습니다: ') + e.message, true); }
    }
    if (m.gate.some(x => x.id && x.decision === 'approve' && !m.gateRes[x.id]) || m.cont) return;
    m.cont = true;
    // calls beside it that the policy allowed or refused have an approval too: their results go back with it
    const need = m.gate.filter(x => x.id && (x.decision === 'approve' || x.approval_id));
    for (const x of need) if (x.approval_id) {
      try {
        const a = await approvalDone(x.approval_id);
        if (!m.gateRes[x.id]) m.gateRes[x.id] = { ok: a.state === 'approved', content: a.content || '' };
        if (a.state === 'approved') made(a.content);
      } catch (e) { if (!m.gateRes[x.id]) m.gateRes[x.id] = { ok: false, content: 'Tool call failed: ' + e.message }; }
    }
    const am = { role: 'assistant', text: '', think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true };
    c.msgs.push(am);
    draw();
    await run({ ...base(), messages: need.map(x => ({ role: 'tool', tool_call_id: x.id, content: m.gateRes[x.id].content })) }, am);
  }
  // the rest of a message the page cut at max_chars (its first characters are in the page): read in parts by the message's
  // own path (offset / next_offset count characters, as the page's chars)
  async function restOf(x) {
    let tx = x.text || '', off = [...tx].length;
    while (off < (x.chars || 0)) {
      const r = await api(`/v1/qml/sessions/${encodeURIComponent(c.session)}/messages/${encodeURIComponent(x.id)}?` +
        new URLSearchParams({ offset: String(off), limit: '16000' }), { engine: c.engine, agent: c.agent });
      tx += r.text || '';
      if (r.next_offset == null) break;
      off = r.next_offset;
    }
    return tx;
  }
  async function loadPage(before) {
    try {
      const q = new URLSearchParams({ limit: '40' });
      if (before) q.set('before', before);
      const [d, kept] = await Promise.all([api(`/v1/qml/sessions/${encodeURIComponent(c.session)}/messages?${q}`, { engine: c.engine, agent: c.agent }),
        api(`/api/chats/${encodeURIComponent(c.engine + ':' + c.session)}`).catch(() => ({}))]);
      const stats = kept.answers || {};                       // when and how fast each answer was made
      // an answer that called tools comes as its text and tool_calls; tool results are messages of role tool (not shown).
      // The calls are the steps of the answer that follows them
      const page = [];
      let steps = [], outs = [];
      const answer = (text, st) => ({ role: 'assistant', text, think: '', steps: st, seen: new Set(), outputs: outs, gate: [], gateRes: {}, calls: [] });
      const flush = () => { if (steps.length || outs.length) page.push(answer('', steps)); steps = []; outs = []; };
      for (const x of d.messages || []) {
        if (x.role === 'user') {
          flush();
          // a long message comes cut (the page's max_chars) and without content: its text and content read by its own path
          // (one read up to the server's 1,048,576 characters holds both; past it the rest of the text by restOf)
          let ut = x.text || '', uc = x.content;
          if (x.truncated) {
            try {
              const r = await api(`/v1/qml/sessions/${encodeURIComponent(c.session)}/messages/${encodeURIComponent(x.id)}?` +
                new URLSearchParams({ offset: '0', limit: String(Math.min(x.chars || 16000, 1048576)) }), { engine: c.engine, agent: c.agent });
              ut = r.text || ut, uc = r.content;
              if (r.next_offset != null) ut = await restOf({ ...x, text: ut });
            } catch (e) { ut = (x.text || '') + ' …'; }
          }
          // content in the OpenAI form: the files of the message (images, documents) are file parts with their names
          const files = Array.isArray(uc) ? uc.filter(p => p.type === 'file')
            .map(p => ({ id: (p.file && p.file.file_id) || '', name: (p.file && p.file.filename) || t('첨부 파일') })) : [];
          page.push({ role: 'user', text: ut, files });
        } else if (x.role === 'tool') {
          // files a server tool made are kept only in its result text (API.md: "[made FILE-n: ...]"); the end of a
          // long result is read by the message's own path
          let tx = x.text || '';
          if (x.truncated) {
            try {
              const r = await api(`/v1/qml/sessions/${encodeURIComponent(c.session)}/messages/${encodeURIComponent(x.id)}?` +
                new URLSearchParams({ offset: String(Math.max(0, x.chars - 4000)), limit: '4000' }), { engine: c.engine, agent: c.agent });
              tx = r.text || '';
            } catch (e) { /* the card is left out */ }
          }
          for (const o of madeFiles(tx)) if (!outs.some(y => y.id === o.id)) outs.push(o);
        } else if (x.role === 'assistant') {
          (x.tool_calls || []).forEach(tx => steps.push({ name: (tx.function || {}).name || 'tool' }));
          if (!x.text && (x.tool_calls || []).length) continue;
          // a long answer comes cut (the page's max_chars): the whole answer, read by its own path
          let at = x.text;
          if (x.truncated) {
            try { at = await restOf(x); } catch (e) { at = x.text + ' …'; }
          }
          page.push({ ...answer(at, steps), stat: stats[x.id] });
          steps = []; outs = [];
        }
      }
      flush();
      c.msgs = before ? page.concat(c.msgs) : page;
      c.older = d.older || null;
      draw();
    } catch (e) { toast(t('대화 기록을 불러오지 못했습니다: ') + e.message, true); }
  }

  // in: request id. out: none; returns when the engine has no such request of this session any more (checked every 3 s)
  async function waitDone(id) {
    for (let i = 0; i < 600 && !c.left; i++) {
      let rq;
      try {
        rq = ((await api('/v1/qml/requests', { engine: c.engine, agent: c.agent })).requests || [])
          .find(x => (x.request_id || x.id) === id || (String(x.session_id) === String(c.session) && !x.aborted));
      } catch (e) { return; }
      if (!rq) return;
      await new Promise(r => setTimeout(r, 3000));
    }
  }
  // the page comes back (a phone wakes it): a stream that slept may never end, so an answer in flight whose request
  // the engine has finished is read from the session
  async function onVisible() {
    if (document.hidden || !c.busy || !c.ctrl || !c.reqId || !c.session) return;
    let rq;
    try {
      rq = ((await api('/v1/qml/requests', { engine: c.engine, agent: c.agent })).requests || [])
        .find(x => (x.request_id || x.id) === c.reqId || String(x.session_id) === String(c.session));
    } catch (e) { return; }
    if (!rq && c.ctrl) { c.stale = true; c.ctrl.abort(); }
  }
  document.addEventListener('visibilitychange', onVisible);
  // the elapsed time of an answer in flight, whoever waits for it: run, waitDone, follow or /image
  const tick = setInterval(() => { if (c.msgs.some(m => m.busy)) draw(); }, 1000);

  // in: none. out: none; a request of this session still in flight on the engine (its browser left before the end, the
  // relay reads it to its end) is shown as a busy answer with the stop button; when it ends the chat is loaded again
  async function follow() {
    const find = async () => ((await api('/v1/qml/requests', { engine: c.engine, agent: c.agent })).requests || [])
      .find(x => String(x.session_id) === String(c.session) && !x.aborted);
    let rq;
    try { rq = await find(); } catch (e) { return; }
    if (!rq || c.busy || c.left) return;
    const m = { role: 'assistant', text: '', think: '', steps: [], seen: new Set(), outputs: [], gate: [], gateRes: {}, calls: [], busy: true,
      t0: Date.now() - (rq.age_ms || 0) };                    // the time goes on from the request's start
    c.msgs.push(m);
    c.busy = true; c.reqId = rq.request_id || rq.id;
    drawSend(); draw();
    for (;;) {
      await new Promise(r => setTimeout(r, 3000));
      if (c.left) return;
      try { if (!(await find())) break; } catch (e) { break; }
    }
    m.busy = false; c.busy = false; c.reqId = '';
    drawSend();
    await loadPage(null);
  }

  drawPend(); drawChips(); layout();
  // the suggestions depend on the engine's tools (image making): drawn again once they are known
  loadTools().then(() => { if (!c.msgs.length && !c.session) layout(); });
  loadSkillsOn();
  if (c.session) { loadSettings(); loadPage(null).then(follow); }
  return { el, title: c.title || t('새 대화'), leave: () => {
    c.left = true; if (c.ctrl) c.ctrl.abort();
    clearInterval(tick);
    document.removeEventListener('visibilitychange', onVisible);
    for (const p of pics.values()) p.then(u => u && URL.revokeObjectURL(u));
  }, shown: () => { grow(); if (!c.session) ta.focus(); } };
}
