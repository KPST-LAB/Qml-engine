// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Skills (Agent Skills, a folder with SKILL.md): the tenant's skills an administrator registers, on for every account
// unless the account turns one off, and the account's own skills. Registered from a .zip or a pasted SKILL.md; the
// skills on go into the first request of a new chat (chat.js) and into scheduled tasks (server).
import { t } from './lang.js';
import { h, set, icon, toast, dialog, confirmDo, fmtBytes, fmtTime, toggle } from './ui.js';
import { raw, api } from './api.js';

// in: none. out: {skills, admin, upload} of GET /api/skills
export async function loadSkills() { return api('/api/skills'); }

// in: the skills on (in list order), ids whose SKILL.md body goes in, {id: body}. out: system message text; the same
// text as skills.system_text of the server
export function skillText(on, chosen, bodies) {
  const parts = ['You can use the following skills (Agent Skills). Each line is a skill\'s name and when to use it.',
    ...on.map(s => `- ${s.name}: ${s.description}`), 'Files in the scripts/ folder of a skill cannot be run here.'];
  for (const s of on) if (chosen.has(s.id)) parts.push('', `# Skill: ${s.name}`, bodies[s.id] || '');
  return parts.join('\n');
}

const b64 = f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(String(r.result).split(',')[1] || ''); r.onerror = no; r.readAsDataURL(f); });

// in: none. out: {el, title}
export async function skillsView() {
  const list = h('div', { class: 'col', style: 'gap:10px' });
  const addBtn = h('button', { class: 'btn p', onclick: () => add() }, icon('plus'), t('스킬 등록'));
  let st = { skills: [], admin: false, upload: false };
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('스킬')), addBtn,
      h('p', {}, t('SKILL.md 폴더 형식(Agent Skills)의 스킬입니다. 켜진 스킬의 이름과 설명은 새 대화의 첫 요청과 예약 작업에 들어가고, 대화 중에는 바뀌지 않습니다. scripts/ 폴더의 스크립트는 저장만 하고 실행하지 않습니다.'))),
    list));

  async function draw() {
    try { st = await loadSkills(); } catch (e) { return set(list, h('div', { class: 'note' }, e.message)); }
    addBtn.hidden = !st.upload;
    const group = (title, rows, empty) => h('div', { class: 'sec' }, h('h2', {}, title),
      rows.length ? h('div', { class: 'col', style: 'gap:8px' }, rows.map(row)) : h('div', { class: 'empty small' }, empty));
    set(list, group(t('테넌트 스킬'), st.skills.filter(s => s.scope === 'tenant'), t('관리자가 등록한 스킬이 없습니다')),
      group(t('내 스킬'), st.skills.filter(s => s.scope === 'user'), st.upload ? t('등록한 스킬이 없습니다') : t('이 서버에서는 관리자만 스킬을 등록합니다')));
  }
  function row(s) {
    return h('div', { class: 'lrow', 'data-key': s.id },
      h('span', { class: 'ic' }, icon('box')),
      h('button', { class: 'sk-name', onclick: () => show(s.id), 'aria-label': t('{0} 자세히', s.name) },
        h('span', { class: 'row', style: 'gap:6px;min-width:0' }, h('span', { class: 'tt ell' }, s.name), h('span', { class: 'tag' }, 'v' + s.version),
          s.state !== 'active' ? h('span', { class: 'tag warn' }, t('정지됨')) : null,
          s.scripts ? h('span', { class: 'tag', title: t('스크립트는 실행되지 않습니다') }, t('스크립트 실행 안 됨')) : null),
        h('span', { class: 'muted small ell' }, s.description)),
      toggle(t('{0} 켜기', s.name), s.enabled, async v => {
        try { await api(`/api/skills/${encodeURIComponent(s.id)}`, { method: 'PATCH', json: { enabled: v } }); draw(); } catch (e) { toast(e.message, true); draw(); }
      }, s.state !== 'active'));
  }
  // in: dialog body element. out: none; the dialog that holds it gets the wide size (skill text is long)
  const wide = body => { const d = body.closest('.dlg'); if (d) d.classList.add('wide'); };
  function add() {
    let scope = 'user';
    const name = h('span', { class: 'grow ell muted small' }, t('선택한 파일 없음'));
    const file = h('input', { type: 'file', accept: '.zip,application/zip', hidden: true,
      onchange: () => { const f = file.files[0]; set(name, f ? `${f.name} · ${fmtBytes(f.size)}` : t('선택한 파일 없음')); name.classList.toggle('muted', !f); } });
    const text = h('textarea', { class: 'in mono', rows: 10, placeholder: '---\nname: my-skill\ndescription: ...\n---\n# ...', 'aria-label': 'SKILL.md' });
    const scopeSel = st.admin ? h('select', { class: 'in', 'aria-label': t('범위'), onchange: e => { scope = e.target.value; } },
      h('option', { value: 'user' }, t('내 스킬 (나만)')), h('option', { value: 'tenant' }, t('테넌트 스킬 (모든 계정, 기본 켜짐)'))) : null;
    const body = h('div', { class: 'col', style: 'gap:16px' },
      scopeSel ? h('div', { class: 'field' }, h('label', {}, t('범위')), scopeSel) : null,
      h('div', { class: 'field' }, h('span', { class: 'lab' }, t('.zip 파일 (스킬 폴더, 5 MB 이내)')),
        h('div', { class: 'sk-file' }, icon('folder', 18), name, file,
          h('button', { class: 'btn s', type: 'button', onclick: () => file.click() }, t('파일 선택')))),
      h('div', { class: 'field' }, h('label', {}, t('또는 SKILL.md 붙여넣기')), text),
      h('div', { class: 'muted small' }, t('같은 이름을 다시 등록하면 새 버전이 되고 이전 버전은 보관됩니다.')));
    dialog(t('스킬 등록'), body,
    [{ label: t('취소') }, { label: t('등록'), primary: true, run: async () => {
      const body = { scope };
      if (file.files[0] && file.files[0].size > 5 * 1024 * 1024) { toast(t('.zip은 5 MB 이내여야 합니다'), true); return false; }
      if (file.files[0]) body.zip = await b64(file.files[0]);
      else if (text.value.trim()) body.text = text.value;
      else { toast(t('.zip 파일을 고르거나 SKILL.md를 붙여 넣으십시오'), true); return false; }
      try { const d = await api('/api/skills', { json: body }); toast(t('{0} v{1}을 등록했습니다', d.name, d.version)); draw(); }
      catch (e) { toast(e.message, true); return false; }
    } }]);
    wide(body);
  }
  async function show(id) {
    let d;
    try { d = await api(`/api/skills/${encodeURIComponent(id)}`); } catch (e) { return toast(e.message, true); }
    const btns = [{ label: t('닫기') }, { label: t('.zip 내보내기'), run: () => exportZip(d) }];
    if (d.can_edit) {
      btns.splice(1, 0, { label: d.state === 'active' ? t('정지') : t('다시 사용'), run: async () => {
        try { await api(`/api/skills/${encodeURIComponent(id)}`, { method: 'PATCH', json: { state: d.state === 'active' ? 'disabled' : 'active' } }); draw(); }
        catch (e) { toast(e.message, true); return false; } } },
      { label: t('삭제'), danger: true, run: () => { confirmDo(t('"{0}" 스킬과 모든 버전을 삭제합니다. 되돌릴 수 없습니다.', d.name), t('삭제'), async () => {
        try { await api(`/api/skills/${encodeURIComponent(id)}`, { method: 'DELETE' }); draw(); } catch (e) { toast(e.message, true); } }); } });
    }
    const body = h('div', { class: 'col', style: 'gap:16px;min-width:0' },
      h('div', { class: 'row wrap', style: 'gap:6px' }, h('span', { class: 'tag blue' }, d.scope === 'tenant' ? t('테넌트 스킬') : t('내 스킬')),
        h('span', { class: 'tag' }, 'v' + d.version), h('span', { class: 'tag' }, fmtBytes(d.size)),
        d.state !== 'active' ? h('span', { class: 'tag warn' }, t('정지됨')) : null,
        d.scripts ? h('span', { class: 'tag warn' }, t('스크립트 실행 안 됨')) : null),
      h('p', { class: 'sk-desc' }, d.description),
      h('div', { class: 'field' }, h('span', { class: 'lab' }, t('파일 {0}개', d.file_list.length)),
        h('div', { class: 'sk-box' }, d.file_list.map(f =>
          h('div', {}, icon(f.path.startsWith('scripts/') ? 'tool' : 'file', 14), h('span', { class: 'grow ell mono' }, f.path), h('span', { class: 'muted' }, fmtBytes(f.size)))))),
      h('div', { class: 'field' }, h('span', { class: 'lab' }, 'SKILL.md'), h('pre', { class: 'sk-md' }, d.skill_md)),
      h('div', { class: 'field' }, h('span', { class: 'lab' }, t('버전')),
        h('div', { class: 'sk-box' }, d.versions.map(v => h('div', {},
          h('b', { style: 'min-width:28px' }, 'v' + v.version), h('span', { class: 'grow muted ell' }, `${fmtTime(v.created_at)} · ${v.created_by} · ${fmtBytes(v.size)}`),
          h('span', { class: 'muted mono', title: 'SHA-256 ' + v.sha256 }, v.sha256.slice(0, 12)))))));
    dialog(d.name, body, btns);
    wide(body);
  }
  async function exportZip(d) {
    const r = await raw(`/api/skills/${encodeURIComponent(d.id)}/export`);
    if (!r.ok) { toast(t('내보내지 못했습니다 (HTTP {0})', r.status), true); return false; }
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a'); a.href = url; a.download = d.name + '.zip'; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    return false;
  }
  draw();
  return { el, title: t('스킬') };
}
