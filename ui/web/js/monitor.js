// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// Monitor screen: the engines' state, speed of the answers relayed here, the GPU / CPU / memory / disk over the last five
// minutes and the recent requests (an administrator sees every user's). Read every 2 seconds; the screen is built once
// and later reads change only the values that changed (patch), so it does not flicker and keeps scroll and selection. An administrator sees the
// engine machine's own samples (its GET /v1/qml/monitor: GPU, CPU, memory, disk, the engine process's memory, warnings);
// without them (another user, or an engine build before that path) this server machine's samples as before.
import { t } from './lang.js';
import { h, icon, fmtNum } from './ui.js';
import { api } from './api.js';

const NS = 'http://www.w3.org/2000/svg';
// in: values (oldest first), line colour, the value at the top (0: the largest value). out: an svg area line
function spark(v, color, max) {
  const W = 280, H = 44, top = Math.max(max || 0, ...v, 1e-9), n = Math.max(2, v.length);
  const pts = v.map((y, i) => `${(i / (n - 1) * W).toFixed(1)},${(H - 2 - y / top * (H - 6)).toFixed(1)}`).join(' ');
  const s = document.createElementNS(NS, 'svg');
  for (const [k, x] of Object.entries({ viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', 'aria-hidden': 'true', class: 'spark' })) s.setAttribute(k, x);
  if (v.length < 2) return s;
  const a = document.createElementNS(NS, 'polygon'); a.setAttribute('points', `0,${H} ${pts} ${W},${H}`); a.setAttribute('fill', color); a.setAttribute('opacity', '.14');
  const l = document.createElementNS(NS, 'polyline'); l.setAttribute('points', pts); l.setAttribute('fill', 'none'); l.setAttribute('stroke', color); l.setAttribute('stroke-width', '1.6'); l.setAttribute('vector-effect', 'non-scaling-stroke');
  s.append(a, l); return s;
}
// in: two nodes' child lists. out: the key of each child (data-key), or null when any child has none or keys repeat
function keysOf(list) {
  const k = list.map(n => (n.nodeType === 1 ? n.getAttribute('data-key') : null));
  return k.every(x => x != null) && new Set(k).size === k.length ? k : null;
}
// in: the node on the screen, a node of the same place built from the new reading. out: the node now on the screen;
// text and attributes are changed in place, a node of another kind is replaced, children are matched by data-key
// (rows of the request table) or by position
function patch(cur, next) {
  if (cur.nodeType !== next.nodeType || cur.nodeName !== next.nodeName || cur.namespaceURI !== next.namespaceURI) { cur.replaceWith(next); return next; }
  if (cur.nodeType === 3) { if (cur.nodeValue !== next.nodeValue) cur.nodeValue = next.nodeValue; return cur; }
  if (cur.nodeType !== 1) return cur;
  for (const a of [...cur.attributes]) if (!next.hasAttribute(a.name)) cur.removeAttribute(a.name);
  for (const a of [...next.attributes]) if (cur.getAttribute(a.name) !== a.value) cur.setAttribute(a.name, a.value);
  const old = [...cur.childNodes], nw = [...next.childNodes], ko = keysOf(old), kn = keysOf(nw);
  if (ko && kn && nw.length) {
    const byKey = new Map(old.map((n, i) => [ko[i], n]));
    let at = cur.firstChild;
    nw.forEach((n, i) => {
      const o = byKey.get(kn[i]);
      const put = o ? patch(o, n) : n;
      if (o) byKey.delete(kn[i]);
      if (put !== at) cur.insertBefore(put, at); else at = at.nextSibling;
    });
    for (const o of byKey.values()) o.remove();
    return cur;
  }
  nw.forEach((n, i) => (i < old.length ? patch(old[i], n) : cur.append(n)));
  for (let i = nw.length; i < old.length; i++) old[i].remove();
  return cur;
}
const last = a => (a && a.length ? a[a.length - 1] : 0);

// in: one warning of the engine ({code, message}). out: its line on the screen
function warnText(w) {
  return w.code === 'low_memory' ? t('엔진 장비의 메모리가 거의 없습니다: {0}', w.message || '')
    : w.code === 'swap_in_use' ? t('엔진 장비가 스왑을 쓰고 있습니다: {0}', w.message || '') : (w.message || w.code);
}

// in: the engine's /v1/qml/monitor answer, the card maker. out: the cards of the engine machine and its process
function engineCards(m, card) {
  const s = m.series || {}, hs = m.host || {}, p = m.process || {}, g = (m.gpus || [])[0], gs = (s.gpus || [])[0] || {};
  const gb = v => (v == null ? '-' : (+v).toFixed(1));
  const out = [];
  if (g) out.push(
    card('cpu', t('엔진 GPU 부하'), g.utilization_percent, '%', g.name + ((m.gpus || []).length > 1 ? ' x ' + m.gpus.length : ''), spark(gs.utilization_percent || [], '#14804a', 100)),
    card('box', t('엔진 VRAM'), gb(g.memory_used_gb), `/ ${gb(g.memory_total_gb)} GB`, '', spark(gs.memory_used_gb || [], '#14804a', g.memory_total_gb)),
    card('radio', t('GPU 온도'), g.temperature_c, '°C', '', spark(gs.temperature_c || [], '#b7791f', 95)),
    card('chart', t('전력'), Math.round(g.power_w || 0), 'W', g.power_limit_w ? t('한도 {0} W', Math.round(g.power_limit_w)) : '', spark(gs.power_w || [], '#14804a', g.power_limit_w)),
    card('panel', 'PCIe', h('span', {}, g.pcie ? `Gen${g.pcie.generation} x${g.pcie.width}` : '-'), '', t('지금 연결 속도')));
  else out.push(h('div', { class: 'card mcard' }, h('div', { class: 'ml' }, icon('cpu', 15), 'GPU'), h('div', { class: 'muted small', style: 'margin-top:8px' }, t('엔진 장비에서 GPU 정보를 읽지 못했습니다.'))));
  out.push(
    card('cpu', t('엔진 CPU'), hs.cpu_percent, '%', t('{0} thread', hs.cores || '?'), spark(s.cpu_percent || [], '#14804a', 100)),
    card('box', t('엔진 장비 가용 메모리'), gb(hs.memory_available_gb), `/ ${gb(hs.memory_total_gb)} GB`,
      hs.swap_total_gb ? t('스왑 {0} / {1} GB', gb(hs.swap_used_gb), gb(hs.swap_total_gb)) : t('스왑 없음'), spark(s.memory_available_gb || [], '#2f5bea', hs.memory_total_gb)),
    card('box', t('엔진 프로세스 메모리'), gb(p.rss_gb), 'GB',
      t('고정 {0} · 일반 {1} · 파일 {2} · 도구 {3} GB', gb(p.rss_shmem_gb), gb(p.rss_anon_gb), gb(p.rss_file_gb), gb(p.children_rss_gb)), spark(s.rss_gb || [], '#b7791f')),
    card('box', t('디스크 읽기'), hs.disk_read_mb_s, 'MB/s', t('쓰기 {0} MB/s', hs.disk_write_mb_s), spark(s.disk_read_mb_s || [], '#2f5bea')));
  return out;
}

// in: this server's snapshot, its series and host, the card maker. out: the cards of this server machine (before the engine path)
function localCards(d, s, hst, card) {
  return [
        d.has_gpu ? [
      card('cpu', t('GPU 부하'), last(s.gpu), '%', hst.gpu, spark(s.gpu, '#14804a', 100)),
      card('box', 'VRAM', last(s.vram), `/ ${hst.vram_total} GB`, '', spark(s.vram, '#14804a', hst.vram_total)),
      card('radio', t('GPU 온도'), last(s.temp), '°C', '', spark(s.temp, '#b7791f', 95)),
      card('chart', t('전력'), last(s.power), 'W', hst.power_limit ? t('한도 {0} W', hst.power_limit) : '', spark(s.power, '#14804a', hst.power_limit)),
      card('panel', 'PCIe', h('span', {}, hst.pcie || '-'), '', t('지금 연결 속도'))]
      : h('div', { class: 'card mcard' }, h('div', { class: 'ml' }, icon('cpu', 15), 'GPU'), h('div', { class: 'muted small', style: 'margin-top:8px' }, t('이 서버 장비에는 GPU 정보가 없습니다. 엔진이 다른 장비에서 돌면 그 장비의 GPU는 여기에 나오지 않습니다.'))),
    card('cpu', 'CPU', last(s.cpu), '%', t('{0} thread · 메모리 {1} / {2} GB', hst.cores || '?', last(s.ram), hst.ram_total || '?'), spark(s.cpu, '#14804a', 100)),
    card('box', t('디스크 읽기'), last(s.disk_r), 'MB/s', t('쓰기 {0} MB/s', last(s.disk_w)), spark(s.disk_r, '#2f5bea'))];
}

// in: none. out: {el, title, leave}
export async function monitorView() {
  const body = h('div', { class: 'col', style: 'gap:14px' });
  const el = h('div', { class: 'page' }, h('div', { class: 'inner' },
    h('div', { class: 'page-h' }, h('h1', {}, t('모니터')), h('p', {}, t('엔진 상태, 이 서버를 거친 요청의 속도, 엔진 장비(관리자에게) 또는 이 서버 장비의 GPU · CPU · 메모리 · 디스크를 최근 5분 동안 보여 줍니다.'))), body));
  const card = (ic, label, big, unit, sub, extra) => h('div', { class: 'card mcard' }, h('div', { class: 'ml' }, icon(ic, 15), label),
    h('div', { class: 'mb' }, big, unit ? h('span', { class: 'unit' }, unit) : null), sub ? h('div', { class: 'muted small' }, sub) : null, extra || null);
  const kv = rows => h('div', { class: 'mkv' }, rows.map(([k, v]) => h('div', {}, h('span', {}, k), h('b', {}, String(v)))));
  let stop = false;
  // in: the children of the page body from one reading. out: none; the screen changed to them in place
  const show = (...kids) => patch(body, h('div', { class: 'col', style: 'gap:14px' }, ...kids));
  async function draw() {
    let d;
    try { d = await api('/api/monitor'); } catch (e) { if (!stop) show(h('div', { class: 'note' }, e.message)); return; }
    if (stop) return;
    const s = d.series, hst = d.host || {}, sp = d.speed, up = d.engines.filter(e => e.state === 'up'), busy = d.engines.reduce((n, e) => n + (e.busy || 0), 0), queued = d.engines.reduce((n, e) => n + (e.queued || 0), 0);
    const state = !d.engines.length || !up.length ? ['bad', t('응답 없음')] : queued ? ['warn', t('대기 중')] : busy ? ['blue', t('생성 중')] : ['ok', t('대기')];
    const e0 = up[0] || d.engines[0] || {};
    const em = d.engine_mon || {}, mon = em[e0.id] || Object.values(em)[0] || null;
    show(
      h('div', { class: 'card col', style: 'gap:8px' }, h('div', { class: 'row wrap' }, h('b', { style: 'font-size:15px;color:var(--t1)' }, t('모델 상태')), h('span', { class: 'tag ' + state[0] }, state[1]),
          d.engines.map(e => h('span', { class: 'tag ' + (e.state === 'up' ? '' : 'bad'), title: e.model || e.error || '' }, e.title, e.state === 'up' && e.busy != null ? ` · ${e.busy} / ${e.queued || 0}` : ''))),
        h('div', { class: 'row' }, h('span', { class: 'muted small grow' }, busy ? t('처리 중 {0} · 대기 {1}', busy, queued) : t('요청을 기다리는 중')),
          sp.last ? h('span', { class: 'muted small' }, t('마지막: {0} 토큰, {1} tok/s', fmtNum(sp.last.output), sp.last.decode_s)) : null)),
      mon && (mon.warnings || []).length ? h('div', { class: 'note' }, (mon.warnings || []).map(w => h('div', {}, warnText(w)))) : null,
      h('div', { class: 'grid3' },
        card('cpu', t('모델'), h('span', { class: 'mname' }, (e0.model || e0.title || '-').replace(/(-\d+-of-\d+)?\.gguf$/, '')), '', `${e0.ctx ? fmtNum(e0.ctx) + ' context' : ''}${e0.slots != null ? ' · ' + e0.slots + ' slot' : ''}`,
          kv([[t('Decode 평균'), sp.decode_avg ? sp.decode_avg + ' t/s' : '-'], [t('Prefill 평균'), sp.prefill_avg ? fmtNum(sp.prefill_avg) + ' t/s' : '-'], [t('입력 / 출력 토큰'), `${fmtNum(sp.input)} / ${fmtNum(sp.output)}`], [t('다시 쓴 프롬프트'), sp.reused_pct + '%'], [t('요청'), sp.since ? t('{0}부터 {1}건', sp.since, fmtNum(d.total)) : '0']])),
        card('chart', t('속도'), h('span', {}, sp.decode_avg || '-'), 't/s', t('Decode 평균 · 최소 {0} · 최대 {1}', sp.decode_min, sp.decode_max),
          [h('div', { class: 'muted small', style: 'margin-top:6px' }, t('Prefill 평균 {0} t/s · 최소 {1} · 최대 {2}', fmtNum(sp.prefill_avg), fmtNum(sp.prefill_min), fmtNum(sp.prefill_max))), spark(s.decode, '#14804a')]),
        mon ? engineCards(mon, card) : localCards(d, s, hst, card)),
      h('div', { class: 'card', style: 'padding:0' }, h('div', { class: 'row', style: 'padding:14px 18px' }, h('b', { class: 'grow', style: 'font-size:15px;color:var(--t1)' }, t('최근 요청')), h('span', { class: 'muted small' }, t('서버를 띄운 뒤 {0}건', fmtNum(d.total)))),
        d.requests.length ? h('table', { class: 't' }, h('thead', {}, h('tr', {}, [t('시각'), d.requests[0].user ? t('사용자') : null, t('엔진'), t('종류'), t('입력'), t('다시 씀'), t('출력'), t('대기 (초)'), 'Prefill t/s', 'Decode t/s', 'Context'].filter(x => x !== null).map(x => h('th', {}, x)))),
          h('tbody', {}, d.requests.map(r => h('tr', { 'data-key': [r.at, r.user || '', r.engine, r.kind, r.input, r.output].join('|') }, h('td', { class: 'mono' }, r.at), r.user ? h('td', {}, r.user) : null, h('td', {}, r.engine), h('td', {}, r.kind), h('td', { class: 'mono' }, fmtNum(r.input)), h('td', { class: 'mono' }, r.input ? Math.round(100 * r.reused / r.input) + '%' : ''),
            h('td', { class: 'mono' }, fmtNum(r.output)), h('td', { class: 'mono' }, r.queue_s), h('td', { class: 'mono' }, r.prefill_s ? fmtNum(r.prefill_s) : ''), h('td', { class: 'mono' }, r.decode_s || ''), h('td', { class: 'mono' }, r.context ? fmtNum(r.context) : '')))))
          : h('div', { class: 'muted small', style: 'padding:0 18px 16px' }, t('서버를 띄운 뒤 아직 요청이 없습니다.'))));
  }
  await draw();
  const timer = setInterval(draw, 2000);
  return { el, title: t('모니터'), leave: () => { stop = true; clearInterval(timer); } };
}
