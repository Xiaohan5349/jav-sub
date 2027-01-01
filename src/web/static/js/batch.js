// Several tasks at once: choosing rows, and one action for all of them.

import { byId, el, showToast } from './dom.js';
import { requestJson } from './api.js';
import { closeJobMoreMenu, openMenu } from './jobs.js';

const WAITING = new Set(['queued', 'paused']);
const hasText = (job) => (job.status === 'export_failed' ? job.mode !== 'ja_only' : Boolean(job.archive_has_translation));
const isEmptyDone = (j) =>
  j.status === 'done' &&
  j.subtitle_cue_count !== null &&
  j.subtitle_cue_count !== undefined &&
  Number(j.subtitle_cue_count) === 0 &&
  !j.archive_has_source;

/** Which of the chosen tasks an action is for. */
export const APPLIES = {
  cancel: (j) => WAITING.has(j.status),
  retry: (j) => ['failed', 'cancelled', 'export_failed'].includes(j.status),
  retryCurrent: (j) => ['failed', 'cancelled'].includes(j.status) && Boolean(j.options),
  export: (j) =>
    (j.status === 'done' && Boolean(j.archive_available) && !isEmptyDone(j)) ||
    (j.status === 'export_failed' && Boolean(j.generation_id)),
  retranslate: (j) => j.status === 'done' && Boolean(j.archive_available) && !isEmptyDone(j),
  remove: (j) => !WAITING.has(j.status) && !['running', 'cancelling'].includes(j.status),
};

/** The ids between two rows, in the order shown. */
export function rangeOf(ids, from, to) {
  const a = ids.indexOf(from);
  const b = ids.indexOf(to);
  return a < 0 || b < 0 ? [to] : ids.slice(Math.min(a, b), Math.max(a, b) + 1);
}

const chosen = new Set();
let listed = []; // Rows from top to bottom.
let finishedIds = [];
let anchor = null;
let withShift = false;
let asking = null; // The tasks the open question is about.
let working = '';
let shownKey = '';
let env = null;

const picked = (name) => listed.filter((j) => chosen.has(j.id) && (!name || APPLIES[name](j)));
const ended = () => (asking || []).filter((a) => listed.some((j) => j.id === a.id && j.run_id === a.run_id && APPLIES.remove(j)));
const url = (job, tail = '') => `/api/jobs/${encodeURIComponent(job.id)}${tail}`;

/** One after the other. A task that has changed meanwhile, for example one that started to run, is left alone. */
async function forEach(label, name, jobs, send, report) {
  if (working) return;
  closeJobMoreMenu();
  asking = null;
  working = label;
  sync();
  let done = 0;
  const errors = [];
  for (const { id, run_id: run } of jobs) {
    const job = env.getJob(id);
    if (!job || job.run_id !== run || !APPLIES[name](job)) continue;
    try {
      await send(job);
      done += 1;
    } catch (err) {
      errors.push(`${job.video_name || job.id}：${err.message}`);
    }
  }
  working = '';
  chosen.clear();
  await env.refresh();
  sync();
  const parts = [done && report(done), errors.length && `${errors.length} 个没有成功，${errors[0]}`].filter(Boolean);
  if (parts.length) showToast(parts.join('。'), errors.length ? 'error' : 'ok', errors.length ? 8000 : 3400);
}

async function retryAll(jobs, { useCurrentSettings = false } = {}) {
  if (working) return;
  const rule = useCurrentSettings ? APPLIES.retryCurrent : APPLIES.retry;
  const runs = {};
  for (const item of jobs || []) {
    if (!item || !item.id) continue;
    const live = env?.getJob?.(item.id);
    if (live && live.run_id !== item.run_id) continue;
    const target = live || item;
    if (!rule(target)) continue;
    runs[target.id] = target.run_id ?? '';
  }
  if (!Object.keys(runs).length) {
    showToast('当前没有可重试的任务', 'info');
    return;
  }
  closeJobMoreMenu();
  asking = null;
  working = '正在重试';
  sync();
  let data = null;
  let failedErr = null;
  try {
    ({ data } = await requestJson('/api/jobs/retry-failed', {
      method: 'POST',
      body: { runs, use_current_settings: Boolean(useCurrentSettings) },
    }));
  } catch (err) {
    failedErr = err;
  } finally {
    working = '';
    if (!failedErr) chosen.clear();
    if (env?.refresh) await env.refresh();
    sync();
  }
  if (failedErr) {
    showToast(failedErr.message, 'error', 8000);
    return;
  }
  const count = Number(data?.retried || 0);
  const skipped = Number(data?.skipped_count || 0);
  const prefix = useCurrentSettings ? '已按当前设置重新排队' : '已按原顺序重新排队';
  if (count > 0 && skipped > 0) {
    showToast(`${prefix} ${count} 个任务（跳过 ${skipped} 个冲突）`, 'warn', 4500);
  } else if (count > 0) {
    showToast(`${prefix} ${count} 个任务`, 'ok');
  } else if (skipped > 0) {
    const firstReason = Array.isArray(data?.skipped) && data.skipped[0]?.reason ? `：${data.skipped[0].reason}` : '';
    showToast(`未重试任何任务（跳过 ${skipped} 个${firstReason}）`, 'warn', 4500);
  } else {
    showToast('当前没有可重试的任务', 'info');
  }
}

export const retryJobs = (jobs) => retryAll(jobs);

async function exportAll(jobs, mode, label, folder = '') {
  await forEach('正在导出', 'export', jobs, (job) => {
    const own = job.mode === 'ja_only' || hasText(job) ? job.mode : 'ja_only';
    return requestJson(url(job, '/reexport'), { method: 'POST', body: { mode: mode || own, output_dir: folder } });
  }, (n) => `已导出 ${n} 个任务${label}`);
}

function openExportMenu(button) {
  const jobs = picked('export');
  const translated = jobs.filter(hasText);
  const some = (list) => (list.length < jobs.length ? ` (${list.length})` : '');
  openMenu(button, `导出 ${jobs.length} 个任务`, [
    { label: `仅译文${some(translated)}`, action: 'batch-zh', disabled: !translated.length, onClick: () => exportAll(translated, 'zh', '：仅译文') },
    { label: `双语${some(translated)}`, action: 'batch-bilingual', disabled: !translated.length, onClick: () => exportAll(translated, 'bilingual', '：双语') },
    { label: '仅原文', action: 'batch-ja', onClick: () => exportAll(jobs, 'ja_only', '：仅原文') },
    null,
    {
      label: '另存到其他文件夹…',
      title: '每个任务沿用自己的输出内容',
      action: 'batch-save-as',
      async onClick() {
        try {
          const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
          if (data.path) await exportAll(jobs, '', `到 ${data.path}`, data.path);
        } catch (err) {
          showToast(err.message, 'error');
        }
      },
    },
  ]);
}

function openMoreMenu(button) {
  const next = picked('cancel');
  const again = picked('retryCurrent');
  const redo = picked('retranslate');
  // Choices that were just made in the boards have to be saved before tasks are built from them.
  const withSettings = (run) => async () => {
    try {
      await env.flushSettings();
      await run();
    } catch (err) {
      showToast(err.message, 'error');
    }
  };
  openMenu(button, '用在选中的任务上', [
    next.length && {
      label: `排到最前 (${next.length})`,
      action: 'batch-next',
      // Each one goes to the very front, so the last comes first.
      onClick: () => forEach('正在排序', 'cancel', [...next].reverse(), (j) => requestJson(url(j, '/move-next'), { method: 'POST' }), (n) => `已把 ${n} 个任务排到最前`),
    },
    again.length && {
      label: `按当前设置重试 (${again.length})`,
      title: '改用现在保存的模型、作品词表和过滤设置',
      action: 'batch-retry-current',
      onClick: withSettings(() => retryAll(again, { useCurrentSettings: true })),
    },
    redo.length && {
      label: `重新翻译，按当前翻译设置 (${redo.length})`,
      title: '新译文自动另存为新文件，现有译文保留',
      action: 'batch-retranslate',
      onClick: withSettings(() => forEach('正在提交', 'retranslate', redo, (j) => requestJson(url(j, '/retranslate'), { method: 'POST', body: { mode: '' } }), (n) => `已把 ${n} 个任务加入重新翻译队列，不用再识别`)),
    },
  ].filter(Boolean));
}

const ACTIONS = {
  cancel: () => forEach('正在取消', 'cancel', picked('cancel'), (j) => requestJson(url(j, `?intent=cancel&run_id=${encodeURIComponent(j.run_id)}`), { method: 'DELETE' }), (n) => `已取消 ${n} 个任务，可以在「已结束」里重试`),
  retry: () => retryAll(picked('retry')),
  export: openExportMenu,
  more: openMoreMenu,
  remove: () => ask(true),
  'remove-no': () => ask(false),
  'remove-yes': () => forEach('正在删除', 'remove', ended(), (j) => requestJson(url(j, `?intent=delete&run_id=${encodeURIComponent(j.run_id)}`), { method: 'DELETE' }), (n) => `已删除 ${n} 条记录`),
  none: clear,
};

function clear() {
  chosen.clear();
  asking = null;
  sync();
}

function ask(open) {
  asking = open ? picked('remove') : null;
  sync();
  byId('batch-bar').querySelector(`[data-act="${open ? 'remove-no' : 'remove'}"]`)?.focus();
}

function makeButton(act, text, cls = '', menu = false) {
  const button = el('button', `btn btn-sm ${cls}`, text);
  button.type = 'button';
  button.dataset.act = act;
  if (menu) {
    button.classList.add('dd');
    button.setAttribute('aria-haspopup', 'menu');
    button.setAttribute('aria-expanded', 'false');
    button.insertAdjacentHTML('beforeend', '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>');
  }
  return button;
}

/** The toolbar turns into the actions for the chosen tasks. A number says how many of them an action is for. */
function renderBar() {
  const bar = byId('batch-bar');
  const count = chosen.size;
  const counts = Object.fromEntries(Object.keys(APPLIES).map((name) => [name, picked(name).length]));
  // Progress reports come several times a second; buttons that are replaced under a pressed pointer get no click.
  const key = JSON.stringify([count, counts, ended().length, working]);
  if (key === shownKey) return;
  shownKey = key;
  bar.hidden = !count;
  byId('job-area-header').hidden = count > 0;
  const focused = bar.contains(document.activeElement) ? document.activeElement.dataset.act : '';
  const button = (name, act, text, cls, menu) => counts[name] > 0 && makeButton(act, counts[name] < count ? `${text} (${counts[name]})` : text, cls, menu);
  let content;
  if (!count) {
    content = [];
  } else if (working) {
    content = [el('b', 'cnt', `${working}…`)];
  } else if (asking) {
    const question = el('span', 'asking', el('span', '', `删除 ${ended().length} 条记录？字幕文件不会删除。`), makeButton('remove-no', '取消'), makeButton('remove-yes', '删除', 'btn-danger'));
    question.setAttribute('role', 'alertdialog');
    question.setAttribute('aria-label', '删除记录');
    content = [question];
  } else {
    const none = el('button', 'link', '全不选');
    none.type = 'button';
    none.dataset.act = 'none';
    none.title = 'Esc';
    const more = counts.cancel + counts.retryCurrent + counts.retranslate > 0;
    content = [
      el('b', 'cnt', `已选 ${count} 项`),
      button('cancel', 'cancel', '取消任务'),
      button('retry', 'retry', '重试'),
      button('export', 'export', '导出字幕', '', true),
      more && makeButton('more', '更多', '', true),
      button('remove', 'remove', '删除记录'),
      el('span', 'sp'),
      none,
    ].filter(Boolean);
  }
  bar.replaceChildren(...content);
  if (focused) bar.querySelector(`[data-act="${focused}"]`)?.focus();
}

function sync() {
  const ids = new Set(listed.map((j) => j.id));
  for (const id of chosen) if (!ids.has(id)) chosen.delete(id);
  if (!ended().length) asking = null;
  for (const row of byId('job-list').querySelectorAll('.row')) {
    const on = chosen.has(row.dataset.jobId);
    row.classList.toggle('on', on);
    row.querySelector('.job-pick').checked = on;
  }
  for (const [box, list] of [[byId('pick-all'), [...ids]], [byId('pick-finished'), finishedIds]]) {
    const n = list.filter((id) => chosen.has(id)).length;
    box.checked = n > 0 && n === list.length;
    box.indeterminate = n > 0 && n < list.length;
    box.disabled = !list.length;
  }
  renderBar();
}

export function syncBatch({ waiting, finished }) {
  listed = [...waiting, ...finished];
  finishedIds = finished.map((j) => j.id);
  sync();
}

function choose(box) {
  const ids = listed.map((j) => j.id);
  let targets;
  if (box.id === 'pick-all') targets = ids;
  else if (box.id === 'pick-finished') targets = finishedIds;
  else {
    const { jobId } = box.closest('.row').dataset;
    targets = withShift && anchor ? rangeOf(ids, anchor, jobId) : [jobId];
    anchor = jobId;
  }
  for (const id of targets) chosen[box.checked ? 'add' : 'delete'](id);
  asking = null;
  sync();
}

export function initBatch(environment) {
  env = environment;
  for (const type of ['pointerdown', 'keydown']) addEventListener(type, (ev) => { withShift = ev.shiftKey; }, true);
  byId('job-area').addEventListener('change', (ev) => {
    if (ev.target.matches('#pick-all, #pick-finished, .job-pick')) choose(ev.target);
  });
  byId('batch-bar').addEventListener('click', (ev) => {
    const button = ev.target.closest('[data-act]');
    if (button) void ACTIONS[button.dataset.act](button);
  });
  document.addEventListener('keydown', (ev) => {
    if (working || !listed.length || document.querySelector('.modal-backdrop:not([hidden]), .job-more-menu, .ctx-paste-menu, #picture-pop:not([hidden]), #preview-detail:popover-open')) return;
    if (ev.target.closest?.('input:not([type="checkbox"]), textarea, select, #picture-pop, #clear-confirm, #log-scroll')) return;
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'a') {
      ev.preventDefault();
      for (const job of listed) chosen.add(job.id);
      sync();
    } else if (ev.key === 'Delete' && picked('remove').length) {
      ask(true);
    } else if (ev.key === 'Escape' && chosen.size) {
      if (asking) ask(false);
      else clear();
    }
  });
}
