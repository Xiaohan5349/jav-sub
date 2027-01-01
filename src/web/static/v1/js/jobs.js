// Monotonic epoch/revision job state reducer, card renderer, and GPU alert banner.

import { byId, showToast } from './dom.js';
import { requestJson } from './api.js';

export const DOCUMENTS = new Set(['txt', 'epub', 'csv', 'json', 'pdf']);
const TEXT_SOURCES = new Set(['srt', 'ass', 'ssa', 'vtt', ...DOCUMENTS]);

/** Lower case and without the dot, or '' when there is none. */
export function fileExt(path) {
  return /\.([^.\\/]+)$/.exec(String(path || '').trim())?.[1].toLowerCase() || '';
}

/** Subtitles and plain text. There is no video to play or to put subtitles into. */
export function isTextSource(path) {
  return TEXT_SOURCES.has(fileExt(path));
}

export function createJobsState() {
  return {
    epoch: 0,
    revision: 0,
    pausing: false,
    byId: new Map(),
    tombstones: new Map(),
  };
}

export function applyJobsSnapshot(state, jobs, epoch, revision, pausing) {
  if (epoch > 0 && state.epoch > 0 && epoch < state.epoch) {
    return false;
  }
  const hasPausing = pausing !== undefined;
  if (epoch > state.epoch) {
    state.epoch = epoch;
    state.revision = revision;
    if (hasPausing) state.pausing = Boolean(pausing);
    state.byId.clear();
    state.tombstones.clear();
    for (const job of jobs || []) {
      state.byId.set(job.id, job);
    }
    return true;
  }
  if (revision < state.revision) {
    return false;
  }
  state.revision = revision;
  if (hasPausing) state.pausing = Boolean(pausing);
  const nextIds = new Set();
  for (const job of jobs || []) {
    nextIds.add(job.id);
    const prev = state.byId.get(job.id);
    if (!prev || Number(job.revision || 0) >= Number(prev.revision || 0)) {
      state.byId.set(job.id, job);
    }
  }
  for (const existingId of Array.from(state.byId.keys())) {
    if (!nextIds.has(existingId)) {
      state.byId.delete(existingId);
      state.tombstones.set(existingId, revision);
    }
  }
  return true;
}

export function applyJobEvent(state, ev) {
  const evEpoch = Number(ev.epoch || 0);
  const evRev = Number(ev.revision || 0);
  if (evEpoch > 0 && state.epoch > 0 && evEpoch < state.epoch) {
    return 'ignore';
  }
  if (evEpoch > state.epoch && state.epoch > 0) {
    return 'resync';
  }
  if (evEpoch > 0 && state.epoch === 0) {
    state.epoch = evEpoch;
  }

  if (ev.stage === 'cleared_finished' && Array.isArray(ev.deleted_ids)) {
    for (const id of ev.deleted_ids) {
      state.byId.delete(id);
      state.tombstones.set(id, evRev);
    }
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }

  const targetId = ev.job_id || (ev.job && ev.job.id) || '';
  if (ev.deleted && targetId) {
    state.byId.delete(targetId);
    state.tombstones.set(targetId, evRev);
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }

  const tombRev = (targetId && state.tombstones.get(targetId)) || 0;
  if (tombRev > 0 && evRev <= tombRev) {
    return 'ignore';
  }

  if (ev.job && ev.job.id) {
    const prev = state.byId.get(ev.job.id);
    if (!prev || Number(ev.job.revision || 0) >= Number(prev.revision || 0)) {
      state.byId.set(ev.job.id, ev.job);
      if (state.pausing && !Array.from(state.byId.values()).some((j) => j.status === 'running')) {
        state.pausing = false;
      }
      if (evRev > state.revision) state.revision = evRev;
      return 'updated';
    }
    return 'ignore';
  }

  if (ev.job_id && state.byId.has(ev.job_id)) {
    const prev = state.byId.get(ev.job_id);
    if (evRev > 0 && evRev < Number(prev.revision || 0)) {
      return 'ignore';
    }
    const next = { ...prev };
    if (ev.percent !== undefined && next.status !== 'cancelling') {
      next.progress = Math.max(Number(next.progress || 0), Number(ev.percent || 0));
    }
    if (ev.label && next.status !== 'cancelling') {
      next.stage_label = ev.label;
    }
    if (ev.stage && next.status !== 'cancelling') {
      next.stage = ev.stage;
      next.done_units = ev.done || 0;
      next.total_units = ev.total || 0;
    }
    if (evRev > 0) next.revision = evRev;
    state.byId.set(ev.job_id, next);
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }
  return 'resync';
}

const UNFINISHED_STATUSES = new Set(['queued', 'running', 'cancelling', 'paused']);
const PENDING_STATUSES = new Set(['queued', 'paused']);

const STATUS_TEXT = {
  queued: '待处理',
  running: '运行中',
  paused: '已暂停',
  cancelling: '停止中',
  done: '已完成',
  failed: '失败',
  cancelled: '已取消',
  export_failed: '导出失败',
};

function jobDisplayGroup(status) {
  if (status === 'running' || status === 'cancelling') return 0;
  if (PENDING_STATUSES.has(status)) return 1;
  return 2;
}

export function sortJobsForDisplay(jobs) {
  return Array.from(jobs || []).sort((a, b) => {
    const ga = jobDisplayGroup(a.status);
    const gb = jobDisplayGroup(b.status);
    if (ga !== gb) return ga - gb;
    if (ga === 1) {
      const oa = Number(a.queue_order || 0);
      const ob = Number(b.queue_order || 0);
      if (oa !== ob) return oa - ob;
      return Number(a.created_at || 0) - Number(b.created_at || 0);
    }
    return Number(b.updated_at || b.created_at || 0) - Number(a.updated_at || a.created_at || 0);
  });
}

export function computeJobsSummary(jobs) {
  const list = Array.from(jobs || []);
  let running = 0;
  let cancelling = 0;
  let queued = 0;
  let paused = 0;
  let runningJob = null;
  for (const job of list) {
    if (job.status === 'running') {
      running += 1;
      if (!runningJob) runningJob = job;
    } else if (job.status === 'cancelling') {
      cancelling += 1;
    } else if (job.status === 'queued') {
      queued += 1;
    } else if (job.status === 'paused') {
      paused += 1;
    }
  }
  const unfinished = running + cancelling + queued + paused;
  const finished = list.length - unfinished;
  const parts = [];
  if (running + cancelling > 0) parts.push(`${running + cancelling} 运行中`);
  if (queued > 0) parts.push(`${queued} 排队`);
  if (paused > 0) parts.push(`${paused} 已暂停`);
  parts.push(`共 ${list.length} 项`);

  let windowTitle = 'SubSakura';
  if (runningJob) {
    const pct = Math.round(Math.max(0, Math.min(100, Number(runningJob.progress || 0))));
    const currentIdx = Math.min(list.length, finished + 1);
    windowTitle = `(${pct}% · ${currentIdx}/${list.length}) SubSakura`;
  } else if (queued + cancelling > 0) {
    windowTitle = `(${queued + cancelling} 待处理) SubSakura`;
  } else if (paused > 0) {
    windowTitle = `(${paused} 已暂停) SubSakura`;
  }
  return { running, cancelling, queued, paused, unfinished, finished, parts, windowTitle };
}

export function hasUnfinishedJobs(state) {
  for (const job of state.byId.values()) {
    if (UNFINISHED_STATUSES.has(job.status)) return true;
  }
  return false;
}

// Stages shown together, and the overall percentage at which each group ends (null: this kind of job skips it).
// Keep in step with compute_overall_percent() in core/events.py.
const STAGE_GROUPS = [
  ['准备', ['probing', 'extracting_audio', 'chunking', 'asr_loading']],
  ['识别', ['asr_transcribing']],
  ['断句', ['planning_cues']],
  ['翻译', ['translating', 'repairing']],
  ['导出', ['exporting']],
];
const GROUP_ENDS = {
  full: [18, 56, 59, 96, 100],
  ja_only: [22, 90, 96, null, 100],
  text_only: [5, null, null, 95, 100],
};

/** A resumed job runs through finished stages again: `fill` keeps what was reached, `state` follows the actual stage. */
export function stageGroups(job) {
  const textOnly = job.job_kind === 'retranslate' || isTextSourceJob(job);
  const ends = GROUP_ENDS[textOnly ? 'text_only' : job.mode === 'ja_only' ? 'ja_only' : 'full'];
  const pct = Number(job.progress || 0);
  let start = 0;
  const groups = STAGE_GROUPS.map(([name, stages], i) => {
    if (ends[i] === null) return { name, state: 'skipped', fill: 0, units: '' };
    const fill = Math.max(0, Math.min(1, (pct - start) / (ends[i] - start)));
    start = ends[i];
    const active = stages.includes(job.stage);
    const units = active && job.total_units > 0 ? `${job.done_units}/${job.total_units}` : '';
    return { name, state: active ? 'active' : fill >= 1 ? 'finished' : 'waiting', fill, units };
  });
  if (pct > 0 && !groups.some((g) => g.state === 'active')) {
    const reached = groups.find((g) => g.state === 'waiting');
    if (reached) reached.state = 'active';
  }
  return groups;
}


function formatDuration(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec)) || Number(sec) < 0) {
    return '--';
  }
  const s = Number(sec);
  if (s < 60) return `${s.toFixed(1)}s`;
  const totalSec = Math.round(s);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (mins < 60) return `${mins}m ${String(remSec).padStart(2, '0')}s`;
  const hrs = Math.floor(mins / 60);
  const remMin = mins % 60;
  return `${hrs}h ${String(remMin).padStart(2, '0')}m`;
}

const AUDIO_SOURCE_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'];

function isAudioSourceJob(job) {
  const low = String(job.video_path || '').trim().toLowerCase();
  return AUDIO_SOURCE_EXTENSIONS.some((ext) => low.endsWith(ext));
}

/** The server calls every kind of subtitle or text input `srt`. */
function isTextSourceJob(job) {
  return job.job_kind === 'srt' || isTextSource(job.video_path);
}

/** Exporting again keeps the format of the job. */
export function exportFormat(job) {
  const ext = fileExt(job.output_path) || 'srt';
  return { ext, noun: DOCUMENTS.has(ext) ? '文本' : '字幕' };
}

function textKindLabel(job) {
  const source = fileExt(job.video_path) || 'srt';
  const { ext } = exportFormat(job);
  return (job.output_path && ext !== source ? `${source} → ${ext}` : `${source} 翻译`).toUpperCase();
}

export const PROFILE_LABELS = { jav: '本地影视', anime: '本地 ACG', local: '本地', api: 'API' };

export function jobMetaParts(job) {
  const kind = job.job_kind === 'srt' ? textKindLabel(job) : job.job_kind === 'retranslate' ? '重译' : '';
  if (job.mode === 'ja_only') return [kind, '仅原文'].filter(Boolean);
  const modeLabel = job.mode === 'bilingual' ? '双语' : (job.target_lang || '译文');
  const backendLabel = PROFILE_LABELS[job.options?.profile] || (job.backend === 'openai' ? 'API' : '本地');
  return [kind, modeLabel, backendLabel, job.options?.work_name].filter(Boolean);
}

function describeJobOptions(job) {
  if (!job.options) return '旧版本留下的任务，按处理时的设置执行';
  const { model, work_name: work, work_terms: terms } = job.options;
  return ['按入队时的设置执行', model && `模型 ${model}`, work && `词表「${work}」${terms} 条`].filter(Boolean).join('；');
}

const RETRY_CURRENT = { label: '按当前设置重试', title: '改用现在保存的模型、作品词表和过滤设置' };

let activeJobMenuEl = null;
let activeJobMenuAnchor = null;
let jobMenuListenersBound = false;

export function closeJobMoreMenu() {
  if (activeJobMenuEl) {
    activeJobMenuEl.remove();
    activeJobMenuEl = null;
  }
  if (activeJobMenuAnchor) {
    activeJobMenuAnchor.setAttribute('aria-expanded', 'false');
    activeJobMenuAnchor = null;
  }
}

function ensureJobMenuGlobalListeners() {
  if (jobMenuListenersBound || typeof document === 'undefined') return;
  jobMenuListenersBound = true;
  document.addEventListener('click', (ev) => {
    if (!activeJobMenuEl) return;
    if (activeJobMenuEl.contains(ev.target)) return;
    if (activeJobMenuAnchor && activeJobMenuAnchor.contains(ev.target)) return;
    closeJobMoreMenu();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && activeJobMenuEl) {
      closeJobMoreMenu();
    }
  });
  if (typeof window !== 'undefined') {
    window.addEventListener('resize', closeJobMoreMenu);
    window.addEventListener('scroll', closeJobMoreMenu, true);
  }
}

function openJobMoreMenu(anchorBtn, job, handlers = {}) {
  ensureJobMenuGlobalListeners();
  if (activeJobMenuAnchor === anchorBtn && activeJobMenuEl) {
    closeJobMoreMenu();
    return;
  }
  closeJobMoreMenu();

  const menu = document.createElement('div');
  menu.className = 'job-more-menu';
  menu.setAttribute('role', 'menu');
  menu.dataset.jobId = job.id;

  const addHeader = (text) => {
    const h = document.createElement('div');
    h.className = 'job-more-header';
    h.textContent = text;
    menu.appendChild(h);
  };

  const addDivider = () => {
    const d = document.createElement('div');
    d.className = 'job-more-divider';
    menu.appendChild(d);
  };

  const addItem = ({ label, title = '', meta = '', disabled = false, action = '', onClick = null }) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'job-more-item';
    btn.title = title;
    btn.setAttribute('role', 'menuitem');
    if (action) btn.dataset.menuAction = action;
    btn.disabled = Boolean(disabled);
    const left = document.createElement('span');
    left.textContent = label;
    btn.appendChild(left);
    if (meta) {
      const right = document.createElement('span');
      right.className = 'job-more-item-meta';
      right.textContent = meta;
      btn.appendChild(right);
    }
    if (!disabled && onClick) {
      btn.addEventListener('click', async () => {
        closeJobMoreMenu();
        await onClick();
      });
    }
    menu.appendChild(btn);
  };

  const targetLangLabel = job.target_lang || '简体中文';
  const { ext, noun } = exportFormat(job);
  const runQuickExport = async (mode, labelText) => {
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/reexport`, {
        method: 'POST',
        body: { mode, output_dir: '' },
      });
      showToast(`已导出${labelText} -> ${data.output_name || data.output_path}`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  const runRetranslate = async (mode = '') => {
    if (typeof handlers.onRetranslate === 'function') {
      await handlers.onRetranslate(job, mode);
      return;
    }
    try {
      await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retranslate`, {
        method: 'POST',
        body: { mode },
      });
      showToast('已加入重新翻译队列（跳过语音识别）', 'ok');
      if (handlers.onRefreshNeeded) handlers.onRefreshNeeded();
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  if (job.status !== 'done') {
    addItem({ ...RETRY_CURRENT, action: 'retry-current', onClick: () => handlers.onRetryWithCurrent(job) });
  } else if (!job.archive_available) {
    const empty = document.createElement('div');
    empty.className = 'job-more-empty';
    empty.textContent = '该任务内部归档已清理，无法重新导出或重新翻译。';
    menu.appendChild(empty);
  } else if (job.archive_has_translation) {
    addHeader(`导出${noun}（基于归档，秒级完成）`);
    addItem({
      label: `${job.mode === 'zh' ? '✓ ' : ''}仅译文（${targetLangLabel}）`,
      meta: `.${ext}`,
      action: 'export-zh',
      onClick: () => runQuickExport('zh', `译文${noun}`),
    });
    addItem({
      label: `${job.mode === 'bilingual' ? '✓ ' : ''}双语`,
      meta: `.${ext}`,
      action: 'export-bilingual',
      onClick: () => runQuickExport('bilingual', `双语${noun}`),
    });
    addItem({
      label: '仅原文',
      meta: `.ja.${ext}`,
      action: 'export-ja',
      onClick: () => runQuickExport('ja_only', `原文${noun}`),
    });
    addItem({
      label: '另存到其他文件夹…',
      action: 'export-save-as',
      onClick: () => {
        if (typeof handlers.onOpenSaveAs === 'function') {
          handlers.onOpenSaveAs(job);
        }
      },
    });
    if (!isTextSourceJob(job) && !isAudioSourceJob(job)) {
      addItem({
        label: '封装软字幕 (MKV)…',
        meta: '.mkv',
        action: 'mux-mkv',
        onClick: () => {
          if (typeof handlers.onOpenMux === 'function') {
            handlers.onOpenMux(job);
          }
        },
      });
    }
    addDivider();
    addItem({
      label: '对比译文…',
      title: '和同一原文的其他译文逐行对比',
      action: 'compare',
      onClick: () => handlers.onOpenCompare(job),
    });
    addItem({
      label: '重新翻译（按当前翻译设置）',
      title: '新译文自动另存为新文件，现有译文保留',
      action: 'retranslate',
      onClick: () => runRetranslate(''),
    });
  } else {
    addHeader(`导出${noun}（基于归档，秒级完成）`);
    addItem({
      label: '✓ 仅原文',
      meta: `.ja.${ext}`,
      action: 'export-ja',
      onClick: () => runQuickExport('ja_only', `原文${noun}`),
    });
    addItem({
      label: '仅译文（需先翻译）',
      disabled: true,
      action: 'export-zh-disabled',
    });
    addItem({
      label: '双语（需先翻译）',
      disabled: true,
      action: 'export-bilingual-disabled',
    });
    addItem({
      label: '另存到其他文件夹…',
      action: 'export-save-as',
      onClick: () => {
        if (typeof handlers.onOpenSaveAs === 'function') {
          handlers.onOpenSaveAs(job);
        }
      },
    });
    if (!isTextSourceJob(job) && !isAudioSourceJob(job)) {
      addItem({
        label: '封装软字幕 (MKV)…',
        meta: '.mkv',
        action: 'mux-mkv',
        onClick: () => {
          if (typeof handlers.onOpenMux === 'function') {
            handlers.onOpenMux(job);
          }
        },
      });
    }
    addDivider();
    addItem({
      label: '翻译为译文字幕（跳过识别）',
      action: 'retranslate-zh',
      onClick: () => runRetranslate('zh'),
    });
    addItem({
      label: '翻译为双语字幕（跳过识别）',
      action: 'retranslate-bilingual',
      onClick: () => runRetranslate('bilingual'),
    });
  }

  document.body.appendChild(menu);
  const rect = anchorBtn.getBoundingClientRect();
  const menuRect = menu.getBoundingClientRect();
  const vw = window.innerWidth || 1024;
  const vh = window.innerHeight || 768;
  const left = Math.max(8, Math.min(vw - menuRect.width - 8, rect.right - menuRect.width));
  const preferBelow = rect.bottom + 6 + menuRect.height <= vh - 8;
  const top = preferBelow ? rect.bottom + 6 : Math.max(8, rect.top - menuRect.height - 6);
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(top)}px`;

  activeJobMenuEl = menu;
  activeJobMenuAnchor = anchorBtn;
  anchorBtn.setAttribute('aria-expanded', 'true');
}

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children);
  return node;
}

/** Short facts side by side; the space between them comes from the stylesheet. */
function setParts(node, parts) {
  node.replaceChildren(...parts.map((text) => el('span', '', text)));
}

function createJobRow() {
  const title = el('div', 'job-title');
  const pill = el('span', 'status-pill');
  const reached = el('span', 'job-reached');
  const detail = el('span', 'job-detail');
  const metaTag = el('span', 'job-meta-tag');
  const actions = el('div', 'job-actions');
  const line = el('div', 'job-line', pill, reached, detail, metaTag);
  const row = el('li', 'job-card', el('div', 'job-text', title, line), actions);
  row._refs = { title, pill, reached, detail, metaTag, line, actions };
  return row;
}

function createCurrentJob() {
  const title = el('h2', 'job-title');
  const pill = el('span', 'status-pill');
  const metaTag = el('span', 'job-meta-tag');
  const percent = el('strong', 'current-percent');
  const detail = el('span', 'job-detail');
  const actions = el('div', 'job-actions');
  const stages = STAGE_GROUPS.map(([name]) => {
    const bar = el('i', 'stage-bar');
    const units = el('span', 'stage-units');
    return { bar, units, item: el('li', '', el('span', '', name), el('span', 'stage-track', bar), units) };
  });
  const card = el(
    'section',
    'tile job-card current-job',
    el('div', 'current-head', pill, metaTag),
    title,
    el('div', 'current-progress', percent, detail),
    el('ol', 'stage-list', ...stages.map((s) => s.item)),
    actions
  );
  card.setAttribute('aria-label', '当前任务');
  card._refs = { title, pill, detail, metaTag, actions, percent, stages };
  return card;
}

function populateJobActions(
  actionsEl,
  job,
  onRefreshNeeded,
  { isFirstPending = false, onOpenSaveAs = null, onOpenMux = null, onOpenCompare = null, onRetranslate = null, onRetryWithCurrent = null } = {}
) {
  actionsEl.textContent = '';

  const makeMoreBtn = (title) => {
    const btn = makeIconBtn('更多操作', 'more', (ev) => {
      ev.stopPropagation();
      openJobMoreMenu(btn, job, { onRefreshNeeded, onOpenSaveAs, onOpenMux, onOpenCompare, onRetranslate, onRetryWithCurrent });
    });
    btn.classList.add('job-more-btn');
    btn.title = title;
    btn.setAttribute('aria-haspopup', 'menu');
    btn.setAttribute('aria-expanded', 'false');
    return btn;
  };

  if (job.status === 'done') {
    if (!isTextSourceJob(job)) {
      const btnPlay = makeIconBtn('播放', 'play', async () => {
        try {
          await requestJson('/api/open-video', { method: 'POST', body: { job_id: job.id } });
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      actionsEl.appendChild(btnPlay);
    }
    const btnFolder = makeIconBtn('打开文件夹', 'folder', async () => {
      try {
        await requestJson('/api/open-folder', { method: 'POST', body: { job_id: job.id } });
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnFolder);
    if (job.subtitle_cue_count !== 0 || job.archive_has_source) {
      actionsEl.appendChild(makeMoreBtn('重新导出或重新翻译'));
    }
  }

  if (job.status === 'failed' || job.status === 'cancelled' || job.status === 'export_failed') {
    if (job.status === 'export_failed' && job.generation_id && onOpenSaveAs) {
      actionsEl.appendChild(makeBtn('另存到其他文件夹…', 'btn-secondary', () => onOpenSaveAs(job)));
    }
    const retryLabel = job.status === 'export_failed' ? '重试导出' : '重试';
    const btnRetry = makeBtn(retryLabel, 'btn-secondary', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retry`, { method: 'POST' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    btnRetry.title = job.status === 'export_failed' ? '' : describeJobOptions(job);
    actionsEl.appendChild(btnRetry);
    if (job.status !== 'export_failed' && job.options) {
      // Narrow windows have no room for this button and show the menu instead, see style.css.
      const btnRetryCurrent = makeBtn(RETRY_CURRENT.label, 'btn-secondary job-retry-current', () => onRetryWithCurrent(job));
      btnRetryCurrent.title = RETRY_CURRENT.title;
      const btnMore = makeMoreBtn(RETRY_CURRENT.label);
      btnMore.classList.add('job-retry-more');
      actionsEl.append(btnRetryCurrent, btnMore);
    }
  }

  if (PENDING_STATUSES.has(job.status) && !isFirstPending) {
    const btnNext = makeBtn('下一个', 'btn-secondary', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/move-next`, { method: 'POST' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnNext);
  }

  if (job.status === 'queued' || job.status === 'running' || job.status === 'paused') {
    const btnCancel = makeBtn('取消', 'btn-danger-ghost', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnCancel);
  } else if (job.status !== 'cancelling') {
    const btnDel = makeIconBtn('删除', 'trash', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnDel);
  }
}

function describeProgress(job) {
  if (job.status === 'failed' || job.status === 'export_failed') return [job.error || '处理失败'];
  if (job.status === 'done') {
    const cues = job.subtitle_cue_count;
    if (cues === 0) return [job.archive_has_source ? '无可导出字幕' : '未检测到对白', '未生成文件'];
    return [cues !== null && cues !== undefined && `${cues} ${DOCUMENTS.has(exportFormat(job).ext) ? '段文本' : '条字幕'}`, `耗时 ${formatDuration(job.duration_s)}`].filter(Boolean);
  }
  if (job.status === 'cancelling') return ['正在安全停止当前阶段...'];
  // A second window can run a job of its own, which is then listed here with its stage.
  if (job.status === 'running') return [job.stage_label].filter(Boolean);
  return [];
}

function describeCurrent(job) {
  if (job.status === 'cancelling') return '正在安全停止当前阶段...';
  if (job.status === 'paused') return '已暂停，恢复后自动复用已完成缓存';
  // The units have their own place next to the stage bar.
  return (job.stage_label || STATUS_TEXT[job.status]).replace(/ \d+\/\d+$/, '');
}

function patchCard(card, job, isFirstPending, onRefreshNeeded, handlers) {
  // Every change replaces the job object, so an update costs only the card it is about.
  if (card._job === job && card._isFirstPending === isFirstPending) return;
  card._job = job;
  card._isFirstPending = isFirstPending;

  const { title, metaTag, pill, detail, actions, percent, stages, reached, line } = card._refs;
  const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));

  title.lang = 'ja';
  title.title = job.video_path || job.video_name || '';
  title.textContent = job.video_name || job.id;
  setParts(metaTag, jobMetaParts(job));
  pill.className = `status-pill ${job.status}`;
  pill.textContent = STATUS_TEXT[job.status] || job.status;
  card.dataset.status = job.status;

  if (percent) {
    percent.replaceChildren(String(Math.round(pct)), el('small', '', '%'));
    detail.textContent = describeCurrent(job);
    metaTag.title = [jobMetaParts(job).join(' · '), describeJobOptions(job)].join('\n');
    stageGroups(job).forEach(({ state, fill, units }, i) => {
      stages[i].item.className = state;
      stages[i].bar.style.width = `${(fill * 100).toFixed(1)}%`;
      stages[i].units.textContent = state === 'skipped' ? '跳过' : units;
    });
  } else {
    const parts = describeProgress(job);
    setParts(detail, parts);
    reached.textContent = job.status !== 'done' && pct > 0 ? `${Math.round(pct)}%` : '';
    // The row cuts off what does not fit, the hint has all of it.
    line.title = [
      `${pill.textContent} ${reached.textContent}`.trim(),
      ...parts,
      job.status === 'paused' && pct > 0 && '恢复后自动复用已完成缓存',
      jobMetaParts(job).join(' · '),
      describeJobOptions(job),
    ].filter(Boolean).join('\n');
  }

  const actionKey = `${job.status}:${isFirstPending ? '1' : '0'}:${job.mode || ''}:${job.target_lang || ''}:${job.archive_available ? '1' : '0'}:${job.archive_has_translation ? '1' : '0'}:${job.archive_has_source ? '1' : '0'}:${job.subtitle_cue_count === 0}:${isTextSourceJob(job) ? '1' : '0'}`;
  if (card.dataset.renderedStatus !== actionKey) {
    populateJobActions(actions, job, onRefreshNeeded, {
      isFirstPending,
      onOpenSaveAs: handlers.onOpenSaveAs,
      onOpenMux: handlers.onOpenMux,
      onOpenCompare: handlers.onOpenCompare,
      onRetranslate: handlers.onRetranslate,
      onRetryWithCurrent: handlers.onRetryWithCurrent,
    });
    card.dataset.renderedStatus = actionKey;
  }
}

/** Reuses the cards already in the container, which keeps the scroll position, bar transitions and pressed buttons. */
function patchCards(container, jobs, createCard, patch) {
  const existing = new Map(Array.from(container.children, (card) => [card.dataset.jobId, card]));
  jobs.forEach((job, i) => {
    let card = existing.get(job.id);
    existing.delete(job.id);
    if (!card) {
      card = createCard();
      card.dataset.jobId = job.id;
    }
    patch(card, job);
    if (container.children[i] !== card) container.insertBefore(card, container.children[i] || null);
  });
  for (const card of existing.values()) card.remove();
}

const MAX_BARS = 30;

/** One bar per task in processing order, merged by state once single bars would get too thin. */
function renderBatchBars(jobs) {
  const barsEl = byId('job-bars');
  const key = jobs.map((job) => `${job.id} ${job.status}`).join();
  if (barsEl.dataset.key === key) return;
  barsEl.dataset.key = key;
  let runs = jobs.map((job) => ({ status: job.status, count: 1, title: job.video_name || job.id }));
  if (runs.length > MAX_BARS) {
    const merge = (list, findSame) => list.reduce((merged, { status, count }) => {
      const same = findSame(merged, status);
      if (same) same.count += count;
      else merged.push({ status, count });
      return merged;
    }, []);
    const sameNeighbour = (merged, status) => (merged.at(-1)?.status === status ? merged.at(-1) : null);
    runs = merge(runs, sameNeighbour);
    if (runs.length > MAX_BARS) runs = merge(runs, (merged, status) => merged.find((run) => run.status === status));
    for (const run of runs) run.title = `${STATUS_TEXT[run.status] || run.status} ${run.count} 项`;
  }
  barsEl.replaceChildren(
    ...runs.map(({ status, count, title }) => {
      const bar = el('i', status);
      bar.style.flexGrow = count;
      bar.title = title;
      return bar;
    })
  );
}

export function renderJobsView(state, onRefreshNeeded, handlers = {}) {
  const areaEl = byId('job-area');
  const headerEl = byId('job-area-header');
  const waitingEl = byId('job-waiting');
  const finishedEl = byId('job-finished');

  const jobs = sortJobsForDisplay(state.byId.values());
  const summary = computeJobsSummary(jobs);

  byId('empty-state').hidden = jobs.length > 0;
  headerEl.hidden = jobs.length === 0;
  setParts(byId('jobs-summary-text'), summary.parts);

  const pauseBtn = byId('btn-toggle-pause-all');
  if (pauseBtn) {
    if (state.pausing) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = true;
      pauseBtn.textContent = '正在暂停...';
      pauseBtn.className = 'btn btn-secondary btn-sm';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.running > 0 || summary.queued > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部暂停';
      pauseBtn.className = 'btn btn-secondary btn-sm';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.paused > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部开始';
      pauseBtn.className = 'btn btn-primary btn-sm';
      pauseBtn.dataset.action = 'resume';
    } else {
      pauseBtn.hidden = true;
    }
  }

  const blockedHint = byId('update-blocked-hint');
  if (blockedHint) {
    blockedHint.hidden = summary.unfinished === 0;
  }

  if (typeof document !== 'undefined' && document.title !== summary.windowTitle) {
    document.title = summary.windowTitle;
  }

  const unfinished = jobs.filter((j) => UNFINISHED_STATUSES.has(j.status));
  const finished = jobs.slice(unfinished.length);
  const [current, ...waiting] = unfinished;
  const firstPending = unfinished.find((j) => PENDING_STATUSES.has(j.status));
  const patch = (card, job) => patchCard(card, job, job === firstPending, onRefreshNeeded, handlers);
  patchCards(byId('job-current'), current ? [current] : [], createCurrentJob, patch);
  patchCards(waitingEl, waiting, createJobRow, patch);
  patchCards(finishedEl, finished, createJobRow, patch);
  // The job is gone or got other buttons: its menu would offer what no longer applies.
  if (activeJobMenuAnchor && !activeJobMenuAnchor.isConnected) closeJobMoreMenu();
  byId('job-waiting-count').textContent = waiting.length || '';
  byId('job-finished-count').textContent = finished.length || '';
  // Jobs may finish while the question is open, so it always names what would be cleared now.
  const failed = finished.filter((j) => j.status !== 'done').length;
  byId('clear-confirm-text').textContent =
    `清空 ${finished.length} 条记录${failed ? `（含 ${failed} 条未成功）` : ''}？已导出的文件保留，但不能再重试、重新导出或重译。`;
  byId('btn-clear-done').hidden = finished.length === 0;
  if (!finished.length) byId('clear-confirm').hidden = true;
  renderBatchBars([...finished].reverse().concat(unfinished));
  areaEl.classList.toggle('is-empty', jobs.length === 0);
  areaEl.classList.toggle('no-current', jobs.length > 0 && !current);
  areaEl.classList.toggle('no-waiting', waiting.length === 0);
}

function makeBtn(label, cls, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = `btn btn-sm ${cls}`;
  b.textContent = label;
  b.addEventListener('click', onClick);
  return b;
}

const ICONS = {
  play: '<path d="M7 4.5v15l12-7.5z"/>',
  folder: '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>',
  more: '<path stroke-width="3" d="M5 12h.01M12 12h.01M19 12h.01"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6.5 7l1 13h9l1-13"/>',
};

function makeIconBtn(label, icon, onClick) {
  const b = makeBtn('', 'btn-icon', onClick);
  b.innerHTML = `<svg class="icon-sm" viewBox="0 0 24 24" aria-hidden="true">${ICONS[icon]}</svg>`;
  b.title = label;
  b.setAttribute('aria-label', label);
  return b;
}

export function renderGpuBanner(gpuState, onUpdated) {
  const banner = byId('gpu-alert');
  if (!banner) return;
  if (!gpuState || (!gpuState.stuck && !gpuState.draining)) {
    banner.hidden = true;
    banner.textContent = '';
    return;
  }
  banner.hidden = false;
  banner.textContent = '';
  const msg = document.createElement('span');
  msg.textContent = gpuState.message || 'GPU 子进程正在等待释放';
  banner.appendChild(msg);

  if (gpuState.stuck) {
    const acts = document.createElement('div');
    acts.className = 'gpu-banner-actions';
    const btnCheck = makeBtn('重新检查', 'btn-secondary', async () => {
      try {
        const res = await requestJson('/api/gpu-state', { noCoalesce: true });
        renderGpuBanner(res.data, onUpdated);
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    const btnRetry = makeBtn('重试清理', 'btn-primary', async () => {
      try {
        const res = await requestJson('/api/gpu-cleanup/retry', { method: 'POST' });
        renderGpuBanner(res.data, onUpdated);
        if (onUpdated) onUpdated();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    acts.append(btnCheck, btnRetry);
    banner.appendChild(acts);
  }
}
