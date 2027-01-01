// Monotonic epoch/revision job state reducer, card renderer, and GPU alert banner.

import { byId, el, showToast } from './dom.js';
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
      if (evRev < Number(state.byId.get(id)?.revision || 0)) continue;
      state.byId.delete(id);
      state.tombstones.set(id, evRev);
    }
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }

  const targetId = ev.job_id || (ev.job && ev.job.id) || '';
  if (ev.deleted && targetId) {
    if (evRev < Number(state.byId.get(targetId)?.revision || 0)) return 'ignore';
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

export const UNFINISHED_STATUSES = new Set(['queued', 'running', 'cancelling', 'paused']);
const INFLIGHT_STATUSES = new Set(['queued', 'running', 'cancelling']);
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
  let failed = 0;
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
    } else if (job.status === 'failed' || job.status === 'export_failed') {
      failed += 1;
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
  if (running > 1) {
    windowTitle = `(${running} 运行中 · ${finished}/${list.length}) SubSakura`;
  } else if (runningJob) {
    const pct = Math.round(Math.max(0, Math.min(100, Number(runningJob.progress || 0))));
    const currentIdx = Math.min(list.length, finished + 1);
    windowTitle = `(${pct}% · ${currentIdx}/${list.length}) SubSakura`;
  } else if (queued + cancelling > 0) {
    windowTitle = `(${queued + cancelling} 待处理) SubSakura`;
  } else if (paused > 0) {
    windowTitle = `(${paused} 已暂停) SubSakura`;
  }
  return { running, cancelling, queued, paused, failed, unfinished, finished, parts, text: parts.join(' · '), windowTitle };
}

export function hasUnfinishedJobs(state) {
  for (const job of state.byId.values()) {
    if (UNFINISHED_STATUSES.has(job.status)) return true;
  }
  return false;
}

export function hasInflightJobs(state) {
  if (state && state.pausing) return true;
  for (const job of state.byId.values()) {
    if (INFLIGHT_STATUSES.has(job.status)) return true;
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
    if (ends[i] === null) return { name, state: 'skipped', fill: 0, units: '', span: 0 };
    const fill = Math.max(0, Math.min(1, (pct - start) / (ends[i] - start)));
    const span = ends[i] - start;
    start = ends[i];
    const active = stages.includes(job.stage);
    const units = active && job.total_units > 0 ? `${job.done_units}/${job.total_units}` : '';
    return { name, state: active ? 'active' : fill >= 1 ? 'finished' : 'waiting', fill, units, span };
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

function isZeroCuesJob(job) {
  return (
    Boolean(job) &&
    job.subtitle_cue_count !== null &&
    job.subtitle_cue_count !== undefined &&
    Number(job.subtitle_cue_count) === 0
  );
}

function canRetryJaOnly(job) {
  return (
    Boolean(job) &&
    (job.status === 'failed' || job.status === 'cancelled') &&
    !isTextSourceJob(job) &&
    job.job_kind !== 'retranslate' &&
    job.mode !== 'ja_only'
  );
}

const DEGRADED_REASON_LABELS = { loop_detected: '重复循环', truncated_at_cap: '触顶' };

function normalizeCount(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return Math.floor(n);
}

export function computeDegradedBadge(job) {
  if (!job || job.status !== 'done' || !job.archive_available) return null;
  const total = normalizeCount(job.asr_degraded_count);
  const empty = normalizeCount(job.asr_degraded_empty_count);
  const review = normalizeCount(job.review_count);
  if (empty > 0) return { tone: 'warn', text: `${empty} 段可能缺字幕` };
  if (review > total) return { tone: 'info', text: `${review} 处建议复核` };
  if (total > 0) return { tone: 'info', text: `${total} 段结果可能不完整` };
  return null;
}

export function formatRangeHms(seconds) {
  if (seconds === null || seconds === undefined || seconds === '') return '--:--:--';
  const s = Number(seconds);
  if (!Number.isFinite(s) || s < 0) return '--:--:--';
  const total = Math.round(s);
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return `${String(hours).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatDegradedRangeLine(range) {
  const r = range && typeof range === 'object' ? range : {};
  const span = `${formatRangeHms(r.start)}–${formatRangeHms(r.end)}`;
  const rawReason = typeof r.reason === 'string' ? r.reason.trim() : '';
  const reason = DEGRADED_REASON_LABELS[rawReason] || rawReason || '未知原因';
  if (typeof r.empty === 'boolean') {
    const state = r.empty ? '未产出字幕' : '保留部分结果';
    return `${span} · ${reason} · ${state}`;
  }
  return `${span} · ${reason}`;
}

export function buildDegradedReportText(job, ranges) {
  const list = Array.isArray(ranges) ? ranges : [];
  const name = (job && (job.video_name || job.id)) || '任务';
  return [`《${name}》复核区间清单（${list.length} 段）：`, ...list.map(formatDegradedRangeLine)].join('\n');
}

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

/** An empty menu for a button, or null when this press closed the open one. */
function createMenu(anchorBtn) {
  ensureJobMenuGlobalListeners();
  if (activeJobMenuAnchor === anchorBtn && activeJobMenuEl) {
    closeJobMoreMenu();
    return null;
  }
  closeJobMoreMenu();

  const menu = document.createElement('div');
  menu.className = 'job-more-menu';
  menu.setAttribute('role', 'menu');

  return {
    menu,
    addHeader: (text) => menu.append(el('div', 'job-more-header', text)),
    addDivider: () => menu.append(el('div', 'job-more-divider')),
    addItem({ label, title = '', meta = '', disabled = false, action = '', onClick = null }) {
      const btn = el('button', 'job-more-item', el('span', '', label));
      btn.type = 'button';
      btn.title = title;
      btn.setAttribute('role', 'menuitem');
      if (action) btn.dataset.menuAction = action;
      btn.disabled = Boolean(disabled);
      if (meta) btn.append(el('span', 'job-more-item-meta', meta));
      if (!disabled && onClick) {
        btn.addEventListener('click', async () => {
          closeJobMoreMenu();
          await onClick();
        });
      }
      menu.append(btn);
    },
    show() {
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
    },
  };
}

/** `items` are menu entries; null draws a line. */
export function openMenu(anchorBtn, header, items) {
  const frame = createMenu(anchorBtn);
  if (!frame) return;
  frame.addHeader(header);
  for (const item of items) {
    if (item) frame.addItem(item);
    else frame.addDivider();
  }
  frame.show();
}

function openJobMoreMenu(anchorBtn, job, handlers = {}) {
  const frame = createMenu(anchorBtn);
  if (!frame) return;
  const { menu, addHeader, addDivider, addItem } = frame;
  menu.dataset.jobId = job.id;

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
    if (job.options && !anchorBtn.parentElement.querySelector('.job-retry-current')?.offsetWidth) {
      addItem({ ...RETRY_CURRENT, action: 'retry-current', onClick: () => handlers.onRetryWithCurrent(job) });
    }
    if (canRetryJaOnly(job)) {
      addItem({
        label: '仅日文重试',
        title: '切换为仅日文模式并重试（自动复用已有语音识别缓存）',
        action: 'retry-ja-only',
        onClick: async () => {
          if (typeof handlers.onRetryJaOnly === 'function') {
            await handlers.onRetryJaOnly(job);
            return;
          }
          try {
            await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retry`, {
              method: 'POST',
              body: { mode: 'ja_only' },
            });
            if (handlers.onRefreshNeeded) handlers.onRefreshNeeded();
          } catch (err) {
            showToast(err.message, 'error');
          }
        },
      });
    }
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

  frame.show();
}

/** Short facts side by side; the space between them comes from the stylesheet. */
function setParts(node, parts) {
  node.replaceChildren(...parts.map((text) => el('span', '', text)));
}

// The colours of the boards, in the order of STAGE_GROUPS.
const STAGE_KINDS = ['audio', 'ja', 'cut', 'zh', 'file'];
const STAGE_TEXT = { finished: '已过', active: '正在', waiting: '未到', skipped: '不停', broken: '出错' };

function createJobRow() {
  const pick = el('input', 'job-pick');
  pick.type = 'checkbox';
  const box = el('label', 'ck', pick);
  const title = el('div', 'job-title');
  const degradedBadge = el('button', 'job-degraded-badge');
  degradedBadge.type = 'button';
  degradedBadge.hidden = true;
  const titleRow = el('div', 'job-title-row', title, degradedBadge);
  const pill = el('span', 'status-pill');
  const metaTag = el('span', 'job-meta-tag');
  const error = el('span', 'job-error');
  const detail = el('div', 'job-detail');
  const actions = el('div', 'job-actions');
  const line = el('div', 'job-line', metaTag, error);
  const stages = STAGE_KINDS.map(() => el('i', ''));
  const row = el('li', 'row job-card', box, pill, el('div', 'tx', titleRow, line), el('div', 'mini', ...stages), detail, actions);
  row._refs = { pick, title, degradedBadge, pill, detail, metaTag, error, line, actions, stages };
  return row;
}

function createCurrentJob() {
  const title = el('h2', 'job-title');
  const pill = el('span', 'status-pill');
  const metaTag = el('span', 'job-meta-tag');
  const percent = el('span', 'current-percent');
  const actions = el('div', 'job-actions');
  const girl = el('span', 'girl wait');
  girl.setAttribute('aria-hidden', 'true');
  const stages = STAGE_KINDS.map(() => {
    const name = el('span', 'stage-name');
    return { name, item: el('li', '', el('i', 'stage-bar'), name) };
  });
  const list = el('ol', 'stage-list', ...stages.map((s) => s.item));
  const trip = el('div', 'trip', list, girl);
  const card = el(
    'section',
    'now glass job-card current-job',
    trip,
    el('div', 'now-line', pill, title, metaTag, el('span', 'sp'), percent, actions)
  );
  card.setAttribute('aria-label', '当前任务');
  card._refs = { title, pill, metaTag, actions, percent, stages, list, trip, girl };
  return card;
}

/** The line the girl runs on: a stage is as wide as it is long, and she stands where the task is. */
function patchTrip({ stages, list, trip, girl }, job) {
  const groups = stageGroups(job);
  const widths = groups.map((g) => (g.state === 'skipped' ? 0.7 : g.span > 24 ? 3 : 1.2));
  const active = groups.findIndex((g) => g.state === 'active');
  if (active >= 0) {
    // What is being done needs room for its words, or they would run into the next stage.
    const words = `${describeCurrent(job)} ${groups[active].units || ''}`;
    const share = Math.min(0.7, ([...words].reduce((sum, c) => sum + (c > '\u00ff' ? 13 : 8), 24)) / (list.clientWidth || 700));
    const others = widths.reduce((a, b) => a + b, 0) - widths[active];
    widths[active] = Math.max(widths[active], (others * share) / (1 - share));
  }
  const total = widths.reduce((a, b) => a + b, 0);
  const at = Math.max(0, active);
  const reached = widths.slice(0, at).reduce((a, b) => a + b, 0) + widths[at] * (active < 0 ? 0 : groups[at].fill);
  const place = (reached / total) * 100;
  list.style.gridTemplateColumns = widths.map((w) => `${w.toFixed(3)}fr`).join(' ');
  girl.classList.toggle('dash', Math.abs(place - (parseFloat(trip.style.getPropertyValue('--at')) || place)) > 1);
  trip.style.setProperty('--at', place.toFixed(2));
  groups.forEach(({ name, state, fill, units }, i) => {
    stages[i].item.className = `k-${STAGE_KINDS[i]} ${state}`;
    stages[i].item.style.setProperty('--f', state === 'finished' ? 1 : state === 'active' ? fill.toFixed(3) : 0);
    if (state === 'active') stages[i].name.replaceChildren(el('b', '', describeCurrent(job)), ...(units ? [' ', el('em', 'n', units)] : []));
    else stages[i].name.textContent = state === 'skipped' ? `${name}，不停` : name;
  });
  const pose = job.status === 'running' ? 'run' : 'wait';
  if (!girl.classList.contains(pose)) {
    girl.classList.remove('run', 'wait');
    girl.classList.add(pose);
    if (pose === 'wait') girl.style.removeProperty('--fr');
  }
}

function populateJobActions(
  actionsEl,
  job,
  onRefreshNeeded,
  {
    isFirstPending = false,
    onOpenSaveAs = null,
    onOpenMux = null,
    onOpenCompare = null,
    onRetranslate = null,
    onRetryWithCurrent = null,
    onRetryJaOnly = null,
  } = {}
) {
  actionsEl.textContent = '';

  const makeMoreBtn = (title) => {
    const btn = makeIconBtn('更多操作', 'more', (ev) => {
      ev.stopPropagation();
      openJobMoreMenu(btn, job, {
        onRefreshNeeded,
        onOpenSaveAs,
        onOpenMux,
        onOpenCompare,
        onRetranslate,
        onRetryWithCurrent,
        onRetryJaOnly,
      });
    });
    btn.classList.add('job-more-btn');
    btn.title = title;
    btn.setAttribute('aria-haspopup', 'menu');
    btn.setAttribute('aria-expanded', 'false');
    return btn;
  };

  if (job.status === 'done') {
    const hideMoreForEmpty = isZeroCuesJob(job) && !job.archive_has_source;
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
    if (!hideMoreForEmpty) {
      actionsEl.appendChild(makeMoreBtn('重新导出或重新翻译'));
    }
  }

  if (job.status === 'failed' || job.status === 'cancelled' || job.status === 'export_failed') {
    if (job.status === 'export_failed' && job.generation_id && onOpenSaveAs) {
      actionsEl.appendChild(makeBtn('另存到其他文件夹…', '', () => onOpenSaveAs(job)));
    }
    const retryLabel = job.status === 'export_failed' ? '重试导出' : '重试';
    const btnRetry = makeBtn(retryLabel, '', async () => {
      btnRetry.disabled = true;
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retry`, { method: 'POST' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        btnRetry.disabled = false;
        showToast(err.message, 'error');
      }
    });
    btnRetry.title = job.status === 'export_failed' ? '' : describeJobOptions(job);
    actionsEl.appendChild(btnRetry);
    const hasRetryCurrent = job.status !== 'export_failed' && Boolean(job.options);
    const hasRetryJaOnly = canRetryJaOnly(job);
    if (hasRetryCurrent) {
      // Narrow windows have no room for this button and show the menu instead, see style.css.
      const btnRetryCurrent = makeBtn(RETRY_CURRENT.label, 'job-retry-current', async () => {
        btnRetryCurrent.disabled = true;
        try {
          await onRetryWithCurrent(job);
        } finally {
          btnRetryCurrent.disabled = false;
        }
      });
      btnRetryCurrent.title = RETRY_CURRENT.title;
      actionsEl.appendChild(btnRetryCurrent);
    }
    if (hasRetryCurrent || hasRetryJaOnly) {
      const btnMore = makeMoreBtn(hasRetryJaOnly ? '更多重试方式' : RETRY_CURRENT.label);
      btnMore.classList.add('job-retry-more');
      if (hasRetryJaOnly) btnMore.classList.add('is-always');
      actionsEl.appendChild(btnMore);
    }
  }

  if (PENDING_STATUSES.has(job.status) && !isFirstPending) {
    const btnNext = makeBtn('下一个', '', async () => {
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
    const btnCancel = makeBtn('取消', '', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}?intent=cancel`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnCancel);
  } else if (job.status !== 'cancelling') {
    const btnDel = makeIconBtn('删除', 'trash', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}?intent=delete`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnDel);
  }
}

const hasFailed = (job) => job.status === 'failed' || job.status === 'export_failed';

function describeProgress(job) {
  const pct = Math.round(Math.max(0, Math.min(100, Number(job.progress || 0))));
  if (job.status === 'done') {
    const cues = job.subtitle_cue_count;
    if (isZeroCuesJob(job)) {
      const emptyHint = job.archive_has_source
        ? '当前模式无可导出字幕，未生成字幕文件'
        : '未检测到有效对白，未生成字幕文件';
      return [emptyHint, `耗时 ${formatDuration(job.duration_s)}`];
    }
    return [cues !== null && cues !== undefined && `${cues} ${DOCUMENTS.has(exportFormat(job).ext) ? '段文本' : '条字幕'}`, `耗时 ${formatDuration(job.duration_s)}`].filter(Boolean);
  }
  // A second window can run a job of its own, which is then listed here with its stage.
  if (job.status === 'running' || job.status === 'cancelling') return [`${pct}%`, job.status === 'running' && job.stage_label].filter(Boolean);
  return pct > 0 ? [`${pct}%`] : [];
}

function describeCurrent(job) {
  if (job.status === 'cancelling') return '正在安全停止当前阶段...';
  // The units have their own place behind the name of the stage.
  const label = (job.stage_label || STATUS_TEXT[job.status]).replace(/ \d+\/\d+$/, '');
  return job.status === 'paused' ? `已暂停${job.stage_label ? `，${label}` : ''}` : label;
}

function patchCard(card, job, isFirstPending, onRefreshNeeded, handlers) {
  // Every change replaces the job object, so an update costs only the card it is about.
  if (card._job === job && card._isFirstPending === isFirstPending) return;
  card._job = job;
  card._isFirstPending = isFirstPending;

  const { pick, title, degradedBadge, metaTag, pill, detail, error, actions, percent, stages, line } = card._refs;
  const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));

  title.lang = 'ja';
  title.title = job.video_path || job.video_name || '';
  title.textContent = job.video_name || job.id;
  setParts(metaTag, jobMetaParts(job));
  pill.className = `status-pill ${job.status}`;
  pill.textContent = STATUS_TEXT[job.status] || job.status;
  card.dataset.status = job.status;

  if (degradedBadge) {
    const degraded = computeDegradedBadge(job);
    degradedBadge.hidden = !degraded;
    degradedBadge.className = `job-degraded-badge${degraded ? ` ${degraded.tone}` : ''}`;
    degradedBadge.textContent = degraded ? degraded.text : '';
    degradedBadge.title = degraded ? '查看可能缺失、不完整或建议复核的区间' : '';
    degradedBadge.onclick =
      degraded && typeof handlers.onShowDegraded === 'function'
        ? (ev) => {
            ev.stopPropagation();
            handlers.onShowDegraded(job);
          }
        : null;
  }

  const facts = jobMetaParts(job).join('，');

  if (percent) {
    percent.replaceChildren(el('b', '', String(Math.round(pct))), '%');
    metaTag.title = [facts, describeJobOptions(job), job.status === 'paused' && '恢复后自动复用已完成缓存'].filter(Boolean).join('\n');
    patchTrip(card._refs, job);
  } else {
    const failed = hasFailed(job);
    const parts = describeProgress(job);
    pick.setAttribute('aria-label', `选择 ${title.textContent}`);
    const empty = job.status === 'done' && isZeroCuesJob(job);
    setParts(detail, empty ? [job.archive_has_source ? '无可导出字幕' : '未检测到对白', '未生成文件'] : parts);
    error.hidden = !failed;
    error.textContent = failed ? job.error || '处理失败' : '';
    stageGroups(job).forEach(({ name, state }, i) => {
      const shown = job.status === 'done' && state !== 'skipped' ? 'finished' : failed && state === 'active' ? 'broken' : state;
      stages[i].className = `k-${STAGE_KINDS[i]} ${shown}`;
      stages[i].title = `${name}，${STAGE_TEXT[shown]}`;
    });
    // The row cuts off what does not fit, the hint has all of it.
    line.title = detail.title = [
      [pill.textContent, ...parts].join(' '),
      failed && error.textContent,
      job.status === 'paused' && pct > 0 && '恢复后自动复用已完成缓存',
      facts,
      describeJobOptions(job),
    ].filter(Boolean).join('\n');
  }

  const actionKey = `${job.status}:${isFirstPending ? '1' : '0'}:${job.mode || ''}:${job.target_lang || ''}:${job.job_kind || ''}:${job.options ? '1' : '0'}:${job.archive_available ? '1' : '0'}:${job.archive_has_translation ? '1' : '0'}:${job.archive_has_source ? '1' : '0'}:${job.generation_id ? '1' : '0'}:${isTextSourceJob(job) ? '1' : '0'}:${isAudioSourceJob(job) ? '1' : '0'}:${isZeroCuesJob(job) ? '0' : '1'}`;
  if (card.dataset.renderedStatus !== actionKey) {
    populateJobActions(actions, job, onRefreshNeeded, {
      isFirstPending,
      onOpenSaveAs: handlers.onOpenSaveAs,
      onOpenMux: handlers.onOpenMux,
      onOpenCompare: handlers.onOpenCompare,
      onRetranslate: handlers.onRetranslate,
      onRetryWithCurrent: handlers.onRetryWithCurrent,
      onRetryJaOnly: handlers.onRetryJaOnly,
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

/** The panel on top belongs to the task that runs, is next, or was paused half way. */
export function splitJobs(jobs) {
  const unfinished = jobs.filter((j) => UNFINISHED_STATUSES.has(j.status));
  const [first] = unfinished;
  const current = first && first.status === 'paused' ? unfinished.find((j) => Number(j.progress || 0) > 0) : first;
  return { current, waiting: unfinished.filter((j) => j !== current), finished: jobs.slice(unfinished.length) };
}

export function renderJobsView(state, onRefreshNeeded, handlers = {}) {
  const areaEl = byId('job-area');
  const waitingEl = byId('job-waiting');
  const finishedEl = byId('job-finished');

  const jobs = sortJobsForDisplay(state.byId.values());
  const summary = computeJobsSummary(jobs);

  byId('empty-state').hidden = jobs.length > 0;
  setParts(byId('jobs-summary-text'), summary.parts);

  const pauseBtn = byId('btn-toggle-pause-all');
  if (pauseBtn) {
    if (state.pausing) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = true;
      pauseBtn.textContent = '正在暂停...';
      pauseBtn.className = 'btn';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.running > 0 || summary.queued > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部暂停';
      pauseBtn.className = 'btn';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.paused > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部开始';
      pauseBtn.className = 'btn btn-primary';
      pauseBtn.dataset.action = 'resume';
    } else {
      pauseBtn.hidden = true;
    }
  }

  const blockedHint = byId('update-blocked-hint');
  if (blockedHint) {
    const inflight = Boolean(state.pausing) || summary.running + summary.cancelling + summary.queued > 0;
    blockedHint.hidden = !inflight;
  }

  if (typeof document !== 'undefined' && document.title !== summary.windowTitle) {
    document.title = summary.windowTitle;
  }

  const { current, waiting, finished } = splitJobs(jobs);
  const firstPending = jobs.find((j) => PENDING_STATUSES.has(j.status));
  const patch = (card, job) => patchCard(card, job, job === firstPending, onRefreshNeeded, handlers);
  patchCards(byId('job-current'), current ? [current] : [], createCurrentJob, patch);
  patchCards(waitingEl, waiting, createJobRow, patch);
  patchCards(finishedEl, finished, createJobRow, patch);
  // The job is gone or got other buttons: its menu would offer what no longer applies.
  if (activeJobMenuAnchor && !activeJobMenuAnchor.isConnected) closeJobMoreMenu();
  byId('finished-group').hidden = finished.length === 0;
  byId('job-finished-count').textContent = finished.length || '';
  // Jobs may finish while the question is open, so it always names what would be cleared now.
  const failed = finished.filter(hasFailed).length;
  const clearable = finished.length - failed;
  byId('clear-confirm-text').textContent =
    `清空 ${clearable} 条记录？字幕文件保留，但不能再重新导出或重译。${failed ? `失败的 ${failed} 条会留下。` : ''}`;
  byId('btn-clear-done').hidden = clearable === 0;
  if (!clearable) closeClearQuestion();
  byId('btn-retry-failed').hidden = failed === 0 || !byId('clear-confirm').hidden;
  byId('btn-retry-failed').textContent = `重试全部失败 (${failed})`;
  areaEl.classList.toggle('is-empty', jobs.length === 0);
  handlers.onRendered?.({ jobs, waiting, finished, failed: finished.filter(hasFailed) });
}

export function closeClearQuestion() {
  byId('clear-confirm').hidden = true;
  byId('btn-clear-done').classList.remove('is-asking');
}

function makeBtn(label, cls, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = `btn btn-sm ${cls}`.trim();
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
    const acts = el('div', 'gpu-banner-actions');
    const btnCheck = makeBtn('重新检查', '', async () => {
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
