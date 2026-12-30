// Choices on the boards, the settings dialog, model readiness, and what this window remembers.

import { byId, createModelCombobox, setOptions, showToast } from './dom.js';
import { requestJson } from './api.js';
import { unfold } from './flow.js';
import { DOCUMENTS, PROFILE_LABELS, fileExt, isTextSource } from './jobs.js';

const UI_MEMORY_KEY = 'jav_sub.ui_prefs.v2';

export const DEFAULT_TERM_MALE = '肉棒';
export const DEFAULT_TERM_FEMALE = '小穴';
export const NATURAL_STYLE_PROMPT =
  '日常对白用自然、简洁的口语。结合上下文保留原有的情绪、亲密程度和说话人的口吻。分清拒绝、否定、疑问、请求和命令，不弱化拒绝。只在原文语气需要时使用语气词，不添加原文没有的动作、含义或情绪。';
export const SPICY_STYLE_PROMPT =
  '亲密对白直白撩人、色气且有情欲张力，多用地道成人字幕口语与自然语气词；日常剧情对话保持自然通顺。';

export function normalizeStyleText(raw) {
  const text = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!text) return '';
  return text
    .split('\n')
    .map((ln) => ln.trim())
    .filter(Boolean)
    .join(' ');
}

export function resolveStylePreset(styleText) {
  const norm = normalizeStyleText(styleText);
  if (!norm) return 'default';
  if (norm === NATURAL_STYLE_PROMPT) return 'natural';
  if (norm === SPICY_STYLE_PROMPT) return 'spicy';
  return 'custom';
}

export function isChineseTargetLang(targetLang) {
  const norm = String(targetLang || '').trim().toLowerCase();
  return ['中文', 'chinese', '简体', '繁體', '繁体', 'zh'].some((tok) => norm.includes(tok));
}

export function formatGlossaryForTextarea(raw) {
  const text = String(raw || '').trim();
  if (!text) return '';
  if (text.includes('\n')) return text;
  return text
    .split(/[,，;；]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .join('\n');
}

/** What the files waiting to be submitted allow and need. Without any, everything a video offers is shown. */
export function describeSources(paths) {
  const texts = [...new Set(paths.filter(isTextSource).map(fileExt))];
  const hasVideo = !paths.length || paths.some((p) => !isTextSource(p));
  return {
    hasVideo,
    hasText: texts.length > 0,
    hasSubtitles: hasVideo || texts.some((ext) => !DOCUMENTS.has(ext)),
    // A video gets an SRT, every other file keeps its own format.
    formats: [...new Set([...(hasVideo ? ['srt'] : []), ...texts])],
    convertible: texts.some((ext) => ['ass', 'ssa', 'vtt'].includes(ext)),
  };
}

let prefs = {};

export function inspectGlossaryText(raw) {
  const normalized = String(raw || '').replace(/\r\n?/g, '\n');
  if (!normalized.trim()) return { count: 0, invalidLines: [] };
  const isMulti = normalized.includes('\n');
  const chunks = isMulti
    ? normalized.split('\n').map((s, idx) => ({ item: s.trim(), line: idx + 1 }))
    : normalized.trim().split(/[,，;；]+/).map((s) => ({ item: s.trim(), line: 1 }));
  const seen = new Set();
  const invalidLines = [];
  const explicitSepRe = /\s*(?:->|=>|→|=)\s*/;
  const fallbackSepRe = /\s*(?::|：|-)\s*/;
  for (const { item, line } of chunks) {
    if (!item || item.startsWith('#')) continue;
    const m = explicitSepRe.exec(item) || fallbackSepRe.exec(item);
    if (!m) {
      if (!invalidLines.includes(line)) invalidLines.push(line);
      continue;
    }
    const srcGroup = item.slice(0, m.index).trim();
    const dst = item.slice(m.index + m[0].length).trim();
    const sources = srcGroup.split(/\s*[/／]\s*/).map((s) => s.trim()).filter(Boolean);
    if (!dst || !sources.length) {
      if (!invalidLines.includes(line)) invalidLines.push(line);
      continue;
    }
    for (const src of sources) seen.add(src);
  }
  return { count: seen.size, invalidLines };
}

function loadPrefs() {
  try {
    prefs = JSON.parse(localStorage.getItem(UI_MEMORY_KEY)) || {};
  } catch {
    // Ignore storage access errors
  }
}

function savePrefs(changes) {
  prefs = { ...prefs, ...changes };
  try {
    localStorage.setItem(UI_MEMORY_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage access errors
  }
}

/** What is written and where. These choices go along with each submission and are kept in the browser. */
function initOutputControls(onChange) {
  const seg = byId('mode-segmented');
  const modeInput = byId('r-mode');
  const formatSel = byId('output-format');
  const formatInfo = byId('output-format-info');
  const destSel = byId('output-dest');
  const dirInput = byId('f-output-dir');
  const pdfOcr = byId('pdf-ocr');
  let sources = describeSources([]);
  let pending = [];
  let previewKey = '';
  let timer;
  let request;
  let editingDir = false;
  const examples = byId('output-examples');

  const summary = byId('preview-summary');
  function showSummary(text) {
    const line = document.createElement('span');
    line.textContent = text;
    summary.replaceChildren(line);
    summary.title = text;
  }

  function previewStatus(text) {
    showSummary(text);
    examples.textContent = text;
  }

  function preview(lang) {
    if (editingDir && destSel.value === 'custom') {
      previewStatus(pending.length ? '确认目录后预览文件名' : '');
      return;
    }
    const custom = destSel.value === 'custom';
    const dir = custom ? dirInput.value.trim() : '';
    const key = JSON.stringify([lang, modeInput.value, formatSel.value, destSel.value, dir]);
    if (previewKey === key) return;
    previewKey = key;
    clearTimeout(timer);
    request?.abort();
    examples.textContent = '';
    if (!pending.length) {
      byId('preview-detail').hidePopover();
      return;
    }
    if (custom && !dir) {
      previewStatus('选择保存目录后预览文件名');
      return;
    }
    request = new AbortController();
    const { signal } = request;
    previewStatus('正在预览…');
    timer = setTimeout(async () => {
      try {
        const { data } = await requestJson('/api/jobs/preflight', {
          method: 'POST', signal,
          body: {
            video_paths: pending, preview_lang: lang, mode: modeInput.value,
            output_format: formatSel.value, output_dir: dir, output_subfolder: destSel.value === 'subfolder',
          },
        });
        if (signal.aborted) return;
        showSummary(data.groups.length === 1
          ? data.groups[0].format + (pending.length > 1 ? ' × ' + pending.length : '') + ' · ' + data.groups[0].example
          : data.groups.map((g) => g.format + ' × ' + g.count).join(' · '));
        examples.replaceChildren();
        for (const group of data.groups) {
          const row = document.createElement('div');
          const label = document.createElement('b');
          label.textContent = pending.length > 1 ? group.format + ' × ' + group.count : group.format;
          const name = document.createElement('span');
          name.textContent = group.example;
          row.append(label, name);
          examples.append(row);
        }
        if (data.numbered) examples.append('同名文件预选跳过。选择另存时才会自动编号。');
      } catch {
        if (signal.aborted) return;
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'link';
        retry.textContent = '预览失败，点击重试';
        retry.onclick = () => {
          previewKey = '';
          preview(byId('api-target-lang').value);
        };
        showSummary('预览失败');
        examples.replaceChildren(retry);
      }
    }, 180);
  }
  let translatedMode = 'zh';

  function sync() {
    for (const btn of seg.querySelectorAll('.seg-btn')) {
      const active = btn.dataset.mode === modeInput.value;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
      btn.disabled = btn.dataset.mode === 'ja_only' && sources.hasText;
    }
    byId('mode-note').hidden = !sources.hasText;

    const [first, ...others] = sources.formats;
    byId('output-format-row').hidden = !sources.convertible;
    setOptions(formatSel, [
      new Option(others.length ? '按文件类型分别导出' : `${first.toUpperCase()}（原格式）`, 'source'),
      new Option(others.length ? '字幕都导出为 SRT' : 'SRT', 'srt'),
    ]);
    formatSel.value = sources.convertible && prefs.format === 'srt' ? 'srt' : 'source';
    formatInfo.hidden = pending.length > 0;
    summary.hidden = !pending.length;
    formatInfo.textContent = !pending.length ? '按输入自动匹配'
      : first === 'txt' ? 'TXT 纯文本' : first === 'srt' ? 'SRT 字幕' : first.toUpperCase();
    const has = (ext) => sources.formats.includes(ext);
    byId('json-fields-row').hidden = !has('json');
    byId('csv-columns-row').hidden = !has('csv');
    byId('fields-note').hidden = !has('json') && !has('csv');
    byId('pdf-ocr-row').hidden = !has('pdf');
    byId('pdf-note').hidden = !has('pdf');
    byId('output-dir-row').hidden = destSel.value !== 'custom';
    onChange();
  }

  function setMode(mode) {
    modeInput.value = mode;
    if (mode !== 'ja_only') translatedMode = mode;
    savePrefs({ mode, translatedMode });
    sync();
  }

  function saveDir() {
    savePrefs({ dest: destSel.value, outputDir: dirInput.value.trim() });
  }

  seg.addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (btn) setMode(btn.dataset.mode);
  });
  formatSel.addEventListener('change', () => {
    savePrefs({ format: formatSel.value });
    sync();
  });
  pdfOcr.addEventListener('change', () => savePrefs({ pdfOcr: pdfOcr.value }));
  dirInput.addEventListener('input', () => {
    editingDir = true;
    clearTimeout(timer);
    request?.abort();
    previewKey = '';
    previewStatus(pending.length ? '确认目录后预览文件名' : '');
  });
  dirInput.addEventListener('blur', () => {
    editingDir = false;
    preview(byId('api-target-lang').value);
  });
  dirInput.addEventListener('change', () => {
    editingDir = false;
    saveDir();
    preview(byId('api-target-lang').value);
  });
  destSel.addEventListener('change', () => {
    saveDir();
    sync();
    if (destSel.value === 'custom') dirInput.focus();
  });

  return {
    restore() {
      if (['zh', 'bilingual'].includes(prefs.translatedMode)) translatedMode = prefs.translatedMode;
      dirInput.value = prefs.outputDir || '';
      // Before there was a choice, any folder in the field was the one to use.
      destSel.value = prefs.dest || (prefs.outputDir ? 'custom' : 'source');
      if ([...pdfOcr.options].some((option) => option.value === prefs.pdfOcr)) pdfOcr.value = prefs.pdfOcr;
      setMode(['zh', 'bilingual', 'ja_only'].includes(prefs.mode) ? prefs.mode : 'zh');
    },
    preview,
    setSources(paths) {
      if (pending.length !== paths.length || paths.some((path, i) => pending[i] !== path)) {
        pending = paths.slice();
        previewKey = '';
      }
      sources = describeSources(paths);
      if (sources.hasText && modeInput.value === 'ja_only') {
        setMode(translatedMode);
        showToast(`这批文件里已有原文，已改回「${translatedMode === 'zh' ? '仅译文' : '双语'}」`, 'info');
      } else {
        sync();
      }
    },
    sources: () => sources,
    isOriginal: () => modeInput.value === 'ja_only',
    modeLabel: () => seg.querySelector('.is-active').textContent,
    destLabel: () => destSel.selectedOptions[0].textContent.replace('…', ''),
    toSrt: () => formatSel.value === 'srt',
    /** The part of a submission that is decided here. */
    read() {
      const custom = destSel.value === 'custom';
      if (custom && !dirInput.value.trim()) {
        unfold();
        dirInput.focus();
        throw new Error('请填写或浏览选择保存目录，或改为「源文件所在目录」');
      }
      return {
        mode: modeInput.value,
        output_dir: custom ? dirInput.value.trim() : '',
        output_subfolder: destSel.value === 'subfolder',
        ...(sources.formats.includes('json') && { json_fields: byId('json-fields').value.trim() }),
        ...(sources.formats.includes('csv') && { csv_columns: byId('csv-columns').value.trim() }),
        ...(sources.formats.includes('pdf') && { pdf_ocr: pdfOcr.value }),
        ...(sources.convertible && { output_format: formatSel.value }),
      };
    },
  };
}

let readinessNotes = []; // [text, class] of each line.
let latestSidebarModelUpdate = null;
let modelUpdateSeq = 0;

let shownNotice = '';

/** Everything about the notice that takes room. The progress of a download is not part of it. */
function noticeShape() {
  const st = latestSidebarModelUpdate;
  return JSON.stringify([readinessNotes, st && [st.state, st.show_sidebar_notice, st.can_update, st.notice_summary]]);
}

function updateReadinessPanelVisibility() {
  const panel = byId('panel-model-requirements');
  const badge = byId('model-update-badge');
  const box = byId('sidebar-model-update');
  const textEl = byId('sidebar-model-update-text');
  const progWrap = byId('sidebar-model-progress-wrap');
  const progBar = byId('sidebar-model-progress-bar');
  const btnUpdate = byId('btn-sidebar-model-update');
  const btnCancel = byId('btn-sidebar-model-cancel');
  const btnDismiss = byId('btn-sidebar-model-dismiss');
  if (!panel) return;

  // The notice takes its place from the task list, whose lowest rows would turn into its buttons under the pointer.
  // So it changes its size only while the pointer is somewhere else.
  const tasks = document.querySelector('.tasks');
  const shape = noticeShape();
  if (shape !== shownNotice && tasks.matches(':hover')) {
    tasks.removeEventListener('pointerleave', updateReadinessPanelVisibility);
    tasks.addEventListener('pointerleave', updateReadinessPanelVisibility, { once: true });
    return;
  }
  shownNotice = shape;
  byId('model-requirements-notice').replaceChildren(...readinessNotes.map(([textContent, className]) => el('div', { textContent, className })));

  const st = latestSidebarModelUpdate;
  const isBusy = Boolean(st && (st.state === 'downloading' || st.state === 'verifying'));
  const showModel = Boolean(st && (isBusy || st.show_sidebar_notice));

  if (badge) {
    badge.hidden = !showModel;
    badge.textContent = isBusy ? (st.state === 'verifying' ? '校验中' : '更新中') : '模型可更新';
  }
  if (box) {
    box.hidden = !showModel;
  }
  if (showModel && st) {
    if (textEl) {
      textEl.textContent = isBusy
        ? (st.message || '正在更新语音识别模型...')
        : (st.notice_summary || st.message || '语音识别模型有新版本可用，当前旧版仍可正常使用。');
    }
    if (progWrap && progBar) {
      progWrap.hidden = !isBusy;
      if (isBusy) {
        progBar.style.width = `${Math.max(0, Math.min(100, Number(st.progress || 0)))}%`;
      }
    }
    if (btnUpdate) btnUpdate.hidden = isBusy || !st.can_update;
    if (btnCancel) btnCancel.hidden = st.state !== 'downloading';
    if (btnDismiss) btnDismiss.hidden = isBusy;
  }

  panel.hidden = !readinessNotes.length && !showModel;
}

export function syncModelUpdatePanel(modelUpdateState) {
  modelUpdateSeq += 1;
  latestSidebarModelUpdate = modelUpdateState || null;
  updateReadinessPanelVisibility();
}

export async function refreshModelRequirements(probeCuda = false) {
  const startSeq = modelUpdateSeq;
  try {
    const { data } = await requestJson(`/api/model-requirements?probe_cuda=${probeCuda ? 'true' : 'false'}`);
    const missing = (data.items || []).filter((it) => !it.ready);
    byId('component-list').replaceChildren(
      ...(data.items || []).map((it) =>
        el('li', {}, el('span', { textContent: it.label }), el('span', {
          className: it.ready ? 'component-ready' : 'component-missing',
          textContent: it.ready ? '已就绪' : `未就绪，${it.size_hint}`,
        }))
      )
    );
    const cudaWarn = (data.cuda && data.cuda.warning) || '';
    readinessNotes = cudaWarn ? [[cudaWarn, 'readiness-warn']] : [];
    if (missing.length) {
      const labels = missing.map((m) => `${m.label} (${m.size_hint})`).join('、');
      readinessNotes.push([missing.some(m => m.manual)
        ? '缺少组件，请检查指定的本地模型文件：' + labels
        : data.auto_download
        ? `首次运行相应阶段时将自动下载：${labels}`
        : `缺少本地组件（已关闭自动下载）：${labels}`, '']);
    }
    if (data.asr_model_update && startSeq === modelUpdateSeq) {
      latestSidebarModelUpdate = data.asr_model_update;
    }
    updateReadinessPanelVisibility();
  } catch {
    // Non-blocking readiness check
  }
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function takeFile(input, maxMb) {
  const file = input.files[0];
  input.value = ''; // Lets the same file be picked again.
  if (file && file.size > maxMb * 1e6) {
    throw new Error(`「${file.name}」超过 ${maxMb} MB，请确认选对了文件。`);
  }
  return file;
}

async function readGlossaryText(file) {
  const bytes = await file.arrayBuffer();
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder('gb18030').decode(bytes);
  }
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1] || '');
    reader.onerror = () => reject(new Error(`读不到「${file.name}」，请重新选择。`));
    reader.readAsDataURL(file);
  });
}

// Terms from a file, a subtitle or a model reach a glossary only after being ticked in this table.
function initReviewDialog() {
  const modal = byId('review-modal');
  const rowsEl = byId('review-rows');
  const errorEl = byId('review-error');
  const btnSuggested = byId('btn-review-suggested');
  const btnDraft = byId('btn-review-draft');
  const btnConfirm = byId('btn-review-confirm');
  let rows = [];
  let pickLabel = '';
  let draftNames = null;
  let settle = null;

  const ticked = () => rows.filter((r) => r.box.checked);
  const blanks = () => rows.filter((r) => !r.locked && !r.targetEl.value.trim());
  const suggested = () => rows.filter((r) => r.suggested && r.targetEl.value.trim());

  function showError(text) {
    errorEl.textContent = text;
    errorEl.hidden = false;
  }

  function sync() {
    errorEl.hidden = true;
    const count = ticked().length;
    byId('review-count').textContent = `已勾选 ${count} / ${rows.length}`;
    btnConfirm.disabled = !count;
    btnDraft.hidden = !draftNames || !blanks().length;
    const list = suggested();
    btnSuggested.hidden = !list.length;
    btnSuggested.textContent = list.every((r) => r.box.checked) ? '取消勾选' : `${pickLabel}（${list.length}）`;
  }

  function finish(result) {
    modal.hidden = true;
    rows = [];
    rowsEl.replaceChildren();
    const done = settle;
    settle = null;
    if (done) done(result);
  }

  function addRow(row) {
    const disabled = Boolean(row.locked);
    const box = el('input', { type: 'checkbox', checked: Boolean(row.checked), disabled, ariaLabel: `选用 ${row.source}` });
    const field = (value, label) =>
      el('input', { type: 'text', maxLength: 60, value: value || '', disabled, ariaLabel: `${row.source} 的${label}` });
    const targetEl = field(row.target, '译名');
    const noteEl = field(row.note, '说明');
    const detailEl = el('td', { className: 'review-detail' }, ...row.detail.map((text) => el('div', { textContent: text })));
    box.addEventListener('change', sync);
    targetEl.addEventListener('input', () => {
      box.checked = Boolean(targetEl.value.trim());
      sync();
    });
    rowsEl.append(
      el(
        'tr',
        { className: disabled ? 'is-locked' : '' },
        el('td', {}, box),
        el('td', { className: 'review-source', textContent: row.source }),
        el('td', {}, targetEl),
        el('td', { className: 'review-note-col' }, noteEl),
        detailEl
      )
    );
    rows.push({ ...row, box, targetEl, noteEl, detailEl });
  }

  btnSuggested.addEventListener('click', () => {
    const list = suggested();
    const next = !list.every((r) => r.box.checked);
    for (const r of list) r.box.checked = next;
    sync();
  });

  btnDraft.addEventListener('click', async () => {
    const list = blanks();
    errorEl.hidden = true;
    btnDraft.disabled = true;
    btnDraft.textContent = `正在起草 ${list.length} 个译名...`;
    try {
      const names = await draftNames(list.map((r) => r.source));
      list.forEach((r, i) => {
        if (r.targetEl.value.trim()) return;
        r.targetEl.value = names[i];
        r.detailEl.append(el('div', { className: 'review-draft', textContent: '译名由本地模型起草，请核对' }));
      });
      sync();
    } catch (err) {
      showError(err.message);
    } finally {
      btnDraft.disabled = false;
      btnDraft.textContent = '用本地模型补译名';
    }
  });

  btnConfirm.addEventListener('click', () => {
    const missing = ticked().find((r) => !r.targetEl.value.trim());
    if (missing) {
      missing.targetEl.focus();
      showError(`「${missing.source}」还没有译名，请填写或取消勾选。`);
      return;
    }
    finish(
      ticked().map((r) => ({
        source: r.source,
        target: r.targetEl.value.trim(),
        note: r.noteEl.value.trim(),
        current: r.current,
      }))
    );
  });
  byId('btn-review-close').addEventListener('click', () => finish(null));
  byId('btn-review-cancel').addEventListener('click', () => finish(null));
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || ev.isComposing || modal.hidden) return;
    ev.stopImmediatePropagation(); // The glossary editor underneath stays open.
    finish(null);
  });

  return {
    /** Resolves to the ticked rows, or null when cancelled. */
    open({ title, note, items, confirmLabel, suggestLabel = '全选', withNotes = true, draft = null }) {
      finish(null);
      byId('review-modal-title').textContent = title;
      byId('review-note').textContent = note;
      byId('review-table').classList.toggle('without-notes', !withNotes);
      btnConfirm.textContent = confirmLabel;
      pickLabel = suggestLabel;
      draftNames = draft;
      items.forEach(addRow);
      sync();
      modal.hidden = false;
      rowsEl.parentElement.parentElement.scrollTop = 0;
      rowsEl.querySelector('input:not(:disabled)')?.focus();
      return new Promise((resolve) => {
        settle = resolve;
      });
    },
  };
}

function initWorkDialog({ review, sidebarSel, canDraft, listWorks, reloadSettings, flushSettings }) {
  const modal = byId('work-modal');
  const dialog = modal.firstElementChild;
  const workSel = byId('work-select');
  const nameEl = byId('work-name');
  const termsEl = byId('work-terms');
  const stateEl = byId('work-state');
  const errorEl = byId('work-error');
  const noticeEl = byId('work-notice');
  const confirmBar = byId('work-confirm');
  const btnSave = byId('btn-work-save');
  const btnCopy = byId('btn-work-copy');
  const btnDelete = byId('btn-work-delete');
  const btnExport = byId('btn-work-export');
  const btnExtract = byId('btn-work-extract');
  const extractPanel = byId('work-extract');
  const jobSel = byId('work-extract-job');
  const btnExtractJob = byId('btn-work-extract-job');
  const importInput = byId('work-import-file');
  const srtInput = byId('work-srt-file');
  const blankWork = () => ({ id: '', name: '', terms: '', count: 0 });
  let saved = blankWork();
  let answer = null;

  const isDirty = () => nameEl.value !== saved.name || termsEl.value !== saved.terms;

  function syncState() {
    const dirty = isDirty();
    stateEl.textContent = dirty ? '有未保存的修改' : saved.id ? `已保存 · ${saved.count} 条` : '新作品，尚未保存';
    stateEl.dataset.dirty = String(dirty);
    noticeEl.textContent = '';
    btnSave.disabled = Boolean(saved.id) && !dirty;
    btnExport.disabled = !saved.id || dirty;
    btnCopy.disabled = !saved.id;
    btnDelete.disabled = !saved.id;
  }

  /** Point the editor at a stored work (or a blank one) without touching the typed text. */
  function setSaved(work) {
    saved = work;
    setOptions(workSel, listWorks().map((w) => new Option(w.name, w.id)));
    if (!saved.id) workSel.add(new Option('（新作品）', ''), 0);
    workSel.value = saved.id;
    syncState();
  }

  function show(work) {
    nameEl.value = work.name;
    termsEl.value = work.terms;
    setSaved(work);
  }

  async function load(id) {
    show(id ? (await requestJson(`/api/works/${encodeURIComponent(id)}`, { noCoalesce: true })).data : blankWork());
  }

  function ask(text, yesLabel) {
    if (answer) answer(false);
    byId('work-confirm-text').textContent = text;
    byId('btn-work-confirm-yes').textContent = yesLabel;
    confirmBar.hidden = false;
    confirmBar.scrollIntoView({ block: 'nearest' });
    byId('btn-work-confirm-no').focus();
    return new Promise((resolve) => {
      answer = (value) => {
        answer = null;
        confirmBar.hidden = true;
        resolve(value);
      };
    });
  }

  async function mayDiscard() {
    return !isDirty() || ask(`「${nameEl.value.trim() || '新作品'}」有未保存的修改。`, '放弃修改');
  }

  /**
   * One action at a time. The editor is locked while it runs, so nothing typed meanwhile gets lost.
   * What the task returns is shown beside the buttons: a toast would cover them in a small window.
   */
  async function run(task) {
    if (dialog.inert) return;
    if (answer) answer(false);
    const focused = document.activeElement;
    errorEl.hidden = true;
    dialog.inert = true;
    let notice;
    try {
      notice = await task();
    } catch (err) {
      errorEl.textContent = err.message;
      errorEl.hidden = false;
    } finally {
      dialog.inert = false;
      syncState();
      noticeEl.textContent = notice || '';
      focused?.focus();
      if (!errorEl.hidden) errorEl.scrollIntoView({ block: 'nearest' });
    }
  }

  async function close() {
    if (!dialog.inert && (await mayDiscard())) modal.hidden = true;
  }

  function merge(incoming, replace = []) {
    return requestJson('/api/works/merge', { method: 'POST', body: { current: termsEl.value, incoming, replace } });
  }

  async function addTerms(picked) {
    const lines = picked.map((r) => `${r.source}->${r.target}${r.note ? ` #${r.note}` : ''}`);
    const { data } = await merge(lines.join('\n'), picked.filter((r) => r.current).map((r) => r.source));
    if (data.errors.length) throw new Error(data.errors[0]);
    termsEl.value = data.text;
    return `已放入 ${picked.length} 条，保存后生效`;
  }

  async function extractFrom(source, label) {
    const { data } = await requestJson('/api/term-candidates', {
      method: 'POST',
      body: { ...source, glossary: termsEl.value },
    });
    if (!data.rows.length) {
      throw new Error(`「${label}」的 ${data.cue_count} 条字幕里没有找到反复出现的专有名词。`);
    }
    const picked = await review.open({
      title: `从「${label}」提取的候选`,
      note: '出现两次以上才会列出。只用平假名写的名字可能漏掉，也会混进普通词。译名只是草稿，请核对后勾选，没勾选的不会写入。',
      confirmLabel: '加入词表',
      suggestLabel: '勾选推荐的',
      items: data.rows.map((r) => ({
        ...r,
        note: ['人名', '地名'].includes(r.kind) ? r.kind : '',
        locked: Boolean(r.current),
        suggested: r.likely && !r.current,
        detail: [
          `${r.kind} · 出现 ${r.count} 次${r.origin ? ` · 译名来自${r.origin}` : ''}`,
          r.current && `词表里已有：${r.current}`,
          r.example,
          r.example_zh,
        ].filter(Boolean),
      })),
      draft: canDraft() ? async (sources) => {
        await flushSettings(); // The server drafts with the saved model choice.
        const { data: drafted } = await requestJson('/api/term-candidates/draft-names', { method: 'POST', body: { sources } });
        return drafted.names;
      } : null,
    });
    return picked && addTerms(picked);
  }

  btnSave.addEventListener('click', () =>
    run(async () => {
      const isNew = !saved.id;
      const body = { name: nameEl.value, terms: termsEl.value };
      const { data } = isNew
        ? await requestJson('/api/works', { method: 'POST', body })
        : await requestJson(`/api/works/${saved.id}`, { method: 'PUT', body: { ...body, revision: saved.revision } });
      show(data);
      await reloadSettings();
      setSaved(data);
      // With an API there is no choice to see, so none is made.
      if (isNew && !byId('work-field').hidden && !sidebarSel().value) {
        sidebarSel().value = data.id;
        sidebarSel().dispatchEvent(new Event('change'));
      }
      return `已保存，共 ${data.count} 条术语`;
    })
  );

  btnDelete.addEventListener('click', async () => {
    if (!(await ask(`删除「${saved.name}」和里面的 ${saved.count} 条术语？已入队的任务不受影响。`, '删除'))) return;
    await run(async () => {
      await requestJson(`/api/works/${saved.id}?revision=${saved.revision}`, { method: 'DELETE' });
      if (sidebarSel().value === saved.id) sidebarSel().value = '';
      await reloadSettings();
      await load(listWorks()[0]?.id);
    });
  });

  btnCopy.addEventListener('click', () => {
    nameEl.value = `${nameEl.value.trim().slice(0, 57)} 副本`;
    setSaved(blankWork());
    nameEl.focus();
    nameEl.select();
  });

  byId('btn-work-new').addEventListener('click', async () => {
    if (!(await mayDiscard())) return;
    show(blankWork());
    nameEl.focus();
  });

  workSel.addEventListener('change', async () => {
    const id = workSel.value;
    if (await mayDiscard()) await run(() => load(id));
    else workSel.value = saved.id;
  });

  btnExport.addEventListener('click', () =>
    run(async () => {
      const { data } = await requestJson(`/api/works/${saved.id}/export`, { method: 'POST' });
      return data.path && `已导出到 ${data.path}`;
    })
  );

  byId('btn-work-import').addEventListener('click', () => importInput.click());
  importInput.addEventListener('change', () =>
    run(async () => {
      const file = takeFile(importInput, 1);
      if (!file) return '';
      const incoming = await readGlossaryText(file);
      const { data } = await merge(incoming);
      if (!data.rows.length) {
        throw new Error(data.errors[0] || `「${file.name}」里没有术语。每行写成：原文->译文 #说明`);
      }
      const unusable = data.errors.length ? `有 ${data.errors.length} 行用不了，不会导入：${data.errors[0]}。` : '';
      const picked = await review.open({
        title: `导入「${file.name}」`,
        note: `${unusable}词表里已有的原文默认保留你的译名，单独勾选才会替换。`,
        confirmLabel: '加入词表',
        items: data.rows.map((r) => ({
          ...r,
          locked: r.same,
          checked: !r.current,
          suggested: !r.current,
          detail: [r.same ? '已有，内容相同' : r.current ? `已有：${r.current}。勾选则替换` : '新增'],
        })),
      });
      if (!picked) return '';
      const notice = await addTerms(picked);
      if (!nameEl.value.trim()) nameEl.value = /^# 作品：(.+)$/m.exec(incoming)?.[1].trim() || '';
      return notice;
    })
  );

  btnExtract.addEventListener('click', () =>
    run(async () => {
      const opening = extractPanel.hidden;
      extractPanel.hidden = !opening;
      btnExtract.setAttribute('aria-expanded', String(opening));
      if (!opening) return;
      const { data } = await requestJson('/api/jobs');
      const done = data.jobs.filter((j) => j.status === 'done' && j.archive_available);
      setOptions(jobSel, done.map((j) => new Option(j.video_name, j.id)));
      if (!done.length) jobSel.add(new Option('还没有已完成的任务', ''));
      btnExtractJob.disabled = !done.length;
      extractPanel.scrollIntoView({ block: 'nearest' });
    })
  );
  btnExtractJob.addEventListener('click', () =>
    run(() => extractFrom({ job_id: jobSel.value }, jobSel.selectedOptions[0].text))
  );
  byId('btn-work-extract-file').addEventListener('click', () => srtInput.click());
  srtInput.addEventListener('change', () =>
    run(async () => {
      const file = takeFile(srtInput, 8);
      return file && extractFrom({ srt_base64: await readBase64(file) }, file.name);
    })
  );

  nameEl.addEventListener('input', syncState);
  termsEl.addEventListener('input', syncState);
  byId('btn-work-confirm-no').addEventListener('click', () => answer(false));
  byId('btn-work-confirm-yes').addEventListener('click', () => answer(true));
  byId('btn-work-close').addEventListener('click', close);
  byId('btn-work-cancel').addEventListener('click', close);
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) close();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || ev.isComposing || modal.hidden) return;
    if (answer) answer(false);
    else close();
  });

  return {
    async open() {
      const works = listWorks();
      const current = works.find((w) => w.id === sidebarSel().value) || works[0];
      extractPanel.hidden = true;
      btnExtract.setAttribute('aria-expanded', 'false');
      show(blankWork());
      modal.hidden = false;
      await run(() => load(current?.id));
      if (!saved.id) nameEl.focus();
    },
  };
}

/** Categories on the left, one page at a time. The controller below knows what the fields mean. */
function initSettingsDialog({ isPageShown, isDirty, onOpen, onDiscard, onSave }) {
  const modal = byId('settings-modal');
  const dialog = modal.firstElementChild;
  const shell = document.querySelector('.app-shell');
  const navButtons = [...modal.querySelectorAll('.settings-nav button')];
  const pages = [...modal.querySelectorAll('.settings-page')];
  const errorEl = byId('settings-error');
  const confirmBar = byId('settings-confirm');
  const btnSave = byId('btn-settings-save');
  let opener = null;

  function showPage(name) {
    for (const btn of navButtons) btn.setAttribute('aria-current', String(btn.dataset.page === name));
    for (const page of pages) page.hidden = page.dataset.page !== name;
    pages[0].parentElement.scrollTop = 0;
  }

  function open(name, from) {
    opener = from;
    for (const btn of navButtons) btn.hidden = !isPageShown(btn.dataset.page);
    const shown = navButtons.filter((btn) => !btn.hidden);
    const target = shown.find((btn) => btn.dataset.page === name) || shown[0];
    showPage(target.dataset.page);
    errorEl.hidden = true;
    confirmBar.hidden = true;
    onOpen();
    shell.inert = true; // Nothing below the dialog can be reached with the keyboard.
    modal.hidden = false;
    target.focus();
  }

  function close() {
    modal.hidden = true;
    shell.inert = false;
    opener.focus();
  }

  function discard() {
    onDiscard();
    close();
  }

  /** Leaving by accident is easy with Escape or a click outside, so typed text is not dropped without asking. */
  function leave() {
    if (dialog.inert) return;
    if (!isDirty()) {
      close();
      return;
    }
    confirmBar.hidden = false;
    byId('btn-settings-keep').focus();
  }

  function keepEditing() {
    confirmBar.hidden = true;
    btnSave.focus();
  }

  for (const btn of navButtons) btn.addEventListener('click', () => showPage(btn.dataset.page));
  byId('btn-settings-close').addEventListener('click', leave);
  byId('btn-settings-cancel').addEventListener('click', discard);
  byId('btn-settings-discard').addEventListener('click', discard);
  byId('btn-settings-keep').addEventListener('click', keepEditing);
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) leave();
  });
  // Capturing: runs before dialogs and menus close themselves, so one press closes only what is on top.
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || ev.isComposing || modal.hidden) return;
    if (document.querySelector('.modal-backdrop:not([hidden], #settings-modal), .ctx-paste-menu')) return;
    if (confirmBar.hidden) leave();
    else keepEditing();
  }, true);

  btnSave.addEventListener('click', async () => {
    if (!isDirty()) {
      close();
      return;
    }
    errorEl.hidden = true;
    confirmBar.hidden = true;
    dialog.inert = true;
    try {
      await onSave();
      close();
      showToast('设置已保存，用于之后的新任务', 'ok');
    } catch (err) {
      errorEl.textContent = err.message;
      errorEl.hidden = false;
    } finally {
      dialog.inert = false;
      if (!modal.hidden) btnSave.focus();
    }
  });

  return { open, showPage, holds: (el) => !modal.hidden && modal.contains(el), contains: (el) => modal.contains(el) };
}

const ENGINE_LABELS = { jav: '影视', anime: 'ACG', api: 'API' };
const DEFAULT_FILTER = { original: false, jav: true, anime: false, api: false };

/**
 * Choices on the boards are saved as soon as they are made, those in the settings dialog with 保存设置.
 * `dirty` holds the fields whose value the server does not have yet.
 */
export function initSettingsController() {
  const backendInput = byId('translation-backend');
  const localGguf = byId('local-gguf');
  const modelInput = byId('api-model');
  const btnFetchModels = byId('btn-fetch-models');
  const targetLangSel = byId('api-target-lang');
  const englishOption = targetLangSel.querySelector('option[value="English"]');
  const stylePresetSel = byId('api-style-preset');
  const workSel = byId('anime-work');
  const hymtWorkSel = byId('hymt-work');
  const activeWork = () => engine === 'anime' ? workSel : hymtWorkSel;
  const originalFilter = byId('original-filter');
  const engineButtons = [...byId('engine-segmented').children];

  const apiKeyInput = byId('api-key');
  const baseUrlInput = byId('api-base-url');
  const workersInput = byId('t-translation-max-workers');
  const styleInput = byId('api-translation-style');
  const termMaleInput = byId('api-term-male');
  const termFemaleInput = byId('api-term-female');
  const glossaryInput = byId('api-glossary');
  const filterBox = byId('filter-vocalisations');

  const proxyEnabled = byId('proxy-enabled');
  const proxyProto = byId('proxy-protocol');
  const proxyHost = byId('proxy-host');
  const proxyPort = byId('proxy-port');
  const proxyFields = [proxyEnabled, proxyProto, proxyHost, proxyPort];
  const btnProxyTest = byId('btn-proxy-test');
  const proxyResult = byId('proxy-test-result');

  const combobox = createModelCombobox(modelInput, byId('api-model-list'));
  const dirty = new Set();
  let loaded = false;
  let engine = 'jav';
  let localModels = [];
  let sakuraModels = [];
  let defaultModelFile = '';
  let works = [];
  let worksError = '';
  let englishElsewhere = false; // ACG has no English. The other modes get it back.
  let testingProxy = false;
  let beforeEditing = new Map();
  let unsavedBefore = new Set(); // A save from the boards that failed or is still running.

  const bindings = [
    { el: byId('cn-mirror-enabled'), key: 'CN_MIRROR_ENABLED', load: (d) => Boolean(d.cn_mirror_enabled) },
    { el: backendInput, key: 'TRANSLATION_BACKEND', load: (d) => d.translation_backend || 'llamacpp' },
    { el: localGguf, key: 'LOCAL_TRANSLATION_GGUF_PATH', load: (d) => d.local_gguf || '' },
    { el: modelInput, key: 'LLM_MODEL_NAME', load: (d) => d.model || '' },
    { el: targetLangSel, key: 'TARGET_LANG', load: (d) => d.target_lang || '简体中文' },
    { el: workSel, key: 'SAKURA_WORK_ID', load: (d) => d.work_id || '' },
    { el: hymtWorkSel, key: 'HYMT_WORK_ID', load: (d) => d.hymt_work_id || '' },
    { el: apiKeyInput, key: 'API_KEY', load: () => '' },
    { el: baseUrlInput, key: 'OPENAI_COMPATIBILITY_BASE_URL', load: (d) => d.base_url || 'https://openrouter.ai/api/v1' },
    { el: workersInput, key: 'TRANSLATION_MAX_WORKERS', load: (d) => String(d.max_workers || 4), send: () => getMaxWorkers() },
    { el: byId('stop-phrase-guard'), key: 'LOCAL_STOP_PHRASE_GUARD', load: (d) => d.stop_phrase_guard },
    { el: byId('spicy-fallback'), key: 'LOCAL_SPICY_FALLBACK', load: (d) => d.spicy_fallback },
    { el: styleInput, key: 'TRANSLATION_STYLE', load: (d) => d.translation_style ?? '' },
    { el: termMaleInput, key: 'TRANSLATION_TERM_MALE', load: (d) => d.term_male ?? DEFAULT_TERM_MALE },
    { el: termFemaleInput, key: 'TRANSLATION_TERM_FEMALE', load: (d) => d.term_female ?? DEFAULT_TERM_FEMALE },
    { el: glossaryInput, key: 'TRANSLATION_CUSTOM_GLOSSARY', load: (d) => formatGlossaryForTextarea(d.custom_glossary ?? '') },
    { el: filterBox, key: 'SUBTITLE_FILTER_VOCALISATIONS', load: (d) => Boolean(d.filter_vocalisations) },
    { el: byId('strip-punctuation'), key: 'SUBTITLE_STRIP_PUNCTUATION', load: (d) => Boolean(d.strip_punctuation) },
  ];

  const read = (el) => (el.type === 'checkbox' ? el.checked : el.value);
  function write(el, value) {
    if (el.type === 'checkbox') el.checked = value;
    else el.value = value;
  }
  function change(el, value) {
    write(el, value);
    dirty.add(el);
  }

  /** Changed since the dialog was opened. A choice on a board that is still being saved is not. */
  const isDraft = (el) => dirty.has(el) && dialog.holds(el) && read(el) !== beforeEditing.get(el);

  function getMaxWorkers() {
    return Math.max(1, Math.min(64, Number(workersInput.value || 4)));
  }

  const output = initOutputControls(() => {
    useFilterOfMode();
    syncUi();
    autosave();
  });

  const dialog = initSettingsDialog({
    isPageShown(name) {
      const { hasVideo, hasSubtitles } = output.sources();
      const translating = !output.isOriginal();
      return { engine: translating, asr: hasVideo, subtitle: hasSubtitles, works: translating && engine !== 'api' }[name] ?? true;
    },
    isDirty: () => [...dirty].some(isDraft),
    onOpen() {
      beforeEditing = new Map([...bindings.map((b) => b.el), ...proxyFields].filter(dialog.contains).map((el) => [el, read(el)]));
      unsavedBefore = new Set(dirty);
      apiKeyInput.type = 'password';
      clearProxyTestFeedback();
      syncUi();
    },
    onDiscard() {
      for (const [el, value] of beforeEditing) {
        write(el, value);
        if (!unsavedBefore.has(el)) dirty.delete(el);
      }
      syncUi();
      autosave();
    },
    async onSave() {
      if (dirty.has(proxyEnabled) && proxyEnabled.checked && !hasProxyEndpoint()) {
        dialog.showPage('proxy');
        throw new Error('启用代理前请填写主机与端口');
      }
      await flush(() => [...dirty]);
      rememberFilter();
    },
  });

  // --- Saving ---

  async function save(els) {
    const sent = els.map((el) => [el, read(el)]);
    const payload = {};
    for (const b of bindings) {
      if (els.includes(b.el)) payload[b.key] = b.send ? b.send() : typeof read(b.el) === 'string' ? read(b.el).trim() : read(b.el);
    }
    if (els.some((el) => proxyFields.includes(el))) {
      Object.assign(payload, !proxyEnabled.checked ? { PROXY_ENABLED: false } : {
        PROXY_ENABLED: true,
        PROXY_PROTOCOL: proxyProto.value,
        PROXY_HOST: proxyHost.value.trim(),
        PROXY_PORT: proxyPort.value.trim(),
      });
    }
    const { data } = await requestJson('/api/settings', { method: 'POST', body: payload });
    // What was changed again meanwhile is still to be saved.
    for (const [el, value] of sent) if (read(el) === value) dirty.delete(el);
    applyLoadedSettings(data);
    void refreshModelRequirements(false);
  }

  let lastSave = Promise.resolve();
  /** One save after the other. Edits in the open dialog stay out until 保存设置. */
  function flush(pick = () => [...dirty].filter((el) => !isDraft(el))) {
    lastSave = lastSave.catch(() => {}).then(() => {
      const els = pick();
      return els.length ? save(els) : undefined;
    });
    return lastSave;
  }

  function autosave() {
    if (loaded) flush().catch((err) => showToast(err.message, 'error'));
  }

  // --- Modes ---

  const filterKey = () => (output.isOriginal() ? 'original' : engine);

  /** The server knows one filter setting. Every mode has its own, which is put there while the mode is selected. */
  function useFilterOfMode() {
    const wanted = prefs.filter?.[filterKey()] ?? DEFAULT_FILTER[filterKey()];
    if (loaded && filterBox.checked !== wanted) change(filterBox, wanted);
  }

  function rememberFilter() {
    savePrefs({ filter: { ...prefs.filter, [filterKey()]: filterBox.checked } });
  }

  function modelsOf(name) {
    if (name === 'anime') return sakuraModels;
    return ['', ...localModels.filter((path) => name === 'api' || !sakuraModels.includes(path))];
  }

  function showModels(selected) {
    setOptions(localGguf, modelsOf(engine).map(
      (path) => new Option(path ? path.split(/[\\/]/).pop() : defaultModelFile || '默认模型', path)
    ));
    localGguf.value = selected;
  }

  function keepLanguageUsable() {
    if (engine === 'anime' && !isChineseTargetLang(targetLangSel.value)) {
      englishElsewhere = true;
      change(targetLangSel, '简体中文');
      showToast('Sakura 仅支持日译中，已临时改为简体中文', 'info');
    } else if (engine !== 'anime' && englishElsewhere) {
      englishElsewhere = false;
      change(targetLangSel, 'English');
    }
  }

  function setEngine(next) {
    if (next === engine) return;
    if (engine !== 'api') savePrefs({ models: { ...prefs.models, [engine]: localGguf.value } });
    engine = next;
    change(backendInput, next === 'api' ? 'openai' : 'llamacpp');
    if (next !== 'api') {
      const models = modelsOf(next);
      showModels([prefs.models?.[next], localGguf.value, models[0]].find((path) => models.includes(path)));
      dirty.add(localGguf);
    }
    keepLanguageUsable();
    useFilterOfMode();
    syncUi();
    autosave();
  }

  // --- Showing ---

  function renderWorks(data) {
    works = data.works || [];
    worksError = data.works_error || '';
    for (const [sel, id] of [[workSel, data.work_id], [hymtWorkSel, data.hymt_work_id]]) {
      const keep = dirty.has(sel) ? sel.value : id || '';
      setOptions(sel, [new Option('不使用作品词表', '')]);
      for (const w of works) sel.add(new Option(`${w.name}（${w.count} 条）`, w.id));
      if (keep && !works.some((w) => w.id === keep)) sel.add(new Option('（找不到所选作品）', keep));
      sel.value = keep;
    }
    for (const id of ['btn-manage-works', 'btn-settings-works', 'btn-open-works']) byId(id).disabled = Boolean(worksError);
  }

  function syncWorkNotes() {
    const selected = activeWork().value;
    const picked = works.find((w) => w.id === selected);
    const usable = isChineseTargetLang(targetLangSel.value);
    hymtWorkSel.disabled = !usable;
    const problem = !usable
      ? '作品词表是中文译名，只用于中文译文。当前目标语言不使用，已选作品会保留。'
      : worksError || (selected && !picked ? '所选作品已不存在，请重新选择。' : '');
    byId('work-warning').textContent = problem;
    byId('work-warning').hidden = !problem || engine === 'api' || (!usable && !selected);
    byId('work-note').dataset.tone = problem ? 'warn' : '';
    byId('work-note').textContent =
      problem || `新任务${picked ? `使用「${picked.name}」的 ${picked.count} 条术语` : '不使用作品词表'}，已入队的任务不变。`;
  }

  function syncStyleUi() {
    const isZh = isChineseTargetLang(targetLangSel.value);
    const preset = resolveStylePreset(styleInput.value);
    const termsCustomized =
      isZh && (termMaleInput.value.trim() !== DEFAULT_TERM_MALE || termFemaleInput.value.trim() !== DEFAULT_TERM_FEMALE);
    stylePresetSel.value = preset;
    styleInput.classList.toggle('mask-text', preset !== 'natural');
    byId('translation-terms-field').hidden = !isZh;
    byId('btn-reset-style').hidden = preset === 'default' && !termsCustomized;
  }

  function hasProxyEndpoint() {
    return Boolean(proxyHost.value.trim() && proxyPort.value.trim());
  }

  function syncUi() {
    const original = output.isOriginal();
    const anime = engine === 'anime';
    const api = engine === 'api';
    for (const btn of engineButtons) {
      const active = btn.dataset.engine === engine;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
      btn.disabled = !loaded || (btn.dataset.engine === 'anime' && !sakuraModels.length);
    }
    byId('preset-anime').title = sakuraModels.length ? '' : '请将 Sakura-14B-Qwen3 v2 GGUF 放入 models/local 后刷新。';
    byId('btn-open-translation').hidden = original;
    byId('btn-manage-works').hidden = original || api;
    byId('engine-short').hidden = original;
    byId('engine-short').textContent = PROFILE_LABELS[engine];
    byId('translate-rows').hidden = original;
    byId('original-rows').hidden = !original;
    byId('local-model-field').hidden = api;
    byId('api-model-field').hidden = !api;
    byId('work-field').hidden = api;
    workSel.hidden = !anime;
    hymtWorkSel.hidden = anime;
    byId('work-label').htmlFor = activeWork().id;
    byId('translation-style-field').hidden = anime;
    byId('btn-open-subtitle').hidden = !output.sources().hasSubtitles;
    englishOption.disabled = anime;
    originalFilter.checked = filterBox.checked;
    const { hasVideo } = output.sources();
    byId('asr-rows').hidden = !hasVideo;
    byId('asr-pass').hidden = hasVideo;
    // What a folded board says.
    byId('brief-asr').textContent = !hasVideo ? '全是文本，跳过' : filterBox.checked ? '过滤密集语气词' : '保留语气词';
    byId('brief-tr').textContent = original
      ? '只要原文，跳过'
      : [PROFILE_LABELS[engine], targetLangSel.value, !api && works.find((w) => w.id === activeWork().value)?.name].filter(Boolean).join('，');
    output.preview(targetLangSel.value);
    byId('brief-out').textContent = `${output.modeLabel()}，${output.destLabel()}`;

    const model = api ? modelInput.value.trim() || '未选择模型' : localGguf.selectedOptions[0]?.textContent;
    byId('engine-summary').textContent = `${ENGINE_LABELS[engine]} · ${model} → ${targetLangSel.value}`;
    byId('settings-context').textContent = original ? '仅原文' : `${ENGINE_LABELS[engine]} · ${output.modeLabel()}`;
    byId('settings-state').textContent = [...dirty].some(isDraft) ? '有未保存的修改' : '队列中的任务保持原设置';
    byId('anime-note').hidden = !anime;
    byId('openai-backend-fields').hidden = !api;
    byId('wording-fields').hidden = anime;
    byId('local-guards').hidden = engine !== 'jav' || !isChineseTargetLang(targetLangSel.value);
    byId('btn-jav-candidates').hidden = engine !== 'jav' || targetLangSel.value !== '简体中文';
    byId('ass-style-note').hidden = !output.toSrt() || !output.sources().formats.some((ext) => ['ass', 'ssa'].includes(ext));
    byId('anime-missing-note').hidden = !loaded || sakuraModels.length > 0;

    for (const el of proxyFields) el.disabled = testingProxy;
    btnProxyTest.disabled = testingProxy || !hasProxyEndpoint();
    const proxyFieldsDirty = proxyFields.some((el) => dirty.has(el));
    if (proxyFieldsDirty && !proxyResult.textContent) proxyResult.textContent = '代理设置尚未保存';
    const info = inspectGlossaryText(glossaryInput.value);
    const hint = byId('glossary-status-hint');
    hint.textContent = info.invalidLines.length
      ? '请检查术语表第 ' + info.invalidLines.join('、') + ' 行'
      : info.count ? '已识别 ' + info.count + ' 条映射' : '';
    hint.classList.toggle('is-warn', info.invalidLines.length > 0);
    syncStyleUi();
    syncWorkNotes();
  }

  function applyLoadedSettings(data) {
    renderWorks(data);
    localModels = [...new Set([...(data.local_models || []), ...(data.local_gguf ? [data.local_gguf] : [])])];
    sakuraModels = data.sakura_models || [];
    defaultModelFile = data.default_model_file || '';
    if (!dirty.has(backendInput) && !dirty.has(localGguf)) {
      engine = data.translation_backend === 'openai' ? 'api' : sakuraModels.includes(data.local_gguf) ? 'anime' : 'jav';
    }
    showModels(localGguf.value);
    for (const b of bindings) if (!dirty.has(b.el)) write(b.el, b.load(data));
    byId('api-key-preview').textContent = data.has_api_key ? `当前已保存密钥：${data.api_key_preview}` : '尚未保存密钥';
    modelInput.disabled = !data.has_api_key && !data.model;
    modelInput.placeholder = data.has_api_key ? '点右侧获取' : '先填写 API Key';

    if (!testingProxy && !proxyFields.some((el) => dirty.has(el))) {
      proxyProto.value = data.proxy_protocol || 'http';
      if (data.proxy_host) proxyHost.value = data.proxy_host;
      if (data.proxy_port) proxyPort.value = data.proxy_port;
      proxyEnabled.checked = Boolean(data.proxy_enabled);
    }
    loaded = true;
    syncUi();
  }

  // --- Boards ---

  byId('engine-segmented').addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (btn) setEngine(btn.dataset.engine);
  });
  modelInput.addEventListener('input', () => dirty.add(modelInput));
  for (const el of [localGguf, modelInput, targetLangSel, workSel, hymtWorkSel]) {
    el.addEventListener('change', () => {
      dirty.add(el);
      if (el === targetLangSel) englishElsewhere = false;
      syncUi();
      autosave();
    });
  }
  originalFilter.addEventListener('change', () => {
    change(filterBox, originalFilter.checked);
    rememberFilter();
    syncUi();
    autosave();
  });
  stylePresetSel.addEventListener('change', () => {
    const choice = stylePresetSel.value;
    if (choice === 'custom') {
      dialog.open('engine', stylePresetSel);
      styleInput.focus();
      return;
    }
    change(styleInput, { natural: NATURAL_STYLE_PROMPT, spicy: SPICY_STYLE_PROMPT }[choice] || '');
    syncUi();
    autosave();
  });
  for (const [id, page] of [['btn-open-settings', ''], ['btn-open-translation', 'engine'], ['btn-open-subtitle', 'subtitle']]) {
    byId(id).addEventListener('click', () => dialog.open(page, byId(id)));
  }

  btnFetchModels.addEventListener('click', async () => {
    btnFetchModels.disabled = true;
    try {
      await flush();
      const q = encodeURIComponent(baseUrlInput.value.trim());
      const { data } = await requestJson(`/api/models?base_url=${q}`, { noCoalesce: true });
      const models = data.models || [];
      combobox.setOptions(models);
      modelInput.disabled = false;
      modelInput.focus();
      showToast(`已获取 ${models.length} 个可用模型`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnFetchModels.disabled = false;
    }
  });

  // --- Dialog ---

  for (const el of [...bindings.map((b) => b.el), ...proxyFields].filter(dialog.contains)) {
    el.addEventListener('input', () => {
      dirty.add(el);
      if (proxyFields.includes(el)) clearProxyTestFeedback();
      syncUi();
    });
  }

  byId('btn-reset-style').addEventListener('click', () => {
    change(styleInput, '');
    if (isChineseTargetLang(targetLangSel.value)) {
      change(termMaleInput, DEFAULT_TERM_MALE);
      change(termFemaleInput, DEFAULT_TERM_FEMALE);
    }
    syncUi();
  });

  byId('btn-show-key').addEventListener('click', () => {
    apiKeyInput.type = apiKeyInput.type === 'password' ? 'text' : 'password';
  });

  const review = initReviewDialog();
  const workDialog = initWorkDialog({
    review,
    sidebarSel: activeWork,
    canDraft: () => engine === 'anime',
    listWorks: () => works,
    async reloadSettings() {
      applyLoadedSettings((await requestJson('/api/settings', { noCoalesce: true })).data);
    },
    flushSettings: flush,
  });
  byId('btn-manage-works').addEventListener('click', () => workDialog.open());
  byId('btn-settings-works').addEventListener('click', () => workDialog.open());
  byId('btn-open-works').addEventListener('click', () => workDialog.open());

  byId('btn-jav-candidates').addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/jav-candidates', { method: 'POST', body: { glossary: glossaryInput.value } });
      const picked = await review.open({
        title: '影视通用译法候选',
        note: '从以往误译记录里挑出的少量说法。启用后，同批其他台词的译文也可能跟着变，整体是否更好没有定论，所以默认不用。勾选后追加到你的自定义术语表末尾，你已有的译法不会改动。',
        confirmLabel: '追加到术语表',
        withNotes: false,
        items: data.rows.map((r) => ({
          ...r,
          locked: Boolean(r.current),
          suggested: !r.current,
          detail: r.current ? [`已有你的译法：${r.current}`] : [r.reason, `风险：${r.risk}`],
        })),
      });
      if (!picked) return;
      change(glossaryInput, [
        formatGlossaryForTextarea(glossaryInput.value),
        ...picked.map((r) => `${r.source}->${r.target}`),
      ].filter(Boolean).join('\n'));
      syncUi();
      showToast(`已追加 ${picked.length} 条，点「保存设置」后生效`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  function clearProxyTestFeedback() {
    proxyResult.textContent = '';
    proxyResult.className = 'test-feedback';
  }

  btnProxyTest.addEventListener('click', async () => {
    testingProxy = true;
    clearProxyTestFeedback();
    proxyResult.textContent = '正在测试...';
    syncUi();
    const tested = { protocol: proxyProto.value, host: proxyHost.value.trim(), port: proxyPort.value.trim() };
    try {
      const { data } = await requestJson('/api/proxy/test', { method: 'POST', body: tested });
      let message = data.message;
      if (data.ok) {
        for (const el of proxyFields) dirty.add(el);
        proxyEnabled.checked = true;
        // The server stores a proxy that worked. Then there is nothing left to save or to take back.
        const { data: now } = await requestJson('/api/settings', { noCoalesce: true });
        if (now.proxy_enabled && now.proxy_protocol === tested.protocol && now.proxy_host === tested.host && now.proxy_port === tested.port) {
          for (const el of proxyFields) {
            dirty.delete(el);
            beforeEditing.set(el, read(el));
          }
          message += '，已保存并启用';
        }
      }
      proxyResult.textContent = message;
      proxyResult.className = `test-feedback ${data.ok ? 'ok' : 'err'}`;
    } catch (err) {
      proxyResult.textContent = err.message;
      proxyResult.className = 'test-feedback err';
    } finally {
      testingProxy = false;
      syncUi();
    }
  });

  return {
    async loadInitial() {
      loadPrefs();
      output.restore();
      const { data } = await requestJson('/api/settings');
      applyLoadedSettings(data);
      rememberFilter();
      keepLanguageUsable();
      syncUi();
      autosave();
      void refreshModelRequirements(true);
    },
    flushIfDirty: () => flush(),
    getMaxWorkers,
    setSources: output.setSources,
    readOutput: output.read,
  };
}
