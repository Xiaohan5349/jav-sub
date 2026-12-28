// Sidebar proxy settings, translation backend settings, model readiness, and local UI memory.

import { byId, createModelCombobox, showToast } from './dom.js';
import { requestJson } from './api.js';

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

export function syncSegmentedModeUi(modeValue) {
  const seg = byId('mode-segmented');
  if (!seg || typeof seg.querySelectorAll !== 'function') return;
  for (const btn of seg.querySelectorAll('.seg-btn')) {
    const active = btn.dataset.mode === modeValue;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  }
}

export function syncSubtitleModeLabels(targetLang) {
  const modeSelect = byId('r-mode');
  if (!modeSelect) return;
  const lang = (targetLang || '简体中文').trim() || '简体中文';
  const optZh = modeSelect.querySelector('option[value="zh"]');
  const optBi = modeSelect.querySelector('option[value="bilingual"]');
  if (optZh) optZh.textContent = lang;
  if (optBi) optBi.textContent = `双语（日文 + ${lang}）`;
  const seg = byId('mode-segmented');
  if (seg && typeof seg.querySelector === 'function') {
    const segZh = seg.querySelector('[data-mode="zh"]');
    if (segZh) segZh.textContent = lang;
  }
}

export function loadFormPreferences() {
  try {
    const raw = localStorage.getItem(UI_MEMORY_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    if (modeEl && ['zh', 'bilingual', 'ja_only'].includes(prefs.mode)) {
      modeEl.value = prefs.mode;
      syncSegmentedModeUi(prefs.mode);
    }
    if (outDirEl && typeof prefs.outputDir === 'string') {
      outDirEl.value = prefs.outputDir;
    }
  } catch {
    // Ignore storage access errors
  }
}

export function saveFormPreferences() {
  try {
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    localStorage.setItem(
      UI_MEMORY_KEY,
      JSON.stringify({
        mode: modeEl ? modeEl.value : 'zh',
        outputDir: outDirEl ? outDirEl.value.trim() : '',
      })
    );
  } catch {
    // Ignore storage access errors
  }
}

let readinessHasWarnings = false;
let latestSidebarModelUpdate = null;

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

  panel.hidden = !readinessHasWarnings && !showModel;
}

/**
 * The notice card can come, change or go at any moment, even while the mouse button is down, and the file tile gives up
 * spare height for it. Call this before the change: under a pointer the sidebar keeps its layout until the pointer
 * leaves. A card that is there keeps its place and height, one that was not there yet appears below all others.
 */
function keepSidebarStill() {
  const sidebar = document.querySelector('.sidebar-scroll');
  if (!sidebar.matches(':hover') || sidebar.classList.contains('is-held')) return;
  const files = byId('section-source');
  files.style.minHeight = `${files.getBoundingClientRect().height}px`;
  sidebar.classList.add('is-held');
  const notice = byId('panel-model-requirements');
  sidebar.classList.add(notice.hidden ? 'has-late-notice' : 'has-fixed-notice');
  if (!notice.hidden) notice.style.height = `${notice.getBoundingClientRect().height}px`;
  sidebar.addEventListener(
    'pointerleave',
    () => {
      files.style.minHeight = '';
      notice.style.height = '';
      sidebar.classList.remove('is-held', 'has-late-notice', 'has-fixed-notice');
    },
    { once: true }
  );
}

export function syncModelUpdatePanel(modelUpdateState) {
  keepSidebarStill();
  latestSidebarModelUpdate = modelUpdateState || null;
  updateReadinessPanelVisibility();
}

export async function refreshModelRequirements(probeCuda = false) {
  const panel = byId('panel-model-requirements');
  const notice = byId('model-requirements-notice');
  if (!panel || !notice) return;
  try {
    const { data } = await requestJson(`/api/model-requirements?probe_cuda=${probeCuda ? 'true' : 'false'}`);
    const missing = (data.items || []).filter((it) => !it.ready);
    const cudaWarn = (data.cuda && data.cuda.warning) || '';
    keepSidebarStill();
    notice.textContent = '';
    if (cudaWarn) {
      const warnDiv = document.createElement('div');
      warnDiv.className = 'readiness-warn';
      warnDiv.textContent = cudaWarn;
      notice.appendChild(warnDiv);
    }
    if (missing.length) {
      const infoDiv = document.createElement('div');
      const labels = missing.map((m) => `${m.label} (${m.size_hint})`).join('、');
      infoDiv.textContent = missing.some(m => m.manual)
        ? '缺少组件，请检查指定的本地模型文件：' + labels
        : data.auto_download
        ? `首次运行相应阶段时将自动下载：${labels}`
        : `缺少本地组件（已关闭自动下载）：${labels}`;
      notice.appendChild(infoDiv);
    }
    readinessHasWarnings = Boolean(missing.length || cudaWarn);
    if (data.asr_model_update) {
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

function initWorkDialog({ review, sidebarSel, listWorks, reloadSettings, flushSettings }) {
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
    workSel.replaceChildren(...listWorks().map((w) => new Option(w.name, w.id)));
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
      async draft(sources) {
        await flushSettings(); // The server drafts with the saved model choice.
        const { data: drafted } = await requestJson('/api/term-candidates/draft-names', { method: 'POST', body: { sources } });
        return drafted.names;
      },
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
      if (isNew && !sidebarSel.value) {
        sidebarSel.value = data.id;
        sidebarSel.dispatchEvent(new Event('change'));
      }
      return `已保存，共 ${data.count} 条术语`;
    })
  );

  btnDelete.addEventListener('click', async () => {
    if (!(await ask(`删除「${saved.name}」和里面的 ${saved.count} 条术语？已入队的任务不受影响。`, '删除'))) return;
    await run(async () => {
      await requestJson(`/api/works/${saved.id}?revision=${saved.revision}`, { method: 'DELETE' });
      if (sidebarSel.value === saved.id) sidebarSel.value = '';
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
      jobSel.replaceChildren(...done.map((j) => new Option(j.video_name, j.id)));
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
      const current = works.find((w) => w.id === sidebarSel.value) || works[0];
      extractPanel.hidden = true;
      btnExtract.setAttribute('aria-expanded', 'false');
      show(blankWork());
      modal.hidden = false;
      await run(() => load(current?.id));
      if (!saved.id) nameEl.focus();
    },
  };
}

/** All settings open over the job lists, from the translation tile or from the proxy entry. */
function initSettingsPanel() {
  const panel = byId('panel-translation');
  const openers = [byId('btn-open-translation'), byId('btn-open-proxy')];
  let opener = openers[0];

  function setOpen(open) {
    panel.hidden = !open;
    for (const btn of openers) btn.setAttribute('aria-expanded', String(open));
  }
  function close() {
    setOpen(false);
    opener.focus();
  }

  openers[0].addEventListener('click', () => {
    if (!panel.hidden) {
      close();
      return;
    }
    [opener] = openers;
    setOpen(true);
    panel.querySelector('.settings-body').scrollTop = 0;
    byId('btn-close-translation').focus();
  });
  openers[1].addEventListener('click', () => {
    if (panel.hidden) [, opener] = openers;
    setOpen(true);
    byId('panel-proxy').scrollIntoView({ block: 'nearest' });
    byId('proxy-enabled').focus({ preventScroll: true });
  });
  byId('btn-close-translation').addEventListener('click', close);
  // Capturing: runs before dialogs and menus close themselves, so one press closes only what is on top.
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || ev.isComposing || panel.hidden) return;
    const onTop = '.modal-backdrop:not([hidden]), .job-more-menu, .ctx-paste-menu, #api-model-list:not([hidden])';
    if (document.querySelector(onTop)) return;
    close();
  }, true);
}

export function initSettingsController() {
  initSettingsPanel();
  const backendSel = byId('translation-backend');
  const openaiBox = byId('openai-backend-fields');
  const llamaBox = byId('llamacpp-backend-fields');
  const apiKeyInput = byId('api-key');
  const btnShowKey = byId('btn-show-key');
  const apiKeyPreview = byId('api-key-preview');
  const baseUrlInput = byId('api-base-url');
  const modelInput = byId('api-model');
  const modelList = byId('api-model-list');
  const modelPreview = byId('api-model-preview');
  const btnFetchModels = byId('btn-fetch-models');
  const workersInput = byId('t-translation-max-workers');
  const targetLangSel = byId('api-target-lang');
  const stylePresetSel = byId('api-style-preset');
  const btnToggleStyleTune = byId('btn-toggle-style-tune');
  const styleTuneDot = byId('style-tune-dot');
  const tunePanel = byId('translation-tune-panel');
  const styleInput = byId('api-translation-style');
  const btnResetStyle = byId('btn-reset-style');
  const termsField = byId('translation-terms-field');
  const termMaleInput = byId('api-term-male');
  const termFemaleInput = byId('api-term-female');
  const glossaryInput = byId('api-glossary');
  const btnSave = byId('btn-save-translation');
  const btnSaveQuick = byId('btn-save-quick');
  const translationSummaryTag = byId('translation-summary-tag');
  const modeSel = byId('r-mode');
  const filterVocCheckbox = byId('filter-vocalisations');
  const stripPunctCheckbox = byId('strip-punctuation');

  const proxyEnabled = byId('proxy-enabled');
  const proxyProto = byId('proxy-protocol');
  const proxyHost = byId('proxy-host');
  const proxyPort = byId('proxy-port');
  const proxyTag = byId('proxy-status-tag');
  const btnProxyTest = byId('btn-proxy-test');
  const proxyResult = byId('proxy-test-result');

  const combobox = createModelCombobox(modelInput, modelList);
  let dirtyFields = new Set();
  let testingProxy = false;
  let savingFilterVoc = false;
  let savingStripPunct = false;
  let tuneAutoOpened = false;

  function syncBackendVisibility() {
    const isApi = backendSel.value === 'openai';
    openaiBox.hidden = !isApi;
    llamaBox.hidden = isApi;
    byId('local-presets').hidden = isApi;
    syncTranslationSummary();
  }

  function syncDirtyUi() {
    const hasDirty = dirtyFields.size > 0;
    btnSave.classList.toggle('btn-save-dirty', hasDirty);
    btnSave.textContent = hasDirty ? '保存翻译设置（未保存）' : '保存翻译设置';
    btnSaveQuick.hidden = !hasDirty;
    syncWorkNote();
    syncTranslationSummary();
  }

  function renderWorks(data) {
    works = data.works || [];
    worksError = data.works_error || '';
    const keep = dirtyFields.has(workSel.id) ? workSel.value : data.work_id || '';
    workSel.replaceChildren(new Option('不使用词表', ''));
    for (const w of works) workSel.add(new Option(`${w.name}（${w.count} 条）`, w.id));
    if (keep && !works.some((w) => w.id === keep)) workSel.add(new Option('（找不到所选作品）', keep));
    workSel.value = keep;
    btnManageWorks.disabled = Boolean(worksError);
  }

  function syncWorkNote() {
    const picked = works.find((w) => w.id === workSel.value);
    const unsaved = [workSel, localGguf, backendSel].some((node) => dirtyFields.has(node.id));
    const note = byId('work-note');
    note.dataset.tone = worksError || unsaved || (workSel.value && !picked) ? 'warn' : '';
    note.textContent = worksError
      ? worksError
      : workSel.value && !picked
        ? '所选作品已不存在，请重新选择。'
        : unsaved
          ? '未保存。点「保存翻译设置」或直接开始任务，就会用于新任务。'
          : `已保存。新任务${picked ? `使用「${picked.name}」的 ${picked.count} 条术语` : '不带术语'}，已入队的任务不变。`;
  }

  /** The short list under the mode buttons: what a new task would use. */
  function syncSummaryList(filterOn, stripOn) {
    const work = works.find((w) => w.id === workSel.value);
    const terms = formatGlossaryForTextarea(glossaryInput.value).split('\n').filter((line) => line.trim()).length;
    const jaOnly = modeSel.value === 'ja_only';
    const [label, value] = backendSel.value === 'openai'
      ? ['翻译引擎', modelInput.value.trim() ? `API · ${modelInput.value.trim()}` : 'API 服务']
      : sakuraModels.includes(localGguf.value)
        ? ['词表', work ? `${work.name}（${work.count} 条）` : '不使用词表']
        : ['自定义术语', terms ? `${terms} 条` : '无'];
    byId('summary-engine-label').textContent = label;
    byId('summary-engine').textContent = value;
    byId('summary-engine').title = value;
    byId('summary-target').textContent = `${jaOnly ? '仅日文，不翻译' : targetLangSel.value}${stripOn ? '，去标点' : ''}`;
    byId('summary-filter').textContent = filterOn ? '开' : '关';
  }

  function syncTranslationSummary() {
    if (!translationSummaryTag) return;
    const filterOn = Boolean(filterVocCheckbox && filterVocCheckbox.checked);
    const stripOn = Boolean(stripPunctCheckbox && stripPunctCheckbox.checked);
    syncSummaryList(filterOn, stripOn);
    const flags = [];
    if (filterOn) flags.push('过滤');
    if (stripOn) flags.push('去标点');
    const suffix = flags.length ? ` · ${flags.join(' · ')}` : '';
    if (modeSel && modeSel.value === 'ja_only') {
      translationSummaryTag.textContent = flags.length ? `仅日文${suffix}` : '仅日文 · 已跳过';
      translationSummaryTag.dataset.on = flags.length ? 'on' : 'off';
      return;
    }
    const work = works.find((w) => w.id === workSel.value);
    const workLabel = work ? ` · ${work.name.length > 10 ? `${work.name.slice(0, 9)}…` : work.name}` : '';
    const engineLabel = backendSel.value === 'openai' ? 'API'
      : sakuraModels.includes(localGguf.value) ? `ACG${workLabel}`
      : !localGguf.value ? '影视' : /q8/i.test(localGguf.value) ? '本地 Q8' : '本地';
    const langMap = { '简体中文': '简中', '繁體中文': '繁中', English: 'EN' };
    const langShort = langMap[targetLangSel.value] || targetLangSel.value || '简中';
    translationSummaryTag.textContent = `${engineLabel} · ${langShort}${suffix}`;
    translationSummaryTag.dataset.on = 'on';
  }

  function updateProxyUiState() {
    const on = Boolean(proxyEnabled.checked);
    const host = proxyHost.value.trim();
    const port = proxyPort.value.trim();
    const hasEndpoint = Boolean(host && port);
    proxyTag.dataset.on = on && hasEndpoint ? 'on' : 'off';
    proxyTag.textContent = on && hasEndpoint ? `${proxyProto.value} :${port}` : '未启用';
    proxyTag.title = on && hasEndpoint ? `${proxyProto.value}://${host}:${port}` : '未启用网络代理';
    proxyProto.disabled = testingProxy;
    proxyHost.disabled = testingProxy;
    proxyPort.disabled = testingProxy;
    proxyEnabled.disabled = testingProxy;
    btnProxyTest.disabled = testingProxy || !hasEndpoint;
  }

  function clearProxyTestFeedback() {
    proxyResult.textContent = '';
    proxyResult.className = 'test-feedback';
  }

  function setTunePanelOpen(open) {
    tunePanel.hidden = !open;
    btnToggleStyleTune.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function syncStyleUi() {
    const isZh = isChineseTargetLang(targetLangSel.value);
    termsField.hidden = !isZh;
    const normStyle = normalizeStyleText(styleInput.value);
    const male = termMaleInput.value.trim();
    const female = termFemaleInput.value.trim();
    const hasGlossary = Boolean(glossaryInput.value.trim());
    const termsCustomized = isZh && (male !== DEFAULT_TERM_MALE || female !== DEFAULT_TERM_FEMALE);
    const styleCustomized = resolveStylePreset(normStyle) === 'custom';
    styleInput.classList.toggle('mask-text', resolveStylePreset(normStyle) !== 'natural');
    btnResetStyle.hidden = !(normStyle !== '' || termsCustomized);
    styleTuneDot.hidden = !(styleCustomized || termsCustomized || hasGlossary);
  }

  const localGguf = byId('local-gguf');
  const workSel = byId('anime-work');
  const btnManageWorks = byId('btn-manage-works');
  let works = [];
  let worksError = '';
  const javBtn = byId('preset-jav');
  const animeBtn = byId('preset-anime');
  const englishOption = targetLangSel.querySelector('option[value="English"]');
  let sakuraModels = [];

  function syncLocalPreset() {
    const anime = backendSel.value === 'llamacpp' && sakuraModels.includes(localGguf.value);
    for (const [button, active] of [[javBtn, !localGguf.value], [animeBtn, anime]]) {
      button.setAttribute('aria-pressed', String(active));
      button.classList.toggle('btn-primary', active);
      button.classList.toggle('btn-secondary', !active);
    }
    animeBtn.disabled = !sakuraModels.length;
    animeBtn.title = sakuraModels.length ? '' : '请将 Sakura-14B-Qwen3 v2 GGUF 放入 models/local 后刷新。';
    byId('preset-note').textContent = anime
      ? 'ACG 模式默认不过滤语气词。Sakura 仅支持日译中，使用模型自带风格；影视模式的风格、术语和保护在这里不起作用。'
      : !sakuraModels.length ? '请将 Sakura-14B-Qwen3 v2 GGUF 放入 models/local 后刷新。'
      : localGguf.value ? '当前使用手动选择的模型。' : '影视模式默认过滤密集语气词，沿用已保存的术语和风格。';
    byId('translation-style-field').hidden = anime;
    byId('work-field').hidden = !anime;
    byId('local-guards').hidden = backendSel.value !== 'llamacpp' || anime || !isChineseTargetLang(targetLangSel.value);
    byId('btn-jav-candidates').hidden = backendSel.value !== 'llamacpp' || anime || targetLangSel.value !== '简体中文';
    if (anime) setTunePanelOpen(false);
    englishOption.disabled = anime;
    if (anime && !isChineseTargetLang(targetLangSel.value)) {
      targetLangSel.value = '简体中文';
      targetLangSel.dispatchEvent(new Event('change'));
    }
    syncTranslationSummary();
  }

  function pickLocalModel(path) {
    localGguf.value = path;
    localGguf.dispatchEvent(new Event('change'));
  }

  javBtn.addEventListener('click', () => pickLocalModel(''));
  animeBtn.addEventListener('click', () => pickLocalModel(sakuraModels[0]));
  localGguf.addEventListener('change', () => {
    if (!localGguf.value || sakuraModels.includes(localGguf.value)) {
      filterVocCheckbox.checked = !localGguf.value;
      dirtyFields.add(filterVocCheckbox.id);
    }
    syncLocalPreset();
  });
  backendSel.addEventListener('change', syncLocalPreset);

  const translationBindings = [
    { el: byId('stop-phrase-guard'), key: 'LOCAL_STOP_PHRASE_GUARD', load: d => d.stop_phrase_guard, read: el => el.checked },
    { el: byId('spicy-fallback'), key: 'LOCAL_SPICY_FALLBACK', load: d => d.spicy_fallback, read: el => el.checked },
    { el: localGguf, key: 'LOCAL_TRANSLATION_GGUF_PATH', load: (d) => {
      const selected = d.local_gguf || '';
      const files = new Set(d.local_models || []);
      if (selected) files.add(selected);
      sakuraModels = d.sakura_models || [];
      javBtn.disabled = false;
      localGguf.replaceChildren(new Option(d.default_model_file || '默认模型', ''));
      for (const path of files) localGguf.add(new Option(path.split(/[\\/]/).pop(), path));
      return selected;
    } },
    { el: workSel, key: 'SAKURA_WORK_ID', load: (d) => d.work_id || '' },
    { el: backendSel, key: 'TRANSLATION_BACKEND', load: (d) => d.translation_backend || 'llamacpp', read: (el) => el.value, afterLoad: syncBackendVisibility },
    { el: baseUrlInput, key: 'OPENAI_COMPATIBILITY_BASE_URL', load: (d) => d.base_url || 'https://openrouter.ai/api/v1' },
    { el: modelInput, key: 'LLM_MODEL_NAME', load: (d) => d.model || '', afterLoad: (d) => { modelInput.disabled = !d.has_api_key && !d.model; } },
    { el: workersInput, key: 'TRANSLATION_MAX_WORKERS', load: (d) => String(d.max_workers || 4), read: (el) => Math.max(1, Math.min(64, Number(el.value || 4))) },
    { el: targetLangSel, key: 'TARGET_LANG', load: (d) => d.target_lang || '简体中文', read: (el) => el.value, afterLoad: () => syncSubtitleModeLabels(targetLangSel.value) },
    { el: styleInput, key: 'TRANSLATION_STYLE', load: (d) => d.translation_style ?? '', afterLoad: () => { stylePresetSel.value = resolveStylePreset(styleInput.value); }, styleField: true },
    { el: termMaleInput, key: 'TRANSLATION_TERM_MALE', load: (d) => d.term_male ?? DEFAULT_TERM_MALE, styleField: true },
    { el: termFemaleInput, key: 'TRANSLATION_TERM_FEMALE', load: (d) => d.term_female ?? DEFAULT_TERM_FEMALE, styleField: true },
    { el: glossaryInput, key: 'TRANSLATION_CUSTOM_GLOSSARY', load: (d) => formatGlossaryForTextarea(d.custom_glossary ?? ''), styleField: true },
  ];

  for (const b of [{ el: apiKeyInput }, ...translationBindings]) {
    const markDirty = () => {
      dirtyFields.add(b.el.id);
      syncDirtyUi();
      if (b.styleField) {
        if (b.el === styleInput) stylePresetSel.value = resolveStylePreset(styleInput.value);
        syncStyleUi();
      }
    };
    b.el.addEventListener('input', markDirty);
    b.el.addEventListener('change', markDirty);
  }

  stylePresetSel.addEventListener('change', () => {
    const choice = stylePresetSel.value;
    if (choice === 'custom') {
      if (tunePanel.hidden) {
        tuneAutoOpened = true;
        setTunePanelOpen(true);
      }
      styleInput.focus();
      syncStyleUi();
      return;
    }
    styleInput.value = choice === 'natural' ? NATURAL_STYLE_PROMPT : choice === 'spicy' ? SPICY_STYLE_PROMPT : '';
    if (tuneAutoOpened) {
      tuneAutoOpened = false;
      setTunePanelOpen(false);
    }
    dirtyFields.add('api-translation-style');
    syncStyleUi();
    syncDirtyUi();
  });

  btnToggleStyleTune.addEventListener('click', () => {
    tuneAutoOpened = false;
    setTunePanelOpen(tunePanel.hidden);
  });

  btnResetStyle.addEventListener('click', () => {
    styleInput.value = '';
    stylePresetSel.value = 'default';
    dirtyFields.add('api-translation-style');
    if (isChineseTargetLang(targetLangSel.value)) {
      termMaleInput.value = DEFAULT_TERM_MALE;
      termFemaleInput.value = DEFAULT_TERM_FEMALE;
      dirtyFields.add('api-term-male');
      dirtyFields.add('api-term-female');
    }
    syncStyleUi();
    syncDirtyUi();
  });

  const review = initReviewDialog();
  const workDialog = initWorkDialog({
    review,
    sidebarSel: workSel,
    listWorks: () => works,
    async reloadSettings() {
      applyLoadedSettings((await requestJson('/api/settings', { noCoalesce: true })).data);
    },
    flushSettings: flushIfDirty,
  });
  workSel.addEventListener('change', syncTranslationSummary);
  btnManageWorks.addEventListener('click', () => workDialog.open());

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
      glossaryInput.value = [
        formatGlossaryForTextarea(glossaryInput.value),
        ...picked.map((r) => `${r.source}->${r.target}`),
      ].filter(Boolean).join('\n');
      glossaryInput.dispatchEvent(new Event('input'));
      showToast(`已追加 ${picked.length} 条，保存翻译设置后生效`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  backendSel.addEventListener('change', syncBackendVisibility);
  targetLangSel.addEventListener('change', () => {
    syncSubtitleModeLabels(targetLangSel.value);
    syncLocalPreset();
    syncStyleUi();
  });
  if (modeSel) {
    modeSel.addEventListener('change', syncTranslationSummary);
  }

  filterVocCheckbox.addEventListener('change', async () => {
    // Keep a preset and its manual override in one settings write.
    if (dirtyFields.has(filterVocCheckbox.id)) {
      syncTranslationSummary();
      return;
    }
    const nextVal = Boolean(filterVocCheckbox.checked);
    savingFilterVoc = true;
    filterVocCheckbox.disabled = true;
    try {
      const { data } = await requestJson('/api/settings', {
        method: 'POST',
        body: { SUBTITLE_FILTER_VOCALISATIONS: nextVal },
      });
      if (!dirtyFields.has(filterVocCheckbox.id)) {
        filterVocCheckbox.checked = Boolean(data.filter_vocalisations);
      }
      syncTranslationSummary();
      showToast(
        filterVocCheckbox.checked ? '已开启语气词过滤' : '已关闭语气词过滤',
        'ok'
      );
    } catch (err) {
      if (!dirtyFields.has(filterVocCheckbox.id)) filterVocCheckbox.checked = !nextVal;
      syncTranslationSummary();
      showToast(err.message, 'error');
    } finally {
      savingFilterVoc = false;
      filterVocCheckbox.disabled = false;
    }
  });

  if (stripPunctCheckbox) {
    stripPunctCheckbox.addEventListener('change', async () => {
      const nextVal = Boolean(stripPunctCheckbox.checked);
      savingStripPunct = true;
      stripPunctCheckbox.disabled = true;
      try {
        const { data } = await requestJson('/api/settings', {
          method: 'POST',
          body: { SUBTITLE_STRIP_PUNCTUATION: nextVal },
        });
        stripPunctCheckbox.checked = Boolean(data.strip_punctuation);
        syncTranslationSummary();
        showToast(
          stripPunctCheckbox.checked ? '已开启去除标点符号' : '已关闭去除标点符号',
          'ok'
        );
      } catch (err) {
        stripPunctCheckbox.checked = !nextVal;
        syncTranslationSummary();
        showToast(err.message, 'error');
      } finally {
        savingStripPunct = false;
        stripPunctCheckbox.disabled = false;
      }
    });
  }

  btnShowKey.addEventListener('click', () => {
    apiKeyInput.type = apiKeyInput.type === 'password' ? 'text' : 'password';
  });

  for (const el of [proxyProto, proxyHost, proxyPort]) {
    el.addEventListener('input', () => {
      clearProxyTestFeedback();
      updateProxyUiState();
    });
  }

  proxyEnabled.addEventListener('change', async () => {
    clearProxyTestFeedback();
    if (proxyEnabled.checked && (!proxyHost.value.trim() || !proxyPort.value.trim())) {
      proxyEnabled.checked = false;
      updateProxyUiState();
      showToast('请先填写代理主机与端口后再开启代理开关', 'warn');
      return;
    }
    try {
      const payload = proxyEnabled.checked
        ? {
            PROXY_ENABLED: true,
            PROXY_PROTOCOL: proxyProto.value,
            PROXY_HOST: proxyHost.value.trim(),
            PROXY_PORT: proxyPort.value.trim(),
          }
        : { PROXY_ENABLED: false };
      await requestJson('/api/settings', { method: 'POST', body: payload });
      updateProxyUiState();
      showToast(proxyEnabled.checked ? '网络代理已启用' : '网络代理已关闭', 'ok');
    } catch (err) {
      proxyEnabled.checked = !proxyEnabled.checked;
      updateProxyUiState();
      showToast(err.message, 'error');
    }
  });

  btnProxyTest.addEventListener('click', async () => {
    testingProxy = true;
    clearProxyTestFeedback();
    proxyResult.textContent = '正在测试...';
    updateProxyUiState();
    try {
      const { data } = await requestJson('/api/proxy/test', {
        method: 'POST',
        body: {
          protocol: proxyProto.value,
          host: proxyHost.value.trim(),
          port: proxyPort.value.trim(),
        },
      });
      if (data.ok) {
        proxyEnabled.checked = true;
      }
      proxyResult.textContent = data.message;
      proxyResult.className = `test-feedback ${data.ok ? 'ok' : 'err'}`;
    } catch (err) {
      proxyResult.textContent = err.message;
      proxyResult.className = 'test-feedback err';
    } finally {
      testingProxy = false;
      updateProxyUiState();
    }
  });

  btnFetchModels.addEventListener('click', async () => {
    btnFetchModels.disabled = true;
    try {
      if (apiKeyInput.value.trim() || dirtyFields.has('api-base-url')) {
        await saveTranslationSettings(false);
      }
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

  async function saveTranslationSettings(notify = true) {
    const payload = {};
    if (dirtyFields.has(filterVocCheckbox.id)) {
      payload.SUBTITLE_FILTER_VOCALISATIONS = filterVocCheckbox.checked;
    }
    for (const b of translationBindings) {
      payload[b.key] = b.read ? b.read(b.el) : b.el.value.trim();
    }
    if (apiKeyInput.value.trim()) {
      payload.API_KEY = apiKeyInput.value.trim();
    }
    const { data } = await requestJson('/api/settings', { method: 'POST', body: payload });
    dirtyFields.clear();
    syncDirtyUi();
    apiKeyInput.value = '';
    applyLoadedSettings(data);
    await refreshModelRequirements(false);
    if (notify) showToast('翻译设置已保存', 'ok');
  }

  btnSaveQuick.addEventListener('click', () => btnSave.click());
  btnSave.addEventListener('click', async () => {
    btnSave.disabled = true;
    try {
      await saveTranslationSettings(true);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnSave.disabled = false;
    }
  });

  async function flushIfDirty() {
    if (dirtyFields.size > 0) {
      await saveTranslationSettings(false);
    }
  }

  function applyLoadedSettings(data) {
    renderWorks(data);
    for (const b of translationBindings) {
      if (!dirtyFields.has(b.el.id)) {
        if (b.el.type === 'checkbox') b.el.checked = b.load(data);
        else b.el.value = b.load(data);
        if (b.afterLoad) b.afterLoad(data);
      }
    }
    apiKeyPreview.textContent = data.has_api_key ? `当前已保存密钥：${data.api_key_preview}` : '尚未保存密钥';
    modelPreview.textContent = data.model ? `当前模型：${data.model}` : '';
    syncStyleUi();

    if (!savingFilterVoc && !dirtyFields.has(filterVocCheckbox.id)) {
      filterVocCheckbox.checked = Boolean(data.filter_vocalisations);
    }
    if (stripPunctCheckbox && !savingStripPunct) {
      stripPunctCheckbox.checked = Boolean(data.strip_punctuation);
    }

    if (!testingProxy) {
      proxyProto.value = data.proxy_protocol || 'http';
      if (data.proxy_host) proxyHost.value = data.proxy_host;
      if (data.proxy_port) proxyPort.value = data.proxy_port;
      proxyEnabled.checked = Boolean(data.proxy_enabled);
      updateProxyUiState();
    }
    syncLocalPreset();
    syncDirtyUi();
  }

  return {
    async loadInitial() {
      loadFormPreferences();
      const { data } = await requestJson('/api/settings');
      applyLoadedSettings(data);
      void refreshModelRequirements(true);
    },
    flushIfDirty,
    getMaxWorkers() {
      return Math.max(1, Math.min(64, Number(workersInput.value || 4)));
    },
  };
}
