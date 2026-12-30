// Comparison of the current translation of a job with an earlier or later one of the same source.

import { byId } from './dom.js';
import { requestJson } from './api.js';
import { DOCUMENTS, PROFILE_LABELS, fileExt } from './jobs.js';
import { resolveStylePreset } from './settings.js';

const PAGE_SIZE = 100;
const CONTEXT_ROWS = 3;
// Above this many token pairs a line is marked from its first to its last difference, without looking inside.
const MAX_DIFF_CELLS = 40000;

const STYLE_LABELS = { default: '忠实口语', natural: '自然情境', spicy: '亲密情境', custom: '自定义' };

const pad = (value, width = 2) => String(value).padStart(width, '0');

function formatCreatedAt(seconds) {
  if (!seconds) return '未记录';
  const d = new Date(seconds * 1000);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** What is known about a version. Jobs from before these fields existed say so instead of showing a guess. */
export function describeVersion({ model, profile, style, created_at: createdAt, target_lang: lang }) {
  const unknown = style === null || style === undefined;
  const preset = unknown ? '' : resolveStylePreset(style);
  return {
    model: model || '模型未记录',
    engine: PROFILE_LABELS[profile] || '未记录',
    style: profile === 'anime' ? 'Sakura 自带' : unknown ? '未记录' : STYLE_LABELS[preset],
    customStyle: profile !== 'anime' && preset === 'custom' ? style : '',
    lang: lang || '未记录',
    created: formatCreatedAt(createdAt),
  };
}

function formatSeconds(seconds) {
  const ms = Math.round(seconds * 1000);
  return `${pad(Math.floor(ms / 3600000))}:${pad(Math.floor(ms / 60000) % 60)}:${pad(Math.floor(ms / 1000) % 60)}.${pad(ms % 1000, 3)}`;
}

/** The line of a text file, the passage of another document, or start and end of a subtitle. */
export function rowPosition({ line, start, end }, unit = '行') {
  if (typeof line === 'number') return [`第 ${line} ${unit}`];
  return [start, end].filter((t) => typeof t === 'number').map(formatSeconds);
}

/** Words of Latin script and numbers stay whole, everything else is compared character by character. */
function tokenize(text) {
  return text.match(/[\p{Script=Latin}\p{M}\p{N}'’]+|[^]/gu) || [];
}

/** Both texts as lists of { text, changed }. */
export function diffText(textA, textB) {
  const a = tokenize(textA);
  const b = tokenize(textB);
  let head = 0;
  while (head < a.length && head < b.length && a[head] === b[head]) head += 1;
  let tail = 0;
  while (tail < a.length - head && tail < b.length - head && a.at(-1 - tail) === b.at(-1 - tail)) tail += 1;
  const rows = a.length - head - tail;
  const cols = b.length - head - tail;

  const sameA = new Set();
  const sameB = new Set();
  if (rows && cols && rows * cols <= MAX_DIFF_CELLS) {
    // Longest common subsequence of what is left between the common start and end.
    const width = cols + 1;
    const lengths = new Uint16Array((rows + 1) * width);
    for (let i = rows - 1; i >= 0; i -= 1) {
      for (let j = cols - 1; j >= 0; j -= 1) {
        lengths[i * width + j] =
          a[head + i] === b[head + j]
            ? lengths[(i + 1) * width + j + 1] + 1
            : Math.max(lengths[(i + 1) * width + j], lengths[i * width + j + 1]);
      }
    }
    for (let i = 0, j = 0; i < rows && j < cols; ) {
      if (a[head + i] === b[head + j]) {
        sameA.add(head + i);
        sameB.add(head + j);
        i += 1;
        j += 1;
      } else if (lengths[(i + 1) * width + j] >= lengths[i * width + j + 1]) i += 1;
      else j += 1;
    }
  }

  const parts = (tokens, same) => {
    const merged = [];
    tokens.forEach((text, i) => {
      const changed = i >= head && i < tokens.length - tail && !same.has(i);
      if (merged.at(-1)?.changed === changed) merged.at(-1).text += text;
      else merged.push({ text, changed });
    });
    return merged;
  };
  return [parts(a, sameA), parts(b, sameB)];
}

/**
 * The page that holds row `anchor`, or the next listed one. Items are row numbers. With `onlyDiff` equal rows
 * become { from, to, before, after } unless they are in `opened`; the flags tell which side has a shown neighbour.
 */
export function comparePage(count, diffs, { onlyDiff, anchor, opened }) {
  const listed = onlyDiff ? diffs : Array.from({ length: count }, (_, i) => i);
  const found = listed.findIndex((i) => i >= anchor);
  const page = Math.max(0, Math.floor((found < 0 ? listed.length - 1 : found) / PAGE_SIZE));
  const first = page * PAGE_SIZE;
  const here = listed.slice(first, first + PAGE_SIZE);
  const starts = listed.filter((_, i) => i % PAGE_SIZE === 0);
  if (!onlyDiff || !here.length) return { page, starts, items: here };

  const shown = new Set(here);
  const end = listed[first + PAGE_SIZE] ?? count;
  const items = [];
  let gap = null;
  for (let i = first ? listed[first - 1] + 1 : 0; i < end; i += 1) {
    if (shown.has(i) || opened.has(i)) {
      if (gap) gap.after = true;
      gap = null;
      items.push(i);
    } else if (gap) {
      gap.to = i + 1;
    } else {
      gap = { from: i, to: i + 1, before: items.length > 0, after: false };
      items.push(gap);
    }
  }
  return { page, starts, items };
}

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children);
  return node;
}

function translationCell(label, parts) {
  const cell = el('td', 'compare-text');
  cell.dataset.label = label;
  if (parts.length) cell.append(...parts.map(({ text, changed }) => (changed ? el('mark', '', text) : text)));
  else cell.append(el('span', 'compare-none', '（无译文）'));
  return cell;
}

function renderVersion(node, version) {
  const { model, engine, style, customStyle, lang, created } = describeVersion(version);
  const facts = [`模式：${engine}`, `风格：${style}`, `语言：${lang}`, `创建：${created}`].map((text) => el('span', '', text));
  node.replaceChildren(el('strong', '', model), el('div', 'compare-facts', ...facts));
  if (version.output_name) node.append(el('div', 'compare-file', version.output_name));
  if (customStyle) node.append(el('details', 'compare-style', el('summary', '', '查看自定义风格'), customStyle));
}

export function initCompareDialog() {
  const modal = byId('compare-modal');
  const shell = document.querySelector('.app-shell');
  const versionsEl = byId('compare-versions');
  const otherSel = byId('compare-other');
  const statusEl = byId('compare-status');
  const errorEl = byId('compare-error');
  const scroller = byId('compare-scroll');
  const rowsEl = byId('compare-rows');
  const onlyDiff = byId('compare-only-diff');
  const pageInput = byId('compare-page');
  const btnPrev = byId('btn-compare-prev');
  const btnNext = byId('btn-compare-next');

  let jobId = '';
  let versions = [];
  let rows = [];
  let diffs = [];
  let opened = new Set();
  let anchor = 0;
  let view = { page: 0, starts: [], items: [] };
  let latestRequest = 0;

  const textOf = (value) => String(value ?? '');

  function rowElement(i) {
    const row = rows[i];
    const ext = fileExt(versions[0].output_name);
    const unit = DOCUMENTS.has(ext) && ext !== 'txt' ? '段' : '行';
    const place = el('td', 'compare-place', ...rowPosition(row, unit).map((text) => el('div', '', text)));
    if (row.speaker) place.append(el('div', 'compare-speaker', textOf(row.speaker)));
    const source = el('td', 'compare-text compare-source', textOf(row.ja));
    source.lang = 'ja';
    const [a, b] = diffText(textOf(row.a), textOf(row.b));
    const tr = el('tr', textOf(row.a) === textOf(row.b) ? '' : 'is-diff', place, source, translationCell('A', a), translationCell('B', b));
    tr.dataset.row = i;
    return tr;
  }

  function gapElement(gap) {
    const btn = el('button', 'btn btn-ghost btn-sm', `显示相邻上下文（隐藏了 ${gap.to - gap.from} 行相同译文）`);
    btn.type = 'button';
    btn.addEventListener('click', () => {
      for (let i = gap.from; i < gap.to; i += 1) {
        if ((gap.before && i < gap.from + CONTEXT_ROWS) || (gap.after && i >= gap.to - CONTEXT_ROWS)) opened.add(i);
      }
      const top = scroller.scrollTop;
      render();
      scroller.focus({ preventScroll: true }); // The button is gone.
      scroller.scrollTop = top;
    });
    const cell = el('td', '', btn);
    cell.colSpan = 4;
    return el('tr', 'compare-gap', cell);
  }

  function render() {
    view = comparePage(rows.length, diffs, { onlyDiff: onlyDiff.checked, anchor, opened });
    const { page, starts, items } = view;
    rowsEl.replaceChildren(...items.map((item) => (typeof item === 'number' ? rowElement(item) : gapElement(item))));
    scroller.hidden = !items.length;
    statusEl.textContent = items.length ? '' : rows.length ? '两版译文完全相同。关闭「仅看差异」可查看全文。' : '没有可以对比的内容。';
    statusEl.hidden = items.length > 0;
    byId('compare-count').textContent = `共 ${rows.length} 行，${diffs.length} 行不同`;
    byId('compare-footer').hidden = !rows.length;
    byId('compare-pager').hidden = starts.length < 2;
    byId('compare-pages').textContent = `/ ${starts.length} 页`;
    pageInput.max = starts.length;
    pageInput.value = page + 1;
    btnPrev.disabled = page === 0;
    btnNext.disabled = page >= starts.length - 1;
  }

  function showPage(page) {
    anchor = view.starts[Math.max(0, Math.min(view.starts.length - 1, page))];
    render();
    scroller.scrollTop = 0;
    if (document.activeElement?.disabled) scroller.focus({ preventScroll: true });
  }

  /** The row being read stays in view when the list around it changes. */
  function rememberPlace() {
    const top = scroller.getBoundingClientRect().top + rowsEl.parentElement.tHead.offsetHeight;
    const reading = [...rowsEl.querySelectorAll('[data-row]')].find((tr) => tr.getBoundingClientRect().bottom > top + 1);
    if (reading) anchor = Number(reading.dataset.row);
  }

  function returnToPlace() {
    const target = [...rowsEl.querySelectorAll('[data-row]')].find((tr) => Number(tr.dataset.row) >= anchor);
    scroller.scrollTop = 0;
    if (!target || target === rowsEl.firstElementChild) return;
    const top = scroller.getBoundingClientRect().top + rowsEl.parentElement.tHead.offsetHeight;
    scroller.scrollTop = target.getBoundingClientRect().top - top;
  }

  function renderVersions(otherId) {
    const others = versions.slice(1);
    versionsEl.hidden = !versions.length;
    if (!versions.length) return;
    renderVersion(byId('compare-a'), versions[0]);
    byId('compare-card-b').hidden = !others.length;
    if (!others.length) return;
    otherSel.replaceChildren(
      ...others.map((version) => {
        const { created, model, style } = describeVersion(version);
        return new Option(`${created} · ${style} · ${version.output_name || version.id} · ${model}`, version.id);
      })
    );
    otherSel.value = otherId;
    renderVersion(byId('compare-b'), others.find((version) => version.id === otherId) || others[0]);
  }

  function clearRows(status) {
    rows = [];
    diffs = [];
    opened = new Set();
    rowsEl.replaceChildren();
    scroller.hidden = true;
    errorEl.hidden = true;
    byId('compare-footer').hidden = true;
    statusEl.textContent = status;
    statusEl.hidden = !status;
  }

  async function load(otherId) {
    latestRequest += 1;
    const request = latestRequest;
    clearRows('正在读取译文…');
    const query = otherId ? `?other_id=${encodeURIComponent(otherId)}` : '';
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(jobId)}/comparison${query}`, { noCoalesce: true });
      if (request !== latestRequest) return; // Closed, or another version was chosen meanwhile.
      versions = data.versions;
      renderVersions(data.other_id);
      if (!data.other_id) {
        clearRows('还没有其他译文可以对比。在任务的 ··· 菜单里点「重新翻译」，新译文会自动另存为新文件，现有译文保留，完成后就能在这里对比。');
        return;
      }
      rows = data.rows;
      diffs = rows.flatMap((row, i) => (textOf(row.a) === textOf(row.b) ? [] : [i]));
      render();
      returnToPlace();
    } catch (err) {
      if (request !== latestRequest) return;
      clearRows('');
      byId('compare-error-text').textContent = `读取译文失败：${err.message}`;
      errorEl.hidden = false;
    }
  }

  function close() {
    latestRequest += 1;
    modal.hidden = true;
    shell.inert = false;
    clearRows('');
    document.querySelector(`[data-job-id="${CSS.escape(jobId)}"] .job-more-btn`)?.focus();
  }

  otherSel.addEventListener('change', () => {
    rememberPlace();
    renderVersions(otherSel.value);
    load(otherSel.value);
  });
  onlyDiff.addEventListener('change', () => {
    rememberPlace();
    render();
    returnToPlace();
  });
  btnPrev.addEventListener('click', () => showPage(view.page - 1));
  btnNext.addEventListener('click', () => showPage(view.page + 1));
  pageInput.addEventListener('change', () => showPage((Math.trunc(Number(pageInput.value)) || 1) - 1));
  byId('btn-compare-retry').addEventListener('click', () => load(versions.length > 1 ? otherSel.value : ''));
  byId('btn-compare-close').addEventListener('click', close);
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) close();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && !ev.isComposing && !modal.hidden) close();
  });

  return {
    open(job) {
      jobId = job.id;
      versions = [];
      anchor = 0;
      onlyDiff.checked = false;
      byId('compare-job-title').textContent = job.video_name || job.id;
      renderVersions('');
      shell.inert = true;
      modal.hidden = false;
      byId('btn-compare-close').focus();
      load('');
    },
  };
}
