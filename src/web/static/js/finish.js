// What happens when the last task has ended: a reminder, or sleep or shutdown after a minute to change one's mind.

import { byId, showToast } from './dom.js';
import { requestJson } from './api.js';
import { UNFINISHED_STATUSES } from './jobs.js';

const MEMORY_KEY = 'jav_sub.after_all';
const WAIT_MS = 60000;
const NAMES = { sleep: '睡眠', shutdown: '关机' };

let before = new Set(); // What was unfinished at the last look.
let batch = new Set(); // Everything since the queue was empty.
let deadline = 0;
let ticking = 0;
let action = '';

const isUnfinished = (job) => UNFINISHED_STATUSES.has(job.status);

/**
 * How the queue came to be empty: 'done' when its last task ended by itself, 'emptied' when someone cancelled or
 * deleted it, '' when it is not empty or already was.
 */
export function howItEnded(before, jobs) {
  if (!before.size || jobs.some(isUnfinished)) return '';
  const last = jobs.filter((j) => before.has(j.id));
  if (last.length < before.size) return 'emptied';
  const latest = last.reduce((a, b) => (Number(b.updated_at || 0) >= Number(a.updated_at || 0) ? b : a));
  return ['done', 'failed', 'export_failed'].includes(latest.status) ? 'done' : 'emptied';
}

async function send(what) {
  try {
    await requestJson('/api/all-done', { method: 'POST', body: { action: what } });
  } catch (err) {
    showToast(err.message, 'error', 6000);
  }
}

function stop() {
  clearInterval(ticking);
  byId('ending-modal').hidden = true;
}

function now() {
  stop();
  void send(action);
}

function tick() {
  const left = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
  byId('ending-left').textContent = left;
  if (!left) now();
}

function countDown(what, jobs) {
  action = what;
  const name = NAMES[what];
  const done = jobs.filter((j) => j.status === 'done').length;
  const failed = jobs.filter((j) => ['failed', 'export_failed'].includes(j.status)).length;
  byId('ending-what').textContent = `秒后${name}`;
  byId('ending-result').textContent =
    `完成 ${done} 个${failed ? `，失败 ${failed} 个` : ''}。请先保存其他软件里的内容。这个选择只用一次，下次默认还是「提醒我」。`;
  byId('btn-ending-now').textContent = `立即${name}`;
  byId('btn-ending-cancel').textContent = `取消${name}`;
  byId('ending-modal').hidden = false;
  byId('btn-ending-cancel').focus();
  deadline = Date.now() + WAIT_MS;
  clearInterval(ticking);
  ticking = setInterval(tick, 250);
  tick();
}

export function watchFinish(jobs) {
  const how = howItEnded(before, jobs);
  before = new Set(jobs.filter(isUnfinished).map((j) => j.id));
  if (before.size) {
    batch = new Set([...batch, ...before]);
    // New work arrived while the minute was running.
    if (!byId('ending-modal').hidden) stop();
    return;
  }
  if (!how) return;
  const ended = jobs.filter((j) => batch.has(j.id));
  batch = new Set();
  const select = byId('after-all');
  const what = select.value;
  // Valid for this queue only, whatever became of it. The next one must not switch the computer off by surprise.
  if (NAMES[what]) select.value = 'remind';
  if (how === 'emptied') {
    if (NAMES[what]) showToast(`队列被清空，不会${NAMES[what]}`, 'info', 5000);
    return;
  }
  if (what !== 'none') void send('remind');
  if (NAMES[what]) countDown(what, ended);
}

export function initFinish() {
  const select = byId('after-all');
  try {
    if (localStorage.getItem(MEMORY_KEY) === 'none') select.value = 'none';
  } catch {
    // Ignore storage access errors
  }
  select.addEventListener('change', () => {
    if (NAMES[select.value]) return; // Valid once, so it is not remembered.
    try {
      localStorage.setItem(MEMORY_KEY, select.value);
    } catch {
      // Ignore storage access errors
    }
  });
  const cancel = () => {
    stop();
    showToast(`已取消${NAMES[action]}`, 'ok');
  };
  byId('btn-ending-cancel').addEventListener('click', cancel);
  byId('btn-ending-now').addEventListener('click', now);
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || byId('ending-modal').hidden) return;
    ev.stopImmediatePropagation();
    cancel();
  }, true);
}
