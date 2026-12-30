// The five boards: folding them into one row, files dropped anywhere on the window, and the running girl.

import { byId, showToast } from './dom.js';
import { paintScene, pictureTop } from './scene.js';

const FOLD_KEY = 'jav_sub.flow_folded';
const EASE = { duration: 170, easing: 'cubic-bezier(.3,.7,.3,1)' };

const isCalm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const shell = () => document.querySelector('.app-shell');

function showFold(folded) {
  shell().classList.toggle('folded', folded);
  const button = byId('btn-fold');
  button.setAttribute('aria-expanded', String(!folded));
  button.firstElementChild.textContent = folded ? '展开流程' : '收起流程';
}

function fold(folded) {
  if (shell().classList.contains('folded') === folded) return;
  const boards = byId('steps');
  const photo = document.querySelector('.photo');
  const height = boards.offsetHeight;
  const top = pictureTop();
  showFold(folded);
  try {
    localStorage.setItem(FOLD_KEY, folded ? '1' : '0');
  } catch {
    // Ignore storage access errors
  }
  void paintScene();
  if (isCalm()) return;
  boards.animate([{ height: `${height}px` }, { height: `${boards.offsetHeight}px` }], EASE);
  photo.animate([{ translate: `0 ${top - pictureTop()}px` }, { translate: '0 0' }], EASE);
}

/** Opens the boards, for a field that needs an answer. */
export function unfold() {
  fold(false);
}

// --- The girl. She stands ready, waits, or runs: eight small pictures a second. ---

function setGirl(girl, pose) {
  if (girl.classList.contains(pose)) return;
  girl.classList.remove('run', 'ready', 'wait');
  girl.classList.add(pose);
  if (pose !== 'run') girl.style.removeProperty('--fr');
}

export function restGirl() {
  const girl = byId('start-girl');
  if (girl.classList.contains('leave')) return;
  const start = byId('btn-submit');
  const busy = start.getAttribute('aria-busy') === 'true';
  setGirl(girl, busy && !isCalm() ? 'run' : start.disabled && !busy ? 'wait' : 'ready');
}

function bindGirl() {
  let step = 0;
  setInterval(() => {
    if (document.hidden || isCalm()) return;
    const running = document.querySelectorAll('.girl.run');
    if (!running.length) return;
    step = (step + 1) % 8;
    for (const girl of running) girl.style.setProperty('--fr', step);
  }, 120);

  const start = byId('btn-submit');
  const girl = byId('start-girl');
  start.addEventListener('pointerenter', () => {
    if (!start.disabled && !isCalm()) setGirl(girl, 'run');
  });
  start.addEventListener('pointerleave', restGirl);
}

/** A batch was started: she runs out of the board and comes back. */
export function sendGirl() {
  const girl = byId('start-girl');
  if (isCalm()) return;
  setGirl(girl, 'run');
  girl.classList.add('leave');
  setTimeout(() => {
    girl.classList.remove('leave');
    restGirl();
  }, 900);
}

// --- Files from anywhere ---

function bindDrop() {
  const cover = byId('drop-over');
  let quiet = 0;
  const hide = () => {
    clearTimeout(quiet);
    cover.hidden = true;
  };
  const seen = (ev) => {
    if (!ev.dataTransfer?.types.includes('Files')) return;
    ev.preventDefault();
    cover.hidden = false;
    // Some drags end without any event.
    clearTimeout(quiet);
    quiet = setTimeout(hide, 900);
  };
  addEventListener('dragenter', seen, true);
  addEventListener('dragover', seen, true);
  addEventListener('dragleave', (ev) => {
    if (!ev.relatedTarget) hide();
  }, true);
  cover.addEventListener('click', hide);
  addEventListener('drop', (ev) => {
    if (!ev.dataTransfer?.types.includes('Files')) return;
    ev.preventDefault();
    hide();
    // The desktop window reads the paths itself, see launcher.py.
    if (!window.pywebview) showToast('浏览器环境无法直接读取拖入文件的本机路径，请点击选择文件', 'warn');
  }, true);
}

export function initFlow() {
  let folded = false;
  try {
    folded = localStorage.getItem(FOLD_KEY) === '1';
  } catch {
    // Ignore storage access errors
  }
  showFold(folded);
  byId('btn-fold').addEventListener('click', () => fold(!shell().classList.contains('folded')));
  byId('steps').addEventListener('click', (ev) => {
    const tile = ev.target.closest('.tile');
    if (!tile) return;
    fold(false);
    byId(tile.dataset.unfold).querySelector('.mb :is(button, select, input):not(:disabled)')?.focus({ preventScroll: true });
  });
  bindGirl();
  bindDrop();
}
