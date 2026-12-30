// The background: a picture, one softened copy of it for the glass, the tint every panel needs, and the colour theme.

import { byId, el, showToast } from './dom.js';
import { requestJson } from './api.js';

const MEMORY_KEY = 'jav_sub.scene';
const THEME_KEY = 'jav_sub.theme'; // Only set while the theme was chosen with the button.
const SHOWN_KEY = 'jav_sub.theme_shown'; // Read in index.html before anything is drawn.

// The weakest text of each theme. Keep in step with --fg2, --bad-t and --warn-t in style.css.
const TEXT = { dark: ['#d3dded', '#ffc0c5', '#ffe08a'], light: ['#2c3a57', '#7d0c1a', '#5c3d00'] };
const PLAIN = { dark: ['#121a3c', '#2d2b66', '#101a35'], light: ['#bcd9f5', '#eef4fc', '#f7dbe8'] };
const SCALE = 0.25; // Size of the softened copy.
const SOFT = 7; // Blur in pixels on the screen.
const REST = 0.04; // Share of spots behind a panel that calm() takes care of.
const MAX_WIDTH = 3840;

// Where the crossing and the station sign are in the two drawn pictures.
const OWN_POINT = [0.75, 0.5];

const GLASS_LIMIT = 80; // Above this point the entire glass layer fades away.
const memory = { pic: 'own', points: {}, clear: GLASS_LIMIT, clearVersion: 2 };
const scene = { image: null, imageUrl: '', frost: '', at: null, tones: null, needs: [], run: 0, folder: '', names: [] };
let root = null;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const theme = () => (root.dataset.theme === 'dark' ? 'dark' : 'light');
const isOwn = () => memory.pic === 'own' || memory.pic === 'none';
/** The drawn picture has a day and a night. */
const pictureKey = () => (memory.pic === 'own' ? (theme() === 'dark' ? 'own:dusk' : 'own:day') : memory.pic);
/** The spot that no panel should cover. null: the user wants none. */
function pointOf(key) {
  const point = memory.points[key];
  return point === undefined && key.startsWith('own:') ? OWN_POINT : point;
}
const pictureUrl = (key) =>
  key.startsWith('own:') ? `/assets/images/scene-${key.slice(4)}.webp` : `/api/pictures/file?name=${encodeURIComponent(key)}`;

function remember(key, value) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    // Ignore storage access errors
  }
}

function recall(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

const saveMemory = () => remember(MEMORY_KEY, JSON.stringify(memory));

function setTheme(next) {
  root.dataset.theme = next;
  byId('icon-theme-sun').toggleAttribute('hidden', next !== 'dark');
  byId('icon-theme-moon').toggleAttribute('hidden', next === 'dark');
  remember(SHOWN_KEY, next);
}

// --- Colour ---

const LINEAR = Array.from({ length: 256 }, (_, i) => (i / 255 <= 0.04045 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4));
const luminance = (r, g, b) => 0.2126 * LINEAR[r | 0] + 0.7152 * LINEAR[g | 0] + 0.0722 * LINEAR[b | 0];

function layer(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return [canvas, canvas.getContext('2d', { willReadFrequently: true })];
}

function toRgb(css) {
  const [, ctx] = layer(1, 1);
  ctx.fillStyle = css;
  ctx.fillRect(0, 0, 1, 1);
  return [...ctx.getImageData(0, 0, 1, 1).data].slice(0, 3);
}

/** Tells whether the weakest text keeps 4.9:1 on a spot of the picture under this much tint. */
function legible(name) {
  const texts = TEXT[name].map((c) => luminance(...toRgb(c)));
  const dark = name === 'dark';
  const text = dark ? Math.min(...texts) : Math.max(...texts);
  const edge = dark ? (text + 0.05) / 4.9 - 0.05 : (text + 0.05) * 4.9 - 0.05;
  return (r, g, b, a, tone) => {
    const l = luminance(tone[0] * a + r * (1 - a), tone[1] * a + g * (1 - a), tone[2] * a + b * (1 - a));
    return dark ? l <= edge : l >= edge;
  };
}

/** The clearest glass on which nearly everything behind it leaves the text legible. */
function leastTint(pixels, tone, name) {
  const fine = legible(name);
  const enough = (a) => pixels.filter((p) => !fine(...p, a, tone)).length <= pixels.length * REST;
  let lo = 0.2;
  let hi = 0.95;
  if (enough(lo)) return lo;
  for (let i = 0; i < 9; i += 1) {
    const mid = (lo + hi) / 2;
    if (enough(mid)) hi = mid;
    else lo = mid;
  }
  return hi;
}

/** The few spots that are still too bright, like street lamps, or too dark are toned down in the softened copy. */
function calm(ctx) {
  const name = theme();
  const fine = legible(name);
  const tone = scene.tones[name];
  const to = name === 'dark' ? 0 : 255;
  for (const need of scene.needs) {
    const [x, y, w, h] = need.box;
    const data = ctx.getImageData(x, y, w, h);
    const v = data.data;
    const a = need[name];
    for (let i = 0; i < v.length; i += 4) {
      if (fine(v[i], v[i + 1], v[i + 2], a, tone)) continue;
      let lo = 0;
      let hi = 1;
      for (let j = 0; j < 6; j += 1) {
        const m = (lo + hi) / 2;
        if (fine(v[i] + (to - v[i]) * m, v[i + 1] + (to - v[i + 1]) * m, v[i + 2] + (to - v[i + 2]) * m, a, tone)) hi = m;
        else lo = m;
      }
      for (let c = 0; c < 3; c += 1) v[i + c] += (to - v[i + c]) * hi;
    }
    ctx.putImageData(data, x, y);
  }
}

// --- Placing & Painting ---

/** Every board has its own tint. The panels below share one, because they come, go and change their height. */
function panels() {
  const floor = document.querySelector('.floor').getBoundingClientRect();
  const column = byId('job-area').getBoundingClientRect();
  return [
    ...[...document.querySelectorAll('.roof, .sign, .fold')].map((node) => ({ node, rect: node.getBoundingClientRect() })),
    { node: byId('job-area'), rect: new DOMRect(column.x, floor.y, column.width, floor.height) },
  ];
}

function measureTints(ctx) {
  const { width, height } = ctx.canvas;
  const parts = panels().map(({ node, rect }) => {
    const x = clamp(Math.floor(rect.x * SCALE) - 1, 0, width - 1);
    const y = clamp(Math.floor(rect.y * SCALE) - 1, 0, height - 1);
    const box = [x, y, clamp(Math.ceil(rect.right * SCALE) + 1 - x, 1, width - x), clamp(Math.ceil(rect.bottom * SCALE) + 1 - y, 1, height - y)];
    const { data } = ctx.getImageData(...box);
    const step = 4 * Math.max(1, Math.floor(data.length / 4 / 1600));
    const pixels = [];
    for (let i = 0; i < data.length; i += step) pixels.push([data[i], data[i + 1], data[i + 2]]);
    return { node, box, pixels };
  });
  // The tint takes the hue of the picture (OKLab of its mean colour).
  const all = parts.flatMap((p) => p.pixels);
  const [r, g, b] = [0, 1, 2].map((i) => all.reduce((sum, p) => sum + LINEAR[p[i]], 0) / all.length);
  const l = Math.cbrt(0.4122 * r + 0.5363 * g + 0.0515 * b);
  const m = Math.cbrt(0.2119 * r + 0.6807 * g + 0.1074 * b);
  const s = Math.cbrt(0.0883 * r + 0.2817 * g + 0.63 * b);
  const labA = 1.978 * l - 2.4286 * m + 0.4506 * s;
  const labB = 0.0259 * l + 0.7828 * m - 0.8087 * s;
  const hue = (Math.atan2(labB, labA) * 180) / Math.PI;
  const chroma = Math.hypot(labA, labB);
  scene.tones = {
    dark: toRgb(`oklch(.17 ${Math.min(0.05, chroma * 0.55)} ${hue})`),
    light: toRgb(`oklch(.98 ${Math.min(0.016, chroma * 0.2)} ${hue})`),
  };
  scene.needs = parts.map(({ node, box, pixels }) => ({
    node,
    box,
    dark: leastTint(pixels, scene.tones.dark, 'dark'),
    light: leastTint(pixels, scene.tones.light, 'light'),
  }));
}

function applyTints() {
  if (!scene.tones) return;
  const name = theme();
  const strength = (need) => 1 - (1 - need[name]) * Math.min(1, memory.clear / GLASS_LIMIT);
  root.style.setProperty('--tone', scene.tones[name].join(' '));
  for (const need of scene.needs) need.node.style.setProperty('--a', strength(need).toFixed(3));
  root.style.setProperty('--ad', Math.max(0.84, ...scene.needs.map(strength)).toFixed(3));
  if (memory.clear > GLASS_LIMIT) {
    root.dataset.clear = memory.clear;
    root.style.setProperty('--glass-opacity', (100 - memory.clear) / (100 - GLASS_LIMIT));
  } else {
    delete root.dataset.clear;
  }
  byId('picture-clear-value').textContent = `${memory.clear}%`;
}

/** Where the tasks start with the boards open, and how much higher that is with the boards folded. */
function measureFloor() {
  const shell = document.querySelector('.app-shell');
  const folded = shell.classList.contains('folded');
  const top = (fold) => {
    shell.classList.toggle('folded', fold);
    return document.querySelector('.floor').getBoundingClientRect();
  };
  const floor = top(false);
  const rise = floor.y - top(true).y;
  shell.classList.toggle('folded', folded);
  return { floor, rise, folded };
}

/** The picture belongs to the tasks: folding the boards moves both up. A chosen point goes into the free space at the right. */
function place(width, height) {
  const { image } = scene;
  const free = parseFloat(getComputedStyle(root).getPropertyValue('--free')) || 0;
  const { floor, rise, folded } = measureFloor();
  const aim = free ? pointOf(pictureKey()) : null;
  // Without the glass, cover the entire window so no blurred filler shows at the edges.
  const clear = memory.clear > GLASS_LIMIT;
  const top = Math.min(floor.y, height * 0.6) - (aim ? 60 : 140);
  const coverHeight = clear ? Math.max(height, height - top + rise) : height - top + rise;
  const scale = Math.max(width / image.width, coverHeight / image.height);
  const w = image.width * scale;
  const h = image.height * scale;
  let x = (width - w) / 2;
  let y = top + (height - top - h) * 0.35;
  if (aim) {
    x = clamp(width - 16 - free / 2 - aim[0] * w, width - w, Math.max(width - w, width - free - 300));
    y = clamp(floor.y + floor.height * 0.24 - aim[1] * h, height - h, top);
  }
  if (folded) y = Math.max(y - rise, height - h);
  if (clear) return { x: Math.min(x, 0), y: Math.min(y, 0), w, h, fadeTop: 0, fadeLeft: 0 };
  return { x, y, w, h, fadeTop: y > 0 ? 70 : 0, fadeLeft: x > 0 ? 180 : 0 };
}

/** The picture fades out at its upper and left edge. Drawn once: a CSS mask is worked out again for every frame. */
function drawFaded(ctx, width, height, scale) {
  const { x, y, w, h, fadeTop, fadeLeft } = scene.at;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(scene.image, x * scale, y * scale, w * scale, h * scale);
  ctx.globalCompositeOperation = 'destination-in';
  for (const [on, x1, y1, x2, y2] of [[fadeTop, 0, y, 0, y + fadeTop], [fadeLeft, x, 0, x + fadeLeft, 0]]) {
    if (!on) continue;
    const fade = ctx.createLinearGradient(x1 * scale, y1 * scale, x2 * scale, y2 * scale);
    fade.addColorStop(0, 'transparent');
    fade.addColorStop(1, '#000');
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, width * scale, height * scale);
  }
}

function drawPhoto(softened, width, height) {
  const photo = document.querySelector('.photo');
  const scale = Math.min(devicePixelRatio || 1, 2);
  photo.width = Math.round(width * scale);
  photo.height = Math.round(height * scale);
  const ctx = photo.getContext('2d', { alpha: false });
  ctx.drawImage(softened, 0, 0, photo.width, photo.height);
  if (!scene.image) return;
  const sharp = document.createElement('canvas');
  sharp.width = photo.width;
  sharp.height = photo.height;
  drawFaded(sharp.getContext('2d'), width, height, scale);
  ctx.drawImage(sharp, 0, 0);
}

/** Draws everything once for this picture, window size and fold. Returns how far the picture moved. */
export async function paintScene({ pickTheme = false } = {}) {
  scene.run += 1;
  const { run } = scene;
  const width = innerWidth;
  const height = innerHeight;
  if (!width || !height) return;
  const w = Math.ceil(width * SCALE);
  const h = Math.ceil(height * SCALE);
  const [under, underCtx] = layer(w, h);
  const [soft, softCtx] = layer(w, h);
  if (scene.image) {
    const { image } = scene;
    scene.at = place(width, height);
    const cover = Math.max(w / image.width, h / image.height) * 1.12;
    underCtx.filter = 'blur(9px)';
    underCtx.drawImage(image, (w - image.width * cover) / 2, (h - image.height * cover) / 2, image.width * cover, image.height * cover);
    underCtx.filter = 'none';
    const [picture, pictureCtx] = layer(w, h);
    drawFaded(pictureCtx, width, height, SCALE);
    underCtx.drawImage(picture, 0, 0);
  } else {
    scene.at = null;
    const plain = underCtx.createLinearGradient(0, 0, w, h);
    PLAIN[theme()].forEach((color, i) => plain.addColorStop(i / 2, color));
    underCtx.fillStyle = plain;
    underCtx.fillRect(0, 0, w, h);
  }
  softCtx.filter = `blur(${SOFT * SCALE}px) saturate(1.35)`;
  softCtx.drawImage(under, -w * 0.05, -h * 0.05, w * 1.1, h * 1.1);
  softCtx.drawImage(under, 0, 0);
  softCtx.filter = 'none';

  measureTints(softCtx);
  if (pickTheme && !recall(THEME_KEY)) {
    const mean = (name) => scene.needs.reduce((sum, need) => sum + need[name], 0);
    setTheme(mean('dark') <= mean('light') ? 'dark' : 'light');
  }
  calm(softCtx);
  applyTints();
  drawPhoto(soft, width, height);

  const blob = await new Promise((resolve) => { soft.toBlob(resolve, 'image/webp', 0.94); });
  const url = URL.createObjectURL(blob);
  const ready = new Image();
  ready.src = url;
  await ready.decode();
  if (run !== scene.run) {
    URL.revokeObjectURL(url);
    return;
  }
  const old = scene.frost;
  scene.frost = url;
  root.style.setProperty('--frost', `url(${url})`);
  root.dataset.ready = '1';
  if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
}

/** The top of the picture, for the movement when the boards are folded. */
export const pictureTop = () => scene.at?.y ?? 0;

// --- Choosing ---

async function readPicture(key) {
  const res = await fetch(pictureUrl(key));
  if (!res.ok) throw new Error(`${res.status}`);
  const blob = await res.blob();
  const image = await createImageBitmap(blob);
  if (image.width <= MAX_WIDTH) return { image, blob };
  const smaller = await createImageBitmap(image, { resizeWidth: MAX_WIDTH, resizeQuality: 'high' });
  image.close();
  return { image: smaller, blob };
}

let choosing = 0;

async function usePicture({ pickTheme = false } = {}) {
  choosing += 1;
  const mine = choosing;
  const key = memory.pic === 'none' ? '' : pictureKey();
  let loaded = null;
  try {
    if (key) loaded = await readPicture(key);
  } catch {
    if (mine !== choosing) return;
    if (!isOwn()) {
      showToast(`打不开背景图片「${memory.pic}」，已换回自带的插画`, 'warn', 5000);
      memory.pic = 'own';
      saveMemory();
      await usePicture();
      return;
    }
  }
  if (mine !== choosing) {
    loaded?.image.close();
    return;
  }
  scene.image?.close();
  if (scene.imageUrl) URL.revokeObjectURL(scene.imageUrl);
  scene.image = loaded?.image || null;
  scene.imageUrl = loaded ? URL.createObjectURL(loaded.blob) : '';
  root.style.setProperty('--pic', loaded ? `url(${scene.imageUrl})` : 'none');
  root.dataset.pic = loaded ? 'on' : 'none';
  await paintScene({ pickTheme: pickTheme && !isOwn() });
  syncPopup();
}

function choosePicture(pic) {
  if (pic === memory.pic) return;
  memory.pic = pic;
  saveMemory();
  // A new picture decides again between dark and light glass.
  if (!isOwn()) remember(THEME_KEY, null);
  syncPopup();
  void usePicture({ pickTheme: true });
}

function setAim(point) {
  memory.points[pictureKey()] = point && point.map((v) => clamp(Math.round(v * 1000) / 1000, 0, 1));
  saveMemory();
  syncPopup();
  void paintScene();
}

// --- Popup ---

const popup = () => byId('picture-pop');
const CHECK = '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';

/** Large pictures: read one at a time and only what can be seen. */
let thumbQueue = Promise.resolve();
let thumbWatcher = null;

function watchThumbs() {
  thumbWatcher?.disconnect();
  thumbWatcher = new IntersectionObserver((entries) => {
    for (const { isIntersecting, target } of entries) {
      if (!isIntersecting) continue;
      thumbWatcher.unobserve(target);
      thumbQueue = thumbQueue.then(() => drawThumb(target)).catch(() => target.replaceWith(el('span', 'none', '打不开')));
    }
  }, { root: byId('picture-list'), rootMargin: '60px' });
  for (const canvas of byId('picture-list').querySelectorAll('canvas')) thumbWatcher.observe(canvas);
}

async function drawThumb(canvas) {
  if (!canvas.isConnected) return;
  const { image } = await readPicture(canvas.dataset.key);
  const scale = Math.max(canvas.width / image.width, canvas.height / image.height);
  const w = image.width * scale;
  const h = image.height * scale;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, (canvas.width - w) / 2, (canvas.height - h) * 0.3, w, h);
  image.close();
}

function renderThumbs() {
  const option = (pic, label, key) => {
    const button = el('button', '');
    button.type = 'button';
    button.dataset.pic = pic;
    button.setAttribute('role', 'radio');
    button.title = label;
    if (key) {
      const canvas = document.createElement('canvas');
      canvas.width = 168;
      canvas.height = 105;
      canvas.dataset.key = key;
      button.append(canvas);
      if (key.startsWith('own:')) button.append(el('em', '', label));
      else button.setAttribute('aria-label', label);
    } else {
      button.append(el('span', 'none', label));
    }
    button.insertAdjacentHTML('beforeend', CHECK);
    return button;
  };
  byId('picture-list').replaceChildren(
    option('none', '不用图片', ''),
    option('own', '自带插画', theme() === 'dark' ? 'own:dusk' : 'own:day'),
    ...scene.names.map((name) => option(name, name, name))
  );
  byId('picture-folder').textContent = scene.folder || '还没有选择文件夹';
  byId('picture-folder').title = scene.folder;
  byId('btn-picture-folder').textContent = scene.folder ? '换文件夹' : '选择文件夹';
  watchThumbs();
}

function syncPopup() {
  if (popup().hidden) return;
  const buttons = [...byId('picture-list').children];
  const chosen = buttons.find((b) => b.dataset.pic === memory.pic);
  for (const button of buttons) {
    button.setAttribute('aria-checked', String(button === chosen));
    button.tabIndex = button === (chosen || buttons[0]) ? 0 : -1;
  }
  const box = byId('picture-aim');
  box.hidden = !scene.image;
  byId('aim-head').hidden = !scene.image;
  if (!scene.image) return;
  box.style.aspectRatio = `${scene.image.width} / ${scene.image.height}`;
  const point = pointOf(pictureKey());
  const dot = box.firstElementChild;
  dot.hidden = !point;
  byId('btn-aim-off').hidden = !point;
  if (point) {
    dot.style.left = `${point[0] * 100}%`;
    dot.style.top = `${point[1] * 100}%`;
  }
}

function showPictures({ folder, names }) {
  const same = folder === scene.folder && names.join('\n') === scene.names.join('\n') && byId('picture-list').childElementCount;
  Object.assign(scene, { folder, names });
  const list = byId('picture-list');
  const hadFocus = list.contains(document.activeElement);
  if (!same) renderThumbs();
  syncPopup();
  if (hadFocus && !same) list.querySelector('[tabindex="0"]')?.focus({ preventScroll: true });
}

/** Returns whether it was open. */
function closePopup() {
  if (popup().hidden) return false;
  const hadFocus = popup().contains(document.activeElement);
  popup().hidden = true;
  byId('btn-pictures').setAttribute('aria-expanded', 'false');
  if (hadFocus) byId('btn-pictures').focus();
  return true;
}

async function openPopup() {
  popup().hidden = false;
  byId('btn-pictures').setAttribute('aria-expanded', 'true');
  renderThumbs();
  syncPopup();
  byId('picture-list').querySelector('[tabindex="0"]').focus({ preventScroll: true });
  try {
    const { data } = await requestJson('/api/pictures', { noCoalesce: true });
    showPictures(data);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function bindPopup() {
  byId('btn-pictures').addEventListener('click', () => {
    if (!closePopup()) void openPopup();
  });
  byId('btn-pictures-close').addEventListener('click', closePopup);
  document.addEventListener('pointerdown', (ev) => {
    if (!ev.target.closest('#picture-pop, #btn-pictures')) closePopup();
  });
  // Also when Tab has left it.
  addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || document.querySelector('.modal-backdrop:not([hidden])') || !closePopup()) return;
    ev.stopPropagation();
  }, true);

  const list = byId('picture-list');
  list.addEventListener('click', (ev) => {
    const button = ev.target.closest('button');
    if (button) choosePicture(button.dataset.pic);
  });
  list.addEventListener('keydown', (ev) => {
    const step = { ArrowLeft: -1, ArrowUp: -4, ArrowRight: 1, ArrowDown: 4 }[ev.key];
    if (!step) return;
    ev.preventDefault();
    const buttons = [...list.children];
    const next = buttons[clamp(buttons.indexOf(document.activeElement) + step, 0, buttons.length - 1)];
    next.focus();
    choosePicture(next.dataset.pic);
  });

  byId('btn-picture-folder').addEventListener('click', async (ev) => {
    const button = ev.currentTarget;
    button.disabled = true;
    try {
      const before = scene.folder;
      const { data } = await requestJson('/api/pictures/pick-folder', { method: 'POST' });
      showPictures(data);
      if (!data.picked) return;
      if (!data.names.length) showToast('这个文件夹里没有图片，支持 JPG、PNG、WebP、AVIF、BMP 和 GIF', 'warn', 5000);
      // The picture in use may be from the folder before, which can no longer be read.
      if (isOwn() || data.folder === before) return;
      if (!data.names.includes(memory.pic)) choosePicture('own');
      else void usePicture({ pickTheme: true }); // Another picture with the same name.
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      button.disabled = false;
    }
  });

  const aim = byId('picture-aim');
  aim.addEventListener('click', (ev) => {
    const box = aim.getBoundingClientRect();
    setAim([(ev.clientX - box.x) / box.width, (ev.clientY - box.y) / box.height]);
  });
  aim.addEventListener('keydown', (ev) => {
    const step = { ArrowLeft: [-0.04, 0], ArrowRight: [0.04, 0], ArrowUp: [0, -0.05], ArrowDown: [0, 0.05] }[ev.key];
    if (!step) return;
    ev.preventDefault();
    const [x, y] = pointOf(pictureKey()) || [0.5, 0.5];
    setAim([x + step[0], y + step[1]]);
  });
  byId('btn-aim-off').addEventListener('click', () => {
    setAim(null);
    aim.focus();
  });

  const clear = byId('picture-clear');
  clear.value = memory.clear;
  clear.addEventListener('input', () => {
    const wasClear = memory.clear > GLASS_LIMIT;
    memory.clear = Number(clear.value);
    if (wasClear !== (memory.clear > GLASS_LIMIT)) void paintScene();
    else applyTints();
  });
  clear.addEventListener('change', saveMemory);

  byId('btn-old-page').addEventListener('click', () => {
    remember('jav_sub.page', 'v1');
    location.href = '/v1/';
  });
}

export function initScene() {
  root = document.documentElement;
  try {
    const saved = JSON.parse(recall(MEMORY_KEY)) || {};
    if (typeof saved.pic === 'string' && saved.pic) memory.pic = saved.pic;
    if (saved.points && typeof saved.points === 'object') memory.points = saved.points;
    if (Number.isFinite(saved.clear)) {
      const value = clamp(saved.clear, 0, 100);
      memory.clear = saved.clearVersion === 2 ? value : Math.round(value * GLASS_LIMIT / 100);
      if (saved.clearVersion !== 2) saveMemory();
    }
  } catch {
    // Start with the drawn picture
  }
  const pinned = recall(THEME_KEY);
  setTheme(['dark', 'light'].includes(pinned) ? pinned : theme());
  byId('btn-theme-toggle').addEventListener('click', () => {
    const next = theme() === 'dark' ? 'light' : 'dark';
    setTheme(next);
    remember(THEME_KEY, next);
    if (memory.pic === 'own') void usePicture();
    else void paintScene();
  });
  bindPopup();
  let timer = 0;
  addEventListener('resize', () => {
    clearTimeout(timer);
    timer = setTimeout(() => void paintScene(), 80);
  });
  void usePicture({ pickTheme: true });
}
