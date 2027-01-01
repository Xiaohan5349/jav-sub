// DOM helpers, non-blocking Toast notifications, the log, searchable combobox, and paste menu.

export function byId(id) {
  return document.getElementById(id);
}

export function el(tag, className, ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children);
  return node;
}

/** Replaces the options only: the button inside a select shows the chosen one and has to stay. */
export function setOptions(select, options) {
  for (const option of [...select.options]) option.remove();
  select.append(...options);
}

export function showToast(message, kind = 'info', durationMs = 3400) {
  const root = byId('toast-root');
  if (!root || !message) return;
  const item = document.createElement('div');
  item.className = `toast-item ${kind}`;
  item.textContent = String(message);
  root.appendChild(item);
  window.setTimeout(() => {
    item.remove();
  }, durationMs);
}

// Whether the log stays at its newest line. A collapsed log has no scroll position to tell this from.
let logFollows = true;
// Warnings and errors since the log was last open.
let logUnseen = 0;

function scrollLogToEnd(viewport) {
  viewport.scrollTop = viewport.scrollHeight;
}

function setLogUnseen(count) {
  logUnseen = count;
  byId('log-unseen').hidden = count === 0;
  byId('log-unseen').textContent = `${count} 条提醒`;
}

export function appendLogLine(message, level = 'info') {
  const viewport = byId('log-scroll');
  if (!viewport || !message) return;
  const line = document.createElement('div');
  const safeLevel = ['info', 'warn', 'stage-error'].includes(level) ? level : 'info';
  line.className = `log-line ${safeLevel}`;
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, '0');
  const mm = String(now.getMinutes()).padStart(2, '0');
  const ss = String(now.getSeconds()).padStart(2, '0');
  line.textContent = `[${hh}:${mm}:${ss}] ${message}`;
  viewport.appendChild(line);
  while (viewport.childElementCount > 400) {
    viewport.firstElementChild.remove();
  }
  if (logFollows) scrollLogToEnd(viewport);
  byId('log-latest').textContent = line.textContent;
  if (safeLevel !== 'info' && byId('log-pane').classList.contains('is-collapsed')) setLogUnseen(logUnseen + 1);
}

export function initLogControls() {
  const btnClear = byId('log-clear');
  const btnCopy = byId('log-copy-all');
  const btnToggle = byId('btn-log-toggle');
  const pane = byId('log-pane');
  const viewport = byId('log-scroll');

  if (viewport) {
    viewport.addEventListener('scroll', () => {
      if (viewport.clientHeight === 0) return;
      logFollows = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40;
    });
  }

  if (btnToggle && pane) {
    try {
      if (localStorage.getItem('jav_sub.log_collapsed') === '0') {
        pane.classList.remove('is-collapsed');
        btnToggle.setAttribute('aria-expanded', 'true');
      }
    } catch {
      // Ignore storage access errors
    }
    btnToggle.addEventListener('click', () => {
      const collapsed = pane.classList.toggle('is-collapsed');
      btnToggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      if (!collapsed) setLogUnseen(0);
      if (!collapsed && viewport && logFollows) scrollLogToEnd(viewport);
      try {
        localStorage.setItem('jav_sub.log_collapsed', collapsed ? '1' : '0');
      } catch {
        // Ignore storage access errors
      }
    });
  }

  if (btnClear && viewport) {
    btnClear.addEventListener('click', () => {
      viewport.textContent = '';
      byId('log-latest').textContent = '';
      logFollows = true;
    });
  }
  if (btnCopy && viewport) {
    btnCopy.addEventListener('click', async () => {
      const text = Array.from(viewport.children).map((el) => el.textContent).join('\n');
      if (!text) {
        showToast('当前没有可复制的日志', 'info');
        return;
      }
      try {
        await navigator.clipboard.writeText(text);
        showToast('已复制全部日志', 'ok');
      } catch {
        showToast('复制失败，请手动选中复制', 'warn');
      }
    });
  }
}

/** Tab stays in the dialog on top instead of reaching the buttons behind it. */
export function initFocusLoop() {
  document.addEventListener('keydown', (ev) => {
    const dialog = ev.key === 'Tab' && [...document.querySelectorAll('.modal-backdrop:not([hidden])')].at(-1);
    if (!dialog) return;
    const stops = [...dialog.querySelectorAll('button, input, select, textarea, summary, a[href], [tabindex]')]
      .filter((e) => e.tabIndex >= 0 && !e.disabled && e.checkVisibility() && !e.parentElement.closest('select'));
    if (!stops.length) return;
    const [first, last] = [stops[0], stops.at(-1)];
    const inside = dialog.contains(document.activeElement);
    if (inside && document.activeElement !== (ev.shiftKey ? first : last)) return;
    ev.preventDefault();
    (ev.shiftKey ? last : first).focus();
  });
}

export function createModelCombobox(inputEl, listEl) {
  let allModels = [];

  // On top of everything: the board it belongs to is too low for a list.
  const open = () => {
    const box = inputEl.getBoundingClientRect();
    listEl.hidden = false;
    if (!listEl.matches(':popover-open')) listEl.showPopover();
    listEl.style.left = `${box.left}px`;
    listEl.style.top = `${box.bottom + 4}px`;
    listEl.style.width = `${box.width}px`;
    listEl.style.maxHeight = `${Math.max(80, Math.min(240, innerHeight - box.bottom - 16))}px`;
  };
  const close = () => {
    if (listEl.matches(':popover-open')) listEl.hidePopover();
    listEl.hidden = true;
  };
  addEventListener('resize', close);
  addEventListener('scroll', (ev) => {
    if (ev.target !== inputEl && ev.target.contains(inputEl)) close();
  }, true);

  function renderFiltered(filterText) {
    const q = (filterText || '').trim().toLowerCase();
    const matched = q ? allModels.filter((m) => m.toLowerCase().includes(q)) : allModels;
    listEl.textContent = '';
    if (!matched.length) {
      close();
      return;
    }
    for (const modelId of matched.slice(0, 120)) {
      const li = document.createElement('li');
      li.textContent = modelId;
      li.addEventListener('mousedown', (ev) => {
        ev.preventDefault();
        inputEl.value = modelId;
        inputEl.dispatchEvent(new Event('input', { bubbles: true }));
        inputEl.dispatchEvent(new Event('change', { bubbles: true }));
        close();
      });
      listEl.appendChild(li);
    }
    open();
  }

  inputEl.addEventListener('focus', () => {
    if (allModels.length) renderFiltered('');
  });
  inputEl.addEventListener('input', () => {
    renderFiltered(inputEl.value);
  });
  inputEl.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') close();
  });
  inputEl.addEventListener('blur', () => {
    window.setTimeout(close, 150);
  });

  return {
    setOptions(models) {
      allModels = Array.isArray(models) ? models.slice() : [];
    },
  };
}

const TEXT_INPUT_TYPES = new Set(['text', 'password', 'search', 'url', 'tel', 'email']);

export function initInputPasteContextMenu() {
  let activeMenu = null;
  const closeMenu = () => {
    if (activeMenu) {
      activeMenu.remove();
      activeMenu = null;
    }
  };
  document.addEventListener('click', closeMenu);
  // Capturing and stopping: the dialog below the menu stays open.
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape' || !activeMenu) return;
    ev.stopImmediatePropagation();
    closeMenu();
  }, true);
  document.addEventListener('contextmenu', (ev) => {
    const target = ev.target;
    const isEditableText =
      target instanceof HTMLTextAreaElement ||
      (target instanceof HTMLInputElement && TEXT_INPUT_TYPES.has((target.type || 'text').toLowerCase()));
    if (!isEditableText || target.disabled || target.readOnly) {
      return;
    }
    ev.preventDefault();
    closeMenu();
    const start = target.selectionStart ?? 0;
    const end = target.selectionEnd ?? 0;
    const hasSelection = end > start;
    const selectedText = hasSelection ? target.value.slice(start, end) : '';

    const menu = document.createElement('div');
    menu.className = 'ctx-paste-menu';
    menu.style.left = `${Math.min(ev.clientX, window.innerWidth - 120)}px`;
    menu.style.top = `${Math.min(ev.clientY, window.innerHeight - 132)}px`;

    const addAction = (label, disabled, handler) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = label;
      btn.disabled = disabled;
      btn.addEventListener('click', async () => {
        closeMenu();
        await handler();
      });
      menu.appendChild(btn);
    };

    addAction('剪切', !hasSelection, async () => {
      try {
        await navigator.clipboard.writeText(selectedText);
        target.setRangeText('', start, end, 'start');
        target.dispatchEvent(new Event('input', { bubbles: true }));
      } catch {
        showToast('无法写入剪贴板，请使用 Ctrl+X', 'warn');
      }
    });
    addAction('复制', !hasSelection, async () => {
      try {
        await navigator.clipboard.writeText(selectedText);
      } catch {
        showToast('无法写入剪贴板，请使用 Ctrl+C', 'warn');
      }
    });
    addAction('粘贴', false, async () => {
      try {
        const clip = await navigator.clipboard.readText();
        if (clip) {
          const s = target.selectionStart ?? target.value.length;
          const e = target.selectionEnd ?? target.value.length;
          target.setRangeText(clip, s, e, 'end');
          target.dispatchEvent(new Event('input', { bubbles: true }));
        }
      } catch {
        showToast('无法读取剪贴板，请使用 Ctrl+V 粘贴', 'warn');
      }
    });
    addAction('全选', !target.value.length, async () => {
      target.focus();
      target.select();
    });

    document.body.appendChild(menu);
    activeMenu = menu;
  });
}

function appendInlineMarkdown(parent, text) {
  const src = String(text || '');
  let pos = 0;
  const len = src.length;
  while (pos < len) {
    const nextCode = src.indexOf('`', pos);
    const nextBold = src.indexOf('**', pos);
    let hitPos = -1;
    let hitKind = '';
    if (nextCode >= 0 && (nextBold < 0 || nextCode < nextBold)) {
      hitPos = nextCode;
      hitKind = 'code';
    } else if (nextBold >= 0) {
      hitPos = nextBold;
      hitKind = 'bold';
    }
    if (hitPos < 0) {
      parent.appendChild(document.createTextNode(src.slice(pos)));
      return;
    }
    if (hitPos > pos) {
      parent.appendChild(document.createTextNode(src.slice(pos, hitPos)));
    }
    if (hitKind === 'code') {
      const end = src.indexOf('`', hitPos + 1);
      if (end > hitPos + 1) {
        const el = document.createElement('code');
        el.className = 'rn-code';
        el.textContent = src.slice(hitPos + 1, end);
        parent.appendChild(el);
        pos = end + 1;
        continue;
      }
      parent.appendChild(document.createTextNode('`'));
      pos = hitPos + 1;
    } else {
      const end = src.indexOf('**', hitPos + 2);
      if (end > hitPos + 2) {
        const el = document.createElement('strong');
        el.textContent = src.slice(hitPos + 2, end);
        parent.appendChild(el);
        pos = end + 2;
        continue;
      }
      parent.appendChild(document.createTextNode('**'));
      pos = hitPos + 2;
    }
  }
}

export function renderReleaseNotesMarkdown(container, markdownText) {
  if (!container) return false;
  container.textContent = '';
  const cleaned = String(markdownText || '').replace(/\r\n/g, '\n').trim();
  if (!cleaned) return false;

  const frag = document.createDocumentFragment();
  let currentList = null;

  const flushList = () => {
    if (currentList) {
      frag.appendChild(currentList);
      currentList = null;
    }
  };

  for (const rawLine of cleaned.split('\n')) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }
    if (/^---+$/.test(line)) {
      flushList();
      const hr = document.createElement('hr');
      hr.className = 'rn-divider';
      frag.appendChild(hr);
      continue;
    }
    const h3 = line.match(/^###\s+(.+)$/);
    if (h3) {
      flushList();
      const el = document.createElement('h5');
      el.className = 'rn-subheading';
      appendInlineMarkdown(el, h3[1]);
      frag.appendChild(el);
      continue;
    }
    const h2 = line.match(/^#{1,2}\s+(.+)$/);
    if (h2) {
      flushList();
      const el = document.createElement('h4');
      el.className = 'rn-heading';
      appendInlineMarkdown(el, h2[1]);
      frag.appendChild(el);
      continue;
    }
    const bullet = line.match(/^[-*·]\s+(.+)$/);
    if (bullet) {
      if (!currentList) {
        currentList = document.createElement('ul');
        currentList.className = 'rn-list';
      }
      const li = document.createElement('li');
      appendInlineMarkdown(li, bullet[1]);
      currentList.appendChild(li);
      continue;
    }
    flushList();
    const p = document.createElement('p');
    p.className = 'rn-para';
    appendInlineMarkdown(p, line);
    frag.appendChild(p);
  }
  flushList();

  container.appendChild(frag);
  return container.childElementCount > 0;
}
