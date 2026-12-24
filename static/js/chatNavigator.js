// In-Chat Find & Conversation Turn Outline Navigator.
// Non-modal floating bar anchored in the chat area for searching inside the
// active conversation (including unloaded older pages) and jumping across turns.

import { escapeHtmlText as esc } from './shared/domain/html.js';

function _contentToPlainText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .filter((b) => b && b.type === 'text' && typeof b.text === 'string')
      .map((b) => b.text)
      .join('\n');
  }
  return '';
}

function _isSyntheticUserContinue(text) {
  const trimmed = String(text || '').trim();
  return (
    trimmed === 'Continue where you left off' ||
    trimmed.startsWith('Your message was cut off.') ||
    trimmed.startsWith('Your previous response was interrupted.') ||
    text.includes('[Instruction: Rewrite') ||
    text.includes('[Instruction: Explain')
  );
}

/**
 * Normalize full session history entries from `/api/history/{sid}` into the
 * message descriptor shape used by Find and Outline.
 */
export function normalizeHistoryMessages(history = []) {
  const out = [];
  for (const msg of Array.isArray(history) ? history : []) {
    if (!msg) continue;
    const meta = msg.metadata || {};
    if (meta.hidden) continue;
    let role = msg.role;
    let text = _contentToPlainText(msg.content);
    if (role === 'user' && meta.group_peer === true && typeof meta.group_model === 'string' && meta.group_model) {
      const prefix = `[${meta.group_model}]: `;
      if (text.startsWith(prefix)) {
        role = 'assistant';
        text = text.slice(prefix.length);
      }
    }
    if (role !== 'user' && role !== 'assistant') continue;
    if (role === 'user' && _isSyntheticUserContinue(text)) continue;
    out.push({
      el: null,
      role,
      id: meta._db_id || '',
      text,
      hasCode: role === 'assistant' && text.includes('```'),
      hasTools:
        role === 'assistant' &&
        !!(
          (Array.isArray(meta.tool_calls) && meta.tool_calls.length) ||
          (Array.isArray(meta.agent_rounds) && meta.agent_rounds.length)
        ),
    });
  }
  return out;
}

/**
 * Pure helper: extract turn entries from message descriptors `{ role, text, id, hasCode, hasTools }`.
 */
export function buildTurnOutline(messages = [], filterQuery = '') {
  const q = String(filterQuery || '')
    .trim()
    .toLowerCase();
  const turns = [];
  let turnNum = 0;
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (!m || m.role !== 'user') continue;
    turnNum++;
    const next = messages[i + 1];
    const reply = next && next.role === 'assistant' ? next : null;
    const rawText = String(m.text || '')
      .replace(/\s+/g, ' ')
      .trim();
    const preview = rawText.length > 96 ? rawText.slice(0, 96) + '…' : rawText || '(empty prompt)';
    if (q) {
      const hay = `${rawText} ${reply ? String(reply.text || '') : ''}`.toLowerCase();
      if (!hay.includes(q)) continue;
    }
    turns.push({
      turnNumber: turnNum,
      msgIndex: i,
      id: m.id || '',
      preview,
      hasCode: !!(reply && reply.hasCode),
      hasTools: !!(reply && reply.hasTools),
    });
  }
  return turns;
}

/**
 * Pure helper: find message indices matching `query` (case-insensitive) and
 * count total occurrences across messages.
 */
export function findMessageMatches(messages = [], query = '') {
  const q = String(query || '')
    .trim()
    .toLowerCase();
  if (!q) return { indices: [], totalOccurrences: 0 };
  const indices = [];
  let totalOccurrences = 0;
  for (let i = 0; i < messages.length; i++) {
    const text = String(messages[i]?.text || '').toLowerCase();
    if (!text) continue;
    let pos = text.indexOf(q);
    if (pos === -1) continue;
    indices.push(i);
    while (pos !== -1) {
      totalOccurrences++;
      pos = text.indexOf(q, pos + q.length);
    }
  }
  return { indices, totalOccurrences };
}

let _barEl = null;
let _mode = 'find'; // 'find' | 'outline'
let _matches = []; // array of { el, id, text }
let _activeMatchIdx = -1;
let _activeMatchFocused = false;
let _lastFocused = null;
let _cachedFullHistory = null; // { sessionId, messages }
let _historyFetchCtrl = null;
let _loadingFullHistory = false;
let _focusSeq = 0;
let _deferredFocusTimer = null;

function _cancelDeferredFocus() {
  if (_deferredFocusTimer) {
    clearTimeout(_deferredFocusTimer);
    _deferredFocusTimer = null;
  }
}

function _readDomMessages() {
  const history = document.getElementById('chat-history');
  if (!history) return [];
  const nodes = Array.from(history.querySelectorAll('.msg'));
  return nodes.map((el) => {
    const isUser = el.classList.contains('msg-user');
    const body = el.querySelector('.body') || el;
    return {
      el,
      role: isUser ? 'user' : 'assistant',
      id: el.dataset?.dbId || '',
      text: body.textContent || '',
      hasCode: !!el.querySelector('pre code'),
      hasTools: !!el.querySelector('.agent-thread, .tool-call-card'),
    };
  });
}

function _findRenderedElById(id) {
  const history = document.getElementById('chat-history');
  if (!history || !id) return null;
  if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
    return history.querySelector(`.msg[data-db-id="${CSS.escape(id)}"]`);
  }
  return Array.from(history.querySelectorAll('.msg[data-db-id]')).find((el) => el.dataset.dbId === id) || null;
}

function _getSourceMessages() {
  const domMessages = _readDomMessages();
  const sid = window.sessionModule?.getCurrentSessionId?.();
  if (sid && _cachedFullHistory && _cachedFullHistory.sessionId === sid) {
    const domById = new Map();
    for (const m of domMessages) {
      if (m.id) domById.set(m.id, m.el);
    }
    const knownIds = new Set();
    const merged = _cachedFullHistory.messages.map((m) => {
      if (m.id) knownIds.add(m.id);
      return {
        ...m,
        el: (m.id && domById.get(m.id)) || null,
      };
    });
    // Include newly sent live messages appended after the full-history snapshot
    for (const m of domMessages) {
      if (!m.id || !knownIds.has(m.id)) {
        merged.push(m);
      }
    }
    return merged;
  }
  return domMessages;
}

function _maybeLoadFullHistory() {
  const sm = window.sessionModule;
  const sid = sm?.getCurrentSessionId?.();
  if (!sid || !sm?.hasMoreHistoryBefore?.()) return;
  if (_cachedFullHistory && _cachedFullHistory.sessionId === sid) return;
  if (_historyFetchCtrl) {
    try {
      _historyFetchCtrl.abort();
    } catch (_) {}
  }
  const ctrl = new AbortController();
  _historyFetchCtrl = ctrl;
  _loadingFullHistory = true;
  fetch(`${window.location.origin}/api/history/${encodeURIComponent(sid)}`, {
    credentials: 'same-origin',
    signal: ctrl.signal,
  })
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data || !Array.isArray(data.history)) return;
      if (window.sessionModule?.getCurrentSessionId?.() !== sid) return;
      _cachedFullHistory = {
        sessionId: sid,
        messages: normalizeHistoryMessages(data.history),
      };
    })
    .catch((err) => {
      if (err && err.name !== 'AbortError') {
        console.warn('chatNavigator full history fetch failed:', err);
      }
    })
    .finally(() => {
      if (_historyFetchCtrl === ctrl) {
        _historyFetchCtrl = null;
        _loadingFullHistory = false;
      }
      if (isOpen()) _updateFindUI();
    });
}

function _clearHighlights() {
  const history = document.getElementById('chat-history');
  if (!history) return;
  history.querySelectorAll('.chat-nav-match, .chat-nav-match-active').forEach((el) => {
    el.classList.remove('chat-nav-match', 'chat-nav-match-active');
  });
}

function _pulseAndScroll(el) {
  if (!el || !el.isConnected) return;
  const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
  el.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'center' });
  el.classList.remove('msg-jump-highlight');
  void el.offsetWidth;
  el.classList.add('msg-jump-highlight');
  setTimeout(() => el.classList.remove('msg-jump-highlight'), 1800);
}

async function _focusEntry(entry, { markActive = false, allowLoadOlder = true } = {}) {
  if (!entry) return;
  _cancelDeferredFocus();
  const seq = ++_focusSeq;
  let el = entry.el && entry.el.isConnected ? entry.el : _findRenderedElById(entry.id);
  if (!el && allowLoadOlder && entry.id && window.sessionModule?.scrollToMessage) {
    const ok = await window.sessionModule.scrollToMessage(entry.id, {
      shouldAbort: () => seq !== _focusSeq || !isOpen(),
    });
    if (!ok || seq !== _focusSeq || !isOpen()) return;
    el = _findRenderedElById(entry.id);
    if (el) {
      entry.el = el;
      _activeMatchFocused = true;
      if (markActive) el.classList.add('chat-nav-match', 'chat-nav-match-active');
    }
    return;
  }
  if (el) {
    entry.el = el;
    _activeMatchFocused = true;
    if (markActive) el.classList.add('chat-nav-match', 'chat-nav-match-active');
    _pulseAndScroll(el);
  }
}

function _updateFindUI() {
  if (!_barEl) return;
  _cancelDeferredFocus();
  _focusSeq++;
  const input = _barEl.querySelector('#chat-nav-input');
  const countEl = _barEl.querySelector('#chat-nav-count');
  const prevBtn = _barEl.querySelector('#chat-nav-prev');
  const nextBtn = _barEl.querySelector('#chat-nav-next');
  const outlineEl = _barEl.querySelector('#chat-nav-outline');

  const query = input ? input.value : '';
  const messages = _getSourceMessages();

  _clearHighlights();
  _matches = [];
  _activeMatchIdx = -1;
  _activeMatchFocused = false;

  if (_mode === 'find') {
    if (outlineEl) outlineEl.hidden = true;
    const { indices, totalOccurrences } = findMessageMatches(messages, query);
    _matches = indices.map((i) => messages[i]);
    _matches.forEach((m) => {
      if (m.el) m.el.classList.add('chat-nav-match');
    });

    if (_loadingFullHistory) {
      if (countEl) countEl.textContent = 'Loading…';
    } else if (!query.trim()) {
      if (countEl) countEl.textContent = `${messages.length} msgs`;
    } else if (_matches.length === 0) {
      if (countEl) countEl.textContent = '0 matches';
    } else {
      _activeMatchIdx = 0;
      const firstMatch = _matches[0];
      if (firstMatch.el && firstMatch.el.isConnected) {
        _focusEntry(firstMatch, { markActive: true, allowLoadOlder: false });
      } else {
        // Avoid firing older-page fetches on every raw keystroke; load once typing pauses
        // (or immediately when the user presses Enter / Prev / Next).
        const scheduledSeq = _focusSeq;
        _deferredFocusTimer = setTimeout(() => {
          _deferredFocusTimer = null;
          if (scheduledSeq !== _focusSeq || !isOpen() || _matches[0] !== firstMatch) return;
          _focusEntry(firstMatch, { markActive: true, allowLoadOlder: true });
        }, 320);
      }
      if (countEl) {
        countEl.textContent =
          totalOccurrences > _matches.length
            ? `1 / ${_matches.length} (${totalOccurrences})`
            : `1 / ${_matches.length}`;
      }
    }
    if (prevBtn) prevBtn.disabled = _matches.length === 0;
    if (nextBtn) nextBtn.disabled = _matches.length === 0;
    return;
  }

  // Outline mode
  if (prevBtn) prevBtn.disabled = true;
  if (nextBtn) nextBtn.disabled = true;
  const turns = buildTurnOutline(messages, query);
  if (countEl) {
    countEl.textContent = _loadingFullHistory ? 'Loading…' : `${turns.length} turn${turns.length === 1 ? '' : 's'}`;
  }
  if (!outlineEl) return;
  outlineEl.hidden = false;

  if (!turns.length) {
    outlineEl.innerHTML = '<div class="chat-nav-empty">No matching turns in this chat</div>';
    return;
  }

  outlineEl.innerHTML = turns
    .map((t) => {
      const badges = [
        t.hasCode ? '<span class="chat-nav-tag">code</span>' : '',
        t.hasTools ? '<span class="chat-nav-tag">tools</span>' : '',
      ]
        .filter(Boolean)
        .join('');
      return `<button type="button" class="chat-nav-turn" data-msg-index="${t.msgIndex}">
      <span class="chat-nav-turn-num">#${t.turnNumber}</span>
      <span class="chat-nav-turn-text">${esc(t.preview)}</span>
      ${badges}
    </button>`;
    })
    .join('');

  outlineEl.querySelectorAll('.chat-nav-turn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.msgIndex);
      const target = messages[idx];
      if (target) _focusEntry(target);
    });
  });
}

function _stepMatch(delta) {
  if (!_matches.length) return;
  _cancelDeferredFocus();
  if (_activeMatchIdx === 0 && !_activeMatchFocused && delta > 0) {
    const first = _matches[0];
    if (first) _focusEntry(first, { markActive: true, allowLoadOlder: true });
    const countEl = _barEl?.querySelector('#chat-nav-count');
    if (countEl) countEl.textContent = `1 / ${_matches.length}`;
    return;
  }
  const prevEl =
    _activeMatchIdx >= 0 ? _matches[_activeMatchIdx]?.el || _findRenderedElById(_matches[_activeMatchIdx]?.id) : null;
  if (prevEl) prevEl.classList.remove('chat-nav-match-active');
  _activeMatchIdx = (_activeMatchIdx + delta + _matches.length) % _matches.length;
  const target = _matches[_activeMatchIdx];
  if (target) _focusEntry(target, { markActive: true, allowLoadOlder: true });
  const countEl = _barEl?.querySelector('#chat-nav-count');
  if (countEl) countEl.textContent = `${_activeMatchIdx + 1} / ${_matches.length}`;
}

function _syncModeTabs() {
  if (!_barEl) return;
  const input = _barEl.querySelector('#chat-nav-input');
  const navBtns = _barEl.querySelector('.chat-nav-step-btns');
  _barEl.querySelectorAll('.chat-nav-mode-btn').forEach((btn) => {
    const active = btn.dataset.mode === _mode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  if (input) {
    input.placeholder = _mode === 'outline' ? 'Filter turns…' : 'Find in this chat…';
  }
  if (navBtns) navBtns.hidden = _mode !== 'find';
}

function _ensureBar() {
  if (_barEl && _barEl.isConnected) return _barEl;
  const container = document.getElementById('chat-container');
  if (!container) return null;

  const bar = document.createElement('div');
  bar.id = 'chat-nav-bar';
  bar.className = 'chat-nav-bar hidden';
  bar.setAttribute('role', 'region');
  bar.setAttribute('aria-label', 'Find in chat and conversation outline');
  bar.innerHTML = `
    <div class="chat-nav-row">
      <div class="chat-nav-modes">
        <button type="button" class="chat-nav-mode-btn active" data-mode="find" aria-pressed="true">Find</button>
        <button type="button" class="chat-nav-mode-btn" data-mode="outline" aria-pressed="false">Outline</button>
      </div>
      <input type="search" id="chat-nav-input" class="chat-nav-input" placeholder="Find in this chat…" aria-label="Find in this chat" autocomplete="off" />
      <span id="chat-nav-count" class="chat-nav-count" aria-live="polite"></span>
      <div class="chat-nav-step-btns">
        <button type="button" id="chat-nav-prev" class="chat-nav-icon-btn" title="Previous match (Shift+Enter)" aria-label="Previous match">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="18 15 12 9 6 15"/></svg>
        </button>
        <button type="button" id="chat-nav-next" class="chat-nav-icon-btn" title="Next match (Enter)" aria-label="Next match">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
        </button>
      </div>
      <button type="button" id="chat-nav-close" class="chat-nav-icon-btn" title="Close (Esc)" aria-label="Close find bar">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
      </button>
    </div>
    <div id="chat-nav-outline" class="chat-nav-outline" hidden></div>
  `;

  bar.querySelectorAll('.chat-nav-mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      _mode = btn.dataset.mode === 'outline' ? 'outline' : 'find';
      _syncModeTabs();
      _updateFindUI();
      bar.querySelector('#chat-nav-input')?.focus();
    });
  });

  const input = bar.querySelector('#chat-nav-input');
  input.addEventListener('input', () => _updateFindUI());
  input.addEventListener('keydown', (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Enter') {
      e.preventDefault();
      if (_mode === 'find') {
        _stepMatch(e.shiftKey ? -1 : 1);
      } else {
        const firstTurn = bar.querySelector('.chat-nav-turn');
        if (firstTurn) firstTurn.click();
      }
    } else if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      close();
    }
  });

  bar.querySelector('#chat-nav-prev').addEventListener('click', () => _stepMatch(-1));
  bar.querySelector('#chat-nav-next').addEventListener('click', () => _stepMatch(1));
  bar.querySelector('#chat-nav-close').addEventListener('click', () => close());

  container.appendChild(bar);
  _barEl = bar;
  return bar;
}

export function isOpen() {
  return !!(_barEl && !_barEl.classList.contains('hidden'));
}

export function open(mode = 'find') {
  const bar = _ensureBar();
  if (!bar) return;
  if (!isOpen()) {
    _lastFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  }
  _mode = mode === 'outline' ? 'outline' : 'find';
  bar.classList.remove('hidden');
  _syncModeTabs();
  _maybeLoadFullHistory();
  _updateFindUI();
  const input = bar.querySelector('#chat-nav-input');
  if (input) {
    input.focus();
    input.select();
  }
}

export function close() {
  _cancelDeferredFocus();
  _focusSeq++;
  if (_historyFetchCtrl) {
    try {
      _historyFetchCtrl.abort();
    } catch (_) {}
    _historyFetchCtrl = null;
  }
  _loadingFullHistory = false;
  _cachedFullHistory = null;
  _clearHighlights();
  _matches = [];
  _activeMatchIdx = -1;
  _activeMatchFocused = false;
  if (_barEl) {
    _barEl.classList.add('hidden');
  }
  if (_lastFocused && _lastFocused.isConnected && typeof _lastFocused.focus === 'function') {
    try {
      _lastFocused.focus({ preventScroll: true });
    } catch (_) {}
  }
  _lastFocused = null;
}

let _eventsWired = false;
export function init() {
  if (_eventsWired || typeof window === 'undefined') return;
  _eventsWired = true;
  window.addEventListener('odysseus:session-changed', () => {
    _cachedFullHistory = null;
    if (isOpen()) close();
  });
}

const chatNavigatorModule = {
  init,
  open,
  close,
  isOpen,
  normalizeHistoryMessages,
  buildTurnOutline,
  findMessageMatches,
};

export default chatNavigatorModule;
