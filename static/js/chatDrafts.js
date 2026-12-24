// Per-session unsent composer draft persistence.
// Keeps unsent prompts across chat switches and page reloads while strictly
// excluding Incognito / "Nobody" mode sessions.

import { KEYS } from './storage.js';

export const CHAT_DRAFTS_KEY = KEYS.CHAT_DRAFTS;
export const MAX_DRAFTS = 30;
export const MAX_DRAFT_CHARS = 20000;
const _INCOGNITO_SESSIONS_KEY = 'ody-incognito-sessions';

function _defaultStore() {
  try {
    return typeof localStorage !== 'undefined' ? localStorage : null;
  } catch (_) {
    return null;
  }
}

function _readMap(store = _defaultStore()) {
  if (!store) return {};
  try {
    const raw = store.getItem(CHAT_DRAFTS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch (_) {
    return {};
  }
}

function _writeMap(map, store = _defaultStore()) {
  if (!store) return;
  try {
    const entries = Object.entries(map).filter(
      ([id, v]) => id && v && typeof v.text === 'string' && v.text.trim().length > 0,
    );
    if (!entries.length) {
      store.removeItem(CHAT_DRAFTS_KEY);
      return;
    }
    entries.sort((a, b) => (Number(b[1].updatedAt) || 0) - (Number(a[1].updatedAt) || 0));
    const trimmed = Object.fromEntries(entries.slice(0, MAX_DRAFTS));
    store.setItem(CHAT_DRAFTS_KEY, JSON.stringify(trimmed));
  } catch (_) {
    // Ignore storage quota / private-mode errors
  }
}

export function isIncognitoActive() {
  try {
    const chk = document.getElementById('incognito-toggle');
    return !!(chk && chk.checked);
  } catch (_) {
    return false;
  }
}

export function isIncognitoSession(sessionId, { sessionModule = null, sessionStore = null } = {}) {
  if (isIncognitoActive()) return true;
  const id = String(sessionId || '').trim();
  if (!id) return false;
  try {
    const sStore = sessionStore || (typeof sessionStorage !== 'undefined' ? sessionStorage : null);
    if (sStore) {
      const ids = JSON.parse(sStore.getItem(_INCOGNITO_SESSIONS_KEY) || '[]');
      if (Array.isArray(ids) && ids.includes(id)) return true;
    }
  } catch (_) {}
  const meta = sessionModule?.getSessions?.()?.find((s) => s.id === id);
  if (meta && (meta.name === 'Nobody' || meta.name === 'Incognito')) return true;
  return false;
}

export function getDraft(sessionId, store = _defaultStore()) {
  const id = String(sessionId || '').trim();
  if (!id) return '';
  const map = _readMap(store);
  const entry = map[id];
  return entry && typeof entry.text === 'string' ? entry.text : '';
}

export function hasDraft(sessionId, store = _defaultStore()) {
  return getDraft(sessionId, store).trim().length > 0;
}

export function getDraftSessionIds(store = _defaultStore()) {
  const map = _readMap(store);
  const ids = new Set();
  for (const [id, entry] of Object.entries(map)) {
    if (entry && typeof entry.text === 'string' && entry.text.trim().length > 0) {
      ids.add(id);
    }
  }
  return ids;
}

/**
 * Save or delete a draft for `sessionId`.
 * Returns `true` when the session's hasDraft presence toggled (empty <-> non-empty).
 */
export function saveDraft(sessionId, text, { incognito = false, store = _defaultStore(), now = Date.now } = {}) {
  const id = String(sessionId || '').trim();
  if (!id || incognito) return false;
  const map = _readMap(store);
  const hadDraft = !!(map[id] && typeof map[id].text === 'string' && map[id].text.trim().length > 0);
  const value = typeof text === 'string' ? text.slice(0, MAX_DRAFT_CHARS) : '';
  const hasNow = value.trim().length > 0;

  if (!hasNow) {
    if (!hadDraft && !(id in map)) return false;
    delete map[id];
    _writeMap(map, store);
    return hadDraft !== hasNow;
  }

  map[id] = { text: value, updatedAt: typeof now === 'function' ? now() : Date.now() };
  _writeMap(map, store);
  return hadDraft !== hasNow;
}

export function clearDraft(sessionId, store = _defaultStore()) {
  return saveDraft(sessionId, '', { incognito: false, store });
}

function _syncSidebarBadge(sessionId, present) {
  if (typeof document === 'undefined' || !sessionId) return;
  const escaped =
    typeof CSS !== 'undefined' && typeof CSS.escape === 'function'
      ? CSS.escape(sessionId)
      : sessionId.replace(/"/g, '\\"');
  const row = document.querySelector(`.session-item[data-session-id="${escaped}"]`);
  if (!row) return;
  const existing = row.querySelector('.session-draft-badge');
  if (present && !existing) {
    const badge = document.createElement('span');
    badge.className = 'session-draft-badge';
    badge.textContent = 'Draft';
    badge.title = 'Unsent draft saved';
    const actions = row.querySelector('.session-actions, .session-kebab-btn');
    if (actions) row.insertBefore(badge, actions);
    else row.appendChild(badge);
  } else if (!present && existing) {
    existing.remove();
  }
}

let _wired = false;
let _saveTimer = null;
let _pending = null; // { sessionId, value, incognito }

export function cancelPending() {
  if (_saveTimer) {
    clearTimeout(_saveTimer);
    _saveTimer = null;
  }
  _pending = null;
}

export function flushForSession(sessionId, value, { incognito = false } = {}) {
  cancelPending();
  if (!sessionId || incognito) return false;
  const toggled = saveDraft(sessionId, value, { incognito: false });
  if (toggled) _syncSidebarBadge(sessionId, hasDraft(sessionId));
  return toggled;
}

export function initComposerDrafts({ sessionModule } = {}) {
  if (_wired || typeof document === 'undefined') return;
  _wired = true;

  const commitPending = () => {
    const snap = _pending;
    cancelPending();
    if (!snap || !snap.sessionId || snap.incognito) return;
    if (isIncognitoSession(snap.sessionId, { sessionModule })) return;
    const toggled = saveDraft(snap.sessionId, snap.value, { incognito: false });
    if (toggled) _syncSidebarBadge(snap.sessionId, hasDraft(snap.sessionId));
  };

  const flushActive = () => {
    if (_pending) {
      commitPending();
      return;
    }
    const input = document.getElementById('message');
    const sid = sessionModule?.getCurrentSessionId?.();
    if (!input || input.disabled || !sid) return;
    if (
      typeof sessionModule?.getComposerOwnerSessionId === 'function' &&
      sessionModule.getComposerOwnerSessionId() !== sid
    ) {
      return;
    }
    if (isIncognitoSession(sid, { sessionModule })) return;
    const toggled = saveDraft(sid, input.value, { incognito: false });
    if (toggled) _syncSidebarBadge(sid, hasDraft(sid));
  };

  const bindInput = () => {
    const input = document.getElementById('message');
    if (!input || input.dataset.draftBound === '1') return;
    input.dataset.draftBound = '1';
    input.addEventListener('input', () => {
      const sid = sessionModule?.getCurrentSessionId?.();
      if (!sid) {
        cancelPending();
        return;
      }
      if (
        typeof sessionModule?.getComposerOwnerSessionId === 'function' &&
        sessionModule.getComposerOwnerSessionId() !== sid
      ) {
        cancelPending();
        return;
      }
      const incog = isIncognitoSession(sid, { sessionModule });
      if (incog) {
        cancelPending();
        return;
      }
      _pending = { sessionId: sid, value: input.value, incognito: false };
      if (_saveTimer) clearTimeout(_saveTimer);
      _saveTimer = setTimeout(commitPending, 250);
    });
  };

  bindInput();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bindInput, { once: true });
  }
  window.addEventListener('beforeunload', flushActive);
}

const chatDraftsModule = {
  CHAT_DRAFTS_KEY,
  MAX_DRAFTS,
  MAX_DRAFT_CHARS,
  isIncognitoActive,
  isIncognitoSession,
  getDraft,
  hasDraft,
  getDraftSessionIds,
  saveDraft,
  clearDraft,
  cancelPending,
  flushForSession,
  syncSidebarBadge: _syncSidebarBadge,
  initComposerDrafts,
};

export default chatDraftsModule;
