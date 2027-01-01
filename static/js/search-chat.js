// Search Chat & Command Palette Module — Ctrl+K unified switcher for
// conversations, FTS5 message search, actions/tools, and model switching.

import uiModule from './ui.js?v=20261231release104';
import { debounceTrailing } from './shared/platform/debounce.js';
import sessionModule from './sessions.js';
import { IS_MAC } from './platform.js';
import { PALETTE_SCOPES, parsePaletteQuery, formatShortcutHint, buildPaletteSections } from './commandPaletteData.js';

let API_BASE = '';
let selectedIndex = -1;
let flatItems = [];
let activeScope = 'all';
let messageResults = [];
let completedMessageQuery = '';
let inflightMessageQuery = '';
let loadingMessages = false;
let searchSeq = 0;
let activeFetchCtrl = null;
let lastFocusedEl = null;

const SCOPE_LABELS = {
  all: 'All',
  chats: 'Chats',
  messages: 'Messages',
  commands: 'Commands',
  models: 'Models',
};

const ICON_SVG = {
  chat: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
  star: '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
  model:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>',
  action:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
  find: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
  plus: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>',
  tool: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>',
  export:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
};

let results = [];
let rawResults = [];
let currentQuery = '';
const SEARCH_SORT_KEY = 'odysseus-search-sort';
let sortMode = 'relevance';
try {
  const savedSort = localStorage.getItem(SEARCH_SORT_KEY);
  if (['relevance', 'newest', 'oldest'].includes(savedSort)) sortMode = savedSort;
} catch (_) {}

function el(id) {
  return document.getElementById(id);
}
var escapeHtml = uiModule.esc;

function _isElementAvailable(id) {
  const node = el(id);
  if (!node) return false;
  if (node.hidden || node.style.display === 'none') return false;
  return true;
}

function _clickIfPresent(id) {
  const node = el(id);
  if (node) node.click();
}

function _buildCommands() {
  const kb = window._odysseusKeybinds || {};
  const fmt = (key) => formatShortcutHint(kb[key] || '', IS_MAC);
  const hasSession = !!(sessionModule && sessionModule.getCurrentSessionId && sessionModule.getCurrentSessionId());

  const defs = [
    {
      id: 'new-chat',
      label: 'New Chat',
      description: 'Start a fresh conversation',
      keywords: 'create session conversation',
      shortcut: fmt('new_session'),
      icon: 'plus',
      run: () => _clickIfPresent('sidebar-new-chat-btn'),
    },
    {
      id: 'find-in-chat',
      label: 'Find in Current Chat',
      description: 'Search messages inside this conversation',
      keywords: 'search filter local messages ctrl+shift+f',
      shortcut: fmt('find_in_chat'),
      icon: 'find',
      available: () => hasSession,
      run: () => window.chatNavigatorModule?.open?.('find'),
    },
    {
      id: 'chat-outline',
      label: 'Conversation Outline',
      description: 'Jump between turns in this chat',
      keywords: 'turns toc jump index navigate',
      icon: 'find',
      available: () => hasSession,
      run: () => window.chatNavigatorModule?.open?.('outline'),
    },
    {
      id: 'export-md',
      label: 'Export Chat as Markdown',
      description: 'Download current conversation (.md)',
      keywords: 'download save md transcript',
      icon: 'export',
      available: () => hasSession && _isElementAvailable('export-md-btn'),
      run: () => _clickIfPresent('export-md-btn'),
    },
    {
      id: 'export-json',
      label: 'Export Chat as JSON',
      description: 'Download structured transcript (.json)',
      keywords: 'download save json backup',
      icon: 'export',
      available: () => hasSession && _isElementAvailable('export-json-btn'),
      run: () => _clickIfPresent('export-json-btn'),
    },
    {
      id: 'copy-chat',
      label: 'Copy Chat Transcript',
      description: 'Copy conversation text to clipboard',
      keywords: 'clipboard export share',
      icon: 'export',
      available: () => hasSession,
      run: () => _clickIfPresent('export-copy-btn'),
    },
    {
      id: 'compact-context',
      label: 'Compact Chat Context',
      description: 'Summarize older turns to free context window',
      keywords: 'summarize tokens trim memory',
      icon: 'action',
      available: () => hasSession,
      run: () => _clickIfPresent('export-compact-btn'),
    },
    {
      id: 'toggle-sidebar',
      label: 'Toggle Sidebar',
      description: 'Expand or collapse navigation',
      keywords: 'nav panel layout',
      shortcut: fmt('toggle_sidebar'),
      icon: 'action',
      run: () => _clickIfPresent('hamburger-btn'),
    },
    {
      id: 'toggle-incognito',
      label: 'Toggle Nobody Mode',
      description: 'Private chat without saving history or memory',
      keywords: 'incognito private ephemeral',
      shortcut: fmt('incognito'),
      icon: 'action',
      run: () => _clickIfPresent('incognito-btn'),
    },
    {
      id: 'open-notes',
      label: 'Open Notes',
      description: 'Notes, checklists, and reminders',
      keywords: 'todos notebook markdown',
      shortcut: fmt('open_notes'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-notes-btn'),
      run: () => _clickIfPresent('tool-notes-btn'),
    },
    {
      id: 'open-calendar',
      label: 'Open Calendar',
      description: 'Events and schedules',
      keywords: 'schedule events date',
      shortcut: fmt('open_calendar'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-calendar-btn'),
      run: () => _clickIfPresent('tool-calendar-btn'),
    },
    {
      id: 'open-research',
      label: 'Open Deep Research',
      description: 'Multi-step web research and reports',
      keywords: 'web report sources',
      shortcut: fmt('open_research'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-research-btn'),
      run: () => _clickIfPresent('tool-research-btn'),
    },
    {
      id: 'open-compare',
      label: 'Open Compare',
      description: 'Blind side-by-side model testing',
      keywords: 'arena benchmark battle side by side',
      shortcut: fmt('open_compare'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-compare-btn'),
      run: () => _clickIfPresent('tool-compare-btn'),
    },
    {
      id: 'open-cookbook',
      label: 'Open Cookbook',
      description: 'Local models, Ollama, and hardware fit',
      keywords: 'ollama vllm llama hardware gpu download',
      shortcut: fmt('open_cookbook'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-cookbook-btn'),
      run: () => _clickIfPresent('tool-cookbook-btn'),
    },
    {
      id: 'open-decisions',
      label: 'Open Decisions',
      description: 'Weighted criteria and tradeoff notebook',
      keywords: 'decision matrix pros cons',
      icon: 'tool',
      available: () => _isElementAvailable('tool-decisions-btn'),
      run: () => _clickIfPresent('tool-decisions-btn'),
    },
    {
      id: 'open-gallery',
      label: 'Open Gallery',
      description: 'Generated images and photo editor',
      keywords: 'images photos editor diffusion',
      shortcut: fmt('open_gallery'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-gallery-btn'),
      run: () => _clickIfPresent('tool-gallery-btn'),
    },
    {
      id: 'open-library',
      label: 'Open Library',
      description: 'Documents, chats, and archive',
      keywords: 'documents files archive',
      shortcut: fmt('open_library'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-library-btn'),
      run: () => _clickIfPresent('tool-library-btn'),
    },
    {
      id: 'open-email',
      label: 'Open Email',
      description: 'Inbox, triage, and drafts',
      keywords: 'mail inbox messages',
      icon: 'tool',
      available: () => _isElementAvailable('email-section-title'),
      run: () => _clickIfPresent('email-section-title'),
    },
    {
      id: 'open-memory',
      label: 'Open Memory',
      description: 'Saved user facts and context',
      keywords: 'facts recall context',
      shortcut: fmt('open_memory'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-memory-btn'),
      run: () => _clickIfPresent('tool-memory-btn'),
    },
    {
      id: 'open-skills',
      label: 'Open Skills',
      description: 'Reusable agent skills',
      keywords: 'agent capabilities instructions',
      shortcut: fmt('open_skills'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-skills-btn'),
      run: () => _clickIfPresent('tool-skills-btn'),
    },
    {
      id: 'open-tasks',
      label: 'Open Tasks',
      description: 'Scheduled agent jobs and automation',
      keywords: 'cron schedule automation jobs',
      shortcut: fmt('open_tasks'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-tasks-btn'),
      run: () => _clickIfPresent('tool-tasks-btn'),
    },
    {
      id: 'open-theme',
      label: 'Open Theme',
      description: 'Colors, fonts, and density',
      keywords: 'appearance dark light colors font',
      shortcut: fmt('open_theme'),
      icon: 'tool',
      available: () => _isElementAvailable('tool-theme-btn'),
      run: () => _clickIfPresent('tool-theme-btn'),
    },
    {
      id: 'open-settings',
      label: 'Open Settings',
      description: 'Endpoints, backups, shortcuts, and account',
      keywords: 'preferences config admin shortcuts',
      shortcut: fmt('settings'),
      icon: 'tool',
      available: () => _isElementAvailable('user-bar-settings'),
      run: () => _clickIfPresent('user-bar-settings'),
    },
  ];
  return defs.filter((d) => !d.available || d.available());
}

function _getPaletteModels() {
  const items = window.modelsModule?.getCachedItems?.() || [];
  const models = [];
  const seen = new Set();
  for (const item of items) {
    const allModels = (item.models || []).concat(item.models_extra || []);
    const allDisplay = (item.models_display || []).concat(item.models_extra_display || []);
    const stale = !!item.offline;
    allModels.forEach((mid, i) => {
      const key = `${item.endpoint_id || item.url || item.endpoint_name || ''}::${mid}`;
      if (seen.has(key)) return;
      seen.add(key);
      models.push({
        key,
        mid,
        display: (allDisplay[i] || mid).split('/').pop(),
        url: item.url || '',
        endpointId: item.endpoint_id || '',
        epName: item.endpoint_name || '',
        category: item.category || '',
        modelsMetadata: item.models_metadata || {},
        providerText: [item.endpoint_name || '', item.category || '', item.host || '', item.url || '']
          .filter(Boolean)
          .join(' '),
        stale,
      });
    });
  }
  return models;
}

function _ensurePaletteChrome() {
  const overlay = el('search-overlay');
  const popup = overlay?.querySelector('.search-popup');
  const input = el('search-input');
  const resultsEl = el('search-results');
  if (!overlay || !popup || !input || !resultsEl) return;

  if (!popup.hasAttribute('role')) {
    popup.setAttribute('role', 'dialog');
    popup.setAttribute('aria-modal', 'true');
    popup.setAttribute('aria-label', 'Command palette and conversation search');
  }
  input.setAttribute('role', 'combobox');
  input.setAttribute('aria-expanded', 'true');
  input.setAttribute('aria-autocomplete', 'list');
  input.setAttribute('aria-controls', 'search-results');
  input.placeholder = 'Search chats, messages, > commands, @ models…';
  resultsEl.setAttribute('role', 'listbox');
  resultsEl.setAttribute('aria-label', 'Search results');

  if (!el('cmd-palette-scopes')) {
    const scopeRow = document.createElement('div');
    scopeRow.id = 'cmd-palette-scopes-row';
    scopeRow.className = 'cmd-palette-scopes-row';

    const scopeBar = document.createElement('div');
    scopeBar.id = 'cmd-palette-scopes';
    scopeBar.className = 'cmd-palette-scopes';
    scopeBar.setAttribute('role', 'tablist');
    scopeBar.setAttribute('aria-label', 'Search scope');
    scopeBar.innerHTML = PALETTE_SCOPES.map(
      (sc) =>
        `<button type="button" class="cmd-palette-scope-btn${sc === activeScope ? ' active' : ''}" data-scope="${sc}" role="tab" aria-selected="${sc === activeScope ? 'true' : 'false'}">${SCOPE_LABELS[sc]}</button>`,
    ).join('');
    scopeBar.addEventListener('click', (e) => {
      const btn = e.target.closest('.cmd-palette-scope-btn');
      if (!btn) return;
      _setScope(btn.dataset.scope || 'all');
      input.focus();
    });

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.id = 'cmd-palette-close-btn';
    closeBtn.className = 'cmd-palette-close-btn';
    closeBtn.setAttribute('aria-label', 'Close search');
    closeBtn.title = 'Close';
    closeBtn.innerHTML =
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>';
    closeBtn.addEventListener('click', () => closeSearch());

    const syncScopeFade = () => {
      const maxScroll = Math.max(0, scopeBar.scrollWidth - scopeBar.clientWidth);
      scopeBar.classList.toggle('has-scroll-start', scopeBar.scrollLeft > 2);
      scopeBar.classList.toggle('has-scroll-end', maxScroll > 2 && scopeBar.scrollLeft < maxScroll - 2);
    };
    scopeBar.addEventListener('scroll', syncScopeFade, { passive: true });
    scopeBar._syncScrollFade = syncScopeFade;

    scopeRow.appendChild(scopeBar);
    scopeRow.appendChild(closeBtn);
    resultsEl.parentNode.insertBefore(scopeRow, resultsEl);
    requestAnimationFrame(syncScopeFade);
  }

  if (!el('cmd-palette-footer')) {
    const footer = document.createElement('div');
    footer.id = 'cmd-palette-footer';
    footer.className = 'cmd-palette-footer';
    footer.innerHTML =
      '<span><kbd>↑</kbd><kbd>↓</kbd> Navigate</span>' +
      '<span><kbd>Enter</kbd> Open</span>' +
      '<span><kbd>Tab</kbd> Scope</span>' +
      '<span><kbd>&gt;</kbd> Commands</span>' +
      '<span><kbd>@</kbd> Models</span>' +
      '<span><kbd>Esc</kbd> Close</span>';
    popup.appendChild(footer);
  }
}

function _syncScopeButtons(effectiveScope) {
  const bar = el('cmd-palette-scopes');
  if (!bar) return;
  bar.querySelectorAll('.cmd-palette-scope-btn').forEach((btn) => {
    const isActive = btn.dataset.scope === effectiveScope;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
    if (isActive && typeof btn.scrollIntoView === 'function') {
      try {
        btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      } catch (_) {}
    }
  });
  if (typeof bar._syncScrollFade === 'function') {
    requestAnimationFrame(bar._syncScrollFade);
  }
}

function _setScope(scope) {
  if (!PALETTE_SCOPES.includes(scope)) return;
  activeScope = scope;
  const input = el('search-input');
  // Strip conflicting quick-prefix if user clicked a different scope pill
  if (input) {
    const raw = input.value;
    if (
      (raw.trimStart().startsWith('>') && scope !== 'commands') ||
      (raw.trimStart().startsWith('@') && scope !== 'models')
    ) {
      input.value = raw.trimStart().slice(1).trimStart();
    }
  }
  _triggerPaletteUpdate();
}

function hideMobileSidebarForSearch() {
  if (window.innerWidth >= 768) return;
  const sidebar = el('sidebar');
  const rail = el('icon-rail');
  const backdrop = el('sidebar-backdrop');
  let changed = false;
  if (sidebar && !sidebar.classList.contains('hidden')) {
    sidebar.classList.add('hidden');
    changed = true;
  }
  if (rail && rail.classList.contains('mobile-mini')) {
    rail.classList.remove('mobile-mini');
    rail.style.cssText = '';
    changed = true;
  }
  if (backdrop) backdrop.classList.remove('visible');
  if (changed && typeof window.syncRailSide === 'function') {
    try {
      window.syncRailSide();
    } catch (_) {}
  }
}

export function openSearch(initialQuery = '') {
  hideMobileSidebarForSearch();
  _ensurePaletteChrome();
  const overlay = el('search-overlay');
  if (!overlay) return;
  lastFocusedEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  activeScope = 'all';
  messageResults = [];
  completedMessageQuery = '';
  inflightMessageQuery = '';
  loadingMessages = false;
  selectedIndex = -1;
  flatItems = [];

  // Freeze the opening offset before focus summons the mobile keyboard.
  // A live `vh` value shrinks during the keyboard animation and visibly
  // pulls the search popup upward even though it is already unobscured.
  const openingHeight = window.innerHeight || document.documentElement.clientHeight;
  const openingTop = Math.max(56, Math.min(140, Math.round(openingHeight * 0.15)));
  overlay.style.setProperty('--search-overlay-top', `${openingTop}px`);
  overlay.classList.remove('hidden');
  const input = el('search-input');
  if (input) {
    input.value = typeof initialQuery === 'string' ? initialQuery : '';
    input.focus();
  }
  // Warm model cache opportunistically without blocking open
  if (window.modelsModule?.getCachedItems && !(window.modelsModule.getCachedItems() || []).length) {
    window.modelsModule
      .refreshModels?.(false)
      ?.then(() => {
        if (isOpen()) _renderPalette();
      })
      .catch(() => {});
  }
  _triggerPaletteUpdate();
}

export function closeSearch() {
  searchAfterPause.cancel();
  if (activeFetchCtrl) {
    try {
      activeFetchCtrl.abort();
    } catch (_) {}
    activeFetchCtrl = null;
  }
  searchSeq++;
  loadingMessages = false;
  inflightMessageQuery = '';
  const overlay = el('search-overlay');
  if (!overlay) return;
  overlay.classList.add('hidden');
  const container = el('search-results');
  if (container) container.innerHTML = '';
  const input = el('search-input');
  if (input) input.removeAttribute('aria-activedescendant');
  selectedIndex = -1;
  flatItems = [];
  if (lastFocusedEl && lastFocusedEl.isConnected && typeof lastFocusedEl.focus === 'function') {
    try {
      lastFocusedEl.focus({ preventScroll: true });
    } catch (_) {}
  }
  lastFocusedEl = null;
}

export function isOpen() {
  const overlay = el('search-overlay');
  return !!(overlay && !overlay.classList.contains('hidden'));
}

function highlightMatch(text, query) {
  if (!query) return escapeHtml(text);
  const escaped = escapeHtml(text);
  const terms = String(query).trim().split(/\s+/).filter(Boolean).slice(0, 5);
  if (!terms.length) return escaped;
  const pattern = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  const regex = new RegExp('(' + pattern + ')', 'gi');
  return escaped.replace(regex, '<mark class="search-highlight">$1</mark>');
}

function formatTimestamp(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const now = new Date();
  const diff = now - d;
  if (diff < 86400000) {
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }
  if (diff < 604800000) {
    return d.toLocaleDateString([], { weekday: 'short', hour: '2-digit', minute: '2-digit' });
  }
  return d.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' });
}

function sortResults(data) {
  const rows = Array.isArray(data) ? data.slice() : [];
  if (sortMode === 'newest' || sortMode === 'oldest') {
    const direction = sortMode === 'newest' ? -1 : 1;
    rows.sort((a, b) => {
      const at = Date.parse(a.timestamp) || 0;
      const bt = Date.parse(b.timestamp) || 0;
      return (at - bt) * direction;
    });
  }
  return rows;
}

function _renderPalette() {
  const container = el('search-results');
  const input = el('search-input');
  if (!container || !input) return;

  const rawQuery = input.value || '';
  const sessions = sessionModule?.getSessions ? sessionModule.getSessions() : [];
  const currentSessionId = sessionModule?.getCurrentSessionId ? sessionModule.getCurrentSessionId() : null;
  const draftSessionIds = window.chatDraftsModule?.getDraftSessionIds?.() || null;
  const commands = _buildCommands();
  const models = _getPaletteModels();
  const { effectiveScope, term, sections } = buildPaletteSections({
    query: rawQuery,
    scope: activeScope,
    sessions,
    currentSessionId,
    draftSessionIds,
    commands,
    models,
    messageResults: completedMatchesCurrent(rawQuery) ? messageResults : [],
    loadingMessages: loadingMessages && inflightMatchesCurrent(rawQuery),
  });

  _syncScopeButtons(effectiveScope);

  flatItems = [];
  let html = '';

  if (!sections.length) {
    if (effectiveScope === 'messages' && !term) {
      html = '<div class="search-empty">Type to search across all chat messages</div>';
    } else if (effectiveScope === 'models' && !models.length) {
      html = '<div class="search-empty">No models loaded yet</div>';
    } else {
      html = term
        ? '<div class="search-empty">No matching chats, messages, commands, or models</div>'
        : '<div class="search-empty">No recent conversations yet</div>';
    }
    container.innerHTML = html;
    selectedIndex = -1;
    input.removeAttribute('aria-activedescendant');
    return;
  }

  for (const section of sections) {
    html += `<div class="search-group-header">${escapeHtml(section.label)}</div>`;
    if (section.loading) {
      html += '<div class="cmd-palette-loading">Searching messages…</div>';
      continue;
    }
    for (const item of section.items) {
      const idx = flatItems.length;
      flatItems.push(item);
      const optId = `cmd-palette-opt-${idx}`;

      if (item.kind === 'chat') {
        const star = item.starred ? `<span class="cmd-palette-star" title="Starred">${ICON_SVG.star}</span>` : '';
        const draftBadge = item.hasDraft ? '<span class="cmd-palette-badge cmd-palette-badge-draft">Draft</span>' : '';
        const currentBadge = item.isCurrent ? '<span class="cmd-palette-badge">Current</span>' : '';
        const modelMeta = item.subtitle ? `<span class="cmd-palette-sub">${escapeHtml(item.subtitle)}</span>` : '';
        const time = formatTimestamp(item.timestamp);
        html += `<div class="search-result-item cmd-palette-item" id="${optId}" role="option" aria-selected="false" data-index="${idx}">
          <span class="cmd-palette-icon">${ICON_SVG.chat}</span>
          <div class="cmd-palette-main">
            <div class="cmd-palette-title">${star}<span class="cmd-palette-title-text">${highlightMatch(item.title, term)}</span>${draftBadge}${currentBadge}</div>
            ${modelMeta}
          </div>
          <div class="search-result-time">${escapeHtml(time)}</div>
        </div>`;
      } else if (item.kind === 'command') {
        const icon = ICON_SVG[item.icon] || ICON_SVG.action;
        const kbd = item.shortcut ? `<kbd class="cmd-palette-kbd">${escapeHtml(item.shortcut)}</kbd>` : '';
        const desc = item.subtitle ? `<span class="cmd-palette-sub">${escapeHtml(item.subtitle)}</span>` : '';
        html += `<div class="search-result-item cmd-palette-item" id="${optId}" role="option" aria-selected="false" data-index="${idx}">
          <span class="cmd-palette-icon">${icon}</span>
          <div class="cmd-palette-main">
            <div class="cmd-palette-title"><span class="cmd-palette-title-text">${highlightMatch(item.title, term)}</span></div>
            ${desc}
          </div>
          ${kbd}
        </div>`;
      } else if (item.kind === 'model') {
        const ep = item.subtitle ? `<span class="cmd-palette-sub">${escapeHtml(item.subtitle)}</span>` : '';
        const staleBadge = item.stale ? '<span class="cmd-palette-badge">Offline</span>' : '';
        html += `<div class="search-result-item cmd-palette-item${item.stale ? ' is-stale' : ''}" id="${optId}" role="option" aria-selected="false" data-index="${idx}">
          <span class="cmd-palette-icon">${ICON_SVG.model}</span>
          <div class="cmd-palette-main">
            <div class="cmd-palette-title"><span class="cmd-palette-title-text">${highlightMatch(item.title, term)}</span>${staleBadge}</div>
            ${ep}
          </div>
        </div>`;
      } else if (item.kind === 'message') {
        const roleLabel = item.role === 'user' ? 'You' : 'AI';
        html += `<div class="search-result-item" id="${optId}" role="option" aria-selected="false" data-index="${idx}" data-session="${escapeHtml(item.sessionId)}">
          <div class="search-result-role">${roleLabel}</div>
          <div class="search-result-snippet">${highlightMatch(item.snippet, term)}</div>
          <div class="search-result-time">${escapeHtml(formatTimestamp(item.timestamp))}</div>
        </div>`;
      }
    }
  }

  container.innerHTML = html;

  // Auto-highlight the first item so Enter acts immediately
  selectedIndex = flatItems.length > 0 ? 0 : -1;
  updateSelection();

  container.querySelectorAll('.search-result-item').forEach((node) => {
    node.addEventListener('click', () => {
      const idx = Number(node.dataset.index);
      if (Number.isInteger(idx) && flatItems[idx]) {
        _activateItem(flatItems[idx]);
      }
    });
  });
}

function completedMatchesCurrent(rawQuery) {
  const { term } = parsePaletteQuery(rawQuery, activeScope);
  return !!term && term === completedMessageQuery;
}

function inflightMatchesCurrent(rawQuery) {
  const { term } = parsePaletteQuery(rawQuery, activeScope);
  return !!term && term === inflightMessageQuery;
}

async function _activateItem(item) {
  if (!item) return;
  if (item.kind === 'chat') {
    closeSearch();
    if (sessionModule?.selectSession) {
      await sessionModule.selectSession(item.sessionId);
    }
    return;
  }
  if (item.kind === 'message') {
    closeSearch();
    if (sessionModule?.selectSession) {
      const alreadyCurrent = sessionModule.getCurrentSessionId?.() === item.sessionId;
      if (!alreadyCurrent) {
        await sessionModule.selectSession(item.sessionId);
      }
      if (sessionModule.scrollToMessage) {
        await sessionModule.scrollToMessage(item.messageId, { snippet: item.snippet });
      }
    }
    return;
  }
  if (item.kind === 'command') {
    const cmd = _buildCommands().find((c) => c.id === item.commandId);
    closeSearch();
    if (cmd && typeof cmd.run === 'function') cmd.run();
    return;
  }
  if (item.kind === 'model' && item.model) {
    closeSearch();
    document.dispatchEvent(
      new CustomEvent('odysseus:select-model', {
        detail: item.model,
      }),
    );
  }
}

function updateSelection() {
  const container = el('search-results');
  const input = el('search-input');
  if (!container) return;
  const items = container.querySelectorAll('.search-result-item');
  items.forEach((item, i) => {
    const isSel = i === selectedIndex;
    item.classList.toggle('selected', isSel);
    item.setAttribute('aria-selected', isSel ? 'true' : 'false');
  });
  if (selectedIndex >= 0 && items[selectedIndex]) {
    items[selectedIndex].scrollIntoView({ block: 'nearest' });
    if (input) input.setAttribute('aria-activedescendant', items[selectedIndex].id);
  } else if (input) {
    input.removeAttribute('aria-activedescendant');
  }
}

function handleKeydown(e) {
  if (!isOpen()) return;
  // IME safety: never activate on composition-confirming Enter (incl. Safari keyCode 229).
  if (e.isComposing || e.keyCode === 229) return;

  const count = flatItems.length;

  if (e.key === 'ArrowDown') {
    e.preventDefault();
    if (count > 0) {
      selectedIndex = (selectedIndex + 1) % count;
      updateSelection();
    }
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    if (count > 0) {
      selectedIndex = selectedIndex <= 0 ? count - 1 : selectedIndex - 1;
      updateSelection();
    }
  } else if (e.key === 'Tab') {
    e.preventDefault();
    const { effectiveScope } = parsePaletteQuery(el('search-input')?.value || '', activeScope);
    const curIdx = PALETTE_SCOPES.indexOf(effectiveScope);
    const step = e.shiftKey ? -1 : 1;
    const nextScope = PALETTE_SCOPES[(curIdx + step + PALETTE_SCOPES.length) % PALETTE_SCOPES.length];
    _setScope(nextScope);
  } else if (e.key === 'Enter') {
    e.preventDefault();
    const target = selectedIndex >= 0 ? flatItems[selectedIndex] : flatItems[0];
    if (target) _activateItem(target);
  } else if (e.key === 'Escape') {
    e.preventDefault();
    e.stopPropagation();
    closeSearch();
  }
}

const searchAfterPause = debounceTrailing(async (query, seq) => {
  if (activeFetchCtrl) {
    try {
      activeFetchCtrl.abort();
    } catch (_) {}
  }
  const ctrl = new AbortController();
  activeFetchCtrl = ctrl;
  try {
    const res = await fetch(`${API_BASE}/api/search?q=${encodeURIComponent(query)}&limit=20`, {
      credentials: 'same-origin',
      signal: ctrl.signal,
    });
    if (seq !== searchSeq || !isOpen()) return;
    if (!res.ok) {
      inflightMessageQuery = '';
      loadingMessages = false;
      _renderPalette();
      return;
    }
    const data = await res.json();
    if (seq !== searchSeq || !isOpen()) return;
    messageResults = sortResults(data);
    completedMessageQuery = query;
    inflightMessageQuery = '';
    loadingMessages = false;
    _renderPalette();
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (seq === searchSeq) {
      inflightMessageQuery = '';
      loadingMessages = false;
      if (isOpen()) _renderPalette();
    }
    console.error('Search error:', err);
  } finally {
    if (activeFetchCtrl === ctrl) activeFetchCtrl = null;
  }
}, 220);

function _triggerPaletteUpdate() {
  const input = el('search-input');
  const raw = input ? input.value : '';
  const { effectiveScope, term } = parsePaletteQuery(raw, activeScope);

  const shouldSearchMessages = !!term && (effectiveScope === 'all' || effectiveScope === 'messages');
  if (!shouldSearchMessages) {
    searchAfterPause.cancel();
    if (activeFetchCtrl) {
      try {
        activeFetchCtrl.abort();
      } catch (_) {}
      activeFetchCtrl = null;
    }
    if (loadingMessages || inflightMessageQuery) {
      searchSeq++;
      inflightMessageQuery = '';
      loadingMessages = false;
    }
    if (!term) {
      messageResults = [];
      completedMessageQuery = '';
    }
    _renderPalette();
    return;
  }

  if (term !== completedMessageQuery && term !== inflightMessageQuery) {
    messageResults = [];
    completedMessageQuery = '';
    inflightMessageQuery = term;
    loadingMessages = true;
    const seq = ++searchSeq;
    _renderPalette();
    searchAfterPause(term, seq);
  } else {
    _renderPalette();
  }
}

function handleInput() {
  _triggerPaletteUpdate();
}

export function init(apiBase) {
  API_BASE = apiBase || '';

  const input = el('search-input');
  if (input) {
    input.addEventListener('input', handleInput);
    input.addEventListener('keydown', handleKeydown);
  }

  const sortSelect = el('search-sort');
  if (sortSelect) {
    sortSelect.value = sortMode;
    sortSelect.addEventListener('change', () => {
      sortMode = sortSelect.value;
      try {
        localStorage.setItem(SEARCH_SORT_KEY, sortMode);
      } catch (_) {}
      if (isOpen()) _renderPalette();
    });
  }

  // Close on overlay click (not popup click)
  const overlay = el('search-overlay');
  if (overlay) {
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) closeSearch();
    });
  }
}

const searchChatModule = {
  init,
  openSearch,
  closeSearch,
  isOpen,
};

export default searchChatModule;
