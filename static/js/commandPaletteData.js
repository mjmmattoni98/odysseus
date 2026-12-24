// Pure command-palette parsing, matching, and section-building helpers.
// Kept DOM-free so ranking and scope rules can be unit-tested directly.

export const PALETTE_SCOPES = ['all', 'chats', 'messages', 'commands', 'models'];

/**
 * Parse optional quick-mode prefixes (`>` for commands, `@` for models) and
 * normalize the search term.
 */
export function parsePaletteQuery(rawQuery, explicitScope = 'all') {
  const raw = String(rawQuery || '');
  const trimmed = raw.trim();
  const safeScope = PALETTE_SCOPES.includes(explicitScope) ? explicitScope : 'all';

  if (trimmed.startsWith('>')) {
    return {
      effectiveScope: 'commands',
      term: trimmed.slice(1).trim(),
      prefix: '>',
    };
  }
  if (trimmed.startsWith('@')) {
    return {
      effectiveScope: 'models',
      term: trimmed.slice(1).trim(),
      prefix: '@',
    };
  }
  return {
    effectiveScope: safeScope,
    term: trimmed,
    prefix: '',
  };
}

/**
 * Score how well `query` matches `haystack` (0 = no match, higher = better).
 * Uses deterministic substring + word-boundary + bounded acronym/fuzzy checks.
 */
export function scoreMatch(haystack, query) {
  const q = String(query || '')
    .trim()
    .toLowerCase();
  if (!q) return 1;
  const text = String(haystack || '').toLowerCase();
  if (!text) return 0;

  if (text === q) return 1000;
  if (text.startsWith(q)) return 800 - Math.min(text.length, 200);

  const idx = text.indexOf(q);
  if (idx !== -1) {
    const prev = idx > 0 ? text[idx - 1] : ' ';
    const atBoundary = /[\s/_.:-]/.test(prev);
    return (atBoundary ? 600 : 400) - Math.min(idx, 180);
  }

  // Multi-word AND match: every space-separated token must appear somewhere.
  const tokens = q.split(/\s+/).filter(Boolean);
  if (tokens.length > 1) {
    let total = 0;
    for (const token of tokens) {
      const pos = text.indexOf(token);
      if (pos === -1) return 0;
      total += pos === 0 || /[\s/_.:-]/.test(text[pos - 1]) ? 120 : 80;
    }
    return total;
  }

  // Ordered subsequence match for short single-word queries (e.g. "cal", "dr").
  if (q.length >= 2 && q.length <= 16) {
    let qi = 0;
    let boundaryHits = 0;
    let firstPos = -1;
    let lastPos = -1;
    for (let i = 0; i < text.length && qi < q.length; i++) {
      if (text[i] === q[qi]) {
        if (firstPos === -1) firstPos = i;
        lastPos = i;
        if (i === 0 || /[\s/_.:-]/.test(text[i - 1])) boundaryHits++;
        qi++;
      }
    }
    if (qi === q.length) {
      const span = lastPos - firstPos + 1;
      if (span <= Math.max(q.length * 4, 24) || boundaryHits >= Math.ceil(q.length * 0.5)) {
        return 150 + boundaryHits * 25 - Math.min(span, 100);
      }
    }
  }
  return 0;
}

/**
 * Format a shortcut combo (`ctrl+alt+n`) for display in the palette.
 */
export function formatShortcutHint(combo, isMac = false) {
  if (typeof combo !== 'string' || !combo.trim()) return '';
  const parts = combo.toLowerCase().split('+').filter(Boolean);
  if (!parts.length) return '';
  const map = isMac
    ? { ctrl: '⌘', alt: '⌥', shift: '⇧', escape: 'Esc', enter: '↵' }
    : { ctrl: 'Ctrl', alt: 'Alt', shift: 'Shift', escape: 'Esc', enter: 'Enter' };
  const formatted = parts.map((p) => map[p] || (p.length === 1 ? p.toUpperCase() : p[0].toUpperCase() + p.slice(1)));
  return isMac ? formatted.join('') : formatted.join('+');
}

function _sessionSortTs(s) {
  const raw = s?.last_message_at || s?.updated_at || s?.created_at || '';
  const ts = raw ? Date.parse(raw) : 0;
  return Number.isFinite(ts) ? ts : 0;
}

/**
 * Build grouped sections for the Ctrl+K command palette.
 */
export function buildPaletteSections({
  query = '',
  scope = 'all',
  sessions = [],
  currentSessionId = null,
  draftSessionIds = null,
  commands = [],
  models = [],
  messageResults = [],
  loadingMessages = false,
} = {}) {
  const { effectiveScope, term } = parsePaletteQuery(query, scope);
  const sections = [];
  const hasDraft = (id) => !!(draftSessionIds && typeof draftSessionIds.has === 'function' && draftSessionIds.has(id));

  // 1. Chats (recent on empty query, scored title/model match when typing)
  if (effectiveScope === 'all' || effectiveScope === 'chats') {
    const activeSessions = (Array.isArray(sessions) ? sessions : []).filter((s) => s && !s.archived);
    let matchedChats;
    if (!term) {
      matchedChats = activeSessions
        .slice()
        .sort((a, b) => {
          if (!!b.is_important !== !!a.is_important) return b.is_important ? 1 : -1;
          return _sessionSortTs(b) - _sessionSortTs(a);
        })
        .slice(0, effectiveScope === 'chats' ? 20 : 6);
    } else {
      matchedChats = activeSessions
        .map((s) => {
          const titleScore = scoreMatch(s.name || 'Untitled', term);
          const modelScore = scoreMatch(s.model || '', term) * 0.6;
          const folderScore = scoreMatch(s.folder || '', term) * 0.5;
          const baseScore = Math.max(titleScore, modelScore, folderScore);
          const score = baseScore > 0 ? baseScore + (s.is_important ? 15 : 0) : 0;
          return { s, score };
        })
        .filter((x) => x.score > 0)
        .sort((a, b) => b.score - a.score || _sessionSortTs(b.s) - _sessionSortTs(a.s))
        .slice(0, effectiveScope === 'chats' ? 25 : 6)
        .map((x) => x.s);
    }

    if (matchedChats.length) {
      sections.push({
        id: 'chats',
        label: term ? 'Conversations' : 'Recent Conversations',
        items: matchedChats.map((s) => ({
          kind: 'chat',
          id: `chat:${s.id}`,
          sessionId: s.id,
          title: s.name || 'Untitled',
          subtitle: s.model ? String(s.model).split('/').pop() : '',
          starred: !!s.is_important,
          isCurrent: s.id === currentSessionId,
          hasDraft: hasDraft(s.id),
          timestamp: s.last_message_at || s.updated_at || s.created_at || '',
        })),
      });
    }
  }

  // 2. Commands & Tools
  if (effectiveScope === 'all' || effectiveScope === 'commands') {
    const cmdList = Array.isArray(commands) ? commands : [];
    const matchedCmds = term
      ? cmdList
          .map((cmd) => {
            const labelScore = scoreMatch(cmd.label, term);
            const kwScore = scoreMatch(cmd.keywords || '', term) * 0.75;
            const descScore = scoreMatch(cmd.description || '', term) * 0.5;
            return { cmd, score: Math.max(labelScore, kwScore, descScore) };
          })
          .filter((x) => x.score > 0)
          .sort((a, b) => b.score - a.score)
          .slice(0, effectiveScope === 'commands' ? 30 : 6)
          .map((x) => x.cmd)
      : cmdList.slice(0, effectiveScope === 'commands' ? 30 : 8);

    if (matchedCmds.length) {
      sections.push({
        id: 'commands',
        label: 'Actions & Tools',
        items: matchedCmds.map((cmd) => ({
          kind: 'command',
          id: `cmd:${cmd.id}`,
          commandId: cmd.id,
          title: cmd.label,
          subtitle: cmd.description || '',
          shortcut: cmd.shortcut || '',
          icon: cmd.icon || 'action',
        })),
      });
    }
  }

  // 3. Models (shown on `@` / Models scope, or when query matches a model)
  if (effectiveScope === 'models' || (effectiveScope === 'all' && term)) {
    const modelList = Array.isArray(models) ? models : [];
    const matchedModels = term
      ? modelList
          .map((m) => {
            const nameScore = scoreMatch(m.display || m.mid, term);
            const idScore = scoreMatch(m.mid, term) * 0.85;
            const epScore = scoreMatch(m.epName || m.providerText || '', term) * 0.5;
            const score = Math.max(nameScore, idScore, epScore) - (m.stale ? 40 : 0);
            return { m, score };
          })
          .filter((x) => x.score > 0)
          .sort((a, b) => b.score - a.score)
          .slice(0, effectiveScope === 'models' ? 25 : 4)
          .map((x) => x.m)
      : modelList.filter((m) => !m.stale).slice(0, 20);

    if (matchedModels.length) {
      sections.push({
        id: 'models',
        label: 'Switch Model',
        items: matchedModels.map((m) => ({
          kind: 'model',
          id: `model:${m.key || `${m.endpointId || m.url || ''}::${m.mid}`}`,
          model: m,
          title:
            m.display ||
            String(m.mid || '')
              .split('/')
              .pop(),
          subtitle: m.epName || m.category || '',
          stale: !!m.stale,
        })),
      });
    }
  }

  // 4. Message search hits (server-side FTS5)
  if ((effectiveScope === 'all' || effectiveScope === 'messages') && term) {
    const hits = Array.isArray(messageResults) ? messageResults : [];
    if (hits.length) {
      // Group message hits by session name while preserving relevance order
      const bySession = new Map();
      for (const hit of hits) {
        const sid = hit.session_id || '';
        if (!bySession.has(sid)) {
          bySession.set(sid, {
            id: `messages:${sid}`,
            label: hit.session_name || 'Untitled',
            isMessageGroup: true,
            items: [],
          });
        }
        bySession.get(sid).items.push({
          kind: 'message',
          id: `msg:${hit.message_id || `${sid}:${bySession.get(sid).items.length}`}`,
          sessionId: sid,
          messageId: hit.message_id || '',
          role: hit.role || 'assistant',
          snippet: hit.content_snippet || '',
          timestamp: hit.timestamp || '',
        });
      }
      for (const grp of bySession.values()) {
        sections.push(grp);
      }
    } else if (loadingMessages) {
      sections.push({
        id: 'messages-loading',
        label: 'Messages',
        loading: true,
        items: [],
      });
    }
  }

  return { effectiveScope, term, sections };
}
