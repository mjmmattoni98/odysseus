import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  parsePaletteQuery,
  scoreMatch,
  formatShortcutHint,
  buildPaletteSections,
} from '../static/js/commandPaletteData.js';
import Storage from '../static/js/storage.js';
import {
  CHAT_DRAFTS_KEY,
  isIncognitoSession,
  getDraft,
  hasDraft,
  saveDraft,
  clearDraft,
  getDraftSessionIds,
  MAX_DRAFTS,
  MAX_DRAFT_CHARS,
} from '../static/js/chatDrafts.js';
import { normalizeHistoryMessages, buildTurnOutline, findMessageMatches } from '../static/js/chatNavigator.js';

function createMemoryStore() {
  const data = new Map();
  return {
    getItem(k) {
      return data.has(k) ? data.get(k) : null;
    },
    setItem(k, v) {
      data.set(k, String(v));
    },
    removeItem(k) {
      data.delete(k);
    },
  };
}

describe('commandPaletteData', () => {
  it('parses > and @ quick prefixes into commands and models scopes', () => {
    assert.deepEqual(parsePaletteQuery('> notes', 'all'), {
      effectiveScope: 'commands',
      term: 'notes',
      prefix: '>',
    });
    assert.deepEqual(parsePaletteQuery('@ qwen3.8', 'all'), {
      effectiveScope: 'models',
      term: 'qwen3.8',
      prefix: '@',
    });
    assert.deepEqual(parsePaletteQuery('hello', 'chats'), {
      effectiveScope: 'chats',
      term: 'hello',
      prefix: '',
    });
  });

  it('scores prefix matches above mid-word substring and fuzzy matches', () => {
    const exact = scoreMatch('Notes', 'notes');
    const prefix = scoreMatch('Notes & Reminders', 'notes');
    const mid = scoreMatch('Open Notes', 'notes');
    const miss = scoreMatch('Calendar', 'notes');
    assert.ok(exact > prefix);
    assert.ok(prefix > mid);
    assert.ok(mid > 0);
    assert.equal(miss, 0);
  });

  it('formats shortcut hints for Linux/Windows and macOS', () => {
    assert.equal(formatShortcutHint('ctrl+alt+n', false), 'Ctrl+Alt+N');
    assert.equal(formatShortcutHint('ctrl+shift+f', true), '⌘⇧F');
    assert.equal(formatShortcutHint('', false), '');
  });

  it('builds recent chats, draft badges, commands, models, and grouped message hits', () => {
    const sessions = [
      {
        id: 's1',
        name: 'Local AMD Tuning',
        model: 'qwen3.8:27b',
        is_important: true,
        last_message_at: '2026-12-05T08:00:00Z',
      },
      { id: 's2', name: 'Old Chat', model: 'gemma4:26b', is_important: false, last_message_at: '2026-12-04T08:00:00Z' },
      { id: 's3', name: 'Archived Chat', model: 'gemma4:26b', archived: true },
    ];
    const commands = [
      { id: 'new-chat', label: 'New Chat', keywords: 'create session', shortcut: 'Ctrl+Alt+N' },
      { id: 'open-notes', label: 'Open Notes', keywords: 'todos' },
    ];
    const models = [
      { key: 'ep1::qwen3.8:27b', mid: 'qwen3.8:27b', display: 'qwen3.8:27b', epName: 'Ollama', stale: false },
    ];

    const empty = buildPaletteSections({
      query: '',
      scope: 'all',
      sessions,
      currentSessionId: 's1',
      draftSessionIds: new Set(['s2']),
      commands,
      models,
    });
    assert.equal(empty.sections[0].id, 'chats');
    assert.deepEqual(
      empty.sections[0].items.map((x) => x.sessionId),
      ['s1', 's2'],
    );
    assert.equal(empty.sections[0].items[0].isCurrent, true);
    assert.equal(empty.sections[0].items[1].hasDraft, true);
    assert.equal(empty.sections[1].id, 'commands');

    const modelOnly = buildPaletteSections({
      query: '@qwen',
      scope: 'all',
      sessions,
      commands,
      models,
    });
    assert.equal(modelOnly.effectiveScope, 'models');
    assert.equal(modelOnly.sections.length, 1);
    assert.equal(modelOnly.sections[0].items[0].title, 'qwen3.8:27b');

    const withMsgs = buildPaletteSections({
      query: 'vulkan',
      scope: 'messages',
      sessions,
      commands,
      models,
      messageResults: [
        {
          message_id: 'm1',
          session_id: 's1',
          session_name: 'Local AMD Tuning',
          role: 'assistant',
          content_snippet: 'Enable Vulkan backend',
        },
      ],
    });
    assert.equal(withMsgs.sections.length, 1);
    assert.equal(withMsgs.sections[0].items[0].messageId, 'm1');

    // Starred chats must NOT match unrelated queries (S12)
    const noMatch = buildPaletteSections({
      query: 'zzzznonexistent',
      scope: 'chats',
      sessions,
      commands,
      models,
    });
    assert.equal(noMatch.sections.length, 0);
  });
});

describe('chatDrafts', () => {
  it('shares CHAT_DRAFTS_KEY with Storage.KEYS and detects incognito session IDs (S1/S13)', () => {
    assert.equal(CHAT_DRAFTS_KEY, Storage.KEYS.CHAT_DRAFTS);
    const sStore = createMemoryStore();
    sStore.setItem('ody-incognito-sessions', JSON.stringify(['nobody-1']));
    assert.equal(isIncognitoSession('nobody-1', { sessionStore: sStore }), true);
    assert.equal(isIncognitoSession('regular-1', { sessionStore: sStore }), false);
  });

  it('saves, restores, clears drafts, and skips incognito sessions', () => {
    const store = createMemoryStore();
    assert.equal(hasDraft('s1', store), false);
    assert.equal(saveDraft('s1', 'Unsent prompt', { store, now: () => 100 }), true);
    assert.equal(hasDraft('s1', store), true);
    assert.equal(getDraft('s1', store), 'Unsent prompt');
    assert.deepEqual([...getDraftSessionIds(store)], ['s1']);

    // Updating existing non-empty draft does not toggle presence
    assert.equal(saveDraft('s1', 'Updated prompt', { store, now: () => 200 }), false);
    assert.equal(getDraft('s1', store), 'Updated prompt');

    // Incognito never persists
    assert.equal(saveDraft('incog', 'Secret', { incognito: true, store }), false);
    assert.equal(hasDraft('incog', store), false);

    // Clearing toggles presence back to false
    assert.equal(clearDraft('s1', store), true);
    assert.equal(hasDraft('s1', store), false);
    assert.equal(getDraft('s1', store), '');
  });

  it('caps stored drafts to MAX_DRAFTS (LRU) and MAX_DRAFT_CHARS', () => {
    const store = createMemoryStore();
    let t = 1;
    for (let i = 0; i < MAX_DRAFTS + 5; i++) {
      saveDraft(`s${i}`, `draft ${i}`, { store, now: () => t++ });
    }
    const ids = getDraftSessionIds(store);
    assert.equal(ids.size, MAX_DRAFTS);
    assert.equal(ids.has('s0'), false);
    assert.equal(ids.has(`s${MAX_DRAFTS + 4}`), true);

    const huge = 'x'.repeat(MAX_DRAFT_CHARS + 500);
    saveDraft('big', huge, { store, now: () => t++ });
    assert.equal(getDraft('big', store).length, MAX_DRAFT_CHARS);
  });
});

describe('chatNavigator', () => {
  const sample = [
    { role: 'user', id: 'm1', text: 'How do I optimize SQLite WAL mode?' },
    {
      role: 'assistant',
      id: 'm2',
      text: 'Set PRAGMA synchronous=NORMAL and cache_size.',
      hasCode: true,
      hasTools: false,
    },
    { role: 'user', id: 'm3', text: 'What about FTS5 search?' },
    {
      role: 'assistant',
      id: 'm4',
      text: 'FTS5 avoids full table scans. Use FTS5 MATCH.',
      hasCode: false,
      hasTools: true,
    },
  ];

  it('builds numbered user turn outlines with code/tool flags and query filtering', () => {
    const all = buildTurnOutline(sample);
    assert.equal(all.length, 2);
    assert.equal(all[0].turnNumber, 1);
    assert.equal(all[0].hasCode, true);
    assert.equal(all[1].turnNumber, 2);
    assert.equal(all[1].hasTools, true);

    const filtered = buildTurnOutline(sample, 'fts5');
    assert.equal(filtered.length, 1);
    assert.equal(filtered[0].turnNumber, 2);
  });

  it('finds matching messages case-insensitively and counts occurrences', () => {
    const res = findMessageMatches(sample, 'fts5');
    assert.deepEqual(res.indices, [2, 3]);
    assert.equal(res.totalOccurrences, 3);
    assert.deepEqual(findMessageMatches(sample, ''), { indices: [], totalOccurrences: 0 });
  });

  it('normalizes full session history for Find/Outline across unloaded pages (S4)', () => {
    const normalized = normalizeHistoryMessages([
      { role: 'user', content: 'First real question', metadata: { _db_id: 'm1' } },
      { role: 'assistant', content: 'Here:\n```js\n1+1\n```', metadata: { _db_id: 'm2' } },
      { role: 'system', content: 'Compaction summary', metadata: { hidden: true, _db_id: 'm-hidden' } },
      { role: 'user', content: 'Continue where you left off', metadata: { _db_id: 'm-cont' } },
      { role: 'user', content: 'Second question', metadata: { _db_id: 'm3' } },
    ]);
    assert.deepEqual(
      normalized.map((m) => m.id),
      ['m1', 'm2', 'm3'],
    );
    assert.equal(normalized[1].hasCode, true);
    const turns = buildTurnOutline(normalized);
    assert.deepEqual(
      turns.map((t) => [t.turnNumber, t.id]),
      [
        [1, 'm1'],
        [2, 'm3'],
      ],
    );
  });
});
