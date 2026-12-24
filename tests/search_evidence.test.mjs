import test from 'node:test';
import assert from 'node:assert/strict';
import module from 'node:module';
import { sourceStatusLabel, searchStatusText } from '../static/js/searchEvidence.js';

test('page retrieval status never labels a snippet as a read page', () => {
  assert.equal(sourceStatusLabel({ read_status: 'snippet' }), 'Search snippet only');
  assert.match(sourceStatusLabel({ read_status: 'failed' }), /unavailable/);
  assert.equal(sourceStatusLabel({ read_status: 'read', partial: true }), 'Page excerpt retrieved');
  assert.equal(sourceStatusLabel({}), '');
});

test('failures and fallbacks have visible explanations', () => {
  assert.match(searchStatusText({ state: 'failed' }), /could not be verified/);
  assert.match(searchStatusText({ state: 'empty' }), /no usable results/);
  assert.match(searchStatusText({ state: 'ok', results: 2, pages_read: 0, pages_failed: 2 }), /Only search snippets/);
  assert.match(
    searchStatusText({ state: 'ok', results: 5, pages_read: 2, fallback: true, provider: 'duckduckgo' }),
    /5 sources; retrieved text from 2 pages.*fallback provider duckduckgo/,
  );
});

test('search status distinguishes Always, Off, and historical search decisions', () => {
  assert.equal(
    searchStatusText({ state: 'decision', mode: 'always', needs_search: true }),
    'Web: Always — searching before answering.',
  );
  assert.equal(searchStatusText({ state: 'decision', mode: 'auto', needs_search: true }), 'Web search was requested.');
  assert.equal(
    searchStatusText({ state: 'decision', mode: 'off', needs_search: false }),
    'Answered without search · Web: Off',
  );
  assert.equal(searchStatusText({ state: 'decision', mode: 'auto', needs_search: false }), 'Answered without search');
  assert.equal(searchStatusText({ state: 'decision', needs_search: null }), 'Search decision unavailable.');
});

test('searchProviders saveSearch parses Response JSON and preserves keys and fallback chain across rapid switches', async () => {
  const hook = module.registerHooks({
    load(url, context, nextLoad) {
      const clean = url.split('?')[0];
      if (clean.endsWith('/static/js/search.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { refresh() {} };' };
      }
      if (clean.endsWith('/static/js/ui.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { showError() {} };' };
      }
      if (clean.endsWith('/static/js/searchProviderIcons.js')) {
        return { format: 'module', shortCircuit: true, source: 'export const SEARCH_PROVIDER_LOGOS = {};' };
      }
      return nextLoad(url, context);
    },
  });
  const elements = new Map();
  const makeEl = (id, extra = {}) => {
    const listeners = {};
    const obj = {
      id,
      value: '',
      textContent: '',
      innerHTML: '',
      placeholder: '',
      disabled: false,
      style: {},
      dataset: {},
      options: [],
      selectedOptions: [],
      children: [],
      classList: {
        toggle() {},
        add() {},
        remove() {},
        contains() {
          return false;
        },
      },
      addEventListener(ev, fn) {
        (listeners[ev] ||= []).push(fn);
      },
      async trigger(ev) {
        for (const fn of listeners[ev] || []) await fn({ target: obj });
      },
      querySelector() {
        return null;
      },
      querySelectorAll() {
        return [];
      },
      appendChild(c) {
        this.children.push(c);
        return c;
      },
      setAttribute() {},
      closest() {
        return null;
      },
      ...extra,
    };
    elements.set(id, obj);
    return obj;
  };
  const provOpts = ['brave', 'tavily', 'serper', 'exa_mcp', 'bing_news_rss', 'searxng'].map((v) => ({
    value: v,
    textContent: v,
    dataset: { searchLogo: v },
  }));
  const provSel = makeEl('set-searchProvider', { options: provOpts });
  makeEl('set-searchResultCount', { value: '5' });
  makeEl('set-searchResultCountCustom');
  makeEl('set-searchUrl');
  makeEl('set-searchUrlRow');
  const keyInput = makeEl('set-searchApiKey');
  makeEl('set-searchKeyRow');
  makeEl('set-searchCx');
  makeEl('set-searchCxRow');
  makeEl('set-searchHint');
  makeEl('set-searchMsg');
  makeEl('set-searchFallbackChain');
  const addBtn = makeEl('set-searchAddFallback');

  const prevDoc = globalThis.document;
  const prevFetch = globalThis.fetch;
  const prevSetTimeout = globalThis.setTimeout;
  const MASK = '••••••••';
  const serverState = {
    search_provider: 'brave',
    brave_api_key: MASK,
    tavily_api_key: MASK,
    serper_api_key: '',
    search_api_key: MASK,
    search_fallback_chain: ['tavily', 'exa_mcp'],
    search_result_count: 5,
    search_url: '',
    google_pse_cx: '',
  };
  try {
    globalThis.document = {
      getElementById: (id) => elements.get(id) || null,
      addEventListener() {},
      createElement: (tag) => makeEl(`_tmp_${tag}_${Math.random()}`),
    };
    globalThis.fetch = async (_url, opts = {}) => {
      if (opts.method === 'POST') {
        const body = JSON.parse(opts.body);
        const oldProv = serverState.search_provider;
        for (const [k, v] of Object.entries(body)) {
          if (v === MASK) continue;
          serverState[k] = v;
        }
        if (body.search_provider && body.search_provider !== oldProv) {
          serverState.search_api_key = '';
        }
      }
      return new Response(JSON.stringify(serverState), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };
    // Suppress the 2-second delayed refreshStatus timer to exercise immediate switches.
    globalThis.setTimeout = () => 0;
    const { initSearchSettings } = await import(`../static/js/settings/searchProviders.js?test=${Date.now()}`);
    await initSearchSettings();
    assert.equal(keyInput.value, MASK);

    // Switch brave -> serper: legacy search_api_key mask must NOT echo into serper.
    provSel.value = 'serper';
    await provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 15));
    assert.equal(keyInput.value, '');

    // Switch right back to brave before delayed refresh: brave key must stay intact!
    provSel.value = 'brave';
    await provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 15));
    assert.equal(keyInput.value, MASK);
    assert.equal(serverState.brave_api_key, MASK);

    // Switch to tavily immediately: tavily key must stay intact!
    provSel.value = 'tavily';
    await provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 15));
    assert.equal(keyInput.value, MASK);
    assert.equal(serverState.tavily_api_key, MASK);

    // Add a fallback row immediately: existing fallback chain must be extended, not replaced.
    await addBtn.trigger('click');
    await new Promise((r) => prevSetTimeout(r, 15));
    assert.ok(serverState.search_fallback_chain.includes('exa_mcp'));
    assert.equal(serverState.search_fallback_chain.length, 3);
  } finally {
    globalThis.document = prevDoc;
    globalThis.fetch = prevFetch;
    globalThis.setTimeout = prevSetTimeout;
    hook.deregister();
  }
});

test('searchProviders overlapping saves never let an older switch response erase a newly entered key', async () => {
  const hook = module.registerHooks({
    load(url, context, nextLoad) {
      const clean = url.split('?')[0];
      if (clean.endsWith('/static/js/search.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { refresh() {} };' };
      }
      if (clean.endsWith('/static/js/ui.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { showError() {} };' };
      }
      if (clean.endsWith('/static/js/searchProviderIcons.js')) {
        return { format: 'module', shortCircuit: true, source: 'export const SEARCH_PROVIDER_LOGOS = {};' };
      }
      return nextLoad(url, context);
    },
  });
  const elements = new Map();
  const makeEl = (id, extra = {}) => {
    const listeners = {};
    const obj = {
      id,
      value: '',
      textContent: '',
      innerHTML: '',
      placeholder: '',
      disabled: false,
      style: {},
      dataset: {},
      options: [],
      selectedOptions: [],
      children: [],
      classList: {
        toggle() {},
        add() {},
        remove() {},
        contains() {
          return false;
        },
      },
      addEventListener(ev, fn) {
        (listeners[ev] ||= []).push(fn);
      },
      trigger(ev) {
        return Promise.all((listeners[ev] || []).map((fn) => fn({ target: obj })));
      },
      querySelector() {
        return null;
      },
      querySelectorAll() {
        return [];
      },
      appendChild(c) {
        this.children.push(c);
        return c;
      },
      setAttribute() {},
      closest() {
        return null;
      },
      ...extra,
    };
    elements.set(id, obj);
    return obj;
  };
  const provSel = makeEl('set-searchProvider');
  makeEl('set-searchResultCount', { value: '5' });
  makeEl('set-searchResultCountCustom');
  makeEl('set-searchUrl');
  makeEl('set-searchUrlRow');
  const keyInput = makeEl('set-searchApiKey');
  makeEl('set-searchKeyRow');
  makeEl('set-searchCx');
  makeEl('set-searchCxRow');
  makeEl('set-searchHint');
  makeEl('set-searchMsg');

  const prevDoc = globalThis.document;
  const prevFetch = globalThis.fetch;
  const prevSetTimeout = globalThis.setTimeout;
  const MASK = '••••••••';
  const serverState = {
    search_provider: 'brave',
    brave_api_key: MASK,
    serper_api_key: '',
    search_api_key: '',
    search_fallback_chain: ['duckduckgo'],
    search_result_count: 5,
    search_url: '',
    google_pse_cx: '',
  };
  let releaseFirstPost;
  let postCount = 0;
  try {
    globalThis.document = {
      getElementById: (id) => elements.get(id) || null,
      addEventListener() {},
      createElement: (tag) => makeEl(`_tmp_${tag}`),
    };
    globalThis.fetch = async (_url, opts = {}) => {
      if (opts.method === 'POST') {
        postCount += 1;
        const myNum = postCount;
        const body = JSON.parse(opts.body);
        if (myNum === 1) {
          await new Promise((r) => {
            releaseFirstPost = r;
          });
        }
        for (const [k, v] of Object.entries(body)) {
          if (v === MASK) continue;
          serverState[k] = k.endsWith('_key') && v ? MASK : v;
        }
      }
      return new Response(JSON.stringify({ ...serverState }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };
    globalThis.setTimeout = () => 0;
    const { initSearchSettings } = await import(`../static/js/settings/searchProviders.js?race=${Date.now()}`);
    await initSearchSettings();

    // 1. Switch brave -> serper (POST #1 hangs in flight with serper_api_key: "").
    provSel.value = 'serper';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 10));

    // 2. While POST #1 is still pending, enter a Serper key and trigger save (POST #2).
    keyInput.value = 'sk-serper-synthetic';
    keyInput.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 10));

    // 3. Release slow POST #1; wait for both queued POSTs to finish.
    releaseFirstPost();
    await new Promise((r) => prevSetTimeout(r, 25));

    // 4. Switch away to brave and right back to serper: saved key must still be intact.
    provSel.value = 'brave';
    await provSel.trigger('change');
    provSel.value = 'serper';
    await provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 25));

    assert.equal(serverState.serper_api_key, MASK);
    assert.equal(keyInput.value, MASK);
  } finally {
    globalThis.document = prevDoc;
    globalThis.fetch = prevFetch;
    globalThis.setTimeout = prevSetTimeout;
    hook.deregister();
  }
});

test('searchProviders delayed refreshStatus timer during in-flight POST never drops save or wipes key/fallbacks', async () => {
  const hook = module.registerHooks({
    load(url, context, nextLoad) {
      const clean = url.split('?')[0];
      if (clean.endsWith('/static/js/search.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { refresh() {} };' };
      }
      if (clean.endsWith('/static/js/ui.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { showError() {} };' };
      }
      if (clean.endsWith('/static/js/searchProviderIcons.js')) {
        return { format: 'module', shortCircuit: true, source: 'export const SEARCH_PROVIDER_LOGOS = {};' };
      }
      return nextLoad(url, context);
    },
  });
  const elements = new Map();
  const makeEl = (id, extra = {}) => {
    const listeners = {};
    const obj = {
      id,
      value: '',
      textContent: '',
      innerHTML: '',
      placeholder: '',
      disabled: false,
      style: {},
      dataset: {},
      options: [],
      selectedOptions: [],
      children: [],
      classList: {
        toggle() {},
        add() {},
        remove() {},
        contains() {
          return false;
        },
      },
      addEventListener(ev, fn) {
        (listeners[ev] ||= []).push(fn);
      },
      trigger(ev) {
        return Promise.all((listeners[ev] || []).map((fn) => fn({ target: obj })));
      },
      querySelector() {
        return null;
      },
      querySelectorAll() {
        return [];
      },
      appendChild(c) {
        this.children.push(c);
        return c;
      },
      setAttribute() {},
      closest() {
        return null;
      },
      ...extra,
    };
    elements.set(id, obj);
    return obj;
  };
  const provOpts = ['brave', 'serper', 'exa_mcp', 'bing_news_rss', 'duckduckgo'].map((v) => ({
    value: v,
    textContent: v,
    dataset: { searchLogo: v },
  }));
  const provSel = makeEl('set-searchProvider', { options: provOpts });
  makeEl('set-searchResultCount', { value: '5' });
  makeEl('set-searchResultCountCustom');
  makeEl('set-searchUrl');
  makeEl('set-searchUrlRow');
  const keyInput = makeEl('set-searchApiKey');
  makeEl('set-searchKeyRow');
  makeEl('set-searchCx');
  makeEl('set-searchCxRow');
  makeEl('set-searchHint');
  const msgEl = makeEl('set-searchMsg');
  makeEl('set-searchFallbackChain');
  const addBtn = makeEl('set-searchAddFallback');

  const prevDoc = globalThis.document;
  const prevFetch = globalThis.fetch;
  const prevSetTimeout = globalThis.setTimeout;
  const prevClearTimeout = globalThis.clearTimeout;
  const MASK = '••••••••';
  const serverState = {
    search_provider: 'brave',
    brave_api_key: MASK,
    serper_api_key: '',
    search_api_key: '',
    search_fallback_chain: ['duckduckgo'],
    search_result_count: 5,
    search_url: '',
    google_pse_cx: '',
  };
  const capturedTimers = [];
  const clearedIds = new Set();
  let nextTimerId = 1;
  let releaseKeyPost;
  let releaseFallbackPost;
  let postIndex = 0;
  try {
    globalThis.document = {
      getElementById: (id) => elements.get(id) || null,
      addEventListener() {},
      createElement: (tag) => makeEl(`_tmp_${tag}_${Math.random()}`),
    };
    globalThis.setTimeout = (fn) => {
      const id = nextTimerId++;
      capturedTimers.push({ id, fn });
      return id;
    };
    globalThis.clearTimeout = (id) => {
      clearedIds.add(id);
    };
    globalThis.fetch = async (_url, opts = {}) => {
      if (opts.method === 'POST') {
        postIndex += 1;
        const myIdx = postIndex;
        const body = JSON.parse(opts.body);
        if (myIdx === 2) {
          await new Promise((r) => {
            releaseKeyPost = r;
          });
        } else if (myIdx === 5) {
          await new Promise((r) => {
            releaseFallbackPost = r;
          });
        }
        for (const [k, v] of Object.entries(body)) {
          if (v === MASK) continue;
          serverState[k] = k.endsWith('_key') && v ? MASK : v;
        }
      }
      return new Response(JSON.stringify({ ...serverState }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };

    const { initSearchSettings } = await import(`../static/js/settings/searchProviders.js?timer=${Date.now()}`);
    await initSearchSettings();

    // 1. Switch brave -> serper (POST #1 completes fast and schedules a 2s refresh timer).
    provSel.value = 'serper';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(capturedTimers.length, 1);
    const staleTimer = capturedTimers[0];

    // 2. Enter Serper key (POST #2 stays in flight). Previous timer must be cleared.
    keyInput.value = 'sk-serper-fresh';
    keyInput.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.ok(clearedIds.has(staleTimer.id), 'stale refresh timer should be cancelled');

    // 3. Even if the old timer callback is invoked forcibly mid-POST, it must NOT
    // clobber _settings or invalidate POST #2's seq!
    msgEl.textContent = '';
    staleTimer.fn();
    await new Promise((r) => prevSetTimeout(r, 15));

    releaseKeyPost();
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(msgEl.textContent, 'Saved');
    assert.equal(serverState.serper_api_key, MASK);

    // 4. Round-trip switch serper -> brave -> serper (POST #3 & #4): key must survive!
    provSel.value = 'brave';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    provSel.value = 'serper';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(keyInput.value, MASK);
    assert.equal(serverState.serper_api_key, MASK);

    // 5. Add a fallback row (POST #5 hangs) and invoke the previous timer mid-POST.
    const fbTimer = capturedTimers[capturedTimers.length - 1];
    msgEl.textContent = '';
    addBtn.trigger('click');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.ok(clearedIds.has(fbTimer.id), 'previous fallback refresh timer should be cancelled');
    fbTimer.fn();
    await new Promise((r) => prevSetTimeout(r, 15));
    releaseFallbackPost();
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(msgEl.textContent, 'Saved');
    assert.equal(serverState.search_fallback_chain.length, 2);

    // 6. Now run the latest timer once saves are idle: status paints "(key set)".
    const finalTimer = capturedTimers[capturedTimers.length - 1];
    finalTimer.fn();
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.match(msgEl.textContent, /Active: Serper \(key set\)/);
  } finally {
    globalThis.document = prevDoc;
    globalThis.fetch = prevFetch;
    globalThis.setTimeout = prevSetTimeout;
    globalThis.clearTimeout = prevClearTimeout;
    hook.deregister();
  }
});

test('searchProviders stalled status GET never blocks a subsequent save POST and stale fallback json() cannot paint Saved', async () => {
  const hook = module.registerHooks({
    load(url, context, nextLoad) {
      const clean = url.split('?')[0];
      if (clean.endsWith('/static/js/search.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { refresh() {} };' };
      }
      if (clean.endsWith('/static/js/ui.js')) {
        return { format: 'module', shortCircuit: true, source: 'export default { showError() {} };' };
      }
      if (clean.endsWith('/static/js/searchProviderIcons.js')) {
        return { format: 'module', shortCircuit: true, source: 'export const SEARCH_PROVIDER_LOGOS = {};' };
      }
      return nextLoad(url, context);
    },
  });
  const elements = new Map();
  const makeEl = (id, extra = {}) => {
    const listeners = {};
    const obj = {
      id,
      value: '',
      textContent: '',
      innerHTML: '',
      placeholder: '',
      disabled: false,
      style: {},
      dataset: {},
      options: [],
      selectedOptions: [],
      children: [],
      classList: {
        toggle() {},
        add() {},
        remove() {},
        contains() {
          return false;
        },
      },
      addEventListener(ev, fn) {
        (listeners[ev] ||= []).push(fn);
      },
      trigger(ev) {
        return Promise.all((listeners[ev] || []).map((fn) => fn({ target: obj })));
      },
      querySelector() {
        return null;
      },
      querySelectorAll() {
        return [];
      },
      appendChild(c) {
        this.children.push(c);
        return c;
      },
      setAttribute() {},
      closest() {
        return null;
      },
      ...extra,
    };
    elements.set(id, obj);
    return obj;
  };
  const provOpts = ['brave', 'serper', 'exa_mcp', 'duckduckgo'].map((v) => ({
    value: v,
    textContent: v,
    dataset: { searchLogo: v },
  }));
  const provSel = makeEl('set-searchProvider', { options: provOpts });
  makeEl('set-searchResultCount', { value: '5' });
  makeEl('set-searchResultCountCustom');
  makeEl('set-searchUrl');
  makeEl('set-searchUrlRow');
  const keyInput = makeEl('set-searchApiKey');
  makeEl('set-searchKeyRow');
  makeEl('set-searchCx');
  makeEl('set-searchCxRow');
  makeEl('set-searchHint');
  const msgEl = makeEl('set-searchMsg');
  makeEl('set-searchFallbackChain');
  const addBtn = makeEl('set-searchAddFallback');

  const prevDoc = globalThis.document;
  const prevFetch = globalThis.fetch;
  const prevSetTimeout = globalThis.setTimeout;
  const prevClearTimeout = globalThis.clearTimeout;
  const MASK = '••••••••';
  const serverState = {
    search_provider: 'brave',
    brave_api_key: MASK,
    serper_api_key: '',
    search_api_key: '',
    search_fallback_chain: ['duckduckgo'],
    search_result_count: 5,
    search_url: '',
    google_pse_cx: '',
  };
  let getCount = 0;
  let releaseStalledGet;
  let releaseFallbackJson;
  let failNextPost = false;
  let scheduledTimers = 0;
  try {
    globalThis.document = {
      getElementById: (id) => elements.get(id) || null,
      addEventListener() {},
      createElement: (tag) => makeEl(`_tmp_${tag}_${Math.random()}`),
    };
    globalThis.setTimeout = () => ++scheduledTimers;
    globalThis.clearTimeout = () => {};
    globalThis.fetch = async (_url, opts = {}) => {
      if (opts.method === 'POST') {
        if (failNextPost) {
          failNextPost = false;
          return new Response(JSON.stringify({ detail: 'boom' }), { status: 500 });
        }
        const body = JSON.parse(opts.body);
        for (const [k, v] of Object.entries(body)) {
          if (v === MASK) continue;
          serverState[k] = k.endsWith('_key') && v ? MASK : v;
        }
        if (body.search_fallback_chain) {
          const snapshot = { ...serverState };
          return {
            ok: true,
            status: 200,
            async json() {
              await new Promise((r) => {
                releaseFallbackJson = r;
              });
              return snapshot;
            },
          };
        }
        return new Response(JSON.stringify({ ...serverState }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      getCount += 1;
      if (getCount === 2) {
        // The startup refreshStatus() GET stalls indefinitely while user saves.
        const staleSnapshot = { ...serverState };
        await new Promise((r) => {
          releaseStalledGet = r;
        });
        return new Response(JSON.stringify(staleSnapshot), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return new Response(JSON.stringify({ ...serverState }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };

    const { initSearchSettings } = await import(`../static/js/settings/searchProviders.js?stalled=${Date.now()}`);
    await initSearchSettings();
    await new Promise((r) => prevSetTimeout(r, 10));
    assert.equal(typeof releaseStalledGet, 'function', 'startup refreshStatus GET should be stalled in flight');

    // A save started WHILE the GET is stalled must complete immediately without waiting for the GET.
    provSel.value = 'serper';
    provSel.trigger('change');
    keyInput.value = 'sk-serper-fast';
    keyInput.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 25));
    assert.equal(serverState.search_provider, 'serper');
    assert.equal(serverState.serper_api_key, MASK);
    assert.equal(msgEl.textContent, 'Saved');

    // Releasing the stale GET afterwards must NOT clobber _settings or msgEl.
    releaseStalledGet();
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(msgEl.textContent, 'Saved');
    provSel.value = 'brave';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    provSel.value = 'serper';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(keyInput.value, MASK);
    assert.equal(serverState.serper_api_key, MASK);

    // A newer failing save starting while _saveFallbackChain awaits savedRes.json()
    // must keep "Failed to save" and must NOT have a stale refresh timer armed.
    addBtn.trigger('click');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(typeof releaseFallbackJson, 'function');
    const timersBefore = scheduledTimers;
    failNextPost = true;
    provSel.value = 'brave';
    provSel.trigger('change');
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(msgEl.textContent, 'Failed to save');
    releaseFallbackJson();
    await new Promise((r) => prevSetTimeout(r, 20));
    assert.equal(msgEl.textContent, 'Failed to save');
    assert.equal(scheduledTimers, timersBefore);
  } finally {
    globalThis.document = prevDoc;
    globalThis.fetch = prevFetch;
    globalThis.setTimeout = prevSetTimeout;
    globalThis.clearTimeout = prevClearTimeout;
    hook.deregister();
  }
});
