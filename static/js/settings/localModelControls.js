import { byId as el } from './dom.js';
import { postSettings } from './api.js';
import { localModelSwapWarnings, parseContextDefault } from './localModels.js';

/* ── Local model thinking effort ── */
export async function initThinkingEffortSettings() {
  const sel = el('set-thinkingEffort');
  if (!sel) return;
  const msg = el('set-thinkingEffortMsg');
  try {
    const res = await fetch('/api/auth/settings', { credentials: 'same-origin' });
    const settings = await res.json();
    if (settings.local_thinking_effort) sel.value = settings.local_thinking_effort;
  } catch (e) {
    console.warn('Failed to load thinking effort', e);
  }
  const budget = el('set-thinkingBudget');
  const idle = el('set-idleUnload');
  try {
    const res = await fetch('/api/auth/settings', { credentials: 'same-origin' });
    const settings = await res.json();
    if (budget && settings.local_thinking_budget_tokens != null) budget.value = settings.local_thinking_budget_tokens;
    if (idle && settings.local_idle_unload_seconds != null) idle.value = settings.local_idle_unload_seconds;
  } catch (e) {
    console.warn('Failed to load local thinking budget', e);
  }
  budget?.addEventListener('change', async () => {
    await postSettings({ local_thinking_budget_tokens: Number(budget.value || 0) });
  });
  idle?.addEventListener('change', async () => {
    await postSettings({ local_idle_unload_seconds: Number(idle.value || 0) });
  });
  sel.addEventListener('change', async () => {
    try {
      const res = await postSettings({ local_thinking_effort: sel.value });
      if (!res.ok) throw new Error(await res.text().catch(() => `HTTP ${res.status}`));
      if (msg) {
        msg.textContent = 'Saved';
        msg.style.color = 'var(--fg)';
        setTimeout(() => {
          msg.textContent = '';
        }, 2000);
      }
    } catch (e) {
      if (msg) {
        msg.textContent = 'Failed to save';
        msg.style.color = 'var(--red)';
      }
    }
  });
}

/* ── Local model context & residency ── */
export async function initLocalModelResidency(catalog, { restricted = () => false } = {}) {
  const ctxInput = el('set-localContextDefault');
  const modeToggle = el('set-singleModelMode');
  const warning = el('set-singleModelWarning');
  const msg = el('set-localContextMsg');
  if (!ctxInput || !modeToggle) return;
  function flash(text, ok) {
    if (!msg) return;
    msg.textContent = text;
    msg.style.color = ok ? 'var(--fg)' : 'var(--red)';
    if (ok)
      setTimeout(() => {
        msg.textContent = '';
      }, 2000);
  }
  async function refreshWarning() {
    // The endpoint pool is admin-only, and so are the settings this warns about.
    if (!warning || (await restricted())) return;
    try {
      const [settingsRes, endpoints] = await Promise.all([
        fetch('/api/auth/settings', { credentials: 'same-origin' }),
        catalog.fetchModelEndpoints(),
      ]);
      const lines = localModelSwapWarnings(await settingsRes.json(), endpoints);
      warning.textContent = lines.length
        ? `Each call to a different model on this server will unload/reload models if the server keeps only one loaded: ${lines.join('; ')}.`
        : '';
      warning.classList.toggle('hidden', !lines.length);
    } catch (e) {
      console.warn('Failed to check local model swaps', e);
    }
  }
  try {
    const res = await fetch('/api/auth/settings', { credentials: 'same-origin' });
    const settings = await res.json();
    if (settings.local_context_limit_default) ctxInput.value = settings.local_context_limit_default;
    modeToggle.checked = settings.local_single_model_mode === true;
  } catch (e) {
    console.warn('Failed to load local model settings', e);
  }
  ctxInput.addEventListener('change', async () => {
    const value = parseContextDefault(ctxInput.value);
    if (value === null) {
      flash('Enter 1024–262144 tokens', false);
      return;
    }
    try {
      const res = await postSettings({ local_context_limit_default: value });
      if (!res.ok) throw new Error(await res.text().catch(() => `HTTP ${res.status}`));
      flash('Saved', true);
    } catch (e) {
      flash('Failed to save', false);
    }
  });
  modeToggle.addEventListener('change', async () => {
    try {
      const res = await postSettings({ local_single_model_mode: modeToggle.checked });
      if (!res.ok) throw new Error(await res.text().catch(() => `HTTP ${res.status}`));
      flash('Saved', true);
    } catch (e) {
      flash('Failed to save', false);
    }
  });
  // Role pickers save on change; re-check once their save has landed.
  let pending = null;
  document.querySelector('[data-settings-panel="ai"]')?.addEventListener('change', () => {
    clearTimeout(pending);
    pending = setTimeout(refreshWarning, 600);
  });
  catalog.registerAiEndpointRefresh(() => {
    refreshWarning();
  });
  refreshWarning();
}
