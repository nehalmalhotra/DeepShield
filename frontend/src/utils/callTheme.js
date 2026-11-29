// Shared styling for the call pages. Colours, type and spacing come from
// src/styles/theme.css; the legacy variable names (--cyan, --card, …) are
// kept as aliases so existing selectors keep working.
export const callTheme = `
  :root {
    --bg: var(--ds-bg);
    --card: var(--ds-surface);
    --border: var(--ds-border);
    --cyan: var(--ds-accent);
    --green: var(--ds-success);
    --red: var(--ds-danger);
    --amber: var(--ds-warning);
    --text: var(--ds-text);
    --muted: var(--ds-muted);
    --dimmer: var(--ds-faint);
  }

  .cp { flex: 1; min-height: 100%; background: var(--ds-bg); color: var(--ds-text);
        font-family: var(--font-sans); overflow-x: hidden; }
  .cp-inner { max-width: 1040px; margin: 0 auto; padding: var(--sp-12) var(--sp-6) var(--sp-16); }

  .cp-hero { text-align: center; margin-bottom: var(--sp-8); }
  .cp-hero h1 { font-size: var(--fs-32); line-height: 1.2; font-weight: 600;
                letter-spacing: -0.02em; color: var(--ds-text); margin: 0 0 var(--sp-2); }
  .cp-hero p { font-size: var(--fs-16); color: var(--ds-muted); margin: 0; }

  .cp-card { background: var(--ds-surface); border: 1px solid var(--ds-border);
             border-radius: var(--r-lg); padding: var(--sp-6); }
  .cp-label { font-size: var(--fs-14); font-weight: 500; color: var(--ds-muted);
              margin-bottom: var(--sp-2); }
  .cp-title { font-size: var(--fs-20); font-weight: 600; color: var(--ds-text);
              line-height: 1.3; margin: 0 0 var(--sp-2); }
  .cp-text { font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.6; margin: 0; }

  .cp-btn, .cp-btn-ghost, .cp-btn-danger {
    display: inline-flex; align-items: center; justify-content: center; gap: var(--sp-2);
    min-height: 44px; padding: 0 var(--sp-6); border: 1px solid transparent;
    border-radius: var(--r-sm); cursor: pointer; text-decoration: none;
    font-family: var(--font-sans); font-size: var(--fs-14); font-weight: 500; line-height: 1;
    transition: background-color var(--ease), border-color var(--ease), color var(--ease);
  }
  .cp-btn { background: var(--ds-accent); color: var(--ds-on-accent); }
  .cp-btn:hover:not(:disabled) { background: var(--ds-accent-hover); }
  .cp-btn:disabled, .cp-btn-ghost:disabled, .cp-btn-danger:disabled { opacity: .45; cursor: not-allowed; }

  .cp-btn-ghost { background: transparent; border-color: var(--ds-border); color: var(--ds-text); }
  .cp-btn-ghost:hover:not(:disabled) { background: var(--ds-elevated); border-color: var(--ds-border-strong); }

  .cp-btn-danger { background: var(--ds-danger); color: #fff; }
  .cp-btn-danger:hover:not(:disabled) { background: var(--ds-danger-hover); }

  .cp-input {
    width: 100%; height: 48px; padding: 0 var(--sp-4); border-radius: var(--r-sm);
    border: 1px solid var(--ds-border); background: var(--ds-bg);
    color: var(--ds-text); font-family: var(--font-mono); font-size: var(--fs-20);
    letter-spacing: .12em; text-align: center;
    outline: none; transition: border-color var(--ease), box-shadow var(--ease);
  }
  .cp-input:focus { border-color: var(--ds-accent); box-shadow: 0 0 0 3px var(--ds-accent-soft); }
  .cp-input::placeholder { color: var(--ds-faint); letter-spacing: .08em; }

  .cp-error { color: var(--ds-danger); font-size: var(--fs-14); margin-top: var(--sp-3); line-height: 1.5; }
  .cp-link { color: var(--ds-accent); text-decoration: none; }
  .cp-link:hover { text-decoration: underline; }

  .cp-spinner { width: 28px; height: 28px; border: 3px solid var(--ds-border);
                border-top-color: var(--ds-accent); border-radius: 50%;
                animation: ds-spin .8s linear infinite; margin: 0 auto var(--sp-3); }
`;
