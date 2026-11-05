// Shared dark/cyan styling for the call pages, matching LoginPage,
// VerificationPage and ProfilePage (Cinzel headings, Crimson Pro body).
export const callTheme = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600&display=swap');

  :root {
    --bg: #060d16;
    --card: rgba(13,21,36,0.9);
    --border: rgba(255,255,255,0.08);
    --cyan: #00bcd4;
    --green: #00e676;
    --red: #e53935;
    --amber: #ffb74d;
    --text: #e8eaf0;
    --muted: #7a8fa8;
    --dimmer: #3d5068;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  .cp { min-height: 100vh; background: var(--bg); color: var(--text);
        font-family: 'Crimson Pro', Georgia, serif; overflow-x: hidden; }
  .cp::before {
    content: ''; position: fixed; top: -10%; left: 50%; transform: translateX(-50%);
    width: 80%; height: 50%;
    background: radial-gradient(ellipse, rgba(0,212,255,.1) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
  }
  .cp-inner { position: relative; z-index: 1; max-width: 960px; margin: 0 auto;
              padding: 32px 24px 64px; }

  .cp-hero { text-align: center; margin-bottom: 28px; }
  .cp-hero h1 { font-family: 'Cinzel', serif; font-size: clamp(24px,3.4vw,34px);
                font-weight: 600; color: #fff; margin-bottom: 8px; }
  .cp-hero p { font-size: 15px; color: var(--muted); font-weight: 300; }

  .cp-card { background: var(--card); border: 1px solid var(--border);
             border-radius: 14px; padding: 26px 24px; }
  .cp-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
              color: var(--cyan); margin-bottom: 10px; }
  .cp-title { font-family: 'Cinzel', serif; font-size: 19px; color: #fff;
              line-height: 1.3; margin-bottom: 10px; }
  .cp-text { font-size: 14px; color: var(--muted); line-height: 1.6;
             font-weight: 300; }

  .cp-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    padding: 13px 28px; border: none; border-radius: 8px; cursor: pointer;
    font-family: 'Cinzel', serif; font-size: 14px; font-weight: 600;
    letter-spacing: .08em; transition: all .2s; background: var(--cyan); color: #020d14;
  }
  .cp-btn:hover:not(:disabled) { background: #00e5ff; box-shadow: 0 6px 24px rgba(0,188,212,.4); transform: translateY(-1px); }
  .cp-btn:disabled { opacity: .4; cursor: not-allowed; transform: none; }

  .cp-btn-ghost {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 11px 24px; border: 1px solid var(--dimmer); border-radius: 8px;
    background: transparent; color: var(--muted); cursor: pointer;
    font-family: 'Cinzel', serif; font-size: 13px; font-weight: 600;
    letter-spacing: .06em; transition: all .2s;
  }
  .cp-btn-ghost:hover { background: rgba(255,255,255,.04); color: var(--text); }

  .cp-btn-danger {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 11px 24px; border: 1px solid var(--red); border-radius: 8px;
    background: transparent; color: var(--red); cursor: pointer;
    font-family: 'Cinzel', serif; font-size: 13px; font-weight: 600;
    letter-spacing: .06em; transition: all .2s;
  }
  .cp-btn-danger:hover { background: rgba(229,57,53,.1); }

  .cp-input {
    width: 100%; padding: 13px 16px; border-radius: 8px;
    border: 1px solid var(--border); background: rgba(255,255,255,.03);
    color: var(--text); font-family: 'Cinzel', serif; font-size: 20px;
    letter-spacing: .36em; text-align: center; text-transform: uppercase;
    outline: none; transition: border-color .2s;
  }
  .cp-input:focus { border-color: var(--cyan); }
  .cp-input::placeholder { color: var(--dimmer); letter-spacing: .2em; }

  .cp-error { color: var(--red); font-size: 14px; margin-top: 12px; line-height: 1.5; }
  .cp-link { color: var(--cyan); text-decoration: none; border-bottom: 1px solid rgba(0,188,212,.4); }
  .cp-link:hover { color: #00e5ff; }

  .cp-spinner { width: 30px; height: 30px; border: 3px solid var(--dimmer);
                border-top-color: var(--cyan); border-radius: 50%;
                animation: cpspin .8s linear infinite; margin: 0 auto 12px; }
  @keyframes cpspin { to { transform: rotate(360deg); } }
`;
