"""Self-contained styling for the offline flamegraph & trace workbench."""

STYLES = r"""
:root {
  color-scheme: dark;
  font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
  line-height: 1.5;
  color: #e8edf2;
  background: #0d1117;
  --bg: #0d1117;
  --surface: #131820;
  --surface-raised: #1a212b;
  --surface-hover: #222b37;
  --border: #28313e;
  --border-soft: #1f2732;
  --text: #e8edf2;
  --muted: #9aa7b6;
  --subtle: #6e7c8c;
  --accent: #5eead4;
  --accent-soft: #163332;
  --warn: #f59e0b;
  --danger: #f87171;
  --mono: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  --canvas-bg: #0d1117;
  --lane-bg: #12171e;
  --lane-alternate: #151b23;
  --ruler-bg: #18202a;
  --canvas-text: #dce5ed;
  --canvas-muted: #8a97a6;
  --grid: #252e3a;
  --selection: #f3fbff;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; height: 100vh; height: 100dvh; display: flex; flex-direction: column; overflow: hidden; background: var(--bg); }
button, input, select { font: inherit; color: inherit; }
button, input, select, summary { -webkit-tap-highlight-color: transparent; }
button { display: inline-flex; align-items: center; justify-content: center; gap: 6px; min-height: 30px; padding: 5px 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface-raised); color: #d5dee7; font-size: 12px; line-height: 1.35; cursor: pointer; transition: background-color 120ms, border-color 120ms, color 120ms; }
button:hover { color: #fff; background: var(--surface-hover); border-color: #425063; }
button:active { background: #293440; }
button:disabled { opacity: .38; cursor: default; }
button:disabled:hover { background: var(--surface-raised); border-color: var(--border); }
button:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible, a:focus-visible, #viewport:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
input:not([type=checkbox]), select { min-height: 30px; padding: 5px 9px; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; outline: none; font-size: 12px; }
input::placeholder { color: #707e8d; opacity: 1; }
a { color: var(--accent); text-decoration: none; }
a:hover { color: #a7f3e6; text-decoration: underline; }
h1, h2, h3, h4, p { margin: 0; }
p { line-height: 1.6; }
.icon { width: 15px; height: 15px; flex: none; stroke-width: 1.65; vertical-align: middle; }
.muted { color: var(--muted); }
.metric, #range, .step-duration, .event-duration, .field-value, .tensor-shape, .flame-stat { font-variant-numeric: tabular-nums; }
header { position: relative; z-index: 3; flex: none; background: var(--surface); border-bottom: 1px solid var(--border); }

/* Appbar */
.appbar { min-height: 52px; padding: 9px 16px; display: flex; align-items: center; justify-content: space-between; gap: 14px; }
.brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-mark { display: flex; align-items: center; justify-content: center; flex: none; width: 30px; height: 30px; border: 1px solid #2e5952; border-radius: 7px; background: linear-gradient(145deg, #163330, #122229); color: var(--accent); }
.brand-copy { display: flex; flex-direction: column; gap: 0; min-width: 0; }
.eyebrow { color: var(--muted); font-size: 9px; line-height: 1.3; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; }
h1 { font-size: 15px; line-height: 1.3; font-weight: 600; letter-spacing: -.25px; white-space: nowrap; }
.view-switcher { display: inline-flex; padding: 2px; border: 1px solid var(--border); border-radius: 7px; background: var(--bg); gap: 2px; }
.view-switcher button { min-height: 26px; padding: 3px 11px; border: 1px solid transparent; border-radius: 5px; background: transparent; color: var(--muted); font-size: 11px; font-weight: 500; }
.view-switcher button:hover { color: var(--text); background: var(--surface-raised); }
.view-switcher button.is-active { background: var(--accent-soft); border-color: #2f655c; color: #b7f7ea; }
.app-actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; justify-content: flex-end; }
.perfetto-group { display: inline-flex; align-items: center; border: 1px solid #2f645b; border-radius: 6px; overflow: hidden; background: #152b2a; }
.perfetto-group select { min-height: 28px; padding: 2px 7px; border: 0; border-right: 1px solid #2b544d; border-radius: 0; background: #112222; color: #9ad8cd; font-size: 11px; cursor: pointer; }
.perfetto-btn { min-height: 28px; padding: 4px 11px; border: 0; border-radius: 0; background: transparent; color: #bdf8ec; font-size: 11px; font-weight: 600; }
.perfetto-btn:hover { background: #1e423f; color: #fff; }
#status { display: inline-flex; align-items: center; gap: 6px; max-width: 340px; padding: 3px 9px; border: 1px solid #2a3e3b; border-radius: 5px; background: #162524; color: #a8cbc1; font-size: 11px; line-height: 1.4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#status::before { content: ""; width: 5px; height: 5px; flex: none; border-radius: 50%; background: var(--accent); }
#status.is-warning { color: #d8c190; border-color: #4f442e; background: #262117; }
#status.is-warning::before { background: var(--warn); }
.session-tag { color: var(--subtle); font: 9px var(--mono); letter-spacing: .08em; display: none; }

/* Toolbar */
.toolbar { min-height: 44px; display: flex; align-items: center; gap: 8px; padding: 7px 16px; border-top: 1px solid var(--border-soft); flex-wrap: wrap; }
.search-field { display: flex; align-items: center; position: relative; flex: 1; min-width: 190px; max-width: 380px; }
.search-field > .icon { position: absolute; left: 10px; color: #7e8d9c; pointer-events: none; }
#search { width: 100%; min-width: 130px; padding-left: 32px; font-size: 12px; }
.scope-pills { display: inline-flex; align-items: center; gap: 4px; padding: 2px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); }
.scope-pills button { min-height: 24px; padding: 2px 9px; border: 1px solid transparent; border-radius: 4px; background: transparent; color: var(--muted); font-size: 11px; }
.scope-pills button:hover { color: var(--text); background: var(--surface-raised); }
.scope-pills button.is-active { background: #20313d; border-color: #3a5c74; color: #d7eefc; }
.scope-badge { display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 5px; background: #1e2835; border: 1px solid #324357; color: #b9d4ec; font: 10px var(--mono); }
.timeline-controls { display: inline-flex; align-items: center; gap: 6px; }
.navigation { display: inline-flex; gap: 0; align-items: center; flex: none; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.navigation button { min-height: 28px; min-width: 30px; border: 0; border-right: 1px solid var(--border); border-radius: 0; background: transparent; padding: 4px 8px; }
.navigation button:last-child { border-right: 0; }
.navigation button:hover { background: var(--surface-hover); }
.icon-button { min-width: 30px; padding: 4px 7px; }
.quiet-button { background: transparent; border-color: transparent; color: var(--muted); }
#range { margin-left: auto; color: #9eb0c0; font-family: var(--mono); font-size: 11px; white-space: nowrap; }

/* Summary & Straggler Strip */
.capture-summary { display: flex; align-items: stretch; border-top: 1px solid var(--border-soft); min-height: 54px; }
#coverage { display: flex; gap: 0; align-items: stretch; padding: 0 16px; flex: 0 1 auto; }
.coverage-stat { display: flex; flex-direction: column; justify-content: center; gap: 1px; padding: 6px 16px; border-right: 1px solid var(--border-soft); min-width: 0; }
.coverage-stat:first-child { padding-left: 0; }
.coverage-stat > span:first-child { color: var(--subtle); font-size: 9px; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; white-space: nowrap; }
.coverage-stat strong { font-family: var(--mono); font-size: 15px; font-weight: 600; line-height: 1.3; color: #edf4f7; white-space: nowrap; }
.coverage-stat.is-alert strong { color: #fbbf24; }

#straggler-strip { flex: 1; display: flex; align-items: center; gap: 10px; padding: 6px 14px; min-width: 0; overflow-x: auto; scrollbar-width: thin; }
.straggler-label { display: flex; flex-direction: column; flex: none; gap: 1px; padding-right: 6px; }
.straggler-label span { font-size: 9px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--subtle); }
.straggler-label strong { font: 11px var(--mono); color: var(--muted); }
.straggler-bars { display: flex; align-items: flex-end; gap: 5px; height: 38px; flex: 1; min-width: 140px; }
.step-bar-btn { position: relative; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; flex: 1; min-width: 44px; max-width: 88px; height: 38px; padding: 0; border: 1px solid var(--border-soft); border-radius: 5px; background: #10161f; overflow: hidden; cursor: pointer; }
.step-bar-btn:hover { border-color: #4b5d73; background: #151e2a; }
.step-bar-btn.is-selected { border-color: var(--accent); box-shadow: 0 0 0 1px #2f6c61; }
.step-bar-btn.is-straggler { border-color: #7c4438; }
.step-bar-fill { width: 100%; display: flex; flex-direction: column; justify-content: flex-end; transition: height 150ms; }
.step-bar-busy { width: 100%; background: linear-gradient(180deg, #38bdf8, #2dd4bf); opacity: .75; }
.step-bar-btn.is-straggler .step-bar-busy { background: linear-gradient(180deg, #fb7185, #f59e0b); opacity: .88; }
.step-bar-gap { width: 100%; background: #334155; opacity: .55; }
.step-bar-caption { position: absolute; inset: 2px 4px; display: flex; flex-direction: column; justify-content: space-between; pointer-events: none; text-align: left; }
.step-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 2px; font: 9px var(--mono); color: #cbd5e1; }
.step-bar-mult { padding: 0 3px; border-radius: 3px; background: #7f1d1d; color: #fecaca; font-size: 8px; font-weight: 700; }
.step-bar-dur { font: 9px var(--mono); color: #f8fafc; text-shadow: 0 1px 2px #000c; }

.summary-actions { display: flex; align-items: center; gap: 12px; padding: 0 16px; border-left: 1px solid var(--border-soft); flex: none; }
.summary-actions > details { position: relative; margin: 0; }
.summary-actions > details > :not(summary) { position: absolute; right: 0; z-index: 12; top: 24px; width: min(500px, 82vw); max-height: 320px; overflow: auto; background: var(--surface-raised); border: 1px solid var(--border); border-radius: 7px; padding: 14px; box-shadow: 0 14px 36px #0008; }

details { margin: 8px 0; }
summary { list-style: none; cursor: pointer; line-height: 1.5; }
summary::-webkit-details-marker { display: none; }
summary::before { content: "›"; display: inline-block; flex: none; width: 11px; margin-right: 3px; font-size: 14px; line-height: 1; color: var(--subtle); transform-origin: 5px 50%; }
details[open] > summary::before { transform: rotate(90deg); }
summary:hover { color: #eff7fc; }
#track-controls { position: relative; margin: 0; flex: none; }
#track-controls > summary { display: flex; align-items: center; min-height: 30px; padding: 4px 9px; gap: 4px; border: 1px solid var(--border); border-radius: 6px; color: #c4ced8; font-size: 11px; }
#track-controls[open] > summary { border-color: #45776d; background: var(--accent-soft); color: #d9f6ee; }
#track-controls[open] { z-index: 6; }
.track-menu { position: absolute; z-index: 10; top: calc(100% + 6px); right: 0; width: 340px; max-height: min(380px, 65vh); overflow: auto; padding: 14px; border: 1px solid #3a4552; border-radius: 7px; background: var(--surface-raised); box-shadow: 0 16px 42px #0008; scrollbar-width: thin; }
.menu-caption { color: #8e9eac; font-size: 9px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 9px; }
.menu-caption:not(:first-child) { margin-top: 13px; padding-top: 11px; border-top: 1px solid var(--border); }
#filters, #levels { display: flex; align-content: flex-start; gap: 6px; flex-wrap: wrap; }
#filters label, #levels label { display: inline-flex; align-items: center; gap: 6px; min-height: 25px; padding: 3px 7px; border: 1px solid var(--border); border-radius: 4px; color: var(--muted); background: var(--surface); font-size: 10px; cursor: pointer; user-select: none; }
#filters label:has(input:checked), #levels label:has(input:checked) { border-color: #3c635b; color: #d8e9e4; background: #192d2a; }
input[type=checkbox] { appearance: none; width: 11px; height: 11px; margin: 0; border: 1px solid #596573; border-radius: 2px; background: transparent; cursor: pointer; flex: none; }
input[type=checkbox]:checked { background: var(--accent); border-color: var(--accent); }
input[type=checkbox]:checked::after { content: ""; display: block; width: 5px; height: 3px; margin: 2px 0 0 2px; border-left: 1.5px solid #0d1d1a; border-bottom: 1.5px solid #0d1d1a; transform: rotate(-45deg); }
#shortcuts { position: absolute; z-index: 15; top: 54px; right: 16px; width: min(520px, calc(100vw - 32px)); padding: 16px; border: 1px solid #3c4856; border-radius: 8px; background: #19202a; box-shadow: 0 20px 60px #0009; color: var(--muted); font-size: 12px; }
#shortcuts strong { color: var(--text); font-size: 13px; font-weight: 600; }
#shortcuts p { margin-top: 10px; }
kbd { padding: 1px 5px; border: 1px solid #394553; border-bottom-width: 2px; border-radius: 4px; background: #10161d; color: #c5d2dc; font: 10px var(--mono); white-space: nowrap; }

/* Main 3-column workbench */
main, #workspace { display: grid; grid-template-columns: 236px minmax(280px, 1fr) 360px; flex: 1; min-height: 0; overflow: hidden; }
main.details-hidden, #workspace.details-hidden { grid-template-columns: 236px minmax(280px, 1fr); }
main.details-hidden #details { display: none; }
aside { min-width: 0; overflow: auto; overscroll-behavior: contain; background: var(--surface); scrollbar-width: thin; scrollbar-color: #36414f transparent; }
.sidebar { border-right: 1px solid var(--border); padding: 14px 10px; overflow-x: hidden; }
.panel-heading { display: block; padding: 0 4px 10px; }
aside h2 { font-size: 12px; font-weight: 600; }
.panel-heading .eyebrow { display: block; margin-bottom: 5px; }
.panel-heading h2 { margin-bottom: 4px; font-size: 13px; font-weight: 600; }
.section-caption { color: var(--subtle); font-family: var(--mono); font-size: 10px; }
#steps > p { color: var(--subtle); font-size: 10px; margin: 0 4px 8px; }
#steps button { width: 100%; justify-content: flex-start; text-align: left; margin: 0 0 4px; }
#steps .step-item { display: flex; gap: 8px; position: relative; min-height: 48px; padding: 8px 8px; border: 1px solid transparent; border-radius: 6px; background: transparent; }
#steps .step-item:hover { background: var(--surface-raised); border-color: var(--border); }
#steps .step-item.is-selected { background: #162c2a; border-color: #33675c; }
#steps .step-item.is-selected::before { content: ""; position: absolute; top: 9px; left: -1px; bottom: 9px; width: 2px; background: var(--accent); border-radius: 2px; }
#steps .step-item.is-straggler .step-number { border-color: #9a4a3a; color: #fca5a5; background: #2c1616; }
.step-number { display: inline-flex; justify-content: center; align-items: center; flex: none; min-width: 22px; height: 22px; border: 1px solid #364350; border-radius: 4px; color: #93a4b4; font: 10px var(--mono); }
.is-selected .step-number { color: var(--accent); border-color: #467b6f; }
.step-copy { display: flex; flex-direction: column; flex: 1; min-width: 0; gap: 2px; }
.step-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #dce5eb; font-size: 12px; font-weight: 500; }
.step-meta { color: var(--subtle); font: 9px var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.step-duration { color: #b5c3ce; font: 10px var(--mono); white-space: nowrap; }
.step-badge { display: inline-block; margin-left: 4px; padding: 0 4px; border-radius: 3px; background: #4c1d1d; color: #fca5a5; font: 8px var(--mono); vertical-align: middle; }
.sidebar > details { padding: 11px 4px; margin: 8px 0 0; border-top: 1px solid var(--border-soft); }
.sidebar > details > summary { color: #b6c1cc; font-size: 11px; font-weight: 500; }
.sidebar details p { color: var(--muted); font-size: 11px; margin-top: 8px; }

/* Center Stage: Flamegraph Workspace + Timeline Viewport */
#center-stage { display: flex; flex-direction: column; min-width: 0; min-height: 0; overflow: hidden; background: var(--bg); }
#flame-workspace { display: flex; flex-direction: column; flex: 1; min-height: 0; overflow: hidden; }
.flame-global-bar { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 7px 14px; border-bottom: 1px solid var(--border); background: #11161e; flex: none; flex-wrap: wrap; }
.flame-global-left, .flame-global-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pill-group { display: inline-flex; padding: 2px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); gap: 2px; }
.pill-group button { min-height: 22px; padding: 2px 8px; border: 1px solid transparent; border-radius: 4px; background: transparent; color: var(--muted); font-size: 10px; font-weight: 500; }
.pill-group button:hover { color: var(--text); }
.pill-group button.is-active { background: #1f2e3b; border-color: #3a566d; color: #e2f2ff; }
.flame-panes { display: grid; grid-template-rows: 1fr 1fr; flex: 1; min-height: 0; overflow: hidden; gap: 1px; background: var(--border); }
.flame-panes.is-single { grid-template-rows: 1fr; }
.flame-panes.is-side { grid-template-rows: 1fr; grid-template-columns: 1fr 1fr; }
.flame-panes.is-single #flame-pane-b { display: none; }
.flame-pane { display: flex; flex-direction: column; min-width: 0; min-height: 0; background: var(--bg); overflow: hidden; border-top: 2px solid transparent; transition: border-color 120ms; }
.flame-pane.is-active-pane { border-top-color: var(--accent); }
.flame-zoom-badge { padding: 1px 6px; border-radius: 4px; background: #172430; border: 1px solid #2b4257; color: #93c5fd; font: 10px var(--mono); font-variant-numeric: tabular-nums; }
.flame-pane-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 6px 12px; border-bottom: 1px solid var(--border-soft); background: #131922; flex: none; flex-wrap: wrap; }
.flame-pane-tabs { display: inline-flex; gap: 3px; flex-wrap: wrap; }
.flame-pane-tabs button { min-height: 24px; padding: 2px 8px; border-radius: 5px; border: 1px solid var(--border-soft); background: transparent; color: var(--muted); font-size: 11px; }
.flame-pane-tabs button:hover { background: var(--surface-raised); color: var(--text); }
.flame-pane-tabs button.is-active { background: #18302f; border-color: #366c61; color: #a7f3e6; font-weight: 500; }
.flame-pane-meta { display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); flex-wrap: wrap; }
.flame-pane-meta select { min-height: 24px; padding: 1px 6px; font-size: 10px; }
.flame-toggle { display: inline-flex; align-items: center; gap: 5px; font-size: 10px; color: #cbd5e1; cursor: pointer; padding: 2px 7px; border: 1px solid #354457; border-radius: 4px; background: #17202b; }
.flame-stat { font: 10px var(--mono); color: #9eb2c4; }
.flame-match { padding: 1px 6px; border-radius: 4px; background: #2d2614; border: 1px solid #6b5320; color: #fde68a; font: 10px var(--mono); }
.flame-crumb-bar { display: flex; align-items: center; gap: 6px; padding: 4px 12px; border-bottom: 1px solid var(--border-soft); background: #10151c; font: 10px var(--mono); color: var(--subtle); flex: none; min-height: 25px; overflow-x: auto; white-space: nowrap; }
.flame-crumb-bar button { min-height: 19px; padding: 1px 6px; font-size: 10px; background: #1a232e; }
.flame-canvas-wrap { position: relative; flex: 1; min-height: 120px; overflow: auto; background: var(--bg); scrollbar-width: thin; }
.flame-canvas-wrap canvas { position: sticky; top: 0; display: block; cursor: grab; touch-action: none; }
.flame-canvas-wrap canvas:active { cursor: grabbing; }
.flame-empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; text-align: center; padding: 20px; color: var(--subtle); font-size: 12px; pointer-events: none; }

/* View modes on #center-stage */
#center-stage[data-view="flamegraphs"] #viewport { display: none; }
#center-stage[data-view="timeline"] #flame-workspace { display: none; }
#center-stage[data-view="split"] #flame-workspace { flex: 0 0 56%; border-bottom: 2px solid var(--border); }
#center-stage[data-view="split"] #viewport { flex: 1; }
#center-stage[data-view="timeline"] #viewport { flex: 1; }

#viewport { overflow: auto; position: relative; min-width: 0; min-height: 0; background: var(--canvas-bg); touch-action: none; scrollbar-width: thin; scrollbar-color: #404b58 #151a20; }
#spacer { width: 100%; pointer-events: none; }
#viewport canvas { position: sticky; top: 0; display: block; cursor: crosshair; }

/* Tooltip */
#flame-tooltip { position: fixed; z-index: 40; max-width: 420px; padding: 9px 11px; border: 1px solid #3c4d61; border-radius: 7px; background: #131a23f2; box-shadow: 0 12px 32px #000b; color: #e2ecf4; font-size: 11px; pointer-events: none; line-height: 1.45; }
#flame-tooltip .tt-title { font-weight: 600; color: #f8fafc; word-break: break-word; margin-bottom: 4px; }
#flame-tooltip .tt-row { font: 10px var(--mono); color: #a7bacb; }
#flame-tooltip .tt-diff-pos { color: #fca5a5; font-weight: 600; }
#flame-tooltip .tt-diff-neg { color: #7dd3fc; font-weight: 600; }

/* Inspector */
.inspector, #details { padding: 0 18px 24px; border-left: 1px solid var(--border); overflow-wrap: anywhere; }
#details > h2:first-child { margin: 18px 0 10px; font-size: 15px; line-height: 1.45; }
#details h3 { padding-top: 16px; margin: 14px 0 8px; border-top: 1px solid var(--border-soft); font-size: 11px; font-weight: 600; color: #d3dee6; }
#details h4 { margin: 10px 0 6px; font-size: 11px; font-weight: 600; color: #cad8e0; }
#details p { margin: 7px 0; color: var(--muted); font-size: 11px; }
#details button { max-width: 100%; min-height: 28px; margin: 3px 0; padding: 5px 9px; justify-content: flex-start; text-align: left; font-size: 11px; background: #18232a; border-color: #2d424b; color: #b6ded6; }
#details button:hover { background: #213638; border-color: #49786e; }
#details details { padding: 10px 0; margin: 0; border-top: 1px solid var(--border-soft); }
#details details > summary { font-size: 11px; font-weight: 500; color: #b7c5d0; }
#details .inspector-empty { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 48px 16px 26px; }
.empty-icon { width: 40px; height: 40px; display: inline-flex; align-items: center; justify-content: center; margin-bottom: 14px; border: 1px solid #35424c; border-radius: 10px; background: #1b232b; color: #7db4ad; }
#details .empty-title { color: #d1dce4; font-size: 13px; font-weight: 500; }
#details .empty-description { max-width: 250px; color: #8493a1; font-size: 11px; line-height: 1.7; }
.event-kind { display: inline-flex; gap: 6px; align-items: center; margin: 0 0 8px; padding: 2px 7px; border: 1px solid #344e5e; border-radius: 4px; color: #9ecce4; background: #1b2a35; font-size: 10px; }
.event-hero { padding: 16px 0 16px; border-bottom: 1px solid var(--border-soft); }
#details .event-hero h2 { margin: 0 0 10px; font-size: 15px; line-height: 1.45; font-weight: 600; word-break: break-word; }
.event-duration { color: #f0f7fb; font: 24px var(--mono); line-height: 1.3; letter-spacing: -.7px; }
.inspector-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.info-grid { margin: 12px 0; }
.info-row { display: grid; grid-template-columns: 82px minmax(0, 1fr); gap: 8px; padding: 4px 0; font-size: 11px; }
.field-label { color: var(--subtle); }
.field-value { color: #c8d5dd; font-family: var(--mono); font-size: 10px; }
.shape-list { display: flex; flex-direction: column; border: 1px solid var(--border); border-radius: 5px; overflow: hidden; }
.tensor-row { padding: 8px 9px; border-bottom: 1px solid var(--border-soft); background: #161d26; }
.tensor-row:last-child { border-bottom: 0; }
.tensor-shape { color: #d4e8e2; font: 11px var(--mono); }
.tensor-meta { display: block; margin-top: 2px; color: var(--subtle); font: 9px var(--mono); }
.evidence-tag { display: inline-flex; align-items: center; gap: 5px; padding: 2px 6px; border: 1px solid #455244; border-radius: 4px; background: #232c22; color: #bdcbb0; font-size: 10px; }
.provenance { margin: 10px 0; padding: 9px 11px; border-left: 2px solid #7a8f69; border-radius: 0 4px 4px 0; background: #1b2223; color: #b9c7bb; }
#details .provenance p { margin: 4px 0; }
pre { max-width: 100%; overflow: auto; padding: 10px; border: 1px solid var(--border-soft); border-radius: 4px; background: #0e131a; color: #a6b7c6; white-space: pre-wrap; word-break: break-word; font: 10px/1.65 var(--mono); tab-size: 2; }
.frame { padding-left: 9px; margin: 5px 0; border-left: 1px solid #3b5157; color: #a9becb; font: 10px/1.55 var(--mono); }
.analysis-row { padding: 8px 0; border-bottom: 1px solid var(--border-soft); }
.analysis-row:last-child { border-bottom: 0; }
.analysis-row button { display: block; width: 100%; text-align: left; margin: 3px 0; padding: 5px 7px; font-size: 10px; background: #19212a; }
.analysis-row p { margin: 4px 0; font-size: 10px; }

/* Footer */
footer, .statusbar { position: relative; z-index: 4; display: flex; align-items: center; flex: none; gap: 8px 16px; padding: 7px 16px; min-height: 32px; max-height: 30vh; overflow: auto; flex-wrap: wrap; border-top: 1px solid var(--border); background: var(--surface); color: #8b9aa8; font-size: 10px; scrollbar-width: thin; }
footer > a { display: inline-flex; align-items: center; gap: 5px; font-size: 10px; color: #a9b9c4; }
footer > a:hover { color: var(--accent); }
footer > details { margin: 0; }
footer > details > summary { white-space: nowrap; font-size: 10px; }
footer > details[open] { flex-basis: 100%; padding-top: 3px; }
footer > details[open] > summary { padding-bottom: 8px; color: #c7d6df; }
footer details p { max-width: 1050px; margin: 7px 0; color: var(--muted); font-size: 11px; }
footer > details > :not(summary) { max-height: 26vh; overflow: auto; }
#legend { display: flex; flex-wrap: wrap; gap: 6px 14px; padding: 6px 0; }
.chip { display: inline-flex; align-items: center; color: #b4c0ca; font-size: 10px; }
.dot { display: inline-block; width: 7px; height: 7px; margin-right: 5px; border-radius: 2px; }
#health-details, #attribution-help { margin: 0; font-size: 10px; }
#health-details summary, #attribution-help summary { color: var(--muted); }
#health-info, #attribution-issues { max-height: 22vh; overflow: auto; }
#compiler-search { width: min(540px, 100%); margin: 4px 0 8px; font-size: 11px; }
#compiler-nodes { padding: 0 10px; border: 1px solid var(--border-soft); border-radius: 5px; background: var(--bg); }
#compiler-nodes > details { padding: 8px 0; margin: 0; border-bottom: 1px solid var(--border-soft); }
#compiler-nodes > details:last-child { border-bottom: 0; }
#compiler-nodes summary { color: #b3c6d1; font: 10px/1.55 var(--mono); }
.statusbar-brand { font: 9px var(--mono); letter-spacing: .1em; color: var(--subtle); }
.view-status { margin-left: auto; color: var(--subtle); font-size: 10px; }
.disclosure-body p { margin: 0 0 9px; color: var(--muted); font-size: 11px; }
.disclosure-body pre { margin: 0; }
#details .evidence-tag { margin: 10px 0; }
.source-section { margin-top: 12px !important; }

@media (max-width: 1100px) {
  main, #workspace { grid-template-columns: 204px minmax(260px, 1fr) 316px; }
  main.details-hidden, #workspace.details-hidden { grid-template-columns: 204px minmax(260px, 1fr); }
  .flame-panes.is-side { grid-template-columns: 1fr; grid-template-rows: 1fr 1fr; }
}
@media (max-width: 820px) {
  main, #workspace { position: relative; grid-template-columns: 165px minmax(240px, 1fr); }
  main.details-hidden, #workspace.details-hidden { grid-template-columns: 165px minmax(240px, 1fr); }
  #details { position: absolute; z-index: 4; top: 0; right: 0; bottom: 0; width: min(320px, calc(100% - 165px)); box-shadow: -12px 0 35px #0006; }
  .capture-summary { flex-wrap: wrap; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; scroll-behavior: auto !important; }
}
"""
