package router

import (
	_ "embed"
	"encoding/base64"
	"net/http"
	"strings"
)

//go:embed assets/swan.png
var swanLogoPNG []byte

var renderedDashboardHTML = buildDashboardHTML()

func buildDashboardHTML() string {
	uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(swanLogoPNG)
	return strings.ReplaceAll(dashboardHTMLTemplate, "__SWAN_LOGO_URI__", uri)
}

func (p *proxy) serveGatewayDashboard(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(renderedDashboardHTML))
}

const dashboardHTMLTemplate = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RWKV Lightning</title>
<link rel="icon" type="image/png" href="__SWAN_LOGO_URI__">
<script>
(function(){
  try {
    if (localStorage.getItem('rwkv_gw_theme') === 'dark') {
      document.documentElement.setAttribute('data-theme', 'dark');
    }
    var lg = localStorage.getItem('rwkv_gw_lang');
    if (lg === 'en') document.documentElement.lang = 'en';
  } catch (e) {}
})();
</script>
<style>
  :root {
    --bg: #FAFAFA;
    --surface: #FFFFFF;
    --surface-2: #F4F4F5;
    --surface-hover: #F8F8F9;
    --line: #EAEAEA;
    --line-strong: #D4D4D8;
    --fg: #0A0A0A;
    --muted: #666666;
    --subtle: #888888;
    --blue: #2563EB;
    --blue-soft: rgba(37, 99, 235, 0.08);
    --blue-border: rgba(37, 99, 235, 0.28);
    --teal: #0D9488;
    --teal-soft: rgba(13, 148, 136, 0.09);
    --green: #16A34A;
    --green-soft: rgba(22, 163, 74, 0.10);
    --green-border: rgba(22, 163, 74, 0.26);
    --amber: #D97706;
    --amber-soft: rgba(217, 119, 6, 0.10);
    --amber-border: rgba(217, 119, 6, 0.28);
    --red: #DC2626;
    --red-soft: rgba(220, 38, 38, 0.09);
    --red-border: rgba(220, 38, 38, 0.26);
    --gray-soft: rgba(102, 102, 102, 0.08);
    --topbar-bg: rgba(255, 255, 255, 0.88);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.04);
    --shadow-md: 0 8px 30px rgba(0, 0, 0, 0.07);
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }
  html[data-theme="dark"] {
    --bg: #09090B;
    --surface: #111113;
    --surface-2: #18181B;
    --surface-hover: #1C1C20;
    --line: rgba(255, 255, 255, 0.10);
    --line-strong: rgba(255, 255, 255, 0.18);
    --fg: #FAFAFA;
    --muted: #A1A1AA;
    --subtle: #71717A;
    --blue: #3B82F6;
    --blue-soft: rgba(59, 130, 246, 0.15);
    --blue-border: rgba(59, 130, 246, 0.42);
    --teal: #2DD4BF;
    --teal-soft: rgba(45, 212, 191, 0.13);
    --green: #22C55E;
    --green-soft: rgba(34, 197, 94, 0.14);
    --green-border: rgba(34, 197, 94, 0.34);
    --amber: #F59E0B;
    --amber-soft: rgba(245, 158, 11, 0.14);
    --amber-border: rgba(245, 158, 11, 0.34);
    --red: #EF4444;
    --red-soft: rgba(239, 68, 68, 0.14);
    --red-border: rgba(239, 68, 68, 0.34);
    --gray-soft: rgba(161, 161, 170, 0.12);
    --topbar-bg: rgba(17, 17, 19, 0.88);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25);
    --shadow-md: 0 14px 40px rgba(0, 0, 0, 0.45);
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 13px; line-height: 1.45; -webkit-font-smoothing: antialiased; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .hidden { display: none !important; }

  /* Official Swan Logo */
  .swan-logo { display: block; object-fit: contain; transition: filter .15s; }
  html[data-theme="dark"] .swan-logo { filter: invert(1); }

  /* Lock Gate */
  #lock-screen {
    min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 24px;
    background: var(--bg);
  }
  .lock-card {
    width: 100%; max-width: 408px; background: var(--surface); border: 1px solid var(--line);
    border-radius: 12px; padding: 26px 26px 26px; box-shadow: var(--shadow-md);
  }
  .lock-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 18px; }
  .lock-brand { display: flex; align-items: center; gap: 10px; }
  .lock-logo-box {
    width: 38px; height: 38px; border-radius: 10px; background: var(--surface-2);
    border: 1px solid var(--line); display: flex; align-items: center; justify-content: center; padding: 4px;
  }
  .lock-controls { display: flex; align-items: center; gap: 6px; }
  .lock-card h1 { margin: 0 0 6px; font-size: 18px; font-weight: 600; letter-spacing: -0.015em; }
  .lock-card p { margin: 0 0 20px; font-size: 13px; color: var(--muted); }
  .field-label { display: block; font-size: 12px; font-weight: 500; color: var(--muted); margin-bottom: 6px; }
  .input-wrap { position: relative; display: flex; align-items: center; }
  .input-wrap input {
    width: 100%; height: 38px; padding: 0 38px 0 12px; border-radius: 8px;
    border: 1px solid var(--line-strong); background: var(--bg); color: var(--fg);
    font-family: var(--mono); font-size: 13px; outline: none; transition: border-color .15s, box-shadow .15s;
  }
  .input-wrap input:focus { border-color: var(--blue); box-shadow: 0 0 0 3px var(--blue-soft); }
  .eye-btn {
    position: absolute; right: 8px; border: none; background: transparent; color: var(--subtle);
    cursor: pointer; padding: 4px; display: flex; align-items: center; justify-content: center; border-radius: 4px;
  }
  .eye-btn:hover { color: var(--fg); }
  .btn-primary {
    margin-top: 14px; width: 100%; height: 38px; border-radius: 8px; border: 1px solid transparent;
    background: var(--fg); color: var(--bg); font-family: var(--sans); font-size: 13px; font-weight: 500;
    cursor: pointer; transition: opacity .15s;
  }
  .btn-primary:hover { opacity: 0.88; }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
  .lock-err {
    margin-top: 12px; padding: 8px 10px; border-radius: 7px; font-size: 12px;
    color: var(--red); background: var(--red-soft); border: 1px solid var(--red-border);
  }

  /* Topbar */
  .topbar {
    position: sticky; top: 0; z-index: 30; height: 56px;
    background: var(--topbar-bg); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
  }
  .topbar-inner {
    max-width: 1420px; height: 100%; margin: 0 auto; padding: 0 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand-group { display: flex; align-items: center; gap: 10px; min-width: 0; flex-wrap: wrap; }
  .brand-logo-wrap {
    width: 28px; height: 28px; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .brand-title { font-size: 14px; font-weight: 600; letter-spacing: -0.015em; white-space: nowrap; }
  .ver-chip {
    font-size: 11px; color: var(--subtle); background: var(--surface-2);
    border: 1px solid var(--line); border-radius: 5px; padding: 1px 6px;
  }
  .divider-v { width: 1px; height: 16px; background: var(--line); margin: 0 2px; }
  .controls { display: flex; align-items: center; gap: 7px; flex-shrink: 0; }
  .live-badge {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
    padding: 4px 9px; border-radius: 6px; background: var(--surface-2); border: 1px solid var(--line);
  }
  .pulse-dot { width: 7px; height: 7px; border-radius: 999px; background: var(--green); box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.5); animation: pulse 2s infinite; }
  .pulse-dot.warn { background: var(--amber); animation: none; }
  .pulse-dot.err { background: var(--red); animation: none; }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.45); }
    70% { box-shadow: 0 0 0 6px rgba(22, 163, 74, 0); }
    100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
  }
  .icon-btn {
    height: 30px; padding: 0 10px; border-radius: 7px; border: 1px solid var(--line);
    background: var(--surface); color: var(--muted); font-family: var(--sans); font-size: 12px; font-weight: 500;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px; transition: background .15s, color .15s, border-color .15s;
  }
  .icon-btn:hover { background: var(--surface-2); color: var(--fg); border-color: var(--line-strong); }

  /* Status Pills */
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.015em; border: 1px solid var(--line); white-space: nowrap;
  }
  .dot { width: 6px; height: 6px; border-radius: 999px; flex-shrink: 0; }
  .pill-ok { color: var(--green); background: var(--green-soft); border-color: var(--green-border); }
  .pill-ok .dot { background: var(--green); }
  .pill-warn { color: var(--amber); background: var(--amber-soft); border-color: var(--amber-border); }
  .pill-warn .dot { background: var(--amber); }
  .pill-err { color: var(--red); background: var(--red-soft); border-color: var(--red-border); }
  .pill-err .dot { background: var(--red); }
  .pill-blue { color: var(--blue); background: var(--blue-soft); border-color: var(--blue-border); }
  .pill-blue .dot { background: var(--blue); }
  .pill-muted { color: var(--muted); background: var(--gray-soft); border-color: var(--line); }
  .pill-muted .dot { background: var(--subtle); }
  .standby-chip {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 500;
    color: var(--subtle); background: var(--surface-2); border: 1px solid var(--line);
    border-radius: 999px; padding: 2px 8px; white-space: nowrap;
  }
  .standby-chip .dot { width: 5px; height: 5px; background: var(--subtle); }

  /* Main Container */
  main { max-width: 1420px; margin: 0 auto; padding: 20px 24px 48px; }

  /* 6-Column Seamless Hairline KPI Strip */
  .kpi-strip {
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    box-shadow: var(--shadow-sm); overflow: hidden; margin-bottom: 16px;
  }
  .kpi-cell { padding: 15px 16px; border-right: 1px solid var(--line); min-width: 0; }
  .kpi-cell:last-child { border-right: none; }
  .kpi-label {
    display: flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500;
    color: var(--muted); margin-bottom: 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi-val { font-size: 21px; font-weight: 600; letter-spacing: -0.02em; color: var(--fg); line-height: 1.18; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .kpi-sub { margin-top: 6px; font-size: 11px; color: var(--subtle); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Dual Charts Row */
  .charts-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }
  .chart-card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    padding: 15px 18px 14px; box-shadow: var(--shadow-sm); position: relative; min-width: 0;
  }
  .chart-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 10px; flex-wrap: wrap; }
  .chart-title { font-size: 13px; font-weight: 600; color: var(--fg); }
  .chart-legend { display: flex; align-items: center; gap: 12px; margin-top: 3px; font-size: 11px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-swatch { width: 10px; height: 2.5px; border-radius: 2px; display: inline-block; }
  .leg-swatch.dashed { background: none !important; border-top: 2px dashed var(--teal); height: 0; }
  .chart-stats { text-align: right; font-size: 11px; color: var(--muted); line-height: 1.5; }
  .chart-stats b { color: var(--fg); font-weight: 600; }
  .chart-box { position: relative; width: 100%; height: 156px; }
  .chart-box svg { width: 100%; height: 100%; display: block; overflow: visible; }
  .chart-tip {
    position: absolute; top: 8px; pointer-events: none; z-index: 5;
    background: var(--surface); border: 1px solid var(--line-strong); border-radius: 7px;
    padding: 6px 9px; font-size: 11px; color: var(--fg); box-shadow: var(--shadow-md);
    white-space: nowrap; transition: opacity .1s;
  }
  .chart-tip .t-row { display: flex; justify-content: space-between; gap: 12px; }
  .chart-tip .t-time { color: var(--subtle); margin-bottom: 3px; font-size: 10px; }

  /* Full-Width Vertical Pools */
  .section-heading { display: flex; align-items: center; justify-content: space-between; margin: 4px 0 10px; }
  .section-heading h2 { margin: 0; font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .pools-stack { display: flex; flex-direction: column; gap: 14px; }
  .pool-card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    box-shadow: var(--shadow-sm); overflow: hidden;
  }
  .pool-head {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 13px 18px; border-bottom: 1px solid var(--line); cursor: pointer; user-select: none; transition: background .12s;
  }
  .pool-card.standby-collapsed .pool-head { border-bottom: none; padding: 11px 18px; }
  .pool-head:hover { background: var(--surface-hover); }
  .pool-head-left { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; min-width: 0; }
  .chev { display: inline-flex; color: var(--subtle); transition: transform .15s; flex-shrink: 0; }
  .chev.open { transform: rotate(90deg); }
  .pool-name { font-size: 14px; font-weight: 600; color: var(--fg); letter-spacing: -0.01em; }
  .pool-host { font-size: 12px; color: var(--subtle); }
  .tag {
    font-size: 11px; font-weight: 500; padding: 1px 7px; border-radius: 5px;
    border: 1px solid var(--line); background: var(--surface-2); color: var(--muted); white-space: nowrap;
  }
  .tag-primary { color: var(--fg); background: var(--surface-2); border-color: var(--line-strong); }
  .tag-switch { color: var(--blue); background: var(--blue-soft); border-color: var(--blue-border); }
  .pool-head-right { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .pool-quick-stat { font-size: 12px; color: var(--muted); }
  .pool-quick-stat b { color: var(--fg); font-weight: 600; }

  /* Model Header Bar (Pool-Level, Read-Only) */
  .model-bar {
    padding: 11px 18px; border-bottom: 1px solid var(--line); background: var(--bg);
    display: flex; flex-direction: column; gap: 9px;
  }
  .active-model-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .active-model-main { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; }
  .m-label { font-size: 11px; font-weight: 600; letter-spacing: 0.03em; color: var(--subtle); }
  .m-name { font-size: 13px; font-weight: 600; color: var(--fg); word-break: break-all; }
  .prec-badge {
    font-size: 10px; font-weight: 600; letter-spacing: 0.04em; padding: 1px 6px; border-radius: 4px;
    border: 1px solid var(--blue-border); background: var(--blue-soft); color: var(--blue);
  }
  .prec-bf16 { border-color: var(--line-strong); background: var(--surface-2); color: var(--muted); }
  .copy-btn {
    height: 24px; padding: 0 8px; border-radius: 5px; border: 1px solid var(--line);
    background: var(--surface); color: var(--muted); font-family: var(--sans); font-size: 11px; font-weight: 500;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px; transition: all .12s;
  }
  .copy-btn:hover { color: var(--fg); border-color: var(--line-strong); background: var(--surface-2); }
  .copy-btn.copied { color: var(--green); border-color: var(--green-border); background: var(--green-soft); }

  .avail-row { display: flex; align-items: flex-start; gap: 8px; flex-wrap: wrap; }
  .avail-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .m-chip {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 6px;
    font-size: 11px; border: 1px solid var(--line); background: var(--surface); color: var(--muted);
    user-select: text;
  }
  .m-chip.is-active { border-color: var(--blue-border); background: var(--blue-soft); color: var(--blue); font-weight: 600; }
  .m-chip.is-active .dot { width: 5px; height: 5px; background: var(--blue); }
  .m-chip .chip-prec { font-size: 10px; opacity: 0.78; font-weight: 600; }

  /* Node Table */
  .table-wrap { width: 100%; overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 9px 12px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th:first-child, td:first-child { padding-left: 18px; }
  th:last-child, td:last-child { padding-right: 18px; }
  th {
    font-size: 11px; font-weight: 600; letter-spacing: 0.03em;
    color: var(--subtle); background: var(--surface); text-align: left;
  }
  th.num, td.num { text-align: right; }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr:hover td { background: var(--surface-hover); }
  .node-name { font-weight: 600; color: var(--fg); }
  .drift-badge {
    display: inline-block; margin-top: 3px; padding: 1px 6px; border-radius: 4px;
    font-size: 10px; font-weight: 600; color: var(--red); background: var(--red-soft); border: 1px solid var(--red-border);
  }
  .vram-cell { display: inline-flex; align-items: center; gap: 8px; justify-content: flex-end; }
  .vram-bar { display: block; flex-shrink: 0; width: 72px; height: 7px; border-radius: 999px; background: var(--surface-2); overflow: hidden; border: 1px solid var(--line); }
  .vram-fill { display: block; height: 100%; border-radius: 999px; transition: width .25s ease; }
  .vram-low { background: var(--blue); }
  .vram-mid { background: var(--amber); }
  .vram-high { background: var(--red); }
  .vram-text { min-width: 110px; text-align: right; font-size: 12px; color: var(--fg); }
  .vram-pct { color: var(--subtle); }
  .val-accent { color: var(--blue); font-weight: 600; }
  .val-teal { color: var(--teal); font-weight: 600; }
  .val-warn { color: var(--amber); font-weight: 600; }
  .val-err { color: var(--red); font-weight: 600; }
  .val-muted { color: var(--subtle); }
  .shared-tag {
    font-size: 11px; color: var(--subtle); background: var(--surface-2);
    border: 1px solid var(--line); border-radius: 4px; padding: 1px 6px;
  }

  /* Responsive */
  @media (max-width: 1180px) {
    .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi-cell { border-bottom: 1px solid var(--line); }
    .kpi-cell:nth-child(3n) { border-right: none; }
    .kpi-cell:nth-last-child(-n+3) { border-bottom: none; }
  }
  @media (max-width: 900px) {
    .charts-grid { grid-template-columns: 1fr; }
    .topbar-inner, main { padding-left: 14px; padding-right: 14px; }
  }
  @media (max-width: 600px) {
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell:nth-child(3n) { border-right: 1px solid var(--line); }
    .kpi-cell:nth-child(2n) { border-right: none; }
  }
</style>
</head>
<body>

<!-- Admin Key Gate Screen -->
<div id="lock-screen" class="hidden">
  <div class="lock-card">
    <div class="lock-head">
      <div class="lock-brand">
        <div class="lock-logo-box">
          <img class="swan-logo" src="__SWAN_LOGO_URI__" alt="RWKV Lightning" width="28" height="28">
        </div>
      </div>
      <div class="lock-controls">
        <button type="button" class="icon-btn" id="lock-lang-btn" title="Switch language"></button>
        <button type="button" class="icon-btn" id="lock-theme-btn" title="Switch theme"></button>
      </div>
    </div>
    <h1>RWKV Lightning</h1>
    <p id="lock-desc"></p>
    <form id="lock-form">
      <label class="field-label" for="admin-key-input" id="lock-key-label"></label>
      <div class="input-wrap">
        <input id="admin-key-input" type="password" autocomplete="current-password" placeholder="rwkv_adm_..." required>
        <button type="button" class="eye-btn" id="toggle-eye" aria-label="Toggle key visibility">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>
        </button>
      </div>
      <button type="submit" class="btn-primary" id="unlock-btn"></button>
      <div id="lock-error" class="lock-err hidden"></div>
    </form>
  </div>
</div>

<!-- Main Dashboard App -->
<div id="app" class="hidden">
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-group">
        <span class="brand-logo-wrap">
          <img class="swan-logo" src="__SWAN_LOGO_URI__" alt="RWKV Lightning" width="26" height="26">
        </span>
        <span class="brand-title">RWKV Lightning</span>
        <span id="gw-version" class="ver-chip mono"></span>
        <span class="divider-v"></span>
        <span id="gw-health-pill" class="pill pill-muted"><span class="dot"></span>...</span>
        <span id="standby-badges" style="display:inline-flex;gap:6px;flex-wrap:wrap"></span>
      </div>
      <div class="controls">
        <span class="live-badge" id="stream-badge">
          <span class="pulse-dot" id="stream-dot"></span>
          <span id="stream-label">LIVE · SSE</span>
          <span id="gw-clock" class="mono" style="color:var(--subtle)">--:--:--</span>
        </span>
        <button type="button" class="icon-btn" id="lang-btn" title="Switch language"></button>
        <button type="button" class="icon-btn" id="theme-btn" title="Switch Light / Dark theme"></button>
        <button type="button" class="icon-btn hidden" id="lock-btn">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
          <span id="lock-btn-txt"></span>
        </button>
      </div>
    </div>
  </header>

  <main>
    <section class="kpi-strip" id="kpis"></section>

    <section class="charts-grid">
      <div class="chart-card">
        <div class="chart-head">
          <div>
            <div class="chart-title" id="chart-tps-title"></div>
            <div class="chart-legend">
              <span class="leg-item"><span class="leg-swatch" style="background:var(--blue)"></span><span id="leg-decode"></span></span>
              <span class="leg-item"><span class="leg-swatch dashed"></span><span id="leg-prefill"></span></span>
            </div>
          </div>
          <div class="chart-stats mono" id="tps-stats"></div>
        </div>
        <div class="chart-box" id="chart-tps-box">
          <svg id="chart-tps" viewBox="0 0 600 156" preserveAspectRatio="none"></svg>
          <div class="chart-tip hidden" id="tip-tps"></div>
        </div>
      </div>

      <div class="chart-card">
        <div class="chart-head">
          <div>
            <div class="chart-title" id="chart-cache-title"></div>
            <div class="chart-legend">
              <span class="leg-item"><span class="leg-swatch" style="background:var(--teal)"></span><span id="leg-cache"></span></span>
              <span class="leg-item"><span class="leg-swatch" style="background:var(--blue)"></span><span id="leg-inflight"></span></span>
            </div>
          </div>
          <div class="chart-stats mono" id="cache-stats"></div>
        </div>
        <div class="chart-box" id="chart-cache-box">
          <svg id="chart-cache" viewBox="0 0 600 156" preserveAspectRatio="none"></svg>
          <div class="chart-tip hidden" id="tip-cache"></div>
        </div>
      </div>
    </section>

    <div class="section-heading">
      <h2 id="pools-heading"></h2>
      <span id="pool-summary-note" class="mono" style="font-size:11px;color:var(--subtle)"></span>
    </div>
    <section class="pools-stack" id="pools"></section>
  </main>
</div>

<script>
(function() {
  var THEME_KEY = 'rwkv_gw_theme';
  var LANG_KEY = 'rwkv_gw_lang';
  var ADMIN_KEY_STORAGE = 'rwkv_gw_admin_key';
  var MAX_POINTS = 120;

  var I18N = {
    zh: {
      lockDesc: '请输入网关管理密钥以查看集群实时状态，验证后将自动保存在本机浏览器。',
      keyLabel: '管理密钥（Admin Key）',
      unlock: '解锁看板',
      verifying: '验证中...',
      invalidKey: '管理密钥无效，请核对后重试。',
      authNetErr: '无法连接网关鉴权接口。',
      savedInvalid: '已保存的密钥已失效，请重新输入。',
      light: '浅色',
      dark: '深色',
      lock: '锁定',
      langSwitch: 'EN',
      liveSSE: 'LIVE · SSE',
      reconnecting: '重连中...',
      polling: '轮询降级',
      healthy: '运行正常',
      degraded: '部分降级',
      switching: '切模中',
      unhealthy: '服务异常',
      primaryShort: '主力',
      standby: '待机',
      kpiDecode: 'Decode 吞吐',
      kpiPrefill: 'Prefill 吞吐',
      kpiCache: 'Prefix 缓存命中',
      kpiInflight: '在途 / 排队',
      kpiVram: '集群显存',
      kpiGpu: 'GPU 功耗与负载',
      peak2m: '近期峰值',
      reqHit: '请求命中',
      slots: '槽位',
      noCacheMetrics: '暂无缓存指标',
      activeSessions: '活跃会话',
      allocated: '已占显存',
      activeModelsUnit: '个在线模型',
      avgUtil: '均值利用',
      maxTemp: '最高温',
      boards: '张物理卡',
      noGpuMetrics: '等待节点 GPU 遥测',
      chartTpsTitle: '全局吞吐走势（tok/s）',
      chartCacheTitle: 'Prefix 缓存与并发走势',
      legDecode: 'Decode TPS',
      legPrefill: 'Prefill TPS',
      legCache: 'Token 命中率 %',
      legInflight: '在途请求',
      tipDecode: 'Decode',
      tipPrefill: 'Prefill',
      tipCache: '缓存命中',
      tipInflight: '在途请求',
      tipQueued: '排队请求',
      poolsHeading: '算力节点池与物理卡状态',
      poolsOnline: '个节点池在线',
      primaryPool: '主力池',
      optionalPool: '可选池',
      switchable: '支持切模',
      fixed: '固定模型',
      clickExpand: '点击展开',
      clickCollapse: '点击收起',
      activeModel: '当前模型',
      copyId: '复制 ID',
      copied: '已复制',
      mixedModels: '模型不一致',
      availableModels: '可用模型',
      colNode: '节点',
      colStatus: '状态',
      colPrefill: 'Prefill',
      colDecode: 'Decode',
      colCache: '缓存命中',
      colInflight: '在途/队列',
      colVram: '显存',
      colUtil: 'GPU 利用',
      colTemp: '温度',
      colPower: '功耗',
      colRtt: '延迟',
      stOnline: '在线',
      stOffline: '离线',
      stProbing: '探测中',
      stDraining: '排空中',
      stSwitching: '切模中',
      poolOnline: '在线',
      poolStandby: '待机',
      poolOffline: '离线',
      poolDegraded: '降级',
      sharedPower: '共享',
      sharedPowerTip: 'MI250 副芯共享整卡功耗（不重复计入总功耗） · 板卡号 ',
      boardPowerTip: '整卡功耗（含上限）',
      tempTipPrefix: '边缘 ',
      tempTipJunc: ' · 结温 ',
      tempTipMem: ' · 显存 ',
      drift: '漂移'
    },
    en: {
      lockDesc: 'Enter the gateway Admin Key to view live cluster telemetry. Stored locally in your browser.',
      keyLabel: 'Admin Key',
      unlock: 'Unlock Dashboard',
      verifying: 'Verifying...',
      invalidKey: 'Invalid Admin Key. Please check your key and try again.',
      authNetErr: 'Failed to reach gateway authentication endpoint.',
      savedInvalid: 'Saved Admin Key is no longer valid. Please sign in again.',
      light: 'Light',
      dark: 'Dark',
      lock: 'Lock',
      langSwitch: '中文',
      liveSSE: 'LIVE · SSE',
      reconnecting: 'Reconnecting',
      polling: 'Polling',
      healthy: 'HEALTHY',
      degraded: 'DEGRADED',
      switching: 'SWITCHING',
      unhealthy: 'UNHEALTHY',
      primaryShort: 'Primary',
      standby: 'standby',
      kpiDecode: 'Decode TPS',
      kpiPrefill: 'Prefill TPS',
      kpiCache: 'Prefix Cache Hit',
      kpiInflight: 'Inflight / Queue',
      kpiVram: 'Cluster VRAM',
      kpiGpu: 'GPU Power & Util',
      peak2m: 'peak',
      reqHit: 'Req',
      slots: 'slots',
      noCacheMetrics: 'No cache metrics',
      activeSessions: 'Sessions',
      allocated: 'allocated',
      activeModelsUnit: 'active model(s)',
      avgUtil: 'Avg Util',
      maxTemp: 'Max',
      boards: 'board(s)',
      noGpuMetrics: 'Awaiting GPU telemetry',
      chartTpsTitle: 'Global Throughput (tok/s)',
      chartCacheTitle: 'Prefix Cache & Concurrency',
      legDecode: 'Decode TPS',
      legPrefill: 'Prefill TPS',
      legCache: 'Token Hit %',
      legInflight: 'Inflight',
      tipDecode: 'Decode',
      tipPrefill: 'Prefill',
      tipCache: 'Cache Hit',
      tipInflight: 'Inflight',
      tipQueued: 'Queued',
      poolsHeading: 'Compute Pools & GPU Nodes',
      poolsOnline: 'pools online',
      primaryPool: 'Primary',
      optionalPool: 'Optional',
      switchable: 'Switchable',
      fixed: 'Fixed',
      clickExpand: 'Click to expand',
      clickCollapse: 'Click to collapse',
      activeModel: 'Active Model',
      copyId: 'Copy ID',
      copied: 'Copied',
      mixedModels: 'Mixed models',
      availableModels: 'Available',
      colNode: 'Node',
      colStatus: 'Status',
      colPrefill: 'Prefill',
      colDecode: 'Decode',
      colCache: 'Cache',
      colInflight: 'Inflight/Q',
      colVram: 'VRAM',
      colUtil: 'GPU Util',
      colTemp: 'Temp',
      colPower: 'Power',
      colRtt: 'RTT',
      stOnline: 'ONLINE',
      stOffline: 'OFFLINE',
      stProbing: 'PROBING',
      stDraining: 'DRAINING',
      stSwitching: 'SWITCHING',
      poolOnline: 'ONLINE',
      poolStandby: 'STANDBY',
      poolOffline: 'OFFLINE',
      poolDegraded: 'DEGRADED',
      sharedPower: 'shared',
      sharedPowerTip: 'Secondary MI250 GCD shares physical board power (deduplicated) · SN ',
      boardPowerTip: 'Board/Device power draw',
      tempTipPrefix: 'Edge ',
      tempTipJunc: ' · Junction ',
      tempTipMem: ' · Mem ',
      drift: 'DRIFT'
    }
  };

  var lang = 'zh';
  try { if (localStorage.getItem(LANG_KEY) === 'en') lang = 'en'; } catch (e) {}
  function t(k) { return (I18N[lang] && I18N[lang][k]) || I18N.en[k] || k; }

  var history = [];
  var poolOpenOverride = {};
  var keyRequired = false;
  var activeAdminKey = '';
  var latestData = null;
  var hoverIdxTps = -1;
  var hoverIdxCache = -1;

  // SSE / fallback state
  var streamAbort = null;
  var reconnectTimer = null;
  var fallbackPollTimer = null;
  var sseFailures = 0;
  var streamState = 'connecting'; // live | reconnecting | polling

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c) {
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function fmtNum(n, d) {
    if (typeof n !== 'number' || !isFinite(n)) return '0';
    return n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function fmtPct(r) {
    if (typeof r !== 'number' || !isFinite(r)) return '—';
    return (r * 100).toFixed(1) + '%';
  }
  function fmtGiB(bytes, d) {
    if (!bytes || bytes <= 0) return '—';
    return (bytes / 1073741824).toFixed(d == null ? 1 : d) + 'G';
  }
  function fmtClock(ts) {
    try {
      var dt = ts ? new Date(ts) : new Date();
      return dt.toLocaleTimeString('en-GB', { hour12: false });
    } catch (e) { return '--:--:--'; }
  }

  function splitModelPrecision(id) {
    if (!id) return { base: '—', prec: '' };
    var low = id.toLowerCase();
    if (low.endsWith('.w8a16.rwkvq')) return { base: id.slice(0, -12), prec: 'W8A16' };
    if (low.endsWith('.w8a16')) return { base: id.slice(0, -6), prec: 'W8A16' };
    if (low.endsWith('.rwkvq')) return { base: id.slice(0, -6), prec: 'QUANT' };
    if (low.endsWith('.int8')) return { base: id.slice(0, -5), prec: 'INT8' };
    if (low.endsWith('.fp8')) return { base: id.slice(0, -4), prec: 'FP8' };
    return { base: id, prec: 'BF16' };
  }

  function humanNodeStatus(b) {
    var raw = b.state || (b.alive ? 'closed' : 'open');
    if (b.drained || raw === 'draining') return { label: t('stDraining'), cls: 'pill-warn', tip: 'state: draining (circuit: ' + raw + ')' };
    if (raw === 'switching') return { label: t('stSwitching'), cls: 'pill-blue', tip: 'model switch in progress' };
    if (raw === 'half_open') return { label: t('stProbing'), cls: 'pill-warn', tip: 'circuit breaker: half_open' };
    if (!b.alive || raw === 'open') return { label: t('stOffline'), cls: 'pill-err', tip: 'circuit breaker: ' + raw + (b.last_error ? ' (' + b.last_error + ')' : '') };
    return { label: t('stOnline'), cls: 'pill-ok', tip: 'circuit breaker: closed' };
  }

  function humanPoolStatus(p) {
    if (p.state === 'switching') return { label: t('stSwitching'), cls: 'pill-blue' };
    if (p.state === 'offline_optional') return { label: t('poolStandby') + ' · 0/' + p.total_backends, cls: 'pill-muted' };
    if (p.state === 'unhealthy') return { label: t('poolOffline') + ' · 0/' + p.total_backends, cls: 'pill-err' };
    if (p.state === 'degraded') return { label: t('poolDegraded') + ' · ' + p.healthy_backends + '/' + p.total_backends, cls: 'pill-warn' };
    return { label: t('poolOnline') + ' · ' + p.healthy_backends + '/' + p.total_backends, cls: 'pill-ok' };
  }

  /* Theme & Language Controls */
  function isDark() { return document.documentElement.getAttribute('data-theme') === 'dark'; }
  function updateStaticTexts() {
    document.documentElement.lang = (lang === 'en') ? 'en' : 'zh-CN';
    var setText = function(id, txt) { var el = document.getElementById(id); if (el) el.textContent = txt; };
    setText('lock-desc', t('lockDesc'));
    setText('lock-key-label', t('keyLabel'));
    var ubtn = document.getElementById('unlock-btn');
    if (ubtn && !ubtn.disabled) ubtn.textContent = t('unlock');
    setText('lock-btn-txt', t('lock'));
    setText('chart-tps-title', t('chartTpsTitle'));
    setText('chart-cache-title', t('chartCacheTitle'));
    setText('leg-decode', t('legDecode'));
    setText('leg-prefill', t('legPrefill'));
    setText('leg-cache', t('legCache'));
    setText('leg-inflight', t('legInflight'));
    setText('pools-heading', t('poolsHeading'));
    setText('lang-btn', t('langSwitch'));
    setText('lock-lang-btn', t('langSwitch'));

    var dark = isDark();
    var sun = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg><span>' + t('light') + '</span>';
    var moon = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg><span>' + t('dark') + '</span>';
    var html = dark ? sun : moon;
    var b1 = document.getElementById('theme-btn');
    var b2 = document.getElementById('lock-theme-btn');
    if (b1) b1.innerHTML = html;
    if (b2) b2.innerHTML = html;
    updateStreamIndicator();
  }

  function updateStreamIndicator() {
    var dot = document.getElementById('stream-dot');
    var lbl = document.getElementById('stream-label');
    if (!dot || !lbl) return;
    if (streamState === 'live') {
      dot.className = 'pulse-dot';
      lbl.textContent = t('liveSSE');
    } else if (streamState === 'polling') {
      dot.className = 'pulse-dot warn';
      lbl.textContent = t('polling');
    } else {
      dot.className = 'pulse-dot warn';
      lbl.textContent = t('reconnecting');
    }
  }

  function toggleTheme() {
    var next = isDark() ? 'light' : 'dark';
    if (next === 'dark') document.documentElement.setAttribute('data-theme', 'dark');
    else document.documentElement.removeAttribute('data-theme');
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
    updateStaticTexts();
    renderCharts();
  }
  function toggleLang() {
    lang = (lang === 'zh') ? 'en' : 'zh';
    try { localStorage.setItem(LANG_KEY, lang); } catch (e) {}
    updateStaticTexts();
    if (latestData) render(latestData, false);
  }
  document.getElementById('theme-btn').addEventListener('click', toggleTheme);
  document.getElementById('lock-theme-btn').addEventListener('click', toggleTheme);
  document.getElementById('lang-btn').addEventListener('click', toggleLang);
  document.getElementById('lock-lang-btn').addEventListener('click', toggleLang);
  updateStaticTexts();

  /* Admin Key Gate */
  async function verifyKey(key) {
    var r = await fetch('/gateway/auth/verify', {
      method: 'POST',
      headers: { 'X-Admin-Key': key },
      cache: 'no-store'
    });
    return r.ok;
  }

  function stopStream() {
    if (streamAbort) { try { streamAbort.abort(); } catch (e) {} streamAbort = null; }
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (fallbackPollTimer) { clearInterval(fallbackPollTimer); fallbackPollTimer = null; }
  }

  function showLockScreen(errMsg) {
    stopStream();
    document.getElementById('app').classList.add('hidden');
    document.getElementById('lock-screen').classList.remove('hidden');
    var errEl = document.getElementById('lock-error');
    if (errMsg) {
      errEl.textContent = errMsg;
      errEl.classList.remove('hidden');
    } else {
      errEl.classList.add('hidden');
    }
    var inp = document.getElementById('admin-key-input');
    if (inp) setTimeout(function() { inp.focus(); }, 30);
  }

  function showApp() {
    document.getElementById('lock-screen').classList.add('hidden');
    document.getElementById('app').classList.remove('hidden');
    var lockBtn = document.getElementById('lock-btn');
    if (keyRequired) lockBtn.classList.remove('hidden');
    else lockBtn.classList.add('hidden');
    connectSSE();
  }

  document.getElementById('toggle-eye').addEventListener('click', function() {
    var inp = document.getElementById('admin-key-input');
    inp.type = inp.type === 'password' ? 'text' : 'password';
  });

  document.getElementById('lock-form').addEventListener('submit', async function(e) {
    e.preventDefault();
    var inp = document.getElementById('admin-key-input');
    var btn = document.getElementById('unlock-btn');
    var errEl = document.getElementById('lock-error');
    var key = (inp.value || '').trim();
    if (!key) return;
    btn.disabled = true;
    btn.textContent = t('verifying');
    errEl.classList.add('hidden');
    try {
      var ok = await verifyKey(key);
      if (ok) {
        activeAdminKey = key;
        try { localStorage.setItem(ADMIN_KEY_STORAGE, key); } catch (ex) {}
        inp.value = '';
        showApp();
      } else {
        errEl.textContent = t('invalidKey');
        errEl.classList.remove('hidden');
      }
    } catch (ex) {
      errEl.textContent = t('authNetErr');
      errEl.classList.remove('hidden');
    } finally {
      btn.disabled = false;
      btn.textContent = t('unlock');
    }
  });

  document.getElementById('lock-btn').addEventListener('click', function() {
    activeAdminKey = '';
    try { localStorage.removeItem(ADMIN_KEY_STORAGE); } catch (e) {}
    showLockScreen('');
  });

  /* Native fetch + ReadableStream SSE Client (header-auth safe, 1s->5s backoff, graceful fallback) */
  async function pollOnce() {
    try {
      var r = await fetch('/gateway/status', { cache: 'no-store' });
      if (r.ok) render(await r.json(), true);
    } catch (e) {}
  }

  function startFallbackPolling() {
    if (fallbackPollTimer) return;
    streamState = 'polling';
    updateStreamIndicator();
    pollOnce();
    fallbackPollTimer = setInterval(pollOnce, 2000);
  }

  function stopFallbackPolling() {
    if (fallbackPollTimer) { clearInterval(fallbackPollTimer); fallbackPollTimer = null; }
  }

  async function connectSSE() {
    stopStream();
    streamState = 'reconnecting';
    updateStreamIndicator();

    var ctrl = new AbortController();
    streamAbort = ctrl;
    var hdrs = { 'Accept': 'text/event-stream' };
    if (keyRequired && activeAdminKey) {
      hdrs['X-Admin-Key'] = activeAdminKey;
    }

    try {
      var resp = await fetch('/gateway/stream', {
        method: 'GET',
        headers: hdrs,
        cache: 'no-store',
        signal: ctrl.signal
      });
      if (resp.status === 401 || resp.status === 403) {
        activeAdminKey = '';
        try { localStorage.removeItem(ADMIN_KEY_STORAGE); } catch (e) {}
        showLockScreen(t('savedInvalid'));
        return;
      }
      if (!resp.ok || !resp.body) {
        throw new Error('HTTP ' + resp.status);
      }

      sseFailures = 0;
      stopFallbackPolling();
      streamState = 'live';
      updateStreamIndicator();

      var reader = resp.body.getReader();
      var decoder = new TextDecoder('utf-8');
      var buf = '';

      while (true) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        buf = buf.replace(/\r\n/g, '\n');
        var sepIdx;
        while ((sepIdx = buf.indexOf('\n\n')) !== -1) {
          var block = buf.slice(0, sepIdx);
          buf = buf.slice(sepIdx + 2);
          var lines = block.split('\n');
          var dataLines = [];
          for (var i = 0; i < lines.length; i++) {
            var ln = lines[i];
            if (ln.indexOf('data:') === 0) {
              dataLines.push(ln.slice(5).trim());
            }
          }
          if (dataLines.length > 0) {
            try {
              var payload = JSON.parse(dataLines.join('\n'));
              render(payload, true);
            } catch (pe) {}
          }
        }
      }
      if (!ctrl.signal.aborted) {
        scheduleSSEReconnect();
      }
    } catch (err) {
      if (ctrl.signal.aborted) return;
      scheduleSSEReconnect();
    }
  }

  function scheduleSSEReconnect() {
    sseFailures++;
    if (sseFailures >= 3) {
      startFallbackPolling();
    } else {
      streamState = 'reconnecting';
      updateStreamIndicator();
    }
    var delay = Math.min(5000, 1000 * Math.pow(2, Math.min(sseFailures - 1, 3)));
    reconnectTimer = setTimeout(function() { connectSSE(); }, delay);
  }

  /* Charts */
  function drawChart(svgId, series, opts) {
    var svg = document.getElementById(svgId);
    if (!svg) return;
    var W = 600, H = 156, padL = 42, padR = 10, padT = 10, padB = 22;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var pts = history.length;
    var maxY = opts.fixedMax || 10;
    if (!opts.fixedMax) {
      var found = 0;
      for (var s = 0; s < series.length; s++) {
        for (var i = 0; i < pts; i++) {
          var v = series[s].values[i] || 0;
          if (v > found) found = v;
        }
      }
      maxY = found > 0 ? found * 1.18 : (opts.emptyMax || 10);
    }

    var cs = getComputedStyle(document.documentElement);
    var lineCol = cs.getPropertyValue('--line').trim();
    var subtleCol = cs.getPropertyValue('--subtle').trim();

    var out = '<defs>';
    for (var g = 0; g < series.length; g++) {
      if (series[g].fill) {
        out += '<linearGradient id="grad-' + svgId + '-' + g + '" x1="0" y1="0" x2="0" y2="1">'
          + '<stop offset="0%" stop-color="' + series[g].color + '" stop-opacity="0.22"/>'
          + '<stop offset="100%" stop-color="' + series[g].color + '" stop-opacity="0.01"/>'
          + '</linearGradient>';
      }
    }
    out += '</defs>';

    for (var k = 0; k <= 2; k++) {
      var gy = padT + (plotH * k / 2);
      var lblVal = maxY * (1 - k / 2);
      var lblTxt = opts.fmtY ? opts.fmtY(lblVal) : fmtNum(lblVal, 0);
      out += '<line x1="' + padL + '" y1="' + gy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + gy.toFixed(1) + '" stroke="' + lineCol + '" stroke-dasharray="' + (k === 2 ? '' : '3 3') + '" stroke-width="1"/>';
      out += '<text x="' + (padL - 6) + '" y="' + (gy + 3.5).toFixed(1) + '" text-anchor="end" fill="' + subtleCol + '" font-size="10" font-family="ui-monospace,monospace">' + esc(lblTxt) + '</text>';
    }

    if (pts > 0) {
      out += '<text x="' + padL + '" y="' + (H - 4) + '" text-anchor="start" fill="' + subtleCol + '" font-size="10" font-family="ui-monospace,monospace">' + esc(history[0].clock) + '</text>';
      out += '<text x="' + (W - padR) + '" y="' + (H - 4) + '" text-anchor="end" fill="' + subtleCol + '" font-size="10" font-family="ui-monospace,monospace">' + esc(history[pts - 1].clock) + '</text>';
    }

    function xFor(idx) {
      if (pts <= 1) return padL + plotW;
      return padL + (idx / Math.max(pts - 1, 1)) * plotW;
    }
    function yFor(val, sMax) {
      var m = sMax || maxY;
      var ratio = m > 0 ? Math.min(1, Math.max(0, val / m)) : 0;
      return padT + plotH * (1 - ratio);
    }

    for (var si = 0; si < series.length; si++) {
      var ser = series[si];
      var sMax = ser.ownMax || maxY;
      if (pts === 0) continue;
      if (pts === 1) {
        var y0 = yFor(ser.values[0] || 0, sMax);
        out += '<line x1="' + padL + '" y1="' + y0.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y0.toFixed(1) + '" stroke="' + ser.color + '" stroke-width="1.8" ' + (ser.dashed ? 'stroke-dasharray="4 3"' : '') + ' opacity="0.6"/>';
        out += '<circle cx="' + (W - padR) + '" cy="' + y0.toFixed(1) + '" r="3" fill="' + ser.color + '"/>';
        continue;
      }
      var coords = [];
      for (var pi = 0; pi < pts; pi++) {
        coords.push(xFor(pi).toFixed(1) + ',' + yFor(ser.values[pi] || 0, sMax).toFixed(1));
      }
      if (ser.fill) {
        var areaD = 'M' + xFor(0).toFixed(1) + ',' + (padT + plotH).toFixed(1)
          + ' L' + coords.join(' L')
          + ' L' + xFor(pts - 1).toFixed(1) + ',' + (padT + plotH).toFixed(1) + ' Z';
        out += '<path d="' + areaD + '" fill="url(#grad-' + svgId + '-' + si + ')"/>';
      }
      out += '<polyline fill="none" stroke="' + ser.color + '" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round" ' + (ser.dashed ? 'stroke-dasharray="4 3"' : '') + ' points="' + coords.join(' ') + '"/>';
    }

    var hi = opts.hoverIdx;
    if (hi >= 0 && hi < pts) {
      var hx = xFor(hi);
      out += '<line x1="' + hx.toFixed(1) + '" y1="' + padT + '" x2="' + hx.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="' + subtleCol + '" stroke-width="1" stroke-dasharray="2 2"/>';
      for (var sj = 0; sj < series.length; sj++) {
        var sy = yFor(series[sj].values[hi] || 0, series[sj].ownMax || maxY);
        out += '<circle cx="' + hx.toFixed(1) + '" cy="' + sy.toFixed(1) + '" r="3.5" fill="' + series[sj].color + '" stroke="var(--surface)" stroke-width="1.5"/>';
      }
    }

    svg.innerHTML = out;
  }

  function renderCharts() {
    var cs = getComputedStyle(document.documentElement);
    var blue = cs.getPropertyValue('--blue').trim();
    var teal = cs.getPropertyValue('--teal').trim();

    var decVals = history.map(function(h) { return h.decode; });
    var preVals = history.map(function(h) { return h.prefill; });
    var hitVals = history.map(function(h) { return h.cachePct; });
    var infVals = history.map(function(h) { return h.inflight; });

    var maxDec = decVals.reduce(function(a, b) { return Math.max(a, b); }, 0);
    var maxPre = preVals.reduce(function(a, b) { return Math.max(a, b); }, 0);
    var last = history.length ? history[history.length - 1] : { decode: 0, prefill: 0, cachePct: 0, cacheAvail: false, inflight: 0, queued: 0 };

    document.getElementById('tps-stats').innerHTML =
      'Decode <b>' + fmtNum(last.decode, 1) + '</b> <span style="color:var(--subtle)">(' + t('peak2m') + ' ' + fmtNum(maxDec, 0) + ')</span>'
      + ' · Prefill <b>' + fmtNum(last.prefill, 1) + '</b> <span style="color:var(--subtle)">(' + t('peak2m') + ' ' + fmtNum(maxPre, 0) + ')</span>';

    document.getElementById('cache-stats').innerHTML =
      t('tipCache') + ' <b>' + (last.cacheAvail ? last.cachePct.toFixed(1) + '%' : '—') + '</b>'
      + ' · ' + t('tipInflight') + ' <b>' + last.inflight + '</b>' + (last.queued > 0 ? ' / Q <b>' + last.queued + '</b>' : '');

    drawChart('chart-tps', [
      { values: preVals, color: teal, dashed: true, fill: false },
      { values: decVals, color: blue, dashed: false, fill: true }
    ], { emptyMax: 100, hoverIdx: hoverIdxTps, fmtY: function(v) { return v >= 1000 ? (v/1000).toFixed(1)+'k' : v.toFixed(0); } });

    var maxInf = infVals.reduce(function(a, b) { return Math.max(a, b); }, 0);
    drawChart('chart-cache', [
      { values: hitVals, color: teal, dashed: false, fill: true, ownMax: 100 },
      { values: infVals, color: blue, dashed: false, fill: false, ownMax: Math.max(8, maxInf * 1.25) }
    ], { fixedMax: 100, hoverIdx: hoverIdxCache, fmtY: function(v) { return v.toFixed(0) + '%'; } });
  }

  function bindChartHover(boxId, tipId, isTps) {
    var box = document.getElementById(boxId);
    var tip = document.getElementById(tipId);
    box.addEventListener('mousemove', function(e) {
      if (!history.length) return;
      var rect = box.getBoundingClientRect();
      var relX = (e.clientX - rect.left) / rect.width;
      var frac = Math.min(1, Math.max(0, (relX - 42/600) / (548/600)));
      var idx = history.length === 1 ? 0 : Math.round(frac * (history.length - 1));
      if (isTps) hoverIdxTps = idx; else hoverIdxCache = idx;
      var pt = history[idx];
      if (isTps) {
        tip.innerHTML = '<div class="t-time mono">' + esc(pt.clock) + '</div>'
          + '<div class="t-row"><span style="color:var(--blue)">' + esc(t('tipDecode')) + '</span><b class="mono">' + fmtNum(pt.decode, 1) + ' tok/s</b></div>'
          + '<div class="t-row"><span style="color:var(--teal)">' + esc(t('tipPrefill')) + '</span><b class="mono">' + fmtNum(pt.prefill, 1) + ' tok/s</b></div>';
      } else {
        tip.innerHTML = '<div class="t-time mono">' + esc(pt.clock) + '</div>'
          + '<div class="t-row"><span style="color:var(--teal)">' + esc(t('tipCache')) + '</span><b class="mono">' + (pt.cacheAvail ? pt.cachePct.toFixed(1) + '%' : '—') + '</b></div>'
          + '<div class="t-row"><span style="color:var(--blue)">' + esc(t('tipInflight')) + '</span><b class="mono">' + pt.inflight + '</b></div>'
          + '<div class="t-row"><span style="color:var(--subtle)">' + esc(t('tipQueued')) + '</span><b class="mono">' + pt.queued + '</b></div>';
      }
      tip.classList.remove('hidden');
      var tipX = (e.clientX - rect.left) + 12;
      if (tipX + 170 > rect.width) tipX = Math.max(8, (e.clientX - rect.left) - 170);
      tip.style.left = tipX + 'px';
      renderCharts();
    });
    box.addEventListener('mouseleave', function() {
      if (isTps) hoverIdxTps = -1; else hoverIdxCache = -1;
      tip.classList.add('hidden');
      renderCharts();
    });
  }
  bindChartHover('chart-tps-box', 'tip-tps', true);
  bindChartHover('chart-cache-box', 'tip-cache', false);

  /* Render Dashboard */
  function render(data, pushPoint) {
    latestData = data;
    var c = data.cluster || {};
    var pools = data.pools || [];
    var pc = c.global_prefix_cache || {};
    var gpu = c.gpu || {};

    if (pushPoint !== false) {
      history.push({
        clock: fmtClock(c.timestamp),
        decode: c.global_decode_tps || 0,
        prefill: c.global_prefill_tps || 0,
        cachePct: pc.available ? (pc.token_hit_ratio || 0) * 100 : 0,
        cacheAvail: !!pc.available,
        inflight: c.total_inflight || 0,
        queued: c.total_queued || 0
      });
      if (history.length > MAX_POINTS) history.shift();
    }

    var ver = String(c.version || '').replace(/^rwkv_router\s*/i, '');
    document.getElementById('gw-version').textContent = ver ? ('v' + ver.replace(/^v/, '')) : 'v-dev';
    document.getElementById('gw-clock').textContent = fmtClock(c.timestamp);

    var reqH = c.required_healthy_backends || 0;
    var reqT = c.required_total_backends || 0;
    var hp = document.getElementById('gw-health-pill');
    if (c.state === 'unhealthy') {
      hp.className = 'pill pill-err';
      hp.innerHTML = '<span class="dot"></span>' + esc(t('unhealthy')) + ' · ' + esc(t('primaryShort')) + ' ' + reqH + '/' + reqT;
    } else if (c.state === 'switching') {
      hp.className = 'pill pill-blue';
      hp.innerHTML = '<span class="dot"></span>' + esc(t('switching')) + ' · ' + esc(t('primaryShort')) + ' ' + reqH + '/' + reqT;
    } else if (reqT > 0 && reqH < reqT) {
      hp.className = 'pill pill-warn';
      hp.innerHTML = '<span class="dot"></span>' + esc(t('degraded')) + ' · ' + esc(t('primaryShort')) + ' ' + reqH + '/' + reqT;
    } else if (reqT > 0) {
      hp.className = 'pill pill-ok';
      hp.innerHTML = '<span class="dot"></span>' + esc(t('healthy')) + ' · ' + esc(t('primaryShort')) + ' ' + reqH + '/' + reqT;
    } else {
      hp.className = 'pill pill-ok';
      hp.innerHTML = '<span class="dot"></span>' + esc(t('healthy')) + ' · ' + (c.healthy_backends || 0) + '/' + (c.total_backends || 0);
    }

    var standbyHtml = pools.filter(function(p) { return p.optional && p.healthy_backends === 0; }).map(function(p) {
      return '<span class="standby-chip"><span class="dot"></span>' + esc(p.name) + ' ' + esc(t('standby')) + '</span>';
    }).join('');
    document.getElementById('standby-badges').innerHTML = standbyHtml;

    var peakDec = history.reduce(function(m, h) { return Math.max(m, h.decode); }, 0);
    var peakPre = history.reduce(function(m, h) { return Math.max(m, h.prefill); }, 0);
    var vramTotal = c.total_vram_bytes || 0;
    var vramUsed = Math.max(0, vramTotal - (c.free_vram_bytes || 0));
    var vramPct = vramTotal > 0 ? ((vramUsed / vramTotal) * 100).toFixed(1) + '%' : '—';

    var gpuVal = '—';
    var gpuSub = t('noGpuMetrics');
    if (gpu.available) {
      if (typeof gpu.total_power_watts === 'number') {
        gpuVal = fmtNum(gpu.total_power_watts, 0) + ' W';
        if (typeof gpu.total_power_cap_watts === 'number' && gpu.total_power_cap_watts > 0) {
          gpuVal += ' / ' + fmtNum(gpu.total_power_cap_watts, 0) + ' W';
        }
      } else if (typeof gpu.avg_utilization_pct === 'number') {
        gpuVal = gpu.avg_utilization_pct.toFixed(0) + '%';
      }
      var parts = [];
      if (typeof gpu.avg_utilization_pct === 'number') parts.push(t('avgUtil') + ' ' + gpu.avg_utilization_pct.toFixed(0) + '%');
      if (typeof gpu.max_temp_c === 'number') parts.push(t('maxTemp') + ' ' + gpu.max_temp_c.toFixed(0) + '°C');
      if (gpu.board_count > 0) parts.push(gpu.board_count + ' ' + t('boards'));
      if (parts.length > 0) gpuSub = parts.join(' · ');
    }

    var kpis = [
      {
        label: '<span class="dot" style="background:var(--blue)"></span>' + esc(t('kpiDecode')),
        val: fmtNum(c.global_decode_tps || 0, 1),
        sub: t('peak2m') + ' ' + fmtNum(peakDec, 1) + ' tok/s'
      },
      {
        label: '<span class="dot" style="background:var(--teal)"></span>' + esc(t('kpiPrefill')),
        val: fmtNum(c.global_prefill_tps || 0, 1),
        sub: t('peak2m') + ' ' + fmtNum(peakPre, 1) + ' tok/s'
      },
      {
        label: esc(t('kpiCache')),
        val: pc.available ? fmtPct(pc.token_hit_ratio) : 'N/A',
        sub: pc.available ? (t('reqHit') + ' ' + fmtPct(pc.req_hit_ratio) + ' · ' + (pc.used_slots || 0) + '/' + (pc.capacity_slots || 0) + ' ' + t('slots')) : t('noCacheMetrics')
      },
      {
        label: esc(t('kpiInflight')),
        val: (c.total_inflight || 0) + ' / ' + (c.total_queued || 0),
        sub: t('activeSessions') + ' ' + (c.active_sessions || 0) + ' · ' + (c.healthy_backends || 0) + '/' + (c.total_backends || 0) + ' nodes'
      },
      {
        label: esc(t('kpiVram')),
        val: fmtGiB(vramUsed, 1) + ' / ' + fmtGiB(vramTotal, 1),
        sub: vramPct + ' ' + t('allocated') + ' · ' + ((c.active_models || []).length) + ' ' + t('activeModelsUnit')
      },
      {
        label: esc(t('kpiGpu')),
        val: gpuVal,
        sub: gpuSub
      }
    ];
    document.getElementById('kpis').innerHTML = kpis.map(function(k) {
      return '<div class="kpi-cell"><div class="kpi-label">' + k.label + '</div><div class="kpi-val mono">' + esc(k.val) + '</div><div class="kpi-sub mono">' + esc(k.sub) + '</div></div>';
    }).join('');

    renderCharts();
    renderPools(pools);
  }

  function renderPools(pools) {
    var activeCount = pools.filter(function(p) { return p.healthy_backends > 0; }).length;
    document.getElementById('pool-summary-note').textContent = activeCount + '/' + pools.length + ' ' + t('poolsOnline');

    var html = pools.map(function(p) {
      var isOfflineOptional = p.optional && p.healthy_backends === 0;
      var isOpen = (p.name in poolOpenOverride) ? poolOpenOverride[p.name] : !isOfflineOptional;
      var pst = humanPoolStatus(p);
      var ppc = p.prefix_cache || {};
      var pgpu = p.gpu || {};

      var primaryModel = (p.active_models && p.active_models.length > 0) ? p.active_models[0] : (p.target_model || '');
      var mp = splitModelPrecision(primaryModel);
      var avail = p.available_models || [];

      var headRight = isOfflineOptional
        ? '<span class="pill ' + pst.cls + '"><span class="dot"></span>' + esc(pst.label) + '</span>'
          + '<span style="font-size:11px;color:var(--subtle)">' + esc(isOpen ? t('clickCollapse') : t('clickExpand')) + '</span>'
        : (pgpu.available && typeof pgpu.total_power_watts === 'number'
            ? '<span class="pool-quick-stat mono"><b>' + fmtNum(pgpu.total_power_watts, 0) + 'W</b>' + (typeof pgpu.max_temp_c === 'number' ? ' · ' + pgpu.max_temp_c.toFixed(0) + '°C' : '') + '</span>'
            : '')
          + '<span class="pool-quick-stat mono">Decode <b>' + fmtNum(p.decode_tps || 0, 1) + '</b> · Prefill <b>' + fmtNum(p.prefill_tps || 0, 1) + '</b></span>'
          + (ppc.available ? '<span class="pool-quick-stat mono">' + esc(t('colCache')) + ' <b>' + fmtPct(ppc.token_hit_ratio) + '</b></span>' : '')
          + '<span class="pill ' + pst.cls + '"><span class="dot"></span>' + esc(pst.label) + '</span>';

      var cardCls = 'pool-card' + (!isOpen ? ' standby-collapsed' : '');
      var out = '<div class="' + cardCls + '" data-pool="' + esc(p.name) + '">';
      out += '<div class="pool-head" data-toggle-pool="' + esc(p.name) + '">';
      out += '<div class="pool-head-left">';
      out += '<span class="chev' + (isOpen ? ' open' : '') + '"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg></span>';
      out += '<span class="pool-name">' + esc(p.name) + '</span>';
      if (p.host) out += '<span class="pool-host mono">' + esc(p.host) + '</span>';
      out += p.optional ? '<span class="tag">' + esc(t('optionalPool')) + '</span>' : '<span class="tag tag-primary">' + esc(t('primaryPool')) + '</span>';
      out += p.switchable ? '<span class="tag tag-switch">' + esc(t('switchable')) + '</span>' : '<span class="tag">' + esc(t('fixed')) + '</span>';
      out += '</div>';
      out += '<div class="pool-head-right">' + headRight + '</div>';
      out += '</div>';

      if (isOpen) {
        out += '<div class="model-bar">';
        out += '<div class="active-model-row">';
        out += '<div class="active-model-main">';
        out += '<span class="m-label">' + esc(t('activeModel')) + '</span>';
        if (primaryModel) {
          out += '<span class="m-name mono">' + esc(mp.base) + '</span>';
          out += '<span class="prec-badge' + (mp.prec === 'BF16' ? ' prec-bf16' : '') + '">' + esc(mp.prec) + '</span>';
          out += '<button type="button" class="copy-btn" data-copy-model="' + esc(primaryModel) + '">' + esc(t('copyId')) + '</button>';
        } else {
          out += '<span class="m-name mono val-muted">—</span>';
        }
        out += '</div>';
        if (p.active_models && p.active_models.length > 1) {
          out += '<span class="pill pill-warn"><span class="dot"></span>' + esc(t('mixedModels')) + ' (' + p.active_models.length + ')</span>';
        }
        out += '</div>';

        if (avail.length > 0) {
          out += '<div class="avail-row">';
          out += '<span class="m-label" style="padding-top:4px">' + esc(t('availableModels')) + ' (' + avail.length + ')</span>';
          out += '<div class="avail-chips">';
          for (var ai = 0; ai < avail.length; ai++) {
            var mid = avail[ai];
            var isAct = (p.active_models || []).indexOf(mid) !== -1;
            var parts = splitModelPrecision(mid);
            out += '<span class="m-chip mono' + (isAct ? ' is-active' : '') + '" title="' + esc(mid) + '">'
              + (isAct ? '<span class="dot"></span>' : '')
              + esc(parts.base)
              + ' <span class="chip-prec">' + esc(parts.prec) + '</span>'
              + '</span>';
          }
          out += '</div></div>';
        }
        out += '</div>';

        var rows = (p.backends || []).map(function(b) {
          var st = humanNodeStatus(b);
          var q = b.prefill_queue || {};
          var bg = b.gpu || null;
          var vTot = (bg && bg.vram_total_bytes > 0) ? bg.vram_total_bytes : (q.total_vram_bytes || 0);
          var vUsed = (bg && bg.vram_used_bytes > 0) ? bg.vram_used_bytes : Math.max(0, (q.total_vram_bytes || 0) - (q.free_vram_bytes || 0));
          var vPct = vTot > 0 ? Math.min(100, (vUsed / vTot) * 100) : 0;
          var vBarCls = vPct >= 85 ? 'vram-high' : (vPct >= 70 ? 'vram-mid' : 'vram-low');
          var drifted = b.alive && b.model_id && primaryModel && b.model_id !== primaryModel;
          var bpc = b.prefix_cache || {};
          var cacheTxt = bpc.available ? fmtPct(bpc.token_hit_ratio) : '—';
          var cacheTip = bpc.available ? (t('reqHit') + ' ' + fmtPct(bpc.req_hit_ratio) + ' · ' + (bpc.used_slots || 0) + '/' + (bpc.capacity_slots || 0) + ' ' + t('slots')) : '';

          var vramHtml = vTot > 0
            ? '<div class="vram-cell"><span class="vram-bar"><span class="vram-fill ' + vBarCls + '" style="width:' + vPct.toFixed(0) + '%"></span></span>'
              + '<span class="vram-text mono">' + fmtGiB(vUsed, 1) + '/' + fmtGiB(vTot, 0) + ' <span class="vram-pct">(' + vPct.toFixed(0) + '%)</span></span></div>'
            : '<span class="mono val-muted">—</span>';

          // GPU Util
          var utilHtml = '<span class="val-muted">—</span>';
          if (b.alive && bg && typeof bg.utilization_pct === 'number') {
            var u = bg.utilization_pct;
            var uCls = u >= 85 ? 'val-accent' : (u > 0 ? 'val-teal' : 'val-muted');
            utilHtml = '<span class="' + uCls + '">' + u.toFixed(0) + '%</span>';
          }

          // GPU Temp
          var tempHtml = '<span class="val-muted">—</span>';
          if (b.alive && bg && typeof bg.temp_c === 'number') {
            var tc = bg.temp_c;
            var tCls = tc >= 85 ? 'val-err' : (tc >= 72 ? 'val-warn' : '');
            var tTip = t('tempTipPrefix') + tc.toFixed(0) + '°C';
            if (typeof bg.junction_temp_c === 'number') tTip += t('tempTipJunc') + bg.junction_temp_c.toFixed(0) + '°C';
            if (typeof bg.mem_temp_c === 'number') tTip += t('tempTipMem') + bg.mem_temp_c.toFixed(0) + '°C';
            tempHtml = '<span class="' + tCls + '" title="' + esc(tTip) + '">' + tc.toFixed(0) + '°C</span>';
          }

          // GPU Power (MI250 secondary GCD renders clean shared tag with board_serial tooltip)
          var powerHtml = '<span class="val-muted">—</span>';
          if (b.alive && bg) {
            if (typeof bg.power_watts === 'number') {
              var pTip = t('boardPowerTip') + ': ' + bg.power_watts.toFixed(1) + ' W';
              if (typeof bg.power_cap_watts === 'number' && bg.power_cap_watts > 0) pTip += ' / ' + bg.power_cap_watts.toFixed(0) + ' W';
              if (bg.board_serial) pTip += ' · SN ' + bg.board_serial;
              powerHtml = '<span title="' + esc(pTip) + '">' + bg.power_watts.toFixed(0) + ' W</span>';
            } else if (bg.power_scope === 'shared') {
              var sTip = t('sharedPowerTip') + (bg.board_serial || bg.pci_bus_id || '—');
              powerHtml = '<span class="shared-tag" title="' + esc(sTip) + '">' + esc(t('sharedPower')) + '</span>';
            }
          }

          return '<tr>'
            + '<td><div class="node-name mono">' + esc(b.name) + '</div>' + (drifted ? '<div class="drift-badge mono">' + esc(t('drift')) + ': ' + esc(b.model_id) + '</div>' : '') + '</td>'
            + '<td><span class="pill ' + st.cls + '" title="' + esc(st.tip) + '"><span class="dot"></span>' + esc(st.label) + '</span></td>'
            + '<td class="num mono ' + ((b.prefill_tps || 0) > 0 ? 'val-teal' : 'val-muted') + '">' + (b.alive ? fmtNum(b.prefill_tps || 0, 1) : '—') + '</td>'
            + '<td class="num mono ' + ((b.decode_tps || 0) > 0 ? 'val-accent' : 'val-muted') + '">' + (b.alive ? fmtNum(b.decode_tps || 0, 1) : '—') + '</td>'
            + '<td class="num mono" title="' + esc(cacheTip) + '">' + (b.alive ? cacheTxt : '<span class="val-muted">—</span>') + '</td>'
            + '<td class="num mono">' + (b.alive ? (b.inflight + ' / ' + (q.queued_requests || 0)) : '<span class="val-muted">—</span>') + '</td>'
            + '<td class="num">' + vramHtml + '</td>'
            + '<td class="num mono">' + utilHtml + '</td>'
            + '<td class="num mono">' + tempHtml + '</td>'
            + '<td class="num mono">' + powerHtml + '</td>'
            + '<td class="num mono ' + (b.alive ? '' : 'val-muted') + '">' + (b.alive ? fmtNum(b.rtt_ms || 0, 1) + ' ms' : '—') + '</td>'
            + '</tr>';
        }).join('');

        out += '<div class="table-wrap"><table><thead><tr>'
          + '<th>' + esc(t('colNode')) + '</th><th>' + esc(t('colStatus')) + '</th>'
          + '<th class="num">' + esc(t('colPrefill')) + '</th><th class="num">' + esc(t('colDecode')) + '</th>'
          + '<th class="num">' + esc(t('colCache')) + '</th><th class="num">' + esc(t('colInflight')) + '</th>'
          + '<th class="num">' + esc(t('colVram')) + '</th><th class="num">' + esc(t('colUtil')) + '</th>'
          + '<th class="num">' + esc(t('colTemp')) + '</th><th class="num">' + esc(t('colPower')) + '</th>'
          + '<th class="num">' + esc(t('colRtt')) + '</th>'
          + '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      }

      out += '</div>';
      return out;
    }).join('');

    document.getElementById('pools').innerHTML = html;
  }

  document.getElementById('pools').addEventListener('click', function(e) {
    var copyBtn = e.target.closest('[data-copy-model]');
    if (copyBtn) {
      e.stopPropagation();
      var modelId = copyBtn.getAttribute('data-copy-model');
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(modelId).catch(function() {});
      } else {
        var ta = document.createElement('textarea');
        ta.value = modelId;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); } catch (ex) {}
        document.body.removeChild(ta);
      }
      copyBtn.classList.add('copied');
      copyBtn.textContent = t('copied');
      setTimeout(function() {
        copyBtn.classList.remove('copied');
        copyBtn.textContent = t('copyId');
      }, 1400);
      return;
    }
    var head = e.target.closest('[data-toggle-pool]');
    if (head && latestData) {
      var pname = head.getAttribute('data-toggle-pool');
      var pool = (latestData.pools || []).find(function(x) { return x.name === pname; });
      if (!pool) return;
      var defOpen = !(pool.optional && pool.healthy_backends === 0);
      var cur = (pname in poolOpenOverride) ? poolOpenOverride[pname] : defOpen;
      poolOpenOverride[pname] = !cur;
      renderPools(latestData.pools || []);
    }
  });

  async function boot() {
    try {
      var r = await fetch('/gateway/auth-info', { cache: 'no-store' });
      if (r.ok) {
        var info = await r.json();
        keyRequired = !!info.key_required;
      }
    } catch (e) {
      keyRequired = false;
    }

    if (!keyRequired) {
      showApp();
      return;
    }

    var saved = '';
    try { saved = localStorage.getItem(ADMIN_KEY_STORAGE) || ''; } catch (e) {}
    if (saved) {
      try {
        if (await verifyKey(saved)) {
          activeAdminKey = saved;
          showApp();
          return;
        }
      } catch (e) {}
      try { localStorage.removeItem(ADMIN_KEY_STORAGE); } catch (e) {}
      showLockScreen(t('savedInvalid'));
      return;
    }
    showLockScreen('');
  }

  boot();
})();
</script>
</body>
</html>
`
