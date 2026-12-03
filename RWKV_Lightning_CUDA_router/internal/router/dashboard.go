package router

import "net/http"

func (p *proxy) serveGatewayDashboard(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(dashboardHTML))
}

const dashboardHTML = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RWKV Gateway Dashboard</title>
<style>
  :root {
    --bg: #09090b; --surface: #121215; --surface-2: #18181c;
    --line: #27272a; --fg: #f4f4f5; --muted: #a1a1aa;
    --accent: #3b82f6; --ok: #22c55e; --warn: #eab308; --err: #ef4444; --opt: #71717a;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--bg); color: var(--fg); font-size: 13px; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 20px; border-bottom: 1px solid var(--line); background: var(--surface); }
  .title { font-size: 15px; font-weight: 700; letter-spacing: 0.02em; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid var(--line); }
  .st-ready, .st-closed { color: var(--ok); border-color: rgba(34,197,94,.4); background: rgba(34,197,94,.1); }
  .st-degraded, .st-switching, .st-draining, .st-half_open { color: var(--warn); border-color: rgba(234,179,8,.4); background: rgba(234,179,8,.1); }
  .st-unhealthy, .st-open, .st-mismatch { color: var(--err); border-color: rgba(239,68,68,.4); background: rgba(239,68,68,.1); }
  .st-offline_optional { color: var(--opt); border-color: rgba(113,113,122,.4); background: rgba(113,113,122,.1); }
  main { padding: 18px 20px; max-width: 1480px; margin: 0 auto; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
  .kpi .label { color: var(--muted); font-size: 11px; margin-bottom: 6px; }
  .kpi .val { font-size: 20px; font-weight: 700; }
  .kpi .sub { color: var(--muted); font-size: 11px; margin-top: 4px; }
  .pools { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; }
  .pool { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
  .pool-head { display: flex; justify-content: space-between; align-items: center; padding: 12px 16px; background: var(--surface-2); border-bottom: 1px solid var(--line); gap: 8px; flex-wrap: wrap; }
  .pool-meta { display: flex; gap: 14px; flex-wrap: wrap; padding: 10px 16px; border-bottom: 1px solid var(--line); color: var(--muted); font-size: 12px; }
  .pool-meta b { color: var(--fg); }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th { color: var(--muted); font-size: 11px; font-weight: 600; }
  tr:last-child td { border-bottom: none; }
  .bar-wrap { width: 88px; height: 8px; background: #27272a; border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .bar { height: 100%; background: var(--accent); }
  .muted { color: var(--muted); }
  .tag { font-size: 11px; padding: 1px 6px; border-radius: 4px; border: 1px solid var(--line); color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <span class="title">RWKV INFERENCE GATEWAY</span>
    <span id="gw-version" class="muted" style="margin-left:10px"></span>
  </div>
  <div>
    <span id="gw-state" class="pill st-ready">loading</span>
    <span id="gw-ts" class="muted" style="margin-left:10px"></span>
  </div>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="pools" id="pools"></section>
</main>
<script>
const fmt = (n, d=1) => (typeof n === 'number' && isFinite(n)) ? n.toFixed(d) : '0.0';
const pct = (n) => (typeof n === 'number' && isFinite(n)) ? (n*100).toFixed(1) + '%' : '—';
const gib = (b) => b > 0 ? (b / 1073741824).toFixed(1) + 'G' : '—';
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function render(data) {
  const c = data.cluster || {};
  document.getElementById('gw-version').textContent = c.version || '';
  const stEl = document.getElementById('gw-state');
  stEl.textContent = c.state || 'unknown';
  stEl.className = 'pill st-' + (c.state || 'unhealthy');
  document.getElementById('gw-ts').textContent = c.timestamp || '';

  const pc = c.global_prefix_cache || {};
  const vramUsed = Math.max(0, (c.total_vram_bytes || 0) - (c.free_vram_bytes || 0));
  document.getElementById('kpis').innerHTML = [
    ['Global Prefill TPS', fmt(c.global_prefill_tps, 1), '有效新算吞吐 (tok/s)'],
    ['Global Decode TPS', fmt(c.global_decode_tps, 1), '全局生成吞吐 (tok/s)'],
    ['Prefix Cache Hit', pc.available ? pct(pc.token_hit_ratio) : 'N/A', pc.available ? ('Req ' + pct(pc.req_hit_ratio) + ' · ' + (pc.used_slots||0) + '/' + (pc.capacity_slots||0) + ' slots') : '等待后端指标补丁'],
    ['Healthy Backends', (c.healthy_backends||0) + ' / ' + (c.total_backends||0), '主力池 ' + (c.required_healthy_backends||0) + '/' + (c.required_total_backends||0)],
    ['Inflight / Queued', (c.total_inflight||0) + ' / ' + (c.total_queued||0), '活跃会话 ' + (c.active_sessions||0)],
    ['Cluster VRAM', gib(vramUsed) + ' / ' + gib(c.total_vram_bytes||0), '在线模型 ' + ((c.active_models||[]).length)]
  ].map(([l,v,s]) => '<div class="kpi"><div class="label">'+l+'</div><div class="val">'+v+'</div><div class="sub">'+s+'</div></div>').join('');

  const pools = data.pools || [];
  document.getElementById('pools').innerHTML = pools.map(p => {
    const ppc = p.prefix_cache || {};
    const rows = (p.backends || []).map(b => {
      const q = b.prefill_queue || {};
      const used = Math.max(0, (q.total_vram_bytes||0) - (q.free_vram_bytes||0));
      const vpct = q.total_vram_bytes > 0 ? Math.min(100, (used / q.total_vram_bytes) * 100) : 0;
      return '<tr>'
        + '<td><b>'+esc(b.name)+'</b></td>'
        + '<td><span class="pill st-'+esc(b.state)+'">'+esc(b.state)+'</span></td>'
        + '<td>'+esc(b.model_id || '—')+'</td>'
        + '<td>'+fmt(b.prefill_tps,0)+' / '+fmt(b.decode_tps,0)+'</td>'
        + '<td>'+(b.prefix_cache && b.prefix_cache.available ? pct(b.prefix_cache.token_hit_ratio) : '—')+'</td>'
        + '<td>'+b.inflight+' / '+(q.queued_requests||0)+'</td>'
        + '<td><span class="bar-wrap"><span class="bar" style="width:'+vpct.toFixed(0)+'%"></span></span>'+gib(used)+'</td>'
        + '<td>'+fmt(b.rtt_ms,1)+'ms</td>'
        + '</tr>';
    }).join('');
    return '<div class="pool">'
      + '<div class="pool-head">'
      + '<div><b>'+esc(p.name)+'</b> <span class="muted">'+esc(p.host || '')+'</span> '
      + '<span class="tag">'+(p.switchable ? '可切模' : '固定模')+'</span> '
      + (p.optional ? '<span class="tag">可选池</span>' : '<span class="tag">主力池</span>')
      + '</div>'
      + '<div><span class="pill st-'+esc(p.state)+'">'+esc(p.state)+' · '+p.healthy_backends+'/'+p.total_backends+'</span></div>'
      + '</div>'
      + '<div class="pool-meta">'
      + '<span>模型: <b>'+esc((p.active_models||[]).join(', ') || '—')+'</b></span>'
      + '<span>Prefill/Decode TPS: <b>'+fmt(p.prefill_tps,1)+' / '+fmt(p.decode_tps,1)+'</b></span>'
      + '<span>Cache: <b>'+(ppc.available ? pct(ppc.token_hit_ratio) : '—')+'</b></span>'
      + '</div>'
      + '<div style="overflow-x:auto"><table><thead><tr>'
      + '<th>Node</th><th>State</th><th>Model</th><th>Prefill/Decode</th><th>Cache</th><th>Inflight/Q</th><th>VRAM</th><th>RTT</th>'
      + '</tr></thead><tbody>'+rows+'</tbody></table></div>'
      + '</div>';
  }).join('');
}

async function poll() {
  try {
    const r = await fetch('/gateway/status', { cache: 'no-store' });
    if (r.ok) render(await r.json());
  } catch (e) {}
}
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
`
