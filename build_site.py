#!/usr/bin/env python3
"""
build_site.py - static website for the tracker: docs/index.html (results) and docs/contribute.html (guide).

    .venv/bin/python build_site.py        then open docs/index.html, or serve the folder with any static host

Everything is generated from the stored runs, published_kappa.csv and contributions/. The pages are
self-contained (no external scripts or fonts). Optional site_config.json next to this script:
    {"title": "...", "code_url": "https://...", "contact": "..."}     all optional
"""
from __future__ import annotations

import html
import json
import shutil
import sys

import combined_plot as cp
import contribute
import kappa_tracker as kt

SITE = kt.HERE / "docs"          # GitHub Pages serves this folder
OUTCOMES = {"IBM": kt.EFFECTS, "IQM": kt.EFFECTS, "Quandela": ["d0", "d1", "d2"]}
DESIGN_WORDS = {"binary": "original circuits", "balanced": "balanced circuits", "threepath": "three optical paths"}


def describe(design: str) -> str:
    base, *tags = design.split("+")
    words = {"twirl": "twirled", "zne": "extrapolated", "mixed": "mixed layout"}
    return ", ".join([DESIGN_WORDS.get(base, base)] + [words.get(t, t) for t in tags])


def points(rows, keys, who):
    out = []
    for r in rows:
        out.append({"t": r["completed_at"], "device": r["backend"], "design": describe(r["design"]), "n": r.get("copies") or r.get("groups"),
                    "by": who.get(r["run_id"], ""), "k": {e: r[f"kappa{e}"] for e in keys}, "s": {e: r[f"sigma{e}"] for e in keys}})
    return out


def collect() -> dict:
    who = {r["run_id"]: r["contributor"] for p in contribute.FOLDERS for r in contribute.contributed(p)}
    providers = {}
    for name, rows, older in cp.qubit_series():
        providers[name] = {"test": "two-qubit test", "current": points(rows, kt.EFFECTS, who), "older": points(older, kt.EFFECTS, who),
                           "mean": {e: cp.running(rows, e) for e in kt.EFFECTS}}
    photon = cp.photonic_rows()
    if photon:
        keys = OUTCOMES["Quandela"]
        providers["Quandela"] = {"test": "photonic three-path test", "current": points(photon, keys, who), "older": [],
                                 "mean": {e: cp.running(photon, e) for e in keys}}
    for name, p in providers.items():
        p["outcomes"], p["colour"] = OUTCOMES[name], cp.COLOUR[name]
    published = [{k: r[k] for k in ("label", "group", "year", "kappa", "sigma", "reference", "url", "key")} for r in cp.published_rows()]
    names = {}
    for n in who.values():
        names[n] = names.get(n, 0) + 1
    return {"providers": providers, "published": published, "contributors": names, "updated": kt.iso(kt.now_utc())}


CSS = """
:root{--bg:#fcfcfb;--panel:#f4f3f0;--ink:#0b0b0b;--ink2:#52514e;--ink3:#8a8985;--grid:#e6e5e1;--link:#1f6fd0;--ibm:#257de0;--iqm:#f47230;--quandela:#00b894}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1e1e1c;--ink:#f3f2ee;--ink2:#b9b8b3;--ink3:#84837f;--grid:#33322f;--link:#6aa9f4;--ibm:#4d97ea;--iqm:#f58a52;--quandela:#2fcfa9}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:920px;margin:0 auto;padding:28px 20px 72px}
nav{display:flex;gap:20px;align-items:baseline;border-bottom:1px solid var(--grid);padding-bottom:12px;margin-bottom:28px;flex-wrap:wrap}
nav .brand{font-weight:650;margin-right:auto}
nav a{color:var(--ink2);text-decoration:none}nav a.on{color:var(--ink);font-weight:600}
a{color:var(--link)}
h1{font-size:30px;line-height:1.2;margin:0 0 10px;letter-spacing:-.01em}
h2{font-size:21px;margin:44px 0 6px}
h3{font-size:16px;margin:26px 0 4px}
p{margin:8px 0 12px}.lede{font-size:18px;color:var(--ink2);max-width:720px}
.note{color:var(--ink2);font-size:14.5px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:26px 0 8px}
.tile{background:var(--panel);border-radius:10px;padding:14px 16px}
.tile .lab{font-size:13px;color:var(--ink2);display:flex;align-items:center;gap:7px}
.tile .val{font-size:21px;white-space:nowrap;font-weight:650;margin:3px 0 1px;font-variant-numeric:tabular-nums;letter-spacing:-.01em}
.tile .sub{font-size:13px;color:var(--ink2)}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;flex:none}
.controls{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0 2px;align-items:center}
.seg{display:inline-flex;background:var(--panel);border-radius:8px;padding:3px}
.seg button{border:0;background:none;color:var(--ink2);font:inherit;font-size:14px;padding:5px 12px;border-radius:6px;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--bg);color:var(--ink);font-weight:600;box-shadow:0 0 0 1px var(--grid)}
.seg button:focus-visible{outline:2px solid var(--link);outline-offset:1px}
.chart{position:relative;margin:6px 0 4px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{font:12px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:var(--ink2)}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;line-height:1.4;padding:7px 10px;border-radius:7px;max-width:270px;opacity:0;transition:opacity .08s;z-index:2}
.tip b{font-weight:650}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13.5px;color:var(--ink2);margin:2px 0 6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend svg{flex:none}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 12px 7px 0;border-bottom:1px solid var(--grid);white-space:nowrap}
table.wrap th,table.wrap td{white-space:normal;vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:13px}td.num,th.num{text-align:right}
ol.steps{padding-left:22px}ol.steps>li{margin:0 0 20px;padding-left:4px}
pre{background:var(--panel);border-radius:8px;padding:12px 14px;overflow-x:auto;font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin:8px 0}
code{font:13.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--panel);padding:1px 5px;border-radius:4px}
pre code{background:none;padding:0}
.callout{background:var(--panel);border-radius:10px;padding:14px 18px;margin:18px 0}
.callout p:last-child{margin-bottom:0}
footer{margin-top:56px;padding-top:14px;border-top:1px solid var(--grid);color:var(--ink3);font-size:13px}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const colourOf = name => css('--' + name.toLowerCase());
const fmt = (x, s) => { const d = Math.max(0, Math.min(6, 1 - Math.floor(Math.log10(Math.abs(s) || 1e-6)))); return (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d) + ' ± ' + s.toFixed(d); };
const sci = x => { const e = Math.floor(Math.log10(x)); const m = x / 10 ** e; return (Math.abs(m - 1) < 0.05 ? '' : m.toFixed(1) + '×') + '10' + String(e).replace('-', '−').split('').map(c => ({'−':'⁻','0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹'}[c])).join(''); };
const day = t => new Date(t).toLocaleDateString('en-GB', {day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'});
const SHAPE = {ibm_fez: 'circle', ibm_kingston: 'triangle', ibm_marrakesh: 'square'};
const GROUP = {laser: ['circle', 'laser light'], single_photon: ['triangle', 'single photons'], spin: ['square', 'spins (NMR, NV centre)']};

const width = box => Math.max(340, Math.min(880, box.clientWidth || 880));   // drawn at the size shown, so text stays readable
function marker(parent, shape, x, y, r, fill, stroke, sw) {
  const a = {fill, stroke, 'stroke-width': sw};
  if (shape === 'square') return el('rect', {...a, x: x - r * .9, y: y - r * .9, width: r * 1.8, height: r * 1.8}, parent);
  if (shape === 'triangle') return el('path', {...a, d: `M${x},${y - r * 1.15}L${x + r * 1.1},${y + r * .85}L${x - r * 1.1},${y + r * .85}Z`}, parent);
  if (shape === 'diamond') return el('path', {...a, d: `M${x},${y - r * 1.25}L${x + r * 1.25},${y}L${x},${y + r * 1.25}L${x - r * 1.25},${y}Z`}, parent);
  return el('circle', {...a, cx: x, cy: y, r}, parent);
}
function swatch(shape, fill, stroke) { const s = document.createElementNS(NS, 'svg'); s.setAttribute('width', 14); s.setAttribute('height', 14); marker(s, shape, 7, 7, 4.6, fill, stroke, 1.6); return s; }
function legend(box, items) { box.replaceChildren(...items.map(([node, text]) => { const s = document.createElement('span'); s.append(node, text); return s; })); }
function line(c, w, dash) { const s = document.createElementNS(NS, 'svg'); s.setAttribute('width', 22); s.setAttribute('height', 14); el('line', {x1: 1, x2: 21, y1: 7, y2: 7, stroke: c, 'stroke-width': w, 'stroke-dasharray': dash || ''}, s); return s; }

function hover(svg, box, tip, pts, W) {
  // pts: [{x, y, html}] in viewBox units; nearest point within reach shows a tooltip
  const ring = el('circle', {r: 9, fill: 'none', stroke: css('--ink'), 'stroke-width': 1.5, visibility: 'hidden'}, svg);
  const show = ev => {
    const b = svg.getBoundingClientRect(), k = W / b.width, x = (ev.clientX - b.left) * k, y = (ev.clientY - b.top) * k;
    let best = null, d = 34 * 34;
    for (const p of pts) { const q = (p.x - x) ** 2 + (p.y - y) ** 2; if (q < d) { d = q; best = p; } }
    if (!best) return hide();
    ring.setAttribute('cx', best.x); ring.setAttribute('cy', best.y); ring.setAttribute('visibility', 'visible');
    tip.innerHTML = best.html; tip.style.opacity = 1;
    const left = Math.min(Math.max(best.x / k - tip.offsetWidth / 2, 0), b.width - tip.offsetWidth);
    tip.style.left = left + 'px'; tip.style.top = (best.y / k - tip.offsetHeight - 14 < 0 ? best.y / k + 16 : best.y / k - tip.offsetHeight - 14) + 'px';
  };
  const hide = () => { ring.setAttribute('visibility', 'hidden'); tip.style.opacity = 0; };
  svg.onpointermove = show; svg.onpointerdown = show; svg.onpointerleave = hide;
}

function drawRecord() {
  const box = document.getElementById('record'), W = width(box), small = W < 600, H = small ? 360 : 430, m = {l: 50, r: small ? 74 : 150, t: 14, b: 34};
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Published bounds on kappa by year, with this tracker'});
  const tip = Object.assign(document.createElement('div'), {className: 'tip'});
  box.replaceChildren(svg, tip);
  const now = new Date(), yNow = now.getUTCFullYear() + now.getUTCMonth() / 12;
  const x0 = 2007.5, x1 = Math.max(2028, yNow + 1.2), lo = -5, hi = 0;
  const X = y => m.l + (y - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => m.t + (hi - Math.log10(v)) / (hi - lo) * (H - m.t - m.b);
  for (let e = lo; e <= hi; e++) { el('line', {x1: m.l, x2: W - m.r, y1: Y(10 ** e), y2: Y(10 ** e), stroke: css('--grid')}, svg); el('text', {x: m.l - 8, y: Y(10 ** e) + 4, 'text-anchor': 'end'}, svg).textContent = sci(10 ** e); }
  for (let y = 2008; y <= x1 - .5; y += small ? 4 : 2) el('text', {x: X(y), y: H - 10, 'text-anchor': 'middle'}, svg).textContent = y;
  const t = el('text', {x: 14, y: (H - m.b + m.t) / 2, 'text-anchor': 'middle', transform: `rotate(-90 14 ${(H - m.b + m.t) / 2})`}, svg); t.textContent = '|κ| and its 1σ uncertainty';
  const pts = [], bg = css('--bg'), ink2 = css('--ink2');
  const put = (x, kappa, sigma, shape, colour, r, htmlText) => {
    const a = Math.max(Math.abs(kappa), 1.2e-5), s = Math.max(sigma, 1.2e-5);
    if (Math.abs(kappa) > sigma) { el('line', {x1: x, x2: x, y1: Y(s), y2: Y(a), stroke: colour, 'stroke-width': 1.4}, svg); marker(svg, shape, x, Y(a), r - .6, bg, colour, 1.7); pts.push({x, y: Y(a), html: htmlText}); }
    marker(svg, shape, x, Y(s), r, colour, bg, 1.5); pts.push({x, y: Y(s), html: htmlText});
  };
  for (const p of D.published) put(X(p.year), p.kappa, p.sigma, GROUP[p.group][0], ink2, 5.2,
    `<b>${p.reference.replace(/^(.*?),.*\((\d{4})\)$/, '$1 ($2)')}</b><br>${GROUP[p.group][1]}<br>κ = ${fmt(p.kappa, p.sigma)}`);
  const best = D.published.reduce((a, b) => a.sigma < b.sigma ? a : b);
  el('text', small ? {x: X(best.year), y: Y(best.sigma) + 20, 'text-anchor': 'middle'} : {x: X(best.year) + 10, y: Y(best.sigma) + 4}, svg).textContent = small ? 'tightest bound' : 'tightest published bound';
  let i = 0;
  for (const [name, p] of Object.entries(D.providers)) {
    const key = p.outcomes[0], last = p.mean[key][p.mean[key].length - 1], at = new Date(p.current[p.current.length - 1].t);
    const x = X(at.getUTCFullYear() + at.getUTCMonth() / 12) + (i++ - 1) * 13, c = colourOf(name);
    put(x, last[0], last[1], 'diamond', c, 5.6, `<b>${name}, this tracker</b><br>${p.test}, outcome ${key}<br>running mean κ = ${fmt(last[0], last[1])}<br>${p.current.length} run${p.current.length > 1 ? 's' : ''}`);
    const lab = el('text', {x: W - m.r + 12, y: Y(Math.max(last[1], 1.2e-5)) + 4, fill: css('--ink')}, svg); lab.textContent = name; lab.style.fill = css('--ink');
    el('line', {x1: x + 8, x2: W - m.r + 8, y1: Y(Math.max(last[1], 1.2e-5)), y2: Y(Math.max(last[1], 1.2e-5)), stroke: css('--grid')}, svg);
  }
  hover(svg, box, tip, pts, W);
  legend(document.getElementById('record-legend'), [...Object.values(GROUP).map(([s, n]) => [swatch(s, ink2, bg), n]),
    [swatch('diamond', css('--ink'), bg), 'this tracker (running mean)'], [swatch('circle', bg, ink2), '|κ| where it is larger than its uncertainty']]);
}

let state = {provider: Object.keys(D.providers)[0], outcome: null};
function drawSeries() {
  const p = D.providers[state.provider], key = p.outcomes.includes(state.outcome) ? state.outcome : p.outcomes[0], c = colourOf(state.provider);
  const box = document.getElementById('series'), W = width(box), H = W < 600 ? 320 : 380, m = {l: 54, r: 16, t: 14, b: 34};
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `kappa over time, ${state.provider}, outcome ${key}`});
  const tip = Object.assign(document.createElement('div'), {className: 'tip'});
  box.replaceChildren(svg, tip);
  const all = [...p.older.map(r => ({...r, old: true})), ...p.current].sort((a, b) => a.t < b.t ? -1 : 1);
  const ts = all.map(r => +new Date(r.t));
  for (let i = 1; i < ts.length; i++) ts[i] = Math.max(ts[i], ts[i - 1] + 0.35 * 864e5);   // same-day runs side by side
  const pad = Math.max(864e5, (ts[ts.length - 1] - ts[0]) * .06), t0 = ts[0] - pad, t1 = ts[ts.length - 1] + pad;
  const lim = 1.2 * Math.max(...all.map(r => Math.abs(r.k[key]) + r.s[key]));
  const X = t => m.l + (t - t0) / (t1 - t0) * (W - m.l - m.r), Y = v => m.t + (lim - v) / (2 * lim) * (H - m.t - m.b);
  const step = [1, 2, 2.5, 5, 10].map(f => f * 10 ** Math.floor(Math.log10(lim / 2))).find(s => lim / s <= 4);
  const dec = Math.max(0, -Math.floor(Math.log10(step)) + (String(step / 10 ** Math.floor(Math.log10(step))).includes('.') ? 1 : 0));
  for (let v = -Math.floor(lim / step) * step; v <= lim + 1e-12; v += step) {
    el('line', {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: Math.abs(v) < step / 2 ? css('--ink2') : css('--grid'), 'stroke-width': Math.abs(v) < step / 2 ? 1.2 : 1}, svg);
    el('text', {x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end'}, svg).textContent = (Math.abs(v) < step / 2 ? '0' : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(dec));
  }
  const nt = Math.min(W < 600 ? 3 : 6, Math.max(2, Math.round((t1 - t0) / 864e5)));
  for (let i = 0; i <= nt; i++) { const t = t0 + (t1 - t0) * (i + .5) / (nt + 1); el('text', {x: X(t), y: H - 10, 'text-anchor': 'middle'}, svg).textContent = new Date(t).toLocaleDateString('en-GB', {day: 'numeric', month: 'short', timeZone: 'UTC'}); }
  const cur = all.map((r, i) => ({r, t: ts[i]})).filter(o => !o.r.old), mean = p.mean[key];
  if (cur.length > 1) {
    const up = cur.map((o, i) => `${X(o.t)},${Y(mean[i][0] + mean[i][1])}`), dn = cur.map((o, i) => `${X(o.t)},${Y(mean[i][0] - mean[i][1])}`).reverse();
    el('polygon', {points: [...up, ...dn].join(' '), fill: c, opacity: .16}, svg);
    el('polyline', {points: cur.map((o, i) => `${X(o.t)},${Y(mean[i][0])}`).join(' '), fill: 'none', stroke: c, 'stroke-width': 2.2, 'stroke-linejoin': 'round'}, svg);
  }
  const pts = [], bg = css('--bg');
  all.forEach((r, i) => {
    const x = X(ts[i]), y = Y(r.k[key]);
    el('line', {x1: x, x2: x, y1: Y(r.k[key] - r.s[key]), y2: Y(r.k[key] + r.s[key]), stroke: c, 'stroke-width': 1.5}, svg);
    marker(svg, SHAPE[r.device] || 'circle', x, y, r.old ? 4.6 : 5.4, r.old ? bg : c, r.old ? c : bg, 1.6);
    pts.push({x, y, html: `<b>${day(r.t)} · ${esc(r.device)}</b><br>κ = ${fmt(r.k[key], r.s[key])}<br>${esc(r.design)}${r.n ? ', ' + r.n + (state.provider === 'Quandela' ? ' group' : ' qubit pair') + (r.n > 1 ? 's' : '') : ''}${r.by ? '<br>contributed by ' + esc(r.by) : ''}${r.old ? '<br><i>not in the running mean</i>' : ''}`});
  });
  hover(svg, box, tip, pts, W);
  const last = mean[mean.length - 1];
  document.getElementById('series-note').textContent = `Running mean ${fmt(last[0], last[1])} from ${p.current.length} run${p.current.length > 1 ? 's' : ''} (statistical error only). Born's rule predicts 0.`;
  const devs = [...new Set(all.map(r => r.device))], items = devs.length > 1 ? devs.map(d => [swatch(SHAPE[d] || 'circle', c, bg), d]) : [[swatch('circle', c, bg), 'one run, ±1σ']];
  if (cur.length > 1) items.push([line(c, 2.2), 'running mean, ±1σ band']);
  if (p.older.length) items.push([swatch('circle', bg, c), 'earlier circuits or settings']);
  legend(document.getElementById('series-legend'), items);
  seg('pick-outcome', p.outcomes, key, v => { state.outcome = v; drawSeries(); }, v => state.provider === 'Quandela' ? 'detector ' + v : '|' + v.replace(/-/g, '−') + '⟩');
}
function seg(id, values, on, pick, label) {
  document.getElementById(id).replaceChildren(...values.map(v => { const b = document.createElement('button'); b.type = 'button'; b.textContent = label ? label(v) : v; b.setAttribute('aria-pressed', v === on); b.onclick = () => pick(v); return b; }));
}
function drawAll() {
  drawRecord();
  seg('pick-provider', Object.keys(D.providers), state.provider, v => { state.provider = v; drawAll(); });
  drawSeries();
}
if (document.getElementById('record')) {
  drawAll(); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawAll);
  let timer, seen = innerWidth; addEventListener('resize', () => { if (innerWidth !== seen) { seen = innerWidth; clearTimeout(timer); timer = setTimeout(drawAll, 150); } });
}
"""


def page(title: str, active: str, body: str, data=None, cfg=None) -> str:
    cfg = cfg or {}
    nav = "".join(f'<a href="{href}"{" class=on" if key == active else ""}>{name}</a>'
                  for key, href, name in (("results", "index.html", "Results"), ("contribute", "contribute.html", "Contribute")))
    code = f' · <a href="{html.escape(cfg["code_url"])}">Code and data</a>' if cfg.get("code_url") else ""
    contact = f' · {html.escape(cfg["contact"])}' if cfg.get("contact") else ""
    blob = f'<script type="application/json" id="data">{json.dumps(data).replace("</", "<\\/")}</script><script>{JS}</script>' if data else ""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>'
            f'<nav><span class="brand">{html.escape(cfg.get("title") or "Born rule tracker")}</span>{nav}</nav>{body}'
            f'<footer>Generated {data["updated"][:10] if data else kt.iso(kt.now_utc())[:10]} from the stored raw counts{code}{contact}</footer></main>{blob}</body></html>')


def num(x: float, s: float) -> str:
    import math

    d = max(0, min(6, 1 - math.floor(math.log10(abs(s) or 1e-6))))
    return f"{'+' if x >= 0 else '−'}{abs(x):.{d}f} ± {s:.{d}f}"


def results_page(data: dict, cfg: dict) -> str:
    tiles = []
    for name, p in data["providers"].items():
        key = p["outcomes"][0]
        mean, sigma = p["mean"][key][-1]
        n = len(p["current"])
        tiles.append(f'<div class="tile"><div class="lab"><span class="dot" style="background:var(--{name.lower()})"></span>{name}, {p["test"]}</div>'
                     f'<div class="val">{num(mean, sigma)}</div><div class="sub">running mean of κ, {n} run{"s" if n != 1 else ""}</div></div>')
    best = min(data["published"], key=lambda r: r["sigma"])
    tiles.append(f'<div class="tile"><div class="lab">Tightest published bound</div><div class="val">±{best["sigma"] * 1e5:.1f}×10⁻⁵</div>'
                 f'<div class="sub">laser light, Kauten et al. 2017</div></div>')
    rows = []
    for name, p in data["providers"].items():
        key = p["outcomes"][0]
        for r in p["older"] + p["current"]:
            rows.append((r["t"], f'<tr><td>{html.escape(r["t"][:10])}</td><td>{name}</td><td>{html.escape(r["device"])}</td><td>{html.escape(r["design"])}</td>'
                                 f'<td class="num">{r["n"] or ""}</td><td class="num">{num(r["k"][key], r["s"][key])}</td><td>{html.escape(r["by"])}</td></tr>'))
    rows = "".join(r for _, r in sorted(rows, reverse=True))
    people = data["contributors"]
    thanks = ("<p class=note>Runs contributed by " + ", ".join(f"{html.escape(n)} ({c})" for n, c in sorted(people.items())) + ".</p>") if people else ""
    return page(cfg.get("title") or "Born rule tracker", "results", f"""
<h1>Testing Born's rule on quantum computers</h1>
<p class="lede">Quantum theory says interference happens between pairs of paths and never between three at once. This tracker
checks that every week on cloud quantum hardware and records the result, κ, which should be exactly zero.</p>
<div class="tiles">{''.join(tiles)}</div>
<p class="note">Values are for outcome |++⟩ (qubits) or detector d0 (photons). Errors are statistical. The offsets from zero seen so far
are consistent with imperfections of the devices, not with a failure of Born's rule: see <a href="#reading">how to read these numbers</a>.</p>

<h2>How this compares with published tests</h2>
<p class="note">Each mark is a published three-path test. Lower is a tighter bound. Hover or tap a mark for its source.</p>
<div class="legend" id="record-legend"></div>
<div class="chart" id="record"></div>

<h2>Results over time</h2>
<div class="controls"><div class="seg" id="pick-provider" role="group" aria-label="Provider"></div><div class="seg" id="pick-outcome" role="group" aria-label="Outcome"></div></div>
<p class="note" id="series-note"></p>
<div class="legend" id="series-legend"></div>
<div class="chart" id="series"></div>

<h2>All runs</h2>
<div class="scroll"><table><thead><tr><th>Date</th><th>Provider</th><th>Device</th><th>Circuits</th><th class="num">Pairs</th><th class="num">κ (first outcome)</th><th>Contributor</th></tr></thead><tbody>{rows}</tbody></table></div>
{thanks}
<p class="note">Download: <a href="data/ibm.csv">IBM</a> · <a href="data/iqm.csv">IQM</a> · <a href="data/quandela.csv">Quandela</a> · <a href="data/published_kappa.csv">published results</a> (CSV, all outcomes).</p>

<h2>What is measured</h2>
<p>A system is prepared in each combination of three "paths" A, B and C: alone, in pairs, and all three together.
With P the probability of a fixed measurement outcome, Born's rule requires</p>
<pre>ε = P(ABC) − P(AB) − P(AC) − P(BC) + P(A) + P(B) + P(C) = 0</pre>
<p>κ is ε divided by the size of the ordinary two-path interference, so it measures any three-path term as a fraction of the two-path one.
On IBM and IQM machines the three paths are the states |00⟩, |01⟩ and |10⟩ of two qubits, repeated on many qubit pairs at once.
On Quandela's photonic processor they are three physical paths for a single photon.</p>

<h2 id="reading">How to read these numbers</h2>
<p><b>A non-zero value here is not evidence against quantum theory.</b> Imperfect gates, readout and qubit reset all shift κ.
The tracker's history shows this directly: changing only the circuits, on the same qubits on the same day, moved IBM's value from about −0.015 to about −0.003.</p>
<p>The error bars are statistical only. The running mean combines runs taken with the same circuits and settings; runs with earlier settings are drawn as open markers and left out of it.
In the qubit tests the weights of the seven configurations are taken from quantum theory, so this is a consistency check of Born's rule on each device, with the same caveat as any gate-based version of the test.</p>
<p>The published record is held by a bright-laser experiment. A counting experiment needs about 10¹⁰ shots to match its statistics, so the aim here is a long-running, open record on programmable hardware, and eventually on error-corrected logical qubits.</p>

<div class="callout"><p><b>Anyone with a free IBM Quantum account can add runs.</b> It takes about ten minutes to set up and uses your own free allowance. <a href="contribute.html">How to contribute</a></p></div>
""", data, cfg)


def contribute_page(cfg: dict) -> str:
    url = html.escape(cfg.get("code_url") or "")
    if url:
        get = (f'Copy the tracker from <a href="{url}">{url}</a> and open a terminal in its folder.'
               f'<pre><code>git clone {url}.git\ncd {url.rstrip("/").rsplit("/", 1)[-1]}</code></pre>')
        send = (f'Add the file to the <code>contributions/</code> folder with a pull request at <a href="{url}">{url}</a>, '
                f'or <a href="{url}/issues/new">open an issue</a> there and attach it.')
        touch = f'<a href="{url}/issues/new">open an issue</a> to discuss it'
    else:
        touch = "get in touch"
        get = "Get the tracker folder from the person who invited you, and open a terminal in it."
        send = f"Send the file to {html.escape(cfg['contact'])}." if cfg.get("contact") else "Send the file to the person who invited you."
    return page("Contribute runs", "contribute", f"""
<h1>Contribute runs</h1>
<p class="lede">Run the same test on your own free IBM Quantum account and send in the results. Each account adds ten minutes of
processor time every 28 days, which is about four weekly runs.</p>
<div class="callout"><p><b>Your API key never leaves your computer.</b> You save it locally yourself, and the file you send holds measurement counts, device names and calibration data only.
Do not send your key or password to anyone, including the person who invited you.</p></div>

<h2>Setup, about ten minutes</h2>
<ol class="steps">
<li><b>Get the code.</b> {get} You need macOS or Linux with Python 3.10 or newer.</li>
<li><b>Install.</b> This creates a private Python environment in the folder.
<pre><code>./setup_env.sh ibm</code></pre></li>
<li><b>Create a free IBM Quantum account</b> at <a href="https://quantum.cloud.ibm.com">quantum.cloud.ibm.com</a> and create an API key there. The Open Plan is free and needs no payment details.</li>
<li><b>Save your key on your own machine.</b> The command prompts for the key and hides what you type.
<pre><code>.venv/bin/python -c "from getpass import getpass; from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=getpass('IBM Cloud API key: '), set_as_default=True)"</code></pre></li>
<li><b>Check the plan.</b> This contacts IBM, picks a device and shows what a run would use. It submits nothing.
<pre><code>.venv/bin/python kappa_tracker.py plan</code></pre></li>
<li><b>Run it.</b> Either submit one run by hand and collect it a few minutes later:
<pre><code>.venv/bin/python kappa_tracker.py submit
.venv/bin/python kappa_tracker.py collect</code></pre>
or, on a Mac, install the daily check, which submits one run a week and collects it the next day:
<pre><code>./install_schedule.sh</code></pre></li>
<li><b>Export and send.</b> Choose the name your runs are shown under.
<pre><code>.venv/bin/python contribute.py export --name your-name</code></pre>
This writes <code>kappa_runs_your-name.jsonl</code>. {send} Export again whenever you have new runs: runs already received are skipped.</li>
</ol>

<h2>What a run costs</h2>
<p>Each weekly run uses about 85 to 130 seconds of the 600 seconds IBM gives a free account every 28 days. The tracker reads your remaining allowance before every run and never submits more than a quarter of the monthly allowance at once.
To stop, run <code>./install_schedule.sh remove</code>.</p>

<h2>What is in the file you send</h2>
<table class="wrap"><thead><tr><th>Included</th><th>Not included</th></tr></thead><tbody>
<tr><td>Counts of each measurement outcome, per qubit pair and circuit</td><td>Your API key or any token</td></tr>
<tr><td>Device name, qubits used, IBM's calibration figures at the time</td><td>Your IBM account or instance identifier</td></tr>
<tr><td>IBM's job identifier, time, and processor seconds used</td><td>Your email address or real name, unless you choose it as your display name</td></tr>
</tbody></table>
<p class="note">Your runs and the display name you choose are published on this site and in its public repository.
Results are recomputed from the raw counts when a file is added, so the numbers on the site always follow from the data.</p>

<h2>Other hardware</h2>
<p>The same two-qubit test runs on IQM Resonance, and a photonic version runs on Quandela Cloud. Trapped-ion and neutral-atom results would be especially useful,
because their error sources differ. If you have access to such a machine, the test is seven short circuits: {touch}.</p>
""", None, cfg)


def main() -> int:
    cfg = kt.read_json(kt.HERE / "site_config.json", {})
    data = collect()
    if not data["providers"]:
        print("no completed runs yet")
        return 0
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(results_page(data, cfg), encoding="utf-8")
    (SITE / "contribute.html").write_text(contribute_page(cfg), encoding="utf-8")
    for name, src in (("ibm", "data/history.csv"), ("iqm", "data_iqm/history.csv"), ("quandela", "data_quandela/history.csv"),
                      ("published_kappa", "published_kappa.csv")):
        if (kt.HERE / src).exists():
            shutil.copyfile(kt.HERE / src, SITE / "data" / f"{name}.csv")
    print(f"wrote {SITE / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
