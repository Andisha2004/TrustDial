// TrustDial website, Results page, portfolio section: charts and tables of the saved portfolio results
// (data/results_portfolio.json, built by examples/build_site.py from results/portfolio_b.csv and portfolio_c.csv),
// and the portfolio playground, which runs site/py/portfolio_playground.py and the trustdial package with Pyodide,
// started only when the reader asks for it.
"use strict";
(function () {
  const {svgEl, niceTicks, axes, line} = window.TDChart;
  const $ = id => document.getElementById(id);
  const narrow = () => window.innerWidth < 640;
  const YEARS = ["2021", "2022", "2023", "2024", "2025"];

  // The rows shown in the main chart and the table: part, rule name in the CSV, display name, colour, marker.
  // "fees" says whether the row has a number after a 0.1% fee; "pop" rows exist only after fees (POP plans for them).
  const ROWS = [
    {part: "c", rule: "geometric-mean floor (GM)", name: "The floor (geometric mean)", color: "var(--ink)", shape: "bar", base: true},
    {part: "c", rule: "buy-and-hold", name: "Buy and hold", color: "var(--twap)", shape: "square", base: true},
    {part: "c", rule: "rebalance-equal", name: "Rebalance equally", color: "var(--resv)", shape: "square", base: true},
    {part: "b", rule: "best coin (hindsight)", name: "Best single coin (hindsight)", color: "var(--follow)", shape: "square", base: true, nofee: true},
    {part: "b", rule: "RAM + random ranking (median)", name: "RAM, random ranking", color: "var(--profile)", shape: "circle", random: true},
    {part: "b", rule: "RAM + momentum-7", name: "RAM, 7-day momentum", color: "var(--profile)", shape: "diamond"},
    {part: "b", rule: "RAM + ML ranking", name: "RAM, boosted trees", color: "var(--profile)", shape: "circle"},
    {part: "b", rule: "dial lam=0.25: BAH + RAM(ML)", name: "Trust dial λ = 0.25 *", color: "var(--maxs)", shape: "triangle"},
    {part: "b", rule: "dial lam=0.5: BAH + RAM(ML)", name: "Trust dial λ = 0.5 *", color: "var(--maxs)", shape: "triangle"},
    {part: "b", rule: "dial lam=0.75: BAH + RAM(ML)", name: "Trust dial λ = 0.75 *", color: "var(--maxs)", shape: "triangle"},
    {part: "c", rule: "MOP + random forecast (median)", name: "MOP, random forecast", color: "var(--dial)", shape: "circle", random: true},
    {part: "c", rule: "MOP + momentum-7", name: "MOP, 7-day momentum", color: "var(--dial)", shape: "diamond"},
    {part: "c", rule: "MOP + ML", name: "MOP, boosted trees", color: "var(--dial)", shape: "circle"},
    {part: "c", rule: "POP + ML (plans for fees)", name: "POP, boosted trees", color: "var(--adapo)", shape: "circle", pop: true},
  ];
  const PERFECT = [
    {part: "c", rule: "OPT: best coin each day", key: "wealth", name: "Best coin every day (the most possible)", color: "var(--ink)", shape: "square"},
    {part: "c", rule: "MOP + perfect (oracle)", key: "wealth", name: "MOP, perfect forecast", color: "var(--dial)", shape: "circle"},
    {part: "c", rule: "MOP + perfect (oracle)", key: "bound", name: "MOP's proven minimum (Theorem 3.4)", color: "var(--dial)", shape: "bar"},
    {part: "c", rule: "RAM + perfect (oracle)", key: "wealth", name: "RAM, perfect forecast", color: "var(--profile)", shape: "diamond"},
    {part: "c", rule: "POP + perfect (oracle, plans for fees)", key: "wealth", name: "POP, perfect forecast, after fees", color: "var(--adapo)", shape: "triangle"},
  ];
  const S = {year: "2024", fees: false};
  let D = null;

  const get = (part, year, rule, key = "wealth") => {
    const r = D[part].find(e => e.year === year && e.rule === rule);
    return r ? r[key] : null;
  };
  // The number for a row in the current view: wealth, or wealth after fees.
  function value(row, year, fees) {
    if (!fees) return row.pop ? null : get(row.part, year, row.rule);
    if (row.random) return null;                       // no fee figure was saved for random forecasts
    if (row.nofee || row.base && row.rule.startsWith("geometric")) return get(row.part, year, row.rule);
    return get(row.part, year, row.rule, "after_fees");
  }
  const kept = (row, year) => get(row.part, year, row.rule, "floor_ok");
  const worst = (row, year) => row.random ? get(row.part, year, row.rule, "worst") : null;
  const fmt = x => x == null ? "–" : x >= 1e4 ? big(x) : x >= 100 ? x.toFixed(0) : x.toFixed(3);
  const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
  const sup = n => String(n).split("").map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"["0123456789-".indexOf(c)]).join("");
  const big = x => { const e = Math.floor(Math.log10(x)); return (x / 10 ** e).toFixed(1) + " × 10" + sup(e); };

  // ---------- tooltips (same look as the rest of the page) ----------
  function tip(box, html, evt) {
    const t = box.querySelector(".tip"), rb = box.getBoundingClientRect();
    t.innerHTML = html; t.hidden = false;
    const x = evt.clientX - rb.left, y = evt.clientY - rb.top, w = t.offsetWidth;
    t.style.left = Math.max(4, Math.min(rb.width - w - 4, x + 14)) + "px";
    t.style.top = Math.max(4, y - t.offsetHeight - 12) + "px";
  }
  function hoverable(el, box, html) {
    el.style.cursor = "pointer";
    el.addEventListener("pointerenter", e => tip(box, html, e));
    el.addEventListener("pointermove", e => tip(box, html, e));
    el.addEventListener("pointerleave", () => { box.querySelector(".tip").hidden = true; });
    el.addEventListener("click", e => { e.stopPropagation(); tip(box, html, e); });
  }
  function marker(parent, shape, x, y, r, color, hollow) {
    const fill = hollow ? "var(--card)" : color, st = {fill, stroke: color, "stroke-width": hollow ? 2.4 : 1.5};
    if (shape === "square") return svgEl("rect", Object.assign({x: x - r * .85, y: y - r * .85, width: r * 1.7, height: r * 1.7, rx: 2}, st), parent);
    if (shape === "diamond") return svgEl("path", Object.assign({d: `M${x},${y - r * 1.2}L${x + r * 1.2},${y}L${x},${y + r * 1.2}L${x - r * 1.2},${y}Z`}, st), parent);
    if (shape === "triangle") return svgEl("path", Object.assign({d: `M${x},${y - r * 1.2}L${x + r * 1.1},${y + r * .8}L${x - r * 1.1},${y + r * .8}Z`}, st), parent);
    if (shape === "bar") return svgEl("rect", Object.assign({x: x - 2, y: y - r * 1.4, width: 4, height: r * 2.8, rx: 1}, st), parent);
    return svgEl("circle", Object.assign({cx: x, cy: y, r}, st), parent);
  }
  const size = (svg, w, h, wn, hn) => { const W = narrow() ? wn : w, H = narrow() ? hn : h; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = ""; return [W, H]; };

  // ---------- main chart: one row per rule, the year's wealth ----------
  function drawDots() {
    const svg = $("pDots"), box = svg.parentElement, y = S.year, fees = S.fees;
    const rows = ROWS.filter(r => r.shape !== "bar").map(r => Object.assign({}, r, {v: value(r, y, fees), w: fees ? null : worst(r, y)})).filter(r => r.v != null);
    const rowH = narrow() ? 30 : 32, top = 14, nar = narrow();
    const [W] = size(svg, 1100, top + rows.length * rowH + 52, 430, top + rows.length * rowH + 52);
    const left = nar ? 200 : 300, b = {x: left, y: top, w: W - left - 26, h: rows.length * rowH};
    const vals = rows.flatMap(r => [r.v, r.w]).filter(v => v != null), lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * .06;
    const p = axes(svg, b, {xlo: lo - pad, xhi: hi + pad, ylo: 0, yhi: rows.length, yticks: [], xlabel: "Wealth at the end of the year (start = 1)",
                            xfmt: v => v.toFixed(hi - lo < 0.2 ? 2 : hi - lo < 2 ? 2 : 1), xn: nar ? 3 : 7});
    const gm = get("c", y, "geometric-mean floor (GM)");
    svgEl("rect", {x: b.x, y: b.y, width: Math.max(0, p.X(gm) - b.x), height: b.h, fill: "var(--coral-pale)", opacity: .55}, p.data);
    svgEl("line", {x1: p.X(gm), x2: p.X(gm), y1: b.y - 6, y2: b.y + b.h, stroke: "var(--ink)", "stroke-width": 1.6, "stroke-dasharray": "5 4"}, p.g);
    rows.forEach((r, i) => {
      const cy = b.y + (i + .5) * rowH;
      if (i % 2 === 0) svgEl("rect", {x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "var(--sky-wash)", opacity: .7}, svg).parentNode.insertBefore(svg.lastChild, svg.firstChild);
      svgEl("text", {x: left - 12, y: cy + 5, "text-anchor": "end", class: "row-label"}, p.g).textContent = r.name;
      if (r.base && r.shape === "bar") return;
      svgEl("line", {x1: p.X(Math.min(gm, r.v)), x2: p.X(Math.max(gm, r.v)), y1: cy, y2: cy, stroke: r.color, "stroke-width": 1.4, opacity: .45}, p.data);
      if (r.w != null) {
        svgEl("line", {x1: p.X(r.w), x2: p.X(r.v), y1: cy, y2: cy, stroke: r.color, "stroke-width": 2, "stroke-dasharray": "2 3"}, p.data);
        hoverable(marker(p.g, "circle", p.X(r.w), cy, 6.5, r.color, true), box, `<b>${r.name}</b><br>Worst of ${r.part === "b" ? 200 : 50} random forecasts: ${fmt(r.w)}<br>Floor: ${fmt(gm)}`);
      }
      const k = kept(r, y);
      const html = `<b>${r.name}</b><br>${fees ? "After fees" : "Wealth"}: ${fmt(r.v)}` + (r.random ? " (middle of many random forecasts)" : "") +
        `<br>Floor: ${fmt(gm)}` + (k === true ? "<br>Never ended a day below its floor ✓" : "") +
        (fees && !r.base && !r.pop ? `<br><span class="muted">Without fees: ${fmt(get(r.part, y, r.rule))}</span>` : "");
      hoverable(marker(p.g, r.shape, p.X(r.v), cy, 7, r.color, false), box, html);
    });
    svgEl("text", {x: p.X(gm) + 6, y: b.y + 2, class: "dot-label"}, p.g).textContent = "floor";
    const days = D.c.find(e => e.year === y).days;
    $("pNote").textContent = `${y}: ${days} days, ${D.c.find(e => e.year === y).start} to ${D.c.find(e => e.year === y).end}. ` +
      (fees ? "After a 0.1% fee on each sale and purchase. POP plans for the fee; the other rules pay it after the fact. Random forecasts have no fee figure." :
              "No fees. POP appears only with fees, since it is built to plan for them.") + " * The trust dial is TrustDial's own addition.";
  }

  // ---------- year-by-year table ----------
  function drawTable() {
    const fees = S.fees, rows = ROWS.filter(r => YEARS.some(y => value(r, y, fees) != null));
    $("pTable").querySelector("thead").innerHTML = `<tr><th>Rule</th>${YEARS.map(y => `<th class="num">${y}</th>`).join("")}</tr>`;
    $("pTable").querySelector("tbody").innerHTML = rows.map(r => {
      const ok = YEARS.every(y => kept(r, y) === true) ? ' <span title="never ended a day below its floor" style="color:var(--good)">✓</span>' : "";
      const cells = YEARS.map(y => {
        const v = value(r, y, fees), ref = value(ROWS[2], y, fees);
        if (v == null) return `<td class="num muted">–</td>`;
        const rel = Math.log(v / ref), a = Math.min(1, Math.abs(rel) / 0.15);
        const bg = r.rule === "rebalance-equal" ? "transparent" : `color-mix(in srgb, ${rel >= 0 ? "var(--sky)" : "var(--coral)"} ${Math.round(a * 42)}%, transparent)`;
        return `<td class="num" style="background:${bg}">${fmt(v)}</td>`;
      }).join("");
      return `<tr><td><span class="key" style="border-color:${r.color}"></span>${r.name}${ok}</td>${cells}</tr>`;
    }).join("");
  }

  // ---------- forecast skill ----------
  function drawSkill() {
    $("pSkillTable").querySelector("thead").innerHTML = `<tr><th>Year</th><th class="num">Trees, top pick</th><th class="num">Trees, rank corr.</th><th class="num">Momentum, top pick</th><th class="num">Momentum, rank corr.</th></tr>`;
    $("pSkillTable").querySelector("tbody").innerHTML = YEARS.map(y => {
      const a = get("b", y, "RAM + ML ranking", "top_hit"), b = get("b", y, "RAM + ML ranking", "spearman");
      const c = get("b", y, "RAM + momentum-7", "top_hit"), d = get("b", y, "RAM + momentum-7", "spearman");
      return `<tr><td>${y}</td><td class="num">${pct(a)}</td><td class="num">${b.toFixed(3)}</td><td class="num">${pct(c)}</td><td class="num">${d.toFixed(3)}</td></tr>`;
    }).join("") + `<tr><td><i>Chance</i></td><td class="num"><i>12.5%</i></td><td class="num"><i>0</i></td><td class="num"><i>12.5%</i></td><td class="num"><i>0</i></td></tr>`;
  }

  // ---------- perfect forecast, log scale ----------
  function drawPerfect() {
    const svg = $("pPerfectChart"), box = svg.parentElement;
    const [W, H] = size(svg, 560, 400, 420, 360);
    const b = {x: 74, y: 16, w: W - 92, h: H - 68};
    const vals = PERFECT.flatMap(s => YEARS.map(y => get(s.part, y, s.rule, s.key)));
    const lo = Math.floor(Math.log10(Math.min(...vals))), hi = Math.ceil(Math.log10(Math.max(...vals)));
    const p = axes(svg, b, {xlo: -0.5, xhi: 4.5, ylo: lo, yhi: hi, xticks: [0, 1, 2, 3, 4], xfmt: i => YEARS[i],
                            yticks: Array.from({length: hi - lo + 1}, (_, i) => lo + i), yfmt: v => "10" + sup(v), ylabel: "Wealth (start = 1)"});
    const off = [-0.24, -0.12, -0.12, 0.06, 0.2];
    PERFECT.forEach((s, j) => YEARS.forEach((y, i) => {
      const v = get(s.part, y, s.rule, s.key), cx = p.X(i + off[j]), cy = p.Y(Math.log10(v));
      const m = s.shape === "bar" ? svgEl("rect", {x: cx - 10, y: cy - 1.5, width: 20, height: 3, fill: s.color}, p.g) : marker(p.g, s.shape, cx, cy, 6, s.color, false);
      hoverable(m, box, `<b>${s.name}</b><br>${y}: ${big(v)}`);
    }));
    $("pPerfectLegend").innerHTML = PERFECT.map(s => {
      const k = s.shape === "bar" ? `<span class="key" style="border-color:${s.color};width:18px"></span>` :
        `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"></svg>`;
      return `<span data-shape="${s.shape}" data-color="${s.color}">${k}${s.name}</span>`;
    }).join("");
    $("pPerfectLegend").querySelectorAll("span[data-shape]").forEach(sp => {
      const sv = sp.querySelector("svg"); if (sv) marker(sv, sp.dataset.shape, 8, 8, 5.5, sp.dataset.color, false);
    });
  }

  // ---------- headline numbers, computed from the data ----------
  function headline() {
    const promised = [...D.b, ...D.c].filter(e => e.floor_ok !== null || e.worst_ok !== null || e.bound_ok !== null);
    const broken = promised.filter(e => e.floor_ok === false || e.worst_ok === false || e.bound_ok === false).length;
    $("pViol").textContent = String(broken);
    $("pViolText").textContent = `RAM, MOP and POP are proven never to end a day below the floor. Checked every day of ${promised.length} rule-years on real coins, random forecasts included.`;
    const hits = YEARS.map(y => get("b", y, "RAM + ML ranking", "top_hit"));
    $("pSkill").textContent = pct(Math.min(...hits), 0) + "–" + pct(Math.max(...hits), 0);
    $("pSkillText").textContent = "How often the boosted trees' top coin was the day's best, by year. A blind guess gets 12.5%.";
    const loss = YEARS.map(y => 1 - get("c", y, "MOP + ML", "after_fees") / get("c", y, "MOP + ML"));
    $("pFees").textContent = pct(Math.min(...loss), 0) + "–" + pct(Math.max(...loss), 0);
    $("pFeesText").textContent = "Of a year's wealth, for MOP with the boosted trees, at a 0.1% fee per trade: it moves 10–19% of its money every day.";
    const opt = get("c", "2024", "MOP + perfect (oracle)");
    $("pPerfect").textContent = big(opt);
    $("pPerfectText").textContent = `What MOP would have made of 1 in 2024 had it known each next day's prices. With the real forecasts: ${fmt(get("c", "2024", "MOP + ML"))}.`;
  }

  // ---------- portfolio playground (Pyodide, started on request) ----------
  const META = document.querySelector('meta[name="trustdial-pyodide"]');
  const PYODIDE = new URLSearchParams(location.search).get("pyodide") || (META && META.content) || "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";
  const PACKED = !!(META && META.dataset.packed === "1" && !new URLSearchParams(location.search).get("pyodide"));
  const PP = {q: 50, fee: 0, seed: 1};
  const LINES = {"Buy and hold": {color: "var(--twap)", dash: "2 4", width: 2}, "Rebalance equally": {color: "var(--resv)", dash: "14 5", width: 2},
                 "RAM": {color: "var(--profile)", dash: "", width: 2.6}, "MOP": {color: "var(--dial)", dash: "8 4", width: 2.6}};
  let api = null, busy = false, again = false;

  function packFetch() {   // see examples/build_preview.py and playground.js: the preview stores archives and .py files as text
    if (!PACKED || window.__tdPacked) return;
    window.__tdPacked = true;
    const plain = window.fetch.bind(window);
    window.fetch = async (u, opts) => {
      const url = String(u && u.url ? u.url : u);
      if (/\.(zip|whl)$/.test(url)) {
        const r = await plain(url + ".b64.txt");
        if (!r.ok) return r;
        const bin = atob((await r.text()).replace(/\s+/g, "")), bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new Response(bytes, {status: 200, headers: {"Content-Type": "application/octet-stream"}});
      }
      if (/\.py$/.test(url)) return plain(url + ".txt", opts);
      return plain(u, opts);
    };
  }
  const status = (t, err) => { $("ppStatus").textContent = t; $("ppStatus").classList.toggle("err", !!err);
    if (!api && t) $("ppIdle").querySelector("p").textContent = t; };
  const pOf = () => PP.q / 100;
  function qLabel() {
    const p = pOf();
    $("ppQv").textContent = "p = " + p.toFixed(2);
    $("ppQhint").textContent = p > 0.5 ? `Exactly right on ${Math.round((2 * p - 1) * 100)}% of days, a random order on the rest.` :
      p < 0.5 ? `Exactly backwards on ${Math.round((1 - 2 * p) * 100)}% of days, a random order on the rest.` : "A random order every day: no skill at all.";
  }

  async function start() {
    if (api) return;
    $("ppStart").disabled = $("ppStart2").disabled = true;
    $("ppIdle").querySelector("p").textContent = "Starting… this takes 10 to 30 seconds the first time.";
    try {
      packFetch();
      status("Downloading Python (Pyodide) into your browser…");
      if (!window.loadPyodide) await new Promise((ok, bad) => { const sc = document.createElement("script"); sc.src = PYODIDE + "pyodide.js"; sc.onload = ok;
        sc.onerror = () => bad(new Error("could not load Pyodide from " + PYODIDE)); document.head.appendChild(sc); });
      status("Starting Python…");
      const py = await loadPyodide({indexURL: PYODIDE});
      status("Loading numpy…");
      await py.loadPackage("numpy");
      status("Loading TrustDial…");
      const files = (await (await fetch("py/trustdial/FILES.txt")).text()).split(/\s+/).filter(Boolean);
      py.FS.mkdirTree("/home/pyodide/trustdial");
      for (const f of files) py.FS.writeFile("/home/pyodide/trustdial/" + f, await (await fetch("py/trustdial/" + f)).text());
      py.FS.writeFile("/home/pyodide/portfolio_playground.py", await (await fetch("py/portfolio_playground.py")).text());
      py.FS.writeFile("/home/pyodide/portfolio_market.json", await (await fetch("data/portfolio_market.json")).text());
      py.runPython(`import sys, json\nsys.path.insert(0, "/home/pyodide")\nimport portfolio_playground as _pp\n_pp.load_market("/home/pyodide/portfolio_market.json")\ndef _pp_api(**kw):\n    return json.dumps(_pp.simulate(**kw))`);
      api = py.globals.get("_pp_api");
      $("ppStartBox").hidden = true; $("ppControls").hidden = false; $("ppIdle").hidden = true; $("ppChart").hidden = false;
      run();
    } catch (e) {
      $("ppStart").disabled = $("ppStart2").disabled = false;
      $("ppIdle").querySelector("p").textContent = "Python could not start. Try reloading the page.";
      status("Could not start Python: " + e.message + ". Try reloading the page.", true);
    }
  }

  function run() {
    if (!api) return;
    if (busy) { again = true; return; }
    busy = true; status("Simulating a year and running the rules…");
    setTimeout(() => {
      try {
        const R = JSON.parse(api.callKwargs({seed: PP.seed, p: pOf(), fee: PP.fee}));
        drawPlay(R); status("");
      } catch (e) { status("Something went wrong: " + e.message, true); }
      busy = false;
      if (again) { again = false; run(); }
    }, 30);
  }

  function drawPlay(R) {
    const svg = $("ppChart"), box = svg.parentElement;
    const [W, H] = size(svg, 760, 420, 420, 340);
    const b = {x: 64, y: 14, w: W - 86, h: H - 62};
    const all = [R.gm, ...Object.values(R.paths)].flat().map(Math.log10);
    const lo = Math.min(...all) - 0.03, hi = Math.max(...all) + 0.03;
    // ticks at 1-2-5 steps (0.5, 1, 2, 5, 10, ...), or at powers of ten when the range is wide
    let yt = [];
    for (let e = Math.floor(lo) - 1; e <= Math.ceil(hi); e++) for (const m of (hi - lo > 2.5 ? [1] : [1, 2, 5])) {
      const v = e + Math.log10(m); if (v >= lo && v <= hi) yt.push(v);
    }
    if (yt.length < 3) yt = [];  // a very narrow range: plain decimal ticks
    if (!yt.length) { const st = (10 ** hi - 10 ** lo) / 4; for (let i = 0; i <= 4; i++) yt.push(Math.log10(10 ** lo + st * i)); }
    const yfmt = v => { const x = 10 ** v; return x >= 999 ? "10" + sup(Math.round(v)) : x >= 10 ? x.toFixed(0) : x >= 1 ? +x.toFixed(2) + "" : x.toFixed(2); };
    const p = axes(svg, b, {xlo: 1, xhi: 365, ylo: lo, yhi: hi, yticks: yt, yfmt, xticks: [1, 91, 182, 274, 365],
                            xfmt: d => ({1: "Day 1", 91: "Apr", 182: "Jul", 274: "Oct", 365: "Dec"})[d], ylabel: "Wealth (log scale)"});
    const lg = R.gm.map(Math.log10);
    const below = `M${p.X(R.days[0])},${p.Y(lg[0])}` + R.days.map((d, i) => `L${p.X(d).toFixed(1)},${p.Y(lg[i]).toFixed(1)}`).join("") +
      `L${p.X(365)},${b.y + b.h}L${p.X(1)},${b.y + b.h}Z`;
    svgEl("path", {d: below, fill: "var(--coral-pale)", opacity: .6}, p.data);
    line(p, R.days, lg, {color: "var(--ink)", dash: "5 4", width: 1.8});
    const names = Object.keys(R.paths);
    for (const n of names) {
      const st = n === "POP" ? {color: "var(--adapo)", dash: "", width: 2.6} : LINES[n];
      const el = line(p, R.days, R.paths[n].map(Math.log10), st);
      hoverable(el, box, `<b>${n}</b><br>End of year: ${fmt(R.final[n])}`);
    }
    $("ppLegend").innerHTML = names.map(n => { const st = LINES[n];
      return `<span><span class="key${st.dash.startsWith("2") ? " dotted" : st.dash ? " dashed" : ""}" style="border-color:${st.color}"></span>${n}</span>`; }).join("") +
      `<span><span class="key dashed" style="border-color:var(--ink)"></span>Floor</span>`;
    const rows = [...names].sort((a, b2) => R.final[b2] - R.final[a]);
    const desc = {"RAM": "Zhang, Zhao and Zomaya (2025): ranks the coins", "MOP": "Same authors (2026): uses the forecast gains",
                  "Buy and hold": "1/8 in each coin, never trades", "Rebalance equally": "back to 1/8 each, every day"};
    $("ppResults").innerHTML = rows.map(n => {
      const k = R.floor_ok[n];
      const mark = k === undefined ? "" : k ? ` <span style="color:var(--good)" title="never below the floor">✓ never below the floor</span>` :
        ` <span style="color:var(--bad)">went below the floor</span>`;
      return `<div class="result"><span class="key${LINES[n].dash.startsWith("2") ? " dotted" : LINES[n].dash ? " dashed" : ""}" style="border-color:${LINES[n].color}"></span>
        <div><div class="name">${n}${mark}</div><div class="desc">${desc[n]}</div></div><div class="pct">${fmt(R.final[n])}</div></div>`;
    }).join("") + `<div class="result"><span class="key dashed" style="border-color:var(--ink)"></span><div><div class="name">The floor</div>
      <div class="desc">geometric mean of the eight coins' growth</div></div><div class="pct">${fmt(R.gm_final)}</div></div>`;
    const fee = PP.fee ? ` With a ${(PP.fee * 100).toFixed(1)}% fee, RAM and MOP pay it after the fact and have no promise to keep; the check shows whether they still stayed above the floor.` : "";
    $("ppNote").textContent = `This simulated year: the forecast's top coin was the day's best on ${pct(R.top_hit, 0)} of days (a blind guess: 12.5%); rank correlation ${R.spearman.toFixed(2)}. ` +
      `The best single coin grew ×${fmt(R.best_coin)}. Picking the best coin every day would give ${big(R.opt)}; with a perfect forecast MOP is proven to make at least ${big(R.mop_perfect_bound)}.` + fee;
  }

  function wirePlay() {
    $("ppStart").addEventListener("click", start);
    $("ppStart2").addEventListener("click", start);
    $("ppQ").addEventListener("input", () => { PP.q = +$("ppQ").value; qLabel(); run(); });
    $("ppFee").addEventListener("click", e => { const bt = e.target.closest("button"); if (!bt) return; PP.fee = +bt.dataset.v;
      $("ppFee").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === bt))); run(); });
    $("ppNew").addEventListener("click", () => { PP.seed += 1; $("ppSeed").textContent = "Year no. " + PP.seed; run(); });
    $("ppSeed").textContent = "Year no. " + PP.seed;
    qLabel();
  }

  // ---------- controls ----------
  async function boot() {
    wirePlay();
    try { D = await (await fetch("data/results_portfolio.json")).json(); }
    catch (e) { $("pNote").textContent = "Could not load the portfolio results: " + e.message; return; }
    $("pYear").innerHTML = YEARS.map(y => `<button type="button" data-v="${y}" aria-pressed="${y === S.year}">${y}</button>`).join("");
    $("pYear").addEventListener("click", e => { const bt = e.target.closest("button"); if (!bt) return; S.year = bt.dataset.v;
      $("pYear").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === bt))); drawDots(); });
    $("pFee").addEventListener("click", e => { const bt = e.target.closest("button"); if (!bt) return; S.fees = bt.dataset.v === "1";
      $("pFee").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === bt))); drawDots(); drawTable(); });
    headline(); drawDots(); drawTable(); drawSkill(); drawPerfect();
    let wasNarrow = narrow();
    window.addEventListener("resize", () => { if (narrow() !== wasNarrow) { wasNarrow = narrow(); drawDots(); drawPerfect(); } });
    window.__portfolio = {S, D, PP};
  }
  boot();
})();
