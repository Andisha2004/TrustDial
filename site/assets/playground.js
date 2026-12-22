// TrustDial website, Playground: runs site/py/playground.py and the trustdial package in the browser with Pyodide.
"use strict";
(function () {
  // Where Pyodide comes from: ?pyodide=<url> for tests, else a <meta name="trustdial-pyodide"> tag (used by the private
  // preview, which may only fetch its own files), else the jsDelivr CDN. data-packed="1" means the two zip-type files
  // (Python's standard library and the numpy wheel) are stored as base64 text, for hosts that refuse binary archives.
  const META = document.querySelector('meta[name="trustdial-pyodide"]');
  const PYODIDE = new URLSearchParams(location.search).get("pyodide") || (META && META.content) || "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";
  const PACKED = !!(META && META.dataset.packed === "1" && !new URLSearchParams(location.search).get("pyodide"));
  const {svgEl, axes, line, area, label} = window.TDChart;
  const $ = id => document.getElementById(id);
  const RULES = [
    {name: "Sun et al.", color: "var(--dial)", dash: "8 5", width: 2.4, forecast: true, desc: "uses the forecast, as far as the trust dial allows (2021)"},
    {name: "PROFILE", color: "var(--profile)", dash: "", width: 3.2, forecast: true, desc: "near-perfect if the forecast is close, safe otherwise (2024)"},
    {name: "ADA-PO", color: "var(--adapo)", dash: "10 4 2 4", width: 2.4, forecast: true, desc: "uses the forecast and adjusts as prices arrive (2024)"},
    {name: "One-way threshold", color: "var(--ignore)", dash: "2 4", width: 2.2, forecast: false, desc: "ignores the forecast, sells a bit at each new high"},
    {name: "Reservation price", color: "var(--resv)", dash: "14 5", width: 2.2, forecast: false, desc: "sells everything once the price reaches √(L × U)"},
    {name: "Sell evenly", color: "var(--twap)", dash: "", width: 1.8, forecast: false, desc: "sells the same amount at every price"},
    {name: "Follow the forecast", color: "var(--follow)", dash: "", width: 1.6, forecast: true, desc: "sells everything once the price reaches the forecast"},
  ];
  const DEFAULT_ON = new Set(["Sun et al.", "PROFILE", "ADA-PO", "One-way threshold", "Follow the forecast"]);
  const S = {kind: "rise-crash", mood: "typical", walkSeed: 0, weekSeed: 1, on: new Set(DEFAULT_ON), week: null, weeks: null,
             real: {}, realIndex: {BTCUSDT: 19, ETHUSDT: 19}};
  let py = null;
  let api = null, busy = false, pending = false, ratioTimer = null, needWeek = false;

  const fmt = (x, d = 3) => !isFinite(x) ? "–" : Math.abs(x) >= 1000 ? x.toFixed(0) : Math.abs(x) >= 100 ? x.toFixed(1) : x.toFixed(d);
  const pctOf = r => (100 / r).toFixed(1) + "%";
  const narrow = () => window.innerWidth < 640;  // phones get narrower drawings so chart text stays readable
  const crypto = () => S.kind === "btc" || S.kind === "eth";            // simulated look-alike weeks
  const real = () => S.kind === "btc-real" || S.kind === "eth-real";     // real weeks from the credited extract
  const weekMode = () => crypto() || real();
  const realAsset = () => (S.kind === "btc-real" ? "BTCUSDT" : "ETHUSDT");
  const realPath = a => `/home/pyodide/real_${a}.json`;
  const call = (fn, kw) => JSON.parse(api.callKwargs(fn, kw));
  const setStatus = (t, err) => {
    $("status").textContent = t; $("status").classList.toggle("err", !!err);
    if (!api || err) { $("bootText").textContent = t; $("boot").classList.toggle("err", !!err); $("boot").hidden = false; }
  };
  // Until Python is ready, every chart box says so instead of standing empty.
  function placeholders(text) {
    for (const id of ["pathChart", "curveChart", "ratioChart"]) {
      const svg = $(id), [, , w, h] = svg.getAttribute("viewBox").split(" ").map(Number);
      svg.innerHTML = ""; svgEl("text", {x: w / 2, y: h / 2, "text-anchor": "middle", class: "wait-text"}, svg).textContent = text;
    }
    $("table").querySelector("tbody").innerHTML = `<tr><td colspan="5" class="wait-text">${text}</td></tr>`;
  }

  // ---------- controls ----------
  function range() {
    if (weekMode() && S.week) return {L: S.week.L, U: S.week.U};
    const L = parseFloat($("L").value), U = parseFloat($("U").value);
    return L > 0 && U > L ? {L, U} : null;
  }
  const logPos = (r, v) => r.L * Math.pow(r.U / r.L, v / 1000);
  const posOf = (r, x) => Math.round(1000 * Math.log(x / r.L) / Math.log(r.U / r.L));

  function readState() {
    const r = range(); if (!r) return null;
    const s = {L: r.L, U: r.U, P: logPos(r, +$("P").value), lam: +$("lam").value / 1000, tol: +$("tol").value / 100,
               crash: $("crash").checked, crash_tail: +$("crashTail").value, rules: [...S.on]};
    if (real()) Object.assign(s, {kind: "real", path: realPath(realAsset()), index: S.realIndex[realAsset()]});
    else if (crypto()) { if (!S.weeks) return s; Object.assign(s, {kind: "crypto", seed: S.weekSeed, sigma: S.weeks.assets[S.kind === "btc" ? "BTCUSDT" : "ETHUSDT"].sigma_5min[S.mood]}); }
    else Object.assign(s, {kind: S.kind, peak: logPos(r, +$("peak").value), seed: S.walkSeed});
    $("Pv").textContent = fmt(s.P, 2); $("lamv").textContent = s.lam.toFixed(3); $("tolv").textContent = "±" + Math.round(s.tol * 100) + "%";
    if (!weekMode()) $("peakv").textContent = fmt(s.peak, 2);
    return s;
  }

  function showKind() {
    document.querySelectorAll("#kind button").forEach(b => b.setAttribute("aria-pressed", b.dataset.kind === S.kind));
    document.querySelectorAll("#mood button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mood === S.mood));
    $("madeUp").hidden = weekMode(); $("cryptoBox").hidden = !weekMode(); $("seedRow").hidden = S.kind !== "random";
    $("mood").hidden = !crypto(); $("reseedWeek").hidden = !crypto(); $("realWrap").hidden = !real(); $("credit").hidden = !real();
    // The worst-case path already ends in a crash to L, so its crash controls are hidden rather than greyed out.
    const wc = S.kind === "rise-crash";
    $("crash").parentElement.hidden = wc; $("crashTailRow").hidden = wc;
    $("crashHint").textContent = wc ? "The worst-case path always ends in a crash to L, so there is nothing to add here. Pick another price path to add a crash." :
      $("crash").checked ? "" : "Tick the box to add the crash; choosing what crashes ticks it for you.";
    $("kindHint").textContent = {
      "rise-crash": "Worst case: the price climbs from the lowest price to the true top, then crashes back down. It is the hardest week for every rule, the one their guarantees are built for.",
      "random": "Random walk: prices that wander up and down at random between the lowest price and the true top. An easier, more ordinary week.",
      "btc-real": "A real Bitcoin week from 2021 to 2025 (Binance Vision data). Its range and forecast are set exactly as in our benchmark: the past four weeks' range, and last week's high.",
      "eth-real": "A real Ethereum week from 2021 to 2025 (Binance Vision data). Its range and forecast are set exactly as in our benchmark: the past four weeks' range, and last week's high.",
      "btc": "A made-up week that swings as much as a real Bitcoin week. Press \"New simulated week\" for another one.",
      "eth": "A made-up week that swings as much as a real Ethereum week. Press \"New simulated week\" for another one.",
    }[S.kind];
  }

  async function loadReal(resetForecast) {
    const a = realAsset();
    if (!S.real[a]) {
      setStatus("Loading real weeks…");
      const text = await (await fetch(`data/real_weeks/${a}.json`)).text();
      py.FS.writeFile(realPath(a), text);
      S.real[a] = JSON.parse(text);
    }
    const d = S.real[a];
    $("realWeek").innerHTML = d.weeks.map((w, i) => `<option value="${i}">${w.start}</option>`).join("");
    $("realWeek").value = S.realIndex[a];
    const w = d.weeks[S.realIndex[a]], lo = Math.min(...w.close), hi = Math.max(...w.close);
    S.week = {L: w.L, U: w.U, forecast: w.forecast};
    $("cryptoInfo").innerHTML = `<b>${d.name}, week starting ${w.start}</b> (5-minute closes, in USDT, a dollar stablecoin).<br>` +
      `Range from the past four weeks, widened by 10%: <b>${fmt(w.L, 2)}</b> to <b>${fmt(w.U, 2)}</b> (θ = ${fmt(w.U / w.L, 2)}).<br>` +
      `Last week's high: <b>${fmt(w.forecast, 2)}</b>. This week's prices: ${fmt(lo, 2)} to ${fmt(hi, 2)}` +
      (w.L <= lo && hi <= w.U ? "." : ", so <b>outside the range</b>, as happens in some real weeks.");
    if (resetForecast) $("P").value = posOf(S.week, w.forecast);
  }

  function loadWeek(resetForecast) {
    if (real()) return loadReal(resetForecast);
    const a = S.weeks.assets[S.kind === "btc" ? "BTCUSDT" : "ETHUSDT"];
    S.week = call("week_info", {sigma: a.sigma_5min[S.mood], seed: S.weekSeed});
    const w = S.week;
    $("cryptoInfo").innerHTML = `<b>${a.name}-like, ${S.mood} week</b> (5-minute volatility ${(a.sigma_5min[S.mood] * 100).toFixed(2)}%).<br>` +
      `Range from the past four weeks, widened by 10%: <b>${fmt(w.L, 2)}</b> to <b>${fmt(w.U, 2)}</b> (θ = ${fmt(w.U / w.L, 2)}).<br>` +
      `Last week's high: <b>${fmt(w.forecast, 2)}</b>. This week's prices: ${fmt(w.low, 2)} to ${fmt(w.high, 2)}` +
      (w.in_range ? "." : ", so <b>outside the range</b>, as happens in some real weeks.");
    if (resetForecast) $("P").value = posOf(w, w.forecast);
  }

  // ---------- drawing ----------
  const on = () => RULES.filter(r => S.on.has(r.name));
  function drawLegend() {
    $("legend").innerHTML = on().map(r => `<span><span class="key ${r.dash ? (r.dash.startsWith("2 ") ? "dotted" : "dashed") : ""}" style="border-color:${r.color}"></span>${r.name}</span>`).join("");
  }

  function drawPath(sim, s) {
    const svg = $("pathChart"); svg.innerHTML = "";
    const W = narrow() ? 380 : 760; svg.setAttribute("viewBox", `0 0 ${W} 400`);
    const n = sim.steps, days = weekMode(), tx = sim.t.map(t => days ? t / 288 : t);
    const lo = Math.min(sim.L, ...sim.prices), hi = Math.max(sim.U, ...sim.prices);
    const top = axes(svg, {x: 66, y: 12, w: W - 90, h: 180}, {xlo: 0, xhi: days ? n / 288 : n - 1, ylo: lo, yhi: hi, ylabel: "Price", xticks: [], yn: 4,
                                                           yfmt: v => +v.toPrecision(4)});
    svgEl("rect", {x: top.box.x, y: top.Y(sim.U), width: top.box.w, height: Math.max(0, top.Y(sim.L) - top.Y(sim.U)), class: "band"}, top.data);
    area(top, tx, sim.prices, "var(--sky)", 0.25);
    line(top, tx, sim.prices, {color: "var(--sky-deep)", width: 2});
    const yP = top.Y(s.P);
    svgEl("line", {x1: top.box.x, x2: top.box.x + top.box.w, y1: yP, y2: yP, stroke: "var(--coral)", "stroke-dasharray": "6 5", "stroke-width": 1.6}, top.data);
    label(top, top.box.x + top.box.w - 84, yP - 6, "forecast P", {fill: "var(--coral)", "font-style": "italic"});
    const bot = axes(svg, {x: 66, y: 222, w: W - 90, h: 130}, {xlo: 0, xhi: days ? n / 288 : n - 1, ylo: 0, yhi: 1, ylabel: "Sold", yticks: [0, 0.5, 1],
      yfmt: v => (v * 100) + "%", xlabel: days ? "Day of the week" : "Time step", xticks: days ? (narrow() ? [0, 2, 4, 6] : [0, 1, 2, 3, 4, 5, 6, 7]) : null, xn: narrow() ? 3 : 6});
    for (const r of on()) if (sim.rules[r.name]) line(bot, tx, sim.rules[r.name].cum_sold, r);
  }

  function drawTable(sim) {
    const g = sim.guarantees, rows = on().filter(r => sim.rules[r.name]);
    const best = Math.min(...rows.map(r => sim.rules[r.name].ratio));
    $("table").querySelector("tbody").innerHTML = rows.map(r => {
      const x = sim.rules[r.name], top = x.ratio <= best * (1 + 1e-9);
      let promise = fmt(g.promise[r.name]);
      if (r.name === "PROFILE") promise += ` (${fmt(g.profile_best)} near P)`;
      if (r.name === "Sun et al.") promise += ` (${fmt(g.sun_consistency)} if exact)`;
      return `<tr><td><span class="key ${r.dash ? (r.dash.startsWith("2 ") ? "dotted" : "dashed") : ""}" style="border-color:${r.color};margin-right:8px"></span>${r.name}` +
        `<div class="small muted">${r.desc}</div></td><td>${r.forecast ? "yes" : "no"}</td><td class="num">${promise}</td>` +
        `<td class="num${top ? " best" : ""}">${pctOf(x.ratio)}${top ? " ★" : ""}</td><td class="num">${fmt(x.ratio)}</td></tr>`;
    }).join("");
    $("promiseNote").textContent = `This range is ${fmt(g.theta, 2)} times wide (highest ÷ lowest price, θ). At trust dial ${(+$("lam").value / 1000).toFixed(2)}, Sun et al., PROFILE and ADA-PO promise a ratio of at most ${fmt(g.robustness)}, at least ${Math.round(100 / g.robustness)}% of the best price, however wrong the forecast. ` +
      `Best price this week: ${fmt(sim.best, 2)}; last price: ${fmt(sim.last, 2)}.` + (sim.in_range ? "" : " Some prices this week fall outside the known range, so the promises need not hold.");
  }

  function drawCurves(sc, s) {
    const svg = $("curveChart"); svg.innerHTML = "";
    const W = narrow() ? 360 : 440; svg.setAttribute("viewBox", `0 0 ${W} 320`);
    const p = axes(svg, {x: 60, y: 14, w: W - 80, h: 240}, {xlo: Math.log(s.L), xhi: Math.log(s.U), ylo: 0, yhi: 1, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => (v * 100) + "%",
      xticks: logTicks(s.L, s.U).map(Math.log), xfmt: v => +Math.exp(v).toPrecision(3), xlabel: "Price level (log scale)", ylabel: "Share sold"});
    const lx = sc.levels.map(Math.log);
    for (const r of on()) if (sc.curves[r.name]) line(p, lx, sc.curves[r.name], r);
    const xP = p.X(Math.log(s.P));
    svgEl("line", {x1: xP, x2: xP, y1: p.box.y, y2: p.box.y + p.box.h, stroke: "var(--coral)", "stroke-dasharray": "5 4"}, p.data);
    label(p, Math.min(xP + 5, p.box.x + p.box.w - 16), p.box.y + 14, "P", {fill: "var(--coral)", "font-style": "italic"});
  }

  function drawRatio(rv, s) {
    const svg = $("ratioChart"); svg.innerHTML = "";
    const W = narrow() ? 360 : 440; svg.setAttribute("viewBox", `0 0 ${W} 320`);
    const names = on().filter(r => rv.ratios[r.name]);
    // Follow-the-forecast can reach θ and squash the other lines; if so, cap the axis and say so on the chart.
    const peakOf = r => Math.max(...rv.ratios[r.name]);
    const others = names.filter(r => r.name !== "Follow the forecast");
    const ff = names.find(r => r.name === "Follow the forecast");
    let top = Math.max(1.05, ...names.map(peakOf)), capped = false;
    if (ff && others.length) { const o = Math.max(1.05, ...others.map(peakOf)); if (peakOf(ff) > 2 * o) { top = o * 1.25; capped = true; } }
    const p = axes(svg, {x: 60, y: 14, w: W - 80, h: 240}, {xlo: Math.log(s.L), xhi: Math.log(s.U), ylo: 1, yhi: top * 1.06, yn: 4, yfmt: v => +v.toPrecision(3),
      xticks: logTicks(s.L, s.U).map(Math.log), xfmt: v => +Math.exp(v).toPrecision(3), xlabel: "Where the peak lands (log scale)", ylabel: "Worst-case ratio"});
    const g = rv.guarantees, bp = g.profile_breakpoints, pr = g.profile_ratios;
    if (bp.length > 2) { const i = pr.indexOf(Math.min(...pr));
      svgEl("rect", {x: p.X(Math.log(bp[i])), y: p.box.y, width: p.X(Math.log(bp[i + 1])) - p.X(Math.log(bp[i])), height: p.box.h, class: "band"}, p.data); }
    const lp = rv.peaks.map(Math.log);
    for (const r of names) line(p, lp, rv.ratios[r.name], r);
    if (capped) label(p, p.box.x + 8, p.box.y + 14, `follow the forecast reaches ${fmt(peakOf(ff), 1)}, above this chart`, {fill: "var(--muted)", "font-style": "italic", "font-size": 13});
    const xP = p.X(Math.log(s.P));
    svgEl("line", {x1: xP, x2: xP, y1: p.box.y, y2: p.box.y + p.box.h, stroke: "var(--coral)", "stroke-dasharray": "5 4"}, p.data);
    label(p, Math.min(xP + 5, p.box.x + p.box.w - 16), p.box.y + 14, "P", {fill: "var(--coral)", "font-style": "italic"});
  }

  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    if (out.length >= 3) return out;
    const k = 4, r = []; for (let i = 0; i <= k; i++) r.push(+(lo * Math.pow(hi / lo, i / k)).toPrecision(3)); return r;
  }

  // ---------- updates ----------
  function update() {
    const s = readState();             // slider labels follow the sliders even while Python is still starting
    if (!api) return;
    if (busy) { pending = true; return; }
    if (!s) { setStatus("Need 0 < L < U.", true); return; }
    busy = true;
    requestAnimationFrame(() => {
      try {
        const sim = call("simulate", s);
        const sc = call("selling_curves", {L: sim.L, U: sim.U, P: sim.P, lam: s.lam, tol: s.tol, rules: s.rules});
        drawLegend(); drawPath(sim, s); drawTable(sim); drawCurves(sc, {L: sim.L, U: sim.U, P: sim.P});
        window.__last = {sim, sc};
        setStatus("Ready.");
      } catch (e) { setStatus("Error: " + String(e.message).split("\n").slice(-2).join(" "), true); }
      busy = false; if (pending) { pending = false; update(); }
    });
  }
  function updateRatio() {
    readState();
    if (!api) return;
    clearTimeout(ratioTimer);
    ratioTimer = setTimeout(() => {
      const s = readState(); if (!s) return;
      $("ratioChart").classList.add("busy"); setStatus("Computing worst cases…");
      setTimeout(() => {
        try { const rv = call("ratio_vs_peak", {L: s.L, U: s.U, P: s.P, lam: s.lam, tol: s.tol, rules: s.rules}); drawRatio(rv, s); window.__ratio = rv; setStatus("Ready."); }
        catch (e) { setStatus("Error: " + String(e.message).split("\n").slice(-2).join(" "), true); }
        $("ratioChart").classList.remove("busy");
      }, 20);
    }, 60);
  }
  const both = () => { update(); updateRatio(); };

  function wire() {
    $("ruleChips").innerHTML = RULES.map((r, i) => `<label class="chip"><input type="checkbox" data-rule="${i}" ${S.on.has(r.name) ? "checked" : ""}>` +
      `<span class="key ${r.dash ? (r.dash.startsWith("2 ") ? "dotted" : "dashed") : ""}" style="border-color:${r.color}"></span><span>${r.name}</span></label>`).join("");
    document.querySelectorAll("#ruleChips input").forEach(c => c.addEventListener("change", () => {
      const r = RULES[+c.dataset.rule].name;
      if (c.checked) S.on.add(r); else if (S.on.size > 1) S.on.delete(r); else c.checked = true;
      both();
    }));
    for (const id of ["P", "peak", "lam", "tol"]) { $(id).addEventListener("input", update); $(id).addEventListener("change", updateRatio); }
    for (const id of ["L", "U"]) $(id).addEventListener("change", both);
    $("crash").addEventListener("change", () => { showKind(); update(); });
    $("crashTail").addEventListener("change", () => { $("crash").checked = true; showKind(); update(); });
    document.querySelectorAll("#kind button").forEach(b => b.addEventListener("click", async () => {
      const was = weekMode(); S.kind = b.dataset.kind; S.week = null; showKind();
      if (!weekMode() && was) $("P").value = 916;
      if (!api) { needWeek = weekMode(); readState(); $("cryptoInfo").textContent = "This week loads as soon as Python is ready."; return; }
      try { if (weekMode()) await loadWeek(true); }
      catch (e) { setStatus("Could not load the week: " + e.message, true); return; }
      both();
    }));
    $("realWeek").addEventListener("change", async () => { S.realIndex[realAsset()] = +$("realWeek").value; if (api) { await loadReal(true); both(); } });
    document.querySelectorAll("#mood button").forEach(b => b.addEventListener("click", () => { S.mood = b.dataset.mood; showKind(); if (api) { loadWeek(true); both(); } }));
    $("reseedWeek").addEventListener("click", () => { S.weekSeed += 1; if (api) { loadWeek(true); both(); } });
    $("useLastHigh").addEventListener("click", () => { if (!S.week) return; $("P").value = posOf(S.week, S.week.forecast); both(); });
    $("reseedWalk").addEventListener("click", () => { S.walkSeed += 1; update(); });
    $("presetPaper").addEventListener("click", () => { $("L").value = 1; $("U").value = 100; $("P").value = 916; $("peak").value = 900; $("lam").value = 990; both(); });
    $("presetNarrow").addEventListener("click", () => { $("L").value = 100; $("U").value = 150; $("P").value = 700; $("peak").value = 600; $("lam").value = 500; both(); });
  }

  // Packed mode (see examples/build_preview.py): the host refuses .zip, .whl and .py files, so the preview stores them
  // as <name>.b64.txt (archives, base64) and <name>.txt (Python sources). This wraps fetch so that Pyodide and the
  // loader below get the original bytes back, unchanged.
  if (PACKED) {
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

  async function boot() {
    showKind(); wire(); readState(); placeholders("Waiting for Python to start…");
    try {
      S.weeks = await (await fetch("data/crypto_weeks.json")).json();
      setStatus("Downloading Python (Pyodide) into your browser…");
      await new Promise((ok, bad) => { const sc = document.createElement("script"); sc.src = PYODIDE + "pyodide.js"; sc.onload = ok;
        sc.onerror = () => bad(new Error("could not load Pyodide from " + PYODIDE)); document.head.appendChild(sc); });
      setStatus("Starting Python…");
      py = await loadPyodide({indexURL: PYODIDE});
      setStatus("Loading numpy…");
      await py.loadPackage("numpy");
      setStatus("Loading TrustDial…");
      const files = (await (await fetch("py/trustdial/FILES.txt")).text()).split(/\s+/).filter(Boolean);
      py.FS.mkdirTree("/home/pyodide/trustdial");
      for (const f of files) py.FS.writeFile("/home/pyodide/trustdial/" + f, await (await fetch("py/trustdial/" + f)).text());
      py.FS.writeFile("/home/pyodide/playground.py", await (await fetch("py/playground.py")).text());
      py.runPython(`import sys, json\nsys.path.insert(0, "/home/pyodide")\nimport playground\ndef _api(fn, **kw):\n    return json.dumps(getattr(playground, fn)(**kw))`);
      api = py.globals.get("_api");
      $("boot").hidden = true;
      if (needWeek && weekMode()) await loadWeek(true);
      both();
      let wasNarrow = narrow();
      window.addEventListener("resize", () => { if (narrow() !== wasNarrow) { wasNarrow = narrow(); both(); } });
    } catch (e) {
      const why = location.protocol === "file:" ? " Open this page through a web server, not as a file." : " Try reloading the page.";
      setStatus("Could not start Python: " + e.message + "." + why, true);
      placeholders("Python could not start, so nothing can be computed. See the message above.");
    }
  }
  boot();
})();
