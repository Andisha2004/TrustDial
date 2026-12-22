// TrustDial website, Home page: the interactive example and the headline findings.
// All numbers come from site/data/*.json, written by examples/build_site.py with the TrustDial library.
"use strict";
(function () {
  const $ = id => document.getElementById(id);
  const {svgEl, axes, line} = window.TDChart;
  const RULES = [
    {key: "follow", name: "Follow the forecast", desc: "Waits for $150k, then sells everything.", color: "var(--follow)", width: 2, dash: "", css: ""},
    {key: "ignore", name: "Ignore the forecast", desc: "Sells a bit more at every new high, and never looks at the forecast.", color: "var(--ignore)", width: 2.2, dash: "2 4", css: "dotted"},
    {key: "dial", name: "Trust dial", desc: "Sun et al.'s rule: uses the forecast, keeps a safety net.", color: "var(--dial)", width: 3, dash: "8 4", css: "dashed"},
  ];
  const pct = r => 100 / r;
  const fmtPct = r => Math.round(pct(r)) + "%";
  const money = v => "$" + (Math.round(v * 10) / 10) + "k";
  let ex = null;
  // Narrow screens get a narrower drawing, so the chart text stays readable instead of shrinking.
  const narrow = () => window.innerWidth < 640;
  const W = () => (narrow() ? 380 : 640);
  const XT = () => (narrow() ? [50, 100, 150, 200] : [50, 75, 100, 125, 150, 175, 200]);

  function state() {
    const i = +$("peak").value, j = +$("lam").value;
    return {i, j, peak: ex.peaks[i], e: ex.by_lambda[j]};
  }

  function drawResults(s) {
    $("peakVal").textContent = money(s.peak);
    $("lamVal").textContent = s.e.lambda.toFixed(2);
    $("results").innerHTML = RULES.map(r => {
      const ratio = s.e.ratios[r.key][s.i];
      return `<div class="result"><span class="key ${r.css}" style="border-color:${r.color}"></span>
        <div><div class="name">${r.name}</div><div class="desc">${r.desc}</div></div>
        <div class="pct">${fmtPct(ratio)}</div></div>`;
    }).join("");
    $("promise").textContent = `At λ = ${s.e.lambda.toFixed(2)}, the trust-dial rule promises at least ${pct(s.e.robustness).toFixed(0)}% of the best price ` +
      `wherever the peak lands, and ${pct(s.e.consistency).toFixed(0)}% when the forecast is exactly right.`;
  }

  function drawRatio(s) {
    const svg = $("ratioChart"); svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W()} 300`);
    const p = axes(svg, {x: 56, y: 12, w: W() - 80, h: 220}, {xlo: ex.L, xhi: ex.U, ylo: 0, yhi: 100,
      xticks: XT(), xfmt: v => "$" + v + "k", yticks: [0, 25, 50, 75, 100], yfmt: v => v + "%",
      xlabel: "Where the real peak lands", ylabel: "Share of best price"});
    const xP = p.X(ex.P);
    svgEl("line", {x1: xP, x2: xP, y1: p.box.y, y2: p.box.y + p.box.h, stroke: "var(--muted)", "stroke-dasharray": "5 4"}, p.data);
    svgEl("text", {x: xP + 5, y: p.box.y + p.box.h - 6, fill: "var(--muted)"}, p.g).textContent = "forecast";
    const net = pct(s.e.robustness);
    svgEl("line", {x1: p.box.x, x2: p.box.x + p.box.w, y1: p.Y(net), y2: p.Y(net), stroke: "var(--dial)", "stroke-opacity": 0.45, "stroke-width": 6}, p.data);
    svgEl("text", {x: p.box.x + 6, y: p.Y(net) + 18, fill: "var(--dial)"}, p.g).textContent = `safety net ${net.toFixed(0)}%`;
    for (const r of RULES) line(p, ex.peaks, s.e.ratios[r.key].map(pct), r);
    for (const r of RULES) svgEl("circle", {cx: p.X(s.peak), cy: p.Y(pct(s.e.ratios[r.key][s.i])), r: 5, fill: r.color, stroke: "var(--card)", "stroke-width": 1.5}, p.data);
  }

  function drawCurves(s) {
    const svg = $("curveChart"); svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W()} 260`);
    const p = axes(svg, {x: 56, y: 12, w: W() - 80, h: 180}, {xlo: ex.L, xhi: ex.U, ylo: 0, yhi: 1,
      xticks: XT(), xfmt: v => "$" + v + "k", yticks: [0, 0.5, 1], yfmt: v => (v * 100) + "%",
      xlabel: "Price level", ylabel: "Share sold"});
    svgEl("rect", {x: p.X(s.peak), y: p.box.y, width: Math.max(0, p.box.x + p.box.w - p.X(s.peak)), height: p.box.h, class: "band"}, p.data);
    svgEl("text", {x: Math.min(p.X(s.peak) + 5, p.box.x + p.box.w - 80), y: p.box.y + p.box.h - 8, fill: "var(--muted)"}, p.g).textContent = "never reached";
    for (const r of RULES) line(p, ex.levels, s.e.curves[r.key], r);
  }

  function update() { const s = state(); drawResults(s); drawRatio(s); drawCurves(s); }

  function findings(f) {
    $("violations").textContent = f.bound_violations;
    $("violationsText").textContent = `Automated tests try thousands of adversarial price paths against every proven bound. In the benchmark, ` +
      `${f.result_rows_checked} rule-and-setting results, each over every real week, broke ${f.bound_violations === 0 ? "none" : f.bound_violations}.`;
    const w = f.worst_week;
    $("weeks").textContent = w.follow.weeks;
    const items = [
      {k: "follow", name: "Follow the forecast", color: "var(--follow)"},
      {k: "profile", name: "PROFILE, trust dial 0.5", color: "var(--profile)"},
      {k: "twap", name: "Sell evenly all week (no forecast)", color: "var(--ignore)"},
    ];
    $("worstWeek").innerHTML = items.map(it => `<div><div class="num-big" style="color:${it.color}">${pct(w[it.k].worst_ratio).toFixed(0)}%</div>` +
      `<div>${it.name}</div></div>`).join("");
    $("worstNote").textContent = "The forecast is last week's high, as in Sun et al. A safety net cuts the worst loss. " +
      "Selling evenly did even better on these real weeks, which are much calmer than the worst case. " +
      "PROFILE is the rule of Elenter et al. (2024). Source: results/benchmark_summary.csv.";
  }

  Promise.all(["data/home_example.json", "data/home_findings.json"].map(u => fetch(u).then(r => {
    if (!r.ok) throw new Error(u + ": " + r.status); return r.json(); })))
    .then(([e, f]) => {
      ex = e;
      $("peak").max = ex.peaks.length - 1;
      $("lam").max = ex.by_lambda.length - 1;
      for (const id of ["peak", "lam"]) $(id).addEventListener("input", update);
      let wasNarrow = narrow();
      window.addEventListener("resize", () => { if (narrow() !== wasNarrow) { wasNarrow = narrow(); update(); } });
      update(); findings(f);
    })
    .catch(err => { $("results").innerHTML = `<p class="loading">Could not load the example (${err.message}). Open this page through a web server, not as a file.</p>`; });
})();
