// TrustDial website, Results page: charts and tables of the saved benchmark (data/results_conversion.json,
// built by examples/build_results_data.py from results/*.csv). Nothing is recomputed here, only read and drawn.
"use strict";
(function () {
  const {svgEl, niceTicks, axes, line} = window.TDChart;
  const $ = id => document.getElementById(id);

  // Display name, colour and line style of each rule family; λ is added for the three dial rules.
  const FAM = {
    "twap": {name: "Sell evenly", color: "var(--twap)", dash: "", uses: false, once: false},
    "one-way-threshold": {name: "One-way threshold", color: "var(--ignore)", dash: "2 4", uses: false, once: false},
    "reservation-sqrt(LU)": {name: "Reservation price √(LU)", color: "var(--resv)", dash: "14 5", uses: false, once: true},
    "follow-forecast": {name: "Follow the forecast", color: "var(--follow)", dash: "", uses: true, once: true},
    "sun-one-way": {name: "Sun et al.", color: "var(--dial)", dash: "8 5", uses: true, once: false, dial: true},
    "sun-max-search": {name: "Sun et al., sell at once", color: "var(--maxs)", dash: "3 3", uses: true, once: true, dial: true},
    "profile": {name: "PROFILE", color: "var(--profile)", dash: "", uses: true, once: false, dial: true},
    "ada-po": {name: "ADA-PO", color: "var(--adapo)", dash: "10 4 2 4", uses: true, once: false, dial: true},
  };
  const METHOD = {"fixed lam=0": "Fixed λ = 0", "fixed lam=0.5": "Fixed λ = 0.5", "fixed lam=1": "Fixed λ = 1",
                  "follow-the-leader": "Follow the leader", "best-in-hindsight": "Best in hindsight"};
  const methodName = m => METHOD[m] || (m.startsWith("hedge") ? "Hedge" : m);
  const ASSET = {BTCUSDT: "Bitcoin", ETHUSDT: "Ethereum"};
  const FC = {"last-week-max": "last week's high", "gbm": "boosted trees", "gbm-q0.3": "boosted trees leaning low", "-": "none"};
  const CRASHES = {ours: [0, 0.1, 0.3], sun: [0, 0.15, 0.3, 0.45]};

  const parse = rule => { const m = rule.match(/^(.*)\(lam=([\d.]+)\)$/); return m ? {fam: m[1], lam: +m[2]} : {fam: rule, lam: null}; };
  const pct = (r, d = 1) => (100 / r).toFixed(d) + "%";
  const share = r => 1 / r;  // one week's ratio as a share of the best price (also fine for a median, percentile or worst week)
  // An average share is the average of the weekly shares (mean_share). It is not 1 / (average ratio), which comes out lower.
  const pctShare = (s, d = 1) => (100 * s).toFixed(d) + "%";
  const f3 = x => x.toFixed(3);
  const narrow = () => window.innerWidth < 640;

  const S = {asset: "BTCUSDT", fc: "gbm-q0.3", test: "ours", crash: 0.3, lam: 0.5, weeks: "in_range", sortK: "worst", sortUp: false};
  const L = {asset: "BTCUSDT", fam: "sun-one-way", fc: "gbm-q0.3", crash: 0.3};
  let D = null;

  // ---------- selection ----------
  // The rows for one coin, forecast, test and crash chance: the forecast-free rules have forecaster "-".
  function rows(sel, crash) {
    return D.benchmark[sel.test].filter(e => e.asset === sel.asset && e.crash === crash && (e.forecaster === sel.fc || e.forecaster === "-"))
      .map(e => Object.assign({}, e, parse(e.rule), {st: e[sel.weeks]}));
  }
  const atLam = (rs, lam) => rs.filter(r => r.lam === null || r.lam === lam);
  const label = r => FAM[r.fam].name + (r.lam !== null ? ` (λ = ${r.lam})` : "");

  // ---------- tooltips ----------
  function tip(box, html, evt) {
    const t = box.querySelector(".tip"), rb = box.getBoundingClientRect();
    t.innerHTML = html; t.hidden = false;
    const x = evt.clientX - rb.left, y = evt.clientY - rb.top, w = t.offsetWidth;
    t.style.left = Math.max(4, Math.min(rb.width - w - 4, x + 14)) + "px";
    t.style.top = Math.max(4, y - t.offsetHeight - 12) + "px";
  }
  const untip = box => { box.querySelector(".tip").hidden = true; };
  function hoverable(el, box, html) {
    el.style.cursor = "pointer";
    el.addEventListener("pointerenter", e => tip(box, html, e));
    el.addEventListener("pointermove", e => tip(box, html, e));
    el.addEventListener("pointerleave", () => untip(box));
    el.addEventListener("click", e => { e.stopPropagation(); tip(box, html, e); });
  }
  const tipHtml = r => `<b>${label(r)}</b><br>Average week: ${pctShare(r.st.mean_share)} (average ratio ${f3(r.st.mean)})<br>` +
    `Bad 1-in-20 week: ${pct(r.st.p95)}<br>Worst week: ${pct(r.st.worst)} (ratio ${f3(r.st.worst)})<br><span class="muted">${r.st.n} weeks</span>`;

  // ---------- charts ----------
  function size(svg, wide, tall, wNarrow, tNarrow) {
    const w = narrow() ? wNarrow : wide, h = narrow() ? tNarrow : tall;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.innerHTML = ""; return [w, h];
  }
  function padRange(lo, hi, frac = 0.08) { const s = (hi - lo) || 0.01; return [lo - s * frac, hi + s * frac]; }

  function drawScatter() {
    const svg = $("scatter"), box = svg.parentElement, [w, h] = size(svg, 560, 420, 380, 400);
    const rs = rows(S, S.crash);
    const xs = rs.map(r => r.st.mean_share), ys = rs.map(r => share(r.st.worst));
    const [xlo, xhi] = padRange(Math.min(...xs), Math.max(...xs), 0.12), [ylo, yhi] = padRange(Math.min(...ys), Math.max(...ys), 0.12);
    const p = axes(svg, {x: 62, y: 14, w: w - 78, h: h - 70}, {xlo, xhi, ylo, yhi, xn: narrow() ? 4 : 6, yn: 5,
      xfmt: v => (v * 100).toFixed(1) + "%", yfmt: v => (v * 100).toFixed(0) + "%",
      xlabel: "Average week: share of the best price", ylabel: "Worst week: share"});
    // dial rules: a faint line through their three λ settings
    for (const fam of Object.keys(FAM).filter(f => FAM[f].dial)) {
      const pts = rs.filter(r => r.fam === fam).sort((a, b) => a.lam - b.lam);
      if (pts.length > 1) line(p, pts.map(r => r.st.mean_share), pts.map(r => share(r.st.worst)), {color: FAM[fam].color, width: 1.6, dash: "3 4"}).setAttribute("opacity", .55);
      for (const r of pts) if (r.lam !== S.lam) {
        const c = svgEl("circle", {cx: p.X(r.st.mean_share), cy: p.Y(share(r.st.worst)), r: 4.5, fill: "var(--card)", stroke: FAM[fam].color, "stroke-width": 1.6}, p.data);
        hoverable(c, box, tipHtml(r));
      }
    }
    const main = atLam(rs, S.lam).sort((a, b) => share(b.st.worst) - share(a.st.worst));
    const placed = [];
    for (const r of main) {
      const cx = p.X(r.st.mean_share), cy = p.Y(share(r.st.worst)), fam = FAM[r.fam];
      const g = svgEl("g", {}, p.data);
      if (fam.once) svgEl("rect", {x: cx - 7, y: cy - 7, width: 14, height: 14, rx: 2, fill: fam.color, stroke: "var(--card)", "stroke-width": 2, transform: `rotate(45 ${cx} ${cy})`}, g);
      else svgEl("circle", {cx, cy, r: 8, fill: fam.color, stroke: "var(--card)", "stroke-width": 2}, g);
      hoverable(g, box, tipHtml(r));
      // a short name beside the dot, moved down if it would overlap an earlier one
      let ly = cy + 4, lx = cx + 12, anchor = "start";
      if (cx > p.box.x + p.box.w * 0.62) { lx = cx - 12; anchor = "end"; }
      while (placed.some(q => Math.abs(q.y - ly) < 15 && Math.abs(q.x - lx) < 120)) ly += 15;
      placed.push({x: lx, y: ly});
      const t = svgEl("text", {x: lx, y: ly, "text-anchor": anchor, class: "dot-label"}, p.g);
      t.textContent = fam.name;
    }
  }

  function drawCrash() {
    const svg = $("crashChart"), box = svg.parentElement, [w, h] = size(svg, 560, 420, 380, 400);
    const cs = CRASHES[S.test];
    const series = {};
    for (const c of cs) for (const r of atLam(rows(S, c), S.lam)) (series[r.rule] = series[r.rule] || {r, ys: []}).ys.push(share(r.st.worst));
    const all = Object.values(series).flatMap(s => s.ys);
    const [ylo, yhi] = padRange(Math.min(...all), Math.max(...all), 0.1);
    const right = narrow() ? 16 : 150;
    const p = axes(svg, {x: 62, y: 14, w: w - 62 - right, h: h - 70}, {xlo: 0, xhi: cs[cs.length - 1], ylo, yhi, xticks: cs,
      xfmt: v => Math.round(v * 100) + "%", yfmt: v => (v * 100).toFixed(0) + "%", yn: 5,
      xlabel: "Chance that a week ends in a crash", ylabel: "Worst week: share"});
    const ends = [];
    for (const {r, ys} of Object.values(series)) {
      const fam = FAM[r.fam];
      line(p, cs, ys, {color: fam.color, dash: fam.dash, width: r.fam === "profile" ? 3.2 : 2.4});
      cs.forEach((c, i) => {
        const dot = svgEl("circle", {cx: p.X(c), cy: p.Y(ys[i]), r: 5, fill: fam.color, stroke: "var(--card)", "stroke-width": 1.5}, p.data);
        const rr = rows(S, c).find(q => q.rule === r.rule);
        hoverable(dot, box, `<b>${label(r)}</b><br>Crash chance ${Math.round(c * 100)}%<br>Worst week: ${pct(rr.st.worst)}<br>Average week: ${pctShare(rr.st.mean_share)}`);
      });
      ends.push({y: p.Y(ys[ys.length - 1]), name: fam.name, color: fam.color});
    }
    // on a phone the names do not fit at the line ends, so a legend under the chart names them
    $("crashLegend").innerHTML = !narrow() ? "" : Object.values(series).map(({r}) => { const fm = FAM[r.fam];
      return `<span><span class="key ${fm.dash ? (fm.dash.startsWith("2 ") || fm.dash.startsWith("3 ") ? "dotted" : "dashed") : ""}" style="border-color:${fm.color}"></span>${fm.name}</span>`; }).join("");
    if (!narrow()) {  // names at the right end, spread so they do not overlap
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
      for (const e of ends) { const t = svgEl("text", {x: p.box.x + p.box.w + 8, y: e.y + 4, class: "dot-label", fill: e.color}, p.g); t.textContent = e.name; t.style.fill = e.color; }
    }
  }

  function drawBoxes() {
    const svg = $("boxes"), box = svg.parentElement;
    const rs = atLam(rows(S, S.crash), S.lam).sort((a, b) => share(b.st.worst) - share(a.st.worst));
    const rowH = 40, top = 10, w = narrow() ? 380 : 1100, left = narrow() ? 130 : 230, h = top + rs.length * rowH + 50;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.innerHTML = "";
    const q = rs.flatMap(r => [share(r.st.worst), share(r.st.q[0])]);
    const lo = Math.min(...q), hi = Math.max(...rs.map(r => share(r.st.q[0]) > 0 ? share(r.st.q[0]) : 1), 1);
    const [xlo, xhi] = padRange(lo, Math.min(1, hi), 0.04);
    const p = axes(svg, {x: left, y: top, w: w - left - 20, h: rs.length * rowH}, {xlo, xhi: Math.min(1.0, xhi), ylo: 0, yhi: rs.length,
      yticks: [], xn: narrow() ? 4 : 8, xfmt: v => (v * 100).toFixed(0) + "%", xlabel: "Share of the best price in a week"});
    rs.forEach((r, i) => {
      const fam = FAM[r.fam], yc = top + (i + 0.5) * rowH, [q5, q25, q50, q75, q95] = r.st.q.map(share);
      // shares of the ratio quantiles: the 5th ratio percentile is the good week, the 95th the bad week
      const g = svgEl("g", {}, p.data);
      svgEl("line", {x1: p.X(q95), x2: p.X(q5), y1: yc, y2: yc, stroke: fam.color, "stroke-width": 2}, g);
      svgEl("rect", {x: p.X(q75), y: yc - 11, width: Math.max(2, p.X(q25) - p.X(q75)), height: 22, rx: 6, fill: fam.color, opacity: .85}, g);
      svgEl("line", {x1: p.X(q50), x2: p.X(q50), y1: yc - 11, y2: yc + 11, stroke: "var(--card)", "stroke-width": 3}, g);
      svgEl("circle", {cx: p.X(share(r.st.worst)), cy: yc, r: 5.5, fill: "var(--bad)", stroke: "var(--card)", "stroke-width": 1.5}, g);
      svgEl("rect", {x: p.box.x, y: yc - rowH / 2, width: p.box.w, height: rowH, fill: "transparent"}, g);
      hoverable(g, box, `<b>${label(r)}</b><br>Middle half of weeks: ${pct(r.st.q[3])} to ${pct(r.st.q[1])}<br>Median week: ${pct(r.st.q[2])}<br>` +
        `Bad 1-in-20 week: ${pct(r.st.q[4])}; good 1-in-20 week: ${pct(r.st.q[0])}<br>Worst week: ${pct(r.st.worst)}`);
      const t = svgEl("text", {x: left - 10, y: yc + 5, "text-anchor": "end", class: "row-label"}, p.g);
      t.textContent = narrow() ? fam.name.replace("Reservation price", "Reservation") : label(r);
    });
  }

  function drawTable() {
    const rs = atLam(rows(S, S.crash), S.lam).map(r => ({r, name: label(r), uses: FAM[r.fam].uses ? 1 : 0,
      mean: r.st.mean_share, p95: share(r.st.p95), worst: share(r.st.worst), rmean: r.st.mean, rworst: r.st.worst, viol: r.all.violations}));
    const k = S.sortK, sgn = S.sortUp ? 1 : -1;
    rs.sort((a, b) => typeof a[k] === "string" ? sgn * b[k].localeCompare(a[k]) : sgn * (a[k] - b[k]));
    const best = key => Math.max(...rs.map(x => x[key]));
    $("table").querySelector("tbody").innerHTML = rs.map(x => `<tr>
      <td><span class="key ${FAM[x.r.fam].dash ? (FAM[x.r.fam].dash.startsWith("2 ") || FAM[x.r.fam].dash.startsWith("3 ") ? "dotted" : "dashed") : ""}" style="border-color:${FAM[x.r.fam].color}"></span> ${x.name}</td>
      <td>${x.uses ? "yes" : "no"}</td>
      <td class="num ${x.mean === best("mean") ? "best" : ""}">${(x.mean * 100).toFixed(1)}%</td>
      <td class="num ${x.p95 === best("p95") ? "best" : ""}">${(x.p95 * 100).toFixed(1)}%</td>
      <td class="num ${x.worst === best("worst") ? "best" : ""}">${(x.worst * 100).toFixed(1)}%</td>
      <td class="num">${f3(x.rmean)}</td><td class="num">${f3(x.rworst)}</td><td class="num">${x.viol}</td></tr>`).join("");
    document.querySelectorAll("#table th").forEach(th => th.setAttribute("aria-sort", th.dataset.k === k ? (S.sortUp ? "ascending" : "descending") : "none"));
    const n = rs[0].r.st.n;
    $("tableNote").textContent = `${ASSET[S.asset]}, forecast: ${FC[S.fc]}, ${Math.round(S.crash * 100)}% chance of a crash (${S.test === "ours" ? "last 10% of the week" : "last price only"}), ` +
      `${S.weeks === "in_range" ? n + " weeks that stayed inside their range" : "all " + n + " weeks"}. The best value in each share column is in bold. Broken promises are counted on weeks inside their range.`;
  }

  function drawBench() {
    const n = rows(S, S.crash)[0].st.n, nIn = rows(S, S.crash)[0].in_range.n;
    $("fNote").textContent = `${ASSET[S.asset]}: ${nIn} of ${rows(S, S.crash)[0].all.n} weeks stayed inside their range. ` +
      (S.test === "sun" ? "Sun et al.'s test drops only the last price of a crashed week to L." : "Our test drops the last 10% of a crashed week's prices to L.");
    drawScatter(); drawCrash(); drawBoxes(); drawTable();
    void n;
  }

  // ---------- λ study ----------
  function drawLambda() {
    const svg = $("lamBars"), box = svg.parentElement, [w, h] = size(svg, 560, 440, 380, 440);
    const rs = D.lambda_study.filter(e => e.asset === L.asset && e.family === L.fam && e.forecaster === L.fc && e.crash === L.crash);
    const order = ["fixed lam=0", "fixed lam=0.5", "fixed lam=1", "follow-the-leader", "hedge", "best-in-hindsight"];
    rs.sort((a, b) => order.findIndex(o => a.method.startsWith(o)) - order.findIndex(o => b.method.startsWith(o)));
    const vals = rs.flatMap(r => [r.mean_share, share(r.worst)]);
    const [xlo] = padRange(Math.min(...vals), 1, 0.06);
    const left = narrow() ? 118 : 150;
    const p = axes(svg, {x: left, y: 26, w: w - left - 20, h: h - 80}, {xlo: Math.max(0, xlo), xhi: 1, ylo: 0, yhi: rs.length, yticks: [],
      xn: narrow() ? 4 : 6, xfmt: v => (v * 100).toFixed(0) + "%", xlabel: "Share of the best price"});
    const rowH = p.box.h / rs.length, worstMin = Math.min(...rs.map(r => share(r.worst)));
    rs.forEach((r, i) => {
      const y = p.box.y + i * rowH, g = svgEl("g", {}, p.data), hedge = r.method.startsWith("hedge");
      // a dumbbell: the worst week (left dot) joined to the average week (right dot), so no bar length is implied
      const yc = y + rowH / 2, xm = p.X(r.mean_share), xw = p.X(share(r.worst));
      svgEl("line", {x1: xw, x2: xm, y1: yc, y2: yc, stroke: "var(--sky-mid)", "stroke-width": hedge ? 6 : 4, "stroke-linecap": "round"}, g);
      svgEl("circle", {cx: xw, cy: yc, r: hedge ? 9 : 7.5, fill: share(r.worst) === worstMin ? "var(--bad)" : "var(--coral)", stroke: "var(--card)", "stroke-width": 2}, g);
      svgEl("circle", {cx: xm, cy: yc, r: hedge ? 9 : 7.5, fill: "var(--sky-deep)", stroke: "var(--card)", "stroke-width": 2}, g);
      svgEl("rect", {x: p.box.x, y, width: p.box.w, height: rowH, fill: "transparent"}, g);
      hoverable(g, box, `<b>${methodName(r.method)}</b><br>Average week: ${pctShare(r.mean_share)} (average ratio ${f3(r.mean)})<br>Worst week: ${pct(r.worst)} (ratio ${f3(r.worst)})<br>Average λ: ${r.mean_lambda.toFixed(2)}`);
      const t = svgEl("text", {x: left - 10, y: y + rowH * 0.55, "text-anchor": "end", class: "row-label"}, p.g);
      t.textContent = methodName(r.method);
      if (hedge) t.setAttribute("font-weight", "700");
    });
    const lg = svgEl("g", {}, svg);
    svgEl("circle", {cx: left + 7, cy: 11, r: 6, fill: "var(--sky-deep)"}, lg);
    svgEl("text", {x: left + 20, y: 15, class: "dot-label"}, lg).textContent = "average week";
    svgEl("circle", {cx: left + 137, cy: 11, r: 6, fill: "var(--coral)"}, lg);
    svgEl("text", {x: left + 150, y: 15, class: "dot-label"}, lg).textContent = "worst week";
    // regret is saved as a total over all weeks; per week it is the gap between two average shares, in cents per $1 of the best price
    const cents = (total, r) => 100 * total / r.weeks;
    const best = rs.find(r => r.method === "best-in-hindsight"), hg = rs.find(r => r.method.startsWith("hedge"));
    $("lamTable").querySelector("tbody").innerHTML = rs.map(r => `<tr><td>${methodName(r.method)}</td><td class="num">${r.mean_lambda.toFixed(2)}</td>` +
      `<td class="num">${cents(r.regret, r).toFixed(2)}</td></tr>`).join("");
    $("lamNote").textContent = `Regret in these results: the best single λ sold for ${pctShare(best.mean_share, 2)} of the best price in an average week. Hedge sold for ${pctShare(hg.mean_share, 2)}. ` +
      `The gap is Hedge's regret: about ${cents(hg.regret, hg).toFixed(2)} cents for every $1 of the best price. The proof says it can never be more than ${cents(hg.regret_bound, hg).toFixed(1)} cents. ` +
      `(${FAM[L.fam].name}, ${ASSET[L.asset]}, forecast: ${FC[L.fc]}, ${Math.round(L.crash * 100)}% chance of a crash, ${hg.weeks} weeks.)`;
  }

  // ---------- headline cards (read from the data, not typed in) ----------
  function headline() {
    const ours = D.benchmark.ours, both = D.benchmark.ours.concat(D.benchmark.sun);
    const btc = ours.find(e => e.asset === "BTCUSDT"), eth = ours.find(e => e.asset === "ETHUSDT");
    $("hWeeks").textContent = btc.all.n;
    $("hWeeksText").textContent = `of Bitcoin and of Ethereum, 2021 to 2025. ${btc.in_range.n} and ${eth.in_range.n} of them stayed inside their range.`;
    $("hViol").textContent = both.reduce((s, e) => s + e.all.violations, 0);
    $("hViolText").textContent = `No rule did worse than its proven bound on any week inside its range, across ${both.length} combinations of coin, forecast, crash and rule.`;
    const calm = ours.filter(e => e.crash === 0).map(e => e.in_range.mean_share);
    $("hCalm").textContent = `${Math.floor(Math.min(...calm) * 100)}–${Math.ceil(Math.max(...calm) * 100)}%`;
    $("hCalmText").textContent = "of the week's best price, for every rule and forecast, when no crash is added. Real weekly ranges are narrow, so forecasts barely matter.";
    const pick = rule => ours.find(e => e.asset === "BTCUSDT" && e.crash === 0.3 && e.rule === rule && (e.forecaster === "gbm-q0.3" || e.forecaster === "-")).in_range.worst;
    const fol = pick("follow-forecast"), pro = pick("profile(lam=0.5)"), twap = pick("twap");
    $("hGap").textContent = `${pct(fol, 0)} vs ${pct(pro, 0)}`;
    $("hGapText").textContent = `Worst Bitcoin week inside its range, with a 30% chance of a crash and the boosted-trees forecast leaning low: following the forecast kept ${pct(fol, 0)} of the best price, PROFILE ${pct(pro, 0)}, selling evenly ${pct(twap, 0)}.`;
  }

  // ---------- controls ----------
  function seg(id, get, set, after) {
    const el = $(id);
    const sync = () => el.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v) === String(get())));
    el.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; set(b.dataset.v); sync(); after(); });
    sync(); return sync;
  }
  function crashButtons() {
    const cs = CRASHES[S.test];
    if (!cs.includes(S.crash)) S.crash = 0.3;
    $("fCrash").innerHTML = cs.map(c => `<button type="button" data-v="${c}">${Math.round(c * 100)}%</button>`).join("");
    $("fCrash").classList.toggle("three", cs.length === 3); $("fCrash").classList.toggle("four", cs.length === 4);
    $("fCrash").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.v === S.crash)));
  }

  async function boot() {
    try { D = await (await fetch("data/results_conversion.json")).json(); }
    catch (e) { $("fNote").textContent = "Could not load the results: " + e.message; return; }
    headline(); crashButtons();
    seg("fAsset", () => S.asset, v => S.asset = v, drawBench);
    seg("fFc", () => S.fc, v => S.fc = v, drawBench);
    seg("fTest", () => S.test, v => { S.test = v; crashButtons(); }, drawBench);
    $("fCrash").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; S.crash = +b.dataset.v; crashButtons(); drawBench(); });
    seg("fLam", () => S.lam, v => S.lam = +v, drawBench);
    seg("fWeeks", () => S.weeks, v => S.weeks = v, drawBench);
    seg("lAsset", () => L.asset, v => L.asset = v, drawLambda);
    seg("lFam", () => L.fam, v => L.fam = v, drawLambda);
    seg("lFc", () => L.fc, v => L.fc = v, drawLambda);
    seg("lCrash", () => L.crash, v => L.crash = +v, drawLambda);
    document.querySelectorAll("#table th").forEach(th => {
      th.tabIndex = 0;
      const go = () => { const k = th.dataset.k; if (S.sortK === k) S.sortUp = !S.sortUp; else { S.sortK = k; S.sortUp = k === "name"; } drawTable(); };
      th.addEventListener("click", go); th.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
    document.addEventListener("click", () => document.querySelectorAll(".tip").forEach(t => t.hidden = true));
    drawBench(); drawLambda();
    let wasNarrow = narrow();
    window.addEventListener("resize", () => { if (narrow() !== wasNarrow) { wasNarrow = narrow(); drawBench(); drawLambda(); } });
    window.__results = {S, L, D};
  }
  boot();
})();
