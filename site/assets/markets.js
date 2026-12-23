// TrustDial website, Results page: the same test with 1,000 random seeds and in markets beyond crypto
// (data/results_markets.json, built by examples/week6_markets_seeds.py). Nothing is recomputed here.
"use strict";
(function () {
  const {svgEl, axes} = window.TDChart;
  const svg = document.getElementById("marketsChart");
  if (!svg) return;
  const box = svg.parentElement, tip = box.querySelector(".tip");
  const RULES = [["follow", "Follow the forecast", "var(--follow)", "diamond"], ["profile", "PROFILE (safety net)", "var(--profile)", "circle"],
                 ["twap", "Sell evenly (no forecast)", "var(--twap)", "square"]];
  const SHOW = {bad: {axis: "Bad 1-in-20 sale: share of the best price", lo: 0.6}, average: {axis: "Average sale: share of the best price", lo: 0.88}};
  const pct = v => (100 * v).toFixed(1) + "%";
  const narrow = () => window.innerWidth < 640;
  let D = null, show = "bad";

  function mark(g, shape, x, y, color, r) {
    const a = {fill: color, stroke: "var(--card)", "stroke-width": 1.5};
    if (shape === "circle") return svgEl("circle", {cx: x, cy: y, r, ...a}, g);
    const s = shape === "square" ? r * 0.9 : r;
    return svgEl("rect", {x: x - s, y: y - s, width: 2 * s, height: 2 * s, rx: 1.5, ...a,
                          transform: shape === "diamond" ? `rotate(45 ${x} ${y})` : ""}, g);
  }

  function showTip(m, evt) {
    tip.innerHTML = `<b>${m.market}</b>, ${m.windows} ${m.daily ? "months" : "weeks"}<br>` +
      RULES.map(([k, name]) => `${name}: ${pct(m.rules[k][show][0])} <span class="muted">(${pct(m.rules[k][show][1])} to ${pct(m.rules[k][show][2])})</span>`).join("<br>");
    tip.hidden = false;
    const b = box.getBoundingClientRect(), x = evt.clientX - b.left, y = evt.clientY - b.top;
    tip.style.left = Math.max(4, Math.min(b.width - tip.offsetWidth - 4, x + 14)) + "px";
    tip.style.top = Math.max(4, y - tip.offsetHeight - 14) + "px";
  }

  function draw() {
    const small = narrow(), w = small ? 380 : 1100, left = small ? 118 : 250, row = small ? 46 : 42, head = 30;
    const groups = [["One-week sales", D.markets.filter(m => !m.daily)], ["One-month sales", D.markets.filter(m => m.daily && !m.market.includes("daily"))]];
    const n = groups.reduce((s, g) => s + g[1].length, 0), h = groups.length * head + n * row + 56;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.innerHTML = "";
    const p = axes(svg, {x: left, y: 6, w: w - left - 24, h: h - 56}, {xlo: SHOW[show].lo, xhi: 1, ylo: 0, yhi: 1, yticks: [], xn: small ? 4 : 8,
                   xfmt: v => Math.round(100 * v) + "%", xlabel: SHOW[show].axis});
    let y = 6;
    for (const [title, markets] of groups) {
      svgEl("text", {x: 4, y: y + 21, "font-weight": 700, style: `fill: var(--sky-deep); font-size: ${small ? 13.5 : 16}px`}, svg).textContent = title;
      y += head;
      for (const m of markets) {
        const c = y + row / 2, g = svgEl("g", {tabindex: 0, role: "img", "aria-label": `${m.market}: ` + RULES.map(([k, name]) => `${name} ${pct(m.rules[k][show][0])}`).join(", ")}, svg);
        svgEl("rect", {x: 0, y, width: w, height: row, fill: "transparent"}, g);
        svgEl("line", {x1: left, x2: w - 24, y1: c, y2: c, class: "grid"}, g);
        svgEl("text", {x: 4, y: c + (small ? -1 : 0), style: `fill: var(--ink); font-size: ${small ? 13.5 : 16}px`}, g).textContent = m.market;
        svgEl("text", {x: 4, y: c + 15, style: `fill: var(--muted); font-size: ${small ? 11.5 : 13}px`}, g).textContent =
          small || m.from === m.to ? `${m.windows} ${m.daily ? "months" : "weeks"}${small ? "" : ", " + m.from}` : `${m.windows} ${m.daily ? "months" : "weeks"}, ${m.from}–${m.to}`;
        RULES.forEach(([k, , color, shape], i) => {
          const [mid, lo, hi] = m.rules[k][show], yy = c + (i - 1) * 9;
          svgEl("line", {x1: p.X(lo), x2: p.X(hi), y1: yy, y2: yy, stroke: color, "stroke-width": 4, "stroke-linecap": "round", opacity: .38}, g);
          mark(g, shape, p.X(mid), yy, color, small ? 4.5 : 5.5);
        });
        g.addEventListener("pointermove", e => showTip(m, e));
        g.addEventListener("click", e => { e.stopPropagation(); showTip(m, e); });
        g.addEventListener("pointerleave", () => { tip.hidden = true; });
        y += row;
      }
    }
  }

  fetch("data/results_markets.json").then(r => r.json()).then(d => {
    D = d;
    document.getElementById("marketsLegend").innerHTML = RULES.map(([, name, color, shape]) =>
      `<span><svg width="16" height="16" aria-hidden="true"></svg>${name}</span>`).join("");
    document.querySelectorAll("#marketsLegend svg").forEach((s, i) => mark(s, RULES[i][3], 8, 8, RULES[i][2], 5));
    document.querySelectorAll("#marketsShow button").forEach(b => b.addEventListener("click", () => {
      show = b.dataset.v;
      document.querySelectorAll("#marketsShow button").forEach(o => o.setAttribute("aria-pressed", o === b));
      draw();
    }));
    draw();
    let was = narrow();
    window.addEventListener("resize", () => { if (narrow() !== was) { was = narrow(); draw(); } });
  }).catch(() => { box.innerHTML = '<p class="note">The results could not be loaded. Please reload the page.</p>'; });
  document.addEventListener("click", () => { tip.hidden = true; });
})();
