// TrustDial website: small SVG chart helpers shared by every page (no outside libraries).
"use strict";
const SVGNS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const mag = Math.pow(10, Math.floor(Math.log10(span / n)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toPrecision(12));
  return out;
}

// Draw axes in box {x, y, w, h}; o = {xlo, xhi, ylo, yhi, xlabel, ylabel, xfmt, yfmt, xn, yn}.
// Returns scales X, Y and a clipped group for the data.
function axes(svg, box, o) {
  const g = svgEl("g", {}, svg);
  const X = v => box.x + box.w * (v - o.xlo) / (o.xhi - o.xlo);
  const Y = v => box.y + box.h * (1 - (v - o.ylo) / (o.yhi - o.ylo));
  svgEl("line", {x1: box.x, y1: box.y + box.h, x2: box.x + box.w, y2: box.y + box.h, class: "axis"}, g);
  svgEl("line", {x1: box.x, y1: box.y, x2: box.x, y2: box.y + box.h, class: "axis"}, g);
  for (const v of (o.yticks || niceTicks(o.ylo, o.yhi, o.yn || 4))) {
    if (v !== o.ylo) svgEl("line", {x1: box.x, x2: box.x + box.w, y1: Y(v), y2: Y(v), class: "grid"}, g);
    const t = svgEl("g", {class: "tick"}, g);
    svgEl("line", {x1: box.x - 4, x2: box.x, y1: Y(v), y2: Y(v), class: "axis"}, t);
    svgEl("text", {x: box.x - 7, y: Y(v) + 4, "text-anchor": "end"}, t).textContent = o.yfmt ? o.yfmt(v) : v;
  }
  for (const v of (o.xticks || niceTicks(o.xlo, o.xhi, o.xn || 6))) {
    const t = svgEl("g", {class: "tick"}, g);
    svgEl("line", {x1: X(v), x2: X(v), y1: box.y + box.h, y2: box.y + box.h + 4, class: "axis"}, t);
    svgEl("text", {x: X(v), y: box.y + box.h + 17, "text-anchor": "middle"}, t).textContent = o.xfmt ? o.xfmt(v) : v;
  }
  if (o.xlabel) svgEl("text", {x: box.x + box.w / 2, y: box.y + box.h + 36, "text-anchor": "middle"}, g).textContent = o.xlabel;
  if (o.ylabel) svgEl("text", {x: 14, y: box.y + box.h / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${box.y + box.h / 2})`}, g).textContent = o.ylabel;
  const id = "clip" + Math.random().toString(36).slice(2);
  const cp = svgEl("clipPath", {id}, g);
  svgEl("rect", {x: box.x, y: box.y - 3, width: box.w, height: box.h + 6}, cp);
  const data = svgEl("g", {"clip-path": `url(#${id})`}, g);
  return {X, Y, g, data, box};
}

function pathD(p, xs, ys) {
  return xs.map((x, i) => (i ? "L" : "M") + p.X(x).toFixed(1) + "," + p.Y(ys[i]).toFixed(1)).join("");
}

function line(p, xs, ys, style) {
  return svgEl("path", {d: pathD(p, xs, ys), fill: "none", stroke: style.color, "stroke-width": style.width || 2,
                        "stroke-dasharray": style.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round"}, p.data);
}

// A soft gradient under a line, fading to the bottom of the plot (a touch of colour, not data).
function area(p, xs, ys, color, opacity = 0.28) {
  const id = "grad" + Math.random().toString(36).slice(2);
  const gr = svgEl("linearGradient", {id, x1: 0, y1: 0, x2: 0, y2: 1}, svgEl("defs", {}, p.g));
  svgEl("stop", {offset: 0, "stop-color": color, "stop-opacity": opacity}, gr);
  svgEl("stop", {offset: 1, "stop-color": color, "stop-opacity": 0}, gr);
  const base = p.box.y + p.box.h;
  const d = pathD(p, xs, ys) + `L${p.X(xs[xs.length - 1]).toFixed(1)},${base}L${p.X(xs[0]).toFixed(1)},${base}Z`;
  return svgEl("path", {d, fill: `url(#${id})`, stroke: "none"}, p.data);
}

// A label with a soft background so it stays readable over lines.
function label(p, x, y, text, attrs = {}) {
  const t = svgEl("text", Object.assign({x, y}, attrs), p.g);
  t.textContent = text;
  const b = t.getBBox();
  if (!b.width) return t;  // drawn while hidden: site.js asks for a redraw when it appears
  const bg = svgEl("rect", {x: b.x - 4, y: b.y - 1, width: b.width + 8, height: b.height + 2, rx: 4, class: "label-bg"});
  p.g.insertBefore(bg, t);
  return t;
}

window.TDChart = {svgEl, niceTicks, axes, line, area, label};
