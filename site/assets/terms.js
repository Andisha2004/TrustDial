// Plain-word pop-ups: any <a class="term" href="glossary.html#id"> shows the glossary's
// definition when pointed at, focused or tapped. The glossary page is the one source.
(function () {
  "use strict";
  const terms = [...document.querySelectorAll("a.term")];
  if (!terms.length) return;
  let defs = null, loading = null, tip = null, current = null;
  const onGlossary = /glossary\.html$/.test(location.pathname);

  function load() {
    if (defs) return Promise.resolve(defs);
    if (!loading) {
      const src = onGlossary ? Promise.resolve(document) :
        fetch("glossary.html").then(r => { if (!r.ok) throw new Error(r.status); return r.text(); })
          .then(html => new DOMParser().parseFromString(html, "text/html"));
      loading = src.then(doc => {
        defs = {};
        doc.querySelectorAll(".gl[id]").forEach(el => {
          defs[el.id] = {term: el.querySelector("dt").textContent, text: el.querySelector("dd").textContent};
        });
        return defs;
      }).catch(() => (defs = {}));
    }
    return loading;
  }

  function hide() { if (tip) tip.hidden = true; current = null; }

  function show(a) {
    const id = a.hash.slice(1);
    load().then(d => {
      const e = d[id];
      if (!e) return;
      if (!tip) {
        tip = document.createElement("div");
        tip.className = "termtip"; tip.setAttribute("role", "tooltip"); tip.id = "termtip";
        document.body.appendChild(tip);
      }
      tip.innerHTML = "";
      const b = document.createElement("b"); b.textContent = e.term;
      const p = document.createElement("p"); p.textContent = e.text;
      const more = document.createElement("a"); more.href = a.getAttribute("href"); more.textContent = "More words in the glossary →";
      tip.append(b, p, more);
      tip.hidden = false;
      current = a;
      a.setAttribute("aria-describedby", "termtip");
      const r = a.getBoundingClientRect(), w = Math.min(340, document.documentElement.clientWidth - 24);
      tip.style.width = w + "px";
      const left = Math.max(12, Math.min(r.left + window.scrollX, window.scrollX + document.documentElement.clientWidth - w - 12));
      tip.style.left = left + "px";
      const below = r.bottom + window.scrollY + 8;
      const h = tip.offsetHeight;
      tip.style.top = (r.bottom + h + 16 > window.innerHeight && r.top > h + 16 ? r.top + window.scrollY - h - 8 : below) + "px";
    });
  }

  let touch = false;
  document.addEventListener("touchstart", () => { touch = true; }, {passive: true, once: true});
  terms.forEach(a => {
    a.addEventListener("mouseenter", () => { if (!touch) show(a); });
    a.addEventListener("mouseleave", () => { if (!touch) setTimeout(() => { if (tip && !tip.matches(":hover")) hide(); }, 120); });
    a.addEventListener("focus", () => show(a));
    a.addEventListener("blur", () => setTimeout(() => { if (tip && !tip.contains(document.activeElement)) hide(); }, 150));
    a.addEventListener("click", ev => {
      // On a phone, the first tap shows the meaning; the link inside the pop-up opens the glossary.
      if (touch && current !== a) { ev.preventDefault(); show(a); }
      else if (onGlossary) { ev.preventDefault(); show(a); }
    });
  });
  document.addEventListener("mouseover", ev => { if (!touch && tip && !tip.hidden && !tip.contains(ev.target) && !ev.target.closest("a.term")) hide(); });
  document.addEventListener("click", ev => { if (tip && !tip.hidden && !tip.contains(ev.target) && !ev.target.closest("a.term")) hide(); });
  document.addEventListener("keydown", ev => { if (ev.key === "Escape") hide(); });
  window.addEventListener("resize", hide);
})();
