// Shared page behaviour: topic tabs, "?" hints and folds. Text that is hidden here is always one click away.
"use strict";
(function () {
  // Charts measure their labels, so anything drawn while hidden is redrawn once it appears.
  const shown = () => window.dispatchEvent(new Event("td:shown"));

  // "?" buttons open and close the hint they name.
  document.addEventListener("click", e => {
    const b = e.target.closest("button.q");
    if (!b) return;
    const hint = document.getElementById(b.getAttribute("aria-controls"));
    hint.hidden = !hint.hidden;
    b.setAttribute("aria-expanded", String(!hint.hidden));
  });

  document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", () => { if (d.open) shown(); }));

  // Tabs: each link in .tabs points at a heading, and the panel holding that heading is the one on screen.
  // Without JavaScript every panel simply shows, one after another.
  const tabs = [...document.querySelectorAll(".tabs a")], panels = [...document.querySelectorAll("section.panel")];

  // Bring the target of the address (#id) into view, opening the tab or folds around it.
  function reveal(scroll) {
    let target = null;
    try { target = document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch (e) { /* not an id */ }
    if (panels.length) {
      const panel = (target && target.closest("section.panel")) || panels.find(p => !p.hidden && scroll) || panels[0];
      panels.forEach(p => { p.hidden = p !== panel; });
      tabs.forEach(a => {
        if (panel.contains(document.getElementById(a.hash.slice(1)))) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
    }
    if (!target) return;
    for (let d = target.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
    shown();
    if (scroll || !tabs.some(a => a.hash === location.hash)) target.scrollIntoView();
  }
  tabs.forEach(a => a.addEventListener("click", e => {
    // Switch in place: the tab bar stays where it is instead of jumping down the page.
    e.preventDefault();
    history.pushState(null, "", a.hash);
    reveal(false);
  }));
  window.addEventListener("hashchange", () => reveal(true));
  window.addEventListener("popstate", () => reveal(false));
  if (panels.length || location.hash) reveal(false);
})();
