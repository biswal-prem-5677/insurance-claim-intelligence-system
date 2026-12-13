/* Offline claim-network viewer: canvas, pan/zoom, hover, search, filters. No external libraries. */
(function () {
  "use strict";
  const COLORS = { p: "#5b6b8c", f: "#e0243f", v: "#d4af37", l: "#3fb68b", z: "#7d6a6e" };
  const NAMES = { p: "Claim", v: "Vehicle", l: "Location", z: "ZIP code" };
  const $ = (s) => document.querySelector(s);

  window.initGraph = function (data, leads) {
    const cv = $("#g"), ctx = cv.getContext("2d"), tip = $("#tip"), info = $("#info");
    const N = data.nodes, E = data.edges;
    const adj = N.map(() => []);
    for (const [a, b] of E) { adj[a].push(b); adj[b].push(a); }
    const show = { p: true, v: true, l: true, z: false }; let fraudOnly = false;
    let view = { s: 1, x: 0, y: 0 }, sel = -1, hover = -1, dpr = 1;
    const radius = (n) => (n.k === "l" ? 4 + Math.sqrt(n.d) * 0.9 : n.k === "v" ? 3 + Math.min(n.d, 6) * 0.4 : n.k === "p" ? (n.f ? 3.2 : 2.2) : 1.8);
    const visible = (n) => show[n.k] && (!fraudOnly || n.k !== "p" || n.f);
    const nbr = new Set();

    function fit() {
      const r = cv.getBoundingClientRect(); dpr = window.devicePixelRatio || 1;
      cv.width = r.width * dpr; cv.height = r.height * dpr;
      const s = Math.min(r.width, r.height) / 1060; view = { s, x: (r.width - 1000 * s) / 2, y: (r.height - 1000 * s) / 2 }; draw();
    }
    const toScreen = (n) => [n.x * view.s + view.x, n.y * view.s + view.y];

    function draw() {
      const r = cv.getBoundingClientRect(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
      const dim = sel >= 0;
      ctx.lineWidth = 1; ctx.strokeStyle = dim ? "rgba(120,90,100,.10)" : "rgba(160,120,130,.22)"; ctx.beginPath();
      for (const [a, b] of E) {
        const A = N[a], B = N[b]; if (!visible(A) || !visible(B)) continue;
        const [x1, y1] = toScreen(A), [x2, y2] = toScreen(B); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      if (dim) {
        ctx.strokeStyle = "#f0d98a"; ctx.lineWidth = 1.6; ctx.beginPath();
        for (const j of adj[sel]) { if (!visible(N[j])) continue; const [x1, y1] = toScreen(N[sel]), [x2, y2] = toScreen(N[j]); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); }
        ctx.stroke();
      }
      for (let i = 0; i < N.length; i++) {
        const n = N[i]; if (!visible(n)) continue;
        const [x, y] = toScreen(n), on = !dim || i === sel || nbr.has(i);
        ctx.globalAlpha = on ? 1 : 0.18; ctx.fillStyle = n.k === "p" && n.f ? COLORS.f : COLORS[n.k];
        ctx.beginPath(); ctx.arc(x, y, Math.max(1.3, radius(n) * Math.sqrt(view.s) * 1.15), 0, 6.2832); ctx.fill();
        if (i === sel || i === hover) { ctx.globalAlpha = 1; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6; ctx.stroke(); }
      }
      ctx.globalAlpha = 1;
    }

    function pick(mx, my) {
      let best = -1, bd = 100;
      for (let i = 0; i < N.length; i++) {
        const n = N[i]; if (!visible(n)) continue; const [x, y] = toScreen(n), d = (x - mx) ** 2 + (y - my) ** 2;
        if (d < bd && d < (radius(n) * Math.sqrt(view.s) + 7) ** 2) { bd = d; best = i; }
      }
      return best;
    }
    function describe(n) {
      const lines = [NAMES[n.k] + ": " + n.l];
      if (n.k === "p") lines.push(`Fraud reported: ${n.f ? "yes" : "no"}`, `Severity: ${n.v}`, `State: ${n.s}`, `Total claim: $${n.a.toLocaleString()}`);
      else lines.push(`Linked claims: ${n.d}`);
      return lines;
    }
    function setText(box, lines) { box.replaceChildren(...lines.map((t, i) => { const d = document.createElement(i ? "div" : "b"); d.textContent = t; return d; })); }
    function select(i) {
      sel = i; nbr.clear();
      if (i >= 0) { for (const j of adj[i]) nbr.add(j); if (N[i].k !== "p") { const f = N[i].k; nbr.forEach((j) => adj[j].forEach((k) => { if (N[k].k === f) nbr.add(k); })); } }
      if (i >= 0) {
        const n = N[i], lines = describe(n);
        if (n.k !== "p") { const cl = [...adj[i]].map((j) => N[j]), fr = cl.filter((c) => c.f).length; lines.push(`Fraud reported on ${fr} of ${cl.length} claims (${cl.length ? Math.round((fr / cl.length) * 100) : 0}%)`); }
        setText(info, lines);
      } else setText(info, ["Click a node", "to see its details and connections."]);
      draw();
    }
    window.focusEntity = function (id) {
      const i = N.findIndex((n) => n.id === id); if (i < 0) return;
      show[N[i].k] = true; document.querySelectorAll("[data-k]").forEach((c) => { c.checked = show[c.dataset.k]; });
      const r = cv.getBoundingClientRect(); view.s = Math.min(r.width, r.height) / 330; view.x = r.width / 2 - N[i].x * view.s; view.y = r.height / 2 - N[i].y * view.s; select(i);
      cv.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };

    let drag = null;
    cv.addEventListener("pointerdown", (e) => { cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false }; cv.style.cursor = "grabbing"; });
    cv.addEventListener("pointermove", (e) => {
      const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; view.x = drag.vx + dx; view.y = drag.vy + dy; draw(); return; }
      const h = pick(mx, my); if (h !== hover) { hover = h; draw(); }
      if (h >= 0) { setText(tip, describe(N[h])); tip.style.display = "block"; tip.style.left = e.clientX + 14 + "px"; tip.style.top = e.clientY + 14 + "px"; } else tip.style.display = "none";
    });
    cv.addEventListener("pointerup", (e) => { cv.style.cursor = "grab"; const moved = drag && drag.moved; drag = null; if (!moved) { const r = cv.getBoundingClientRect(); select(pick(e.clientX - r.left, e.clientY - r.top)); } });
    cv.addEventListener("pointerleave", () => { tip.style.display = "none"; hover = -1; draw(); });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault(); const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, f = Math.exp(-e.deltaY * 0.0015);
      view.x = mx - (mx - view.x) * f; view.y = my - (my - view.y) * f; view.s *= f; draw();
    }, { passive: false });

    document.querySelectorAll("[data-k]").forEach((c) => c.addEventListener("change", () => { show[c.dataset.k] = c.checked; draw(); }));
    $("#fraud-only").addEventListener("change", (e) => { fraudOnly = e.target.checked; draw(); });
    $("#reset-view").addEventListener("click", () => { select(-1); fit(); });
    $("#search").addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase(); if (q.length < 3) return;
      const i = N.findIndex((n) => n.l.toLowerCase().includes(q) || n.id.toLowerCase().endsWith(q)); if (i >= 0) window.focusEntity(N[i].id);
    });
    window.addEventListener("resize", fit);

    $("#gstats").textContent = `${data.counts.nodes.toLocaleString()} nodes, ${data.counts.edges.toLocaleString()} links, ${data.counts.fraud_claims} claims with reported fraud`;
    renderLeads(leads); fit(); select(-1);
  };

  function renderLeads(L) {
    const box = $("#leads"); box.replaceChildren();
    const sum = document.createElement("p"); sum.className = "muted small";
    sum.textContent = `${L.entities_tested.location + L.entities_tested.vehicle} entities with at least ${L.min_claims} claims were tested against the ${(L.base_rate * 100).toFixed(1)}% base fraud rate. After multiple-testing correction (false-discovery rate ${(L.fdr_level * 100).toFixed(0)}%), ${L.significant} stand out.`;
    box.append(sum);
    const t = document.createElement("table"), th = document.createElement("thead"), tr = document.createElement("tr");
    for (const h of ["Entity", "Claims", "Fraud", "Lift", "p", "q"]) { const c = document.createElement("th"); c.textContent = h; tr.append(c); }
    th.append(tr); t.append(th); const tb = document.createElement("tbody");
    for (const r of L.leads.slice(0, 8)) {
      const row = document.createElement("tr"); row.className = "click"; row.tabIndex = 0;
      for (const v of [r.label, r.claims, `${r.frauds} (${(r.rate * 100).toFixed(0)}%)`, r.lift + "x", r.p, r.q]) { const c = document.createElement("td"); c.textContent = v; row.append(c); }
      const go = () => window.focusEntity(r.id); row.addEventListener("click", go); row.addEventListener("keydown", (e) => e.key === "Enter" && go()); tb.append(row);
    }
    t.append(tb); box.append(t);
  }
})();
