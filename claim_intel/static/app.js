/* Shared UI for the Flask app and the browser demo. The environment supplies window.ClaimIntel:
   { schema(), examples(), score(claim), card() } (server-backed in Flask, in-browser in the demo). */
(function () {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k === "class" ? (n.className = v) : n.setAttribute(k, v);
    for (const c of kids) n.append(c);
    return n;
  };
  const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
  function renderForm(form, schema) {
    const groups = [...new Set(schema.map((f) => f.group))];
    const fields = $("#fields", form);
    fields.replaceChildren();
    for (const g of groups) {
      const fs = el("fieldset", {}, el("legend", {}, g));
      const box = el("div", { class: "fields" });
      for (const f of schema.filter((x) => x.group === g)) {
        const id = "f_" + f.key;
        let input;
        if (f.kind === "choice") {
          input = el("select", { id, name: f.key, required: "" });
          input.append(el("option", { value: "" }, "Select..."));
          for (const [v, l] of f.choices) input.append(el("option", { value: v }, l));
        } else {
          input = el("input", { id, name: f.key, type: "number", required: "", min: f.min, max: f.max, step: f.kind === "int" ? 1 : "any", inputmode: "decimal" });
        }
        box.append(el("div", { class: "fld", "data-key": f.key }, el("label", { for: id }, f.label), input, el("div", { class: "err", id: id + "_e", "aria-live": "polite" })));
      }
      fs.append(box);
      fields.append(fs);
    }
  }

  function fill(form, claim) {
    for (const [k, v] of Object.entries(claim)) { const i = form.elements[k]; if (i) i.value = v; }
    clearErrors(form);
  }
  function clearErrors(form) {
    form.querySelectorAll(".fld").forEach((n) => { n.classList.remove("bad"); $(".err", n).textContent = ""; });
  }
  function showErrors(form, errors) {
    clearErrors(form);
    let first = null;
    for (const [k, msg] of Object.entries(errors)) {
      const n = form.querySelector(`.fld[data-key="${k}"]`);
      if (!n) continue;
      n.classList.add("bad"); $(".err", n).textContent = msg;
      first = first || n.querySelector("input,select");
    }
    if (first) first.focus();
  }

  function ring(p, base) {
    const C = 2 * Math.PI * 70, color = p >= base ? "#c0182f" : "#3fb68b";
    const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 170 170"); svg.setAttribute("class", "ring"); svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `Fraud probability ${pct(p)}`);
    const mk = (n, a) => { const e = document.createElementNS(ns, n); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
    svg.append(mk("circle", { cx: 85, cy: 85, r: 70, fill: "none", stroke: "#2a1219", "stroke-width": 14 }));
    const arc = mk("circle", { class: "v", cx: 85, cy: 85, r: 70, fill: "none", stroke: color, "stroke-width": 14, "stroke-linecap": "round", transform: "rotate(-90 85 85)", "stroke-dasharray": `0 ${C}` });
    svg.append(arc);
    requestAnimationFrame(() => requestAnimationFrame(() => arc.setAttribute("stroke-dasharray", `${C * p} ${C}`)));
    const t = mk("text", { x: 85, y: 93, "text-anchor": "middle", "font-size": 34, "font-weight": 700, fill: "#efe7dc" }); t.textContent = pct(p);
    const s = mk("text", { x: 85, y: 114, "text-anchor": "middle", "font-size": 11, fill: "#a89a98" }); s.textContent = "fraud probability";
    svg.append(t, s);
    return svg;
  }

  function renderResult(box, r) {
    box.replaceChildren();
    const high = r.band === "HIGH";
    box.append(
      el("div", { class: "center" }, ring(r.probability, r.base_rate),
        el("span", { class: "band " + r.band }, high ? "REFER FOR REVIEW" : "ROUTINE HANDLING")),
      el("p", { class: "center muted small" }, high
        ? `Scored above the ${pct(r.base_rate)} average fraud rate of this portfolio.`
        : `Scored below the ${pct(r.base_rate)} average fraud rate of this portfolio.`)
    );
    for (const w of r.warnings) box.append(el("div", { class: "note" }, w));
    box.append(el("h3", {}, "What moved this score"), el("p", { class: "muted small" }, "Each bar shows how many percentage points this input adds or removes compared with a typical claim."));
    const shown = r.drivers.filter((d) => Math.abs(d.delta) >= 0.005).slice(0, 6);
    const max = Math.max(0.05, ...shown.map((d) => Math.abs(d.delta)));
    if (!shown.length) box.append(el("p", { class: "muted small" }, "No single input moves this score by more than half a point."));
    for (const d of shown) {
      const w = (Math.abs(d.delta) / max) * 50;
      const bar = el("div", { class: "bar " + (d.delta >= 0 ? "pos" : "neg") }, el("i", { style: `width:${w}%` }));
      box.append(el("div", { class: "drv" }, el("div", { class: "nm" }, d.label, el("span", {}, d.value)), bar,
        el("b", { class: d.delta >= 0 ? "p" : "n" }, (d.delta >= 0 ? "+" : "") + (d.delta * 100).toFixed(1))));
    }
    box.append(el("p", { class: "muted small" }, `Model ${r.model_version}. A decision-support score, not a verdict.`));
  }

  async function initScorer() {
    const form = $("#claim-form"); if (!form) return;
    const schema = await window.ClaimIntel.schema();
    renderForm(form, schema);
    const out = $("#result");
    const ex = $("#examples");
    for (const [name, claim] of Object.entries(await window.ClaimIntel.examples())) {
      const b = el("button", { type: "button", class: "chip" }, name);
      b.addEventListener("click", () => { fill(form, claim); form.requestSubmit(); });
      ex.append(b);
    }
    $("#reset", form).addEventListener("click", () => { form.reset(); clearErrors(form); out.replaceChildren(el("p", { class: "muted" }, "Fill in the claim, or load an example, to see its score.")); });
    form.addEventListener("submit", async (e) => {
      e.preventDefault(); clearErrors(form);
      const claim = {};
      for (const f of schema) claim[f.key] = form.elements[f.key].value;
      try {
        const r = await window.ClaimIntel.score(claim);
        if (r.error) { showErrors(form, r.fields || {}); out.replaceChildren(el("div", { class: "note" }, "Please correct the highlighted fields.")); return; }
        renderResult(out, r);
      } catch (err) { out.replaceChildren(el("div", { class: "note" }, "Scoring failed: " + err.message)); }
    });
  }

  function table(head, rows, cls) {
    const t = el("table"), tb = el("tbody");
    t.append(el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))));
    for (const r of rows) tb.append(el("tr", cls ? { class: cls(r) } : {}, ...r.map((c) => el("td", {}, String(c)))));
    t.append(tb); return t;
  }
  async function initCard() {
    const root = $("#card"); if (!root) return;
    const c = await window.ClaimIntel.card();
    $("#m-auc").textContent = c.roc_auc.toFixed(2);
    $("#m-auc-ci").textContent = `95% CI ${c.roc_auc_95ci[0].toFixed(2)} to ${c.roc_auc_95ci[1].toFixed(2)}`;
    $("#m-claims").textContent = c.claims.toLocaleString();
    $("#m-frauds").textContent = `${c.frauds} fraud (${pct(c.frauds / c.claims, 1)})`;
    $("#t-bands").replaceChildren(table(["Band", "Claims", "Share", "Fraud rate"], c.band_table.map((b) => [b.band, b.claims, pct(b.share), pct(b.fraud_rate, 1)]), (r) => (r[0] === "HIGH" ? "hl" : "")));
    $("#t-capacity").replaceChildren(table(["Review the top", "Claims", "Fraud caught", "Precision", "Lift"], c.review_capacity.map((r) => [pct(r.review_share), r.claims_reviewed, pct(r.recall), pct(r.precision), r.lift + "x"])));
    $("#t-abl").replaceChildren(table(["Variant", "ROC-AUC", "PR-AUC"], c.ablations.map((a) => [a.variant, a.roc_auc.toFixed(3), a.pr_auc.toFixed(3)]), (r) => (r[0].startsWith("Final") ? "hl" : "")));
    $("#t-cal").replaceChildren(table(["Score range", "Claims", "Predicted", "Observed"], c.calibration.map((r) => [r.range, r.claims, pct(r.predicted, 1), pct(r.observed, 1)])));
  }

  window.addEventListener("DOMContentLoaded", () => { initScorer(); initCard(); });
})();
