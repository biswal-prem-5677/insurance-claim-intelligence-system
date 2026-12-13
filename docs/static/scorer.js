/* In-browser scorer used by the static demo. It evaluates the same models/model.json as the Python
   service (tests prove the two agree), so the demo runs the real model with no server. */
(function (root) {
  "use strict";
  const f32 = Math.fround;
  const fmt = (n) => String(Number(n.toPrecision(6)));
  const r4 = (x) => Math.round(x * 1e4) / 1e4;

  function createScorer(spec) {
    const schema = spec.schema;
    const byKey = Object.fromEntries(schema.map((f) => [f.key, f]));
    const numeric = schema.filter((f) => f.kind !== "choice").map((f) => f.key);
    const categorical = schema.filter((f) => f.kind === "choice").map((f) => f.key);
    const claimKeys = ["injury_claim", "property_claim", "vehicle_claim"];
    const trees = spec.trees.map((t) => ({ left: t.left, right: t.right, feature: t.feature, value: t.threshold.map(f32) }));

    function validate(raw) {
      const errors = {}, clean = {};
      if (raw === null || typeof raw !== "object" || Array.isArray(raw)) return { errors: { _: "Expected a JSON object with the claim fields." } };
      for (const f of schema) {
        let v = raw[f.key];
        if (v === undefined || v === null || (typeof v === "string" && !v.trim())) { errors[f.key] = "This field is required."; continue; }
        if (f.kind === "choice") {
          v = String(v).trim();
          const allowed = f.choices.map((c) => c[0]);
          allowed.includes(v) ? (clean[f.key] = v) : (errors[f.key] = "Choose one of: " + allowed.join(", "));
          continue;
        }
        const n = typeof v === "string" ? Number(v.replace(/,/g, "")) : Number(v);
        if (typeof v === "string" && !v.replace(/,/g, "").trim()) { errors[f.key] = "Enter a number."; continue; }
        if (Number.isNaN(n)) errors[f.key] = "Enter a number.";
        else if (!Number.isFinite(n)) errors[f.key] = "Enter a finite number.";
        else if (f.kind === "int" && !Number.isInteger(n)) errors[f.key] = "Enter a whole number.";
        else if (n < f.min || n > f.max) errors[f.key] = `Must be between ${fmt(f.min)} and ${fmt(f.max)}.`;
        else clean[f.key] = n;
      }
      const total = claimKeys.reduce((s, k) => s + (clean[k] || 0), 0);
      if (!Object.keys(errors).length && total <= 0) errors.injury_claim = "The total claim amount must be greater than zero.";
      return { errors, clean };
    }

    function vector(c) {
      const total = claimKeys.reduce((s, k) => s + c[k], 0);
      const derived = { total_claim: total, claim_to_premium: total / c.policy_annual_premium, vehicle_share: total ? c.vehicle_claim / total : 0, injury_share: total ? c.injury_claim / total : 0 };
      return spec.features.map((name) => {
        if (name.includes("=")) { const i = name.indexOf("="); return c[name.slice(0, i)] === name.slice(i + 1) ? 1 : 0; }
        return name in derived ? derived[name] : c[name];
      });
    }
    function probability(c) {
      const x = vector(c).map(f32);
      let m = spec.base_margin;
      for (const t of trees) {
        let node = 0;
        while (t.left[node] !== -1) node = x[t.feature[node]] < t.value[node] ? t.left[node] : t.right[node];
        m += t.value[node];
      }
      return 1 / (1 + Math.exp(-m));
    }
    function drivers(c, p) {
      const groups = numeric.concat(categorical).filter((k) => !claimKeys.includes(k)).map((k) => [k]);
      groups.push(claimKeys.slice());
      return groups.map((g) => {
        const probe = Object.assign({}, c); for (const k of g) probe[k] = spec.baseline[k];
        const delta = p - probability(probe);
        let label, value;
        if (g.length > 1) { label = "Claim amounts"; value = "$" + Math.round(g.reduce((s, k) => s + c[k], 0)).toLocaleString("en-US") + " total"; }
        else {
          const f = byKey[g[0]]; label = f.label.split(" (")[0];
          value = f.kind === "choice" ? (f.choices.find((x) => x[0] === c[g[0]]) || [0, c[g[0]]])[1] : fmt(c[g[0]]);
        }
        return { fields: g, label, value: String(value), delta };
      }).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
    }
    function warnings(c) {
      const out = [];
      for (const [k, [lo, hi]] of Object.entries(spec.train_range)) {
        if (c[k] < lo || c[k] > hi) out.push(`${byKey[k].label.split(" (")[0]} is outside the range the model was trained on (${fmt(lo)} to ${fmt(hi)}); treat the score with extra caution.`);
      }
      return out;
    }
    function score(raw) {
      const { errors, clean } = validate(raw);
      if (Object.keys(errors).length) return { error: true, fields: errors };
      const p = probability(clean);
      return { probability: r4(p), band: p >= spec.bands.high ? "HIGH" : "LOW", base_rate: spec.base_rate,
               drivers: drivers(clean, p).map((d) => Object.assign(d, { delta: r4(d.delta) })), warnings: warnings(clean), model_version: spec.version };
    }
    return { score, validate, vector, probability };
  }

  root.createScorer = createScorer;
  if (typeof module !== "undefined" && module.exports) module.exports = { createScorer };
})(typeof window !== "undefined" ? window : globalThis);
