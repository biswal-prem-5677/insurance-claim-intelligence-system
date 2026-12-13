// Checks that the browser scorer (claim_intel/static/scorer.js) agrees with the Python scorer.
// Run: node tests/parity.js
const fs = require("fs");
const path = require("path");
const { createScorer } = require("../claim_intel/static/scorer.js");

const root = path.join(__dirname, "..");
const spec = JSON.parse(fs.readFileSync(path.join(root, "models", "model.json"), "utf8"));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures", "parity.json"), "utf8"));
const scorer = createScorer(spec);

let failures = 0, valid = 0, invalid = 0, worst = 0;
const fail = (i, msg) => { failures++; if (failures <= 10) console.error(`case ${i}: ${msg}`); };

cases.forEach((c, i) => {
  const r = scorer.score(c.input);
  if (c.error) {
    invalid++;
    const got = r.error ? Object.keys(r.fields).sort() : [];
    if (JSON.stringify(got) !== JSON.stringify(c.error)) fail(i, `invalid fields ${JSON.stringify(got)} != ${JSON.stringify(c.error)}`);
    return;
  }
  valid++;
  if (r.error) return fail(i, "rejected a valid claim: " + JSON.stringify(r.fields));
  worst = Math.max(worst, Math.abs(r.probability - c.probability));
  if (Math.abs(r.probability - c.probability) > 2e-4) fail(i, `probability ${r.probability} != ${c.probability}`);
  if (r.band !== c.band) fail(i, `band ${r.band} != ${c.band}`);
  if (JSON.stringify(r.warnings) !== JSON.stringify(c.warnings)) fail(i, "warnings differ");
  const got = Object.fromEntries(r.drivers.map((d) => [d.label, d.delta]));
  for (const [label, delta] of Object.entries(c.drivers)) if (!(label in got) || Math.abs(got[label] - delta) > 3e-4) fail(i, `driver ${label}: ${got[label]} != ${delta}`);
});

console.log(`parity: ${valid} valid + ${invalid} invalid cases, max probability difference ${worst.toExponential(2)}`);
if (failures) { console.error(`${failures} mismatches`); process.exit(1); }
console.log("OK: the browser scorer matches the Python scorer");
