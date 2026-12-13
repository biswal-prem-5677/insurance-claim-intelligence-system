/* Browser-only environment for the static demo: everything runs locally from data/model.json. */
(function () {
  const spec = fetch("data/model.json").then((r) => r.json());
  const scorer = spec.then((s) => window.createScorer(s));
  window.ClaimIntel = {
    schema: () => spec.then((s) => s.schema),
    examples: () => spec.then((s) => s.examples),
    card: () => spec.then((s) => s.card),
    score: (claim) => scorer.then((sc) => sc.score(claim)),
  };
})();
