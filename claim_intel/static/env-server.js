/* Server-backed environment for the shared UI (the browser demo swaps this for an in-browser scorer). */
window.ClaimIntel = {
  schema: () => fetch("/api/schema").then((r) => r.json()),
  examples: () => fetch("/api/examples").then((r) => r.json()),
  card: () => fetch("/api/model").then((r) => r.json()),
  score: async (claim) => {
    const r = await fetch("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(claim) });
    const j = await r.json();
    if (r.status === 422) return { error: true, fields: j.fields };
    if (!r.ok) throw new Error(j.message || "request failed");
    return j;
  },
};
