(async function () {
  const base = document.body.dataset.base || "/data/";
  try {
    const [graph, leads] = await Promise.all([fetch(base + "graph.json").then((r) => r.json()), fetch(base + "leads.json").then((r) => r.json())]);
    window.initGraph(graph, leads);
  } catch (e) {
    document.getElementById("info").textContent = "Could not load the network data: " + e.message;
  }
})();
