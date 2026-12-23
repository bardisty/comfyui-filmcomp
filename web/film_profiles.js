// Load Film Profile lists the files that were there when the page loaded. After Save Film Profile writes one, refresh
// the lists, and choose the new file in the nodes that had none to choose.
const { app } = window.comfyAPI.app;

function* nodesOf(graph) {
  for (const node of graph?.nodes ?? graph?._nodes ?? []) {
    yield node;
    if (node.subgraph) yield* nodesOf(node.subgraph);
  }
}

const picker = node => node.widgets?.find(widget => widget.name === "filename");

async function refresh(filename) {
  const root = app.rootGraph ?? app.graph;
  const loaders = [...nodesOf(root)].filter(node => node.comfyClass === "FilmCompLoadFilmProfile" && picker(node));
  if (loaders.length && loaders.every(node => picker(node).options.values.includes?.(filename))) return;
  // A placeholder such as "Save a profile, then refresh ComfyUI" is the only entry without a file extension.
  const waiting = loaders.filter(node => !String(picker(node).value).endsWith(".json"));
  await app.refreshComboInNodes();
  for (const node of waiting) {
    const widget = picker(node);
    widget.value = filename;
    widget.callback?.(filename, app.canvas, node);
  }
  app.canvas?.setDirty(true, true);
}

app.registerExtension({
  name: "FilmComp.FilmProfiles",
  async beforeRegisterNodeDef(nodeType, data) {
    if (data.name !== "FilmCompSaveFilmProfile") return;
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      executed?.apply(this, arguments);
      const filename = message?.filmcomp_profile?.[0];
      if (filename) refresh(filename).catch(error => console.warn("[FilmComp] Couldn't refresh the film profiles", error));
    };
  },
});
