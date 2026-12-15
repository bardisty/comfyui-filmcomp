// Film Grain Match and Match Film Optics: after a run with auto_detect on, write the detected values into the node's widgets.
// The node switches auto_detect off in the same message, so the values become the starting point for tuning.
const { app } = window.comfyAPI.app;

const NODE_IDS = new Set(["FilmCompGrainMatch", "FilmCompMatchFilmOptics"]);

app.registerExtension({
  name: "FilmComp.GrainMatchDetect",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_IDS.has(nodeData.name)) return;
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const detected = message?.filmcomp_detected?.[0];
      if (!detected) return;
      for (const [name, value] of Object.entries(detected)) {
        const widget = this.widgets?.find((w) => w.name === name);
        if (!widget) continue;
        widget.value = value;
        widget.callback?.(value, app.canvas, this);
      }
      this.setDirtyCanvas?.(true, true);
      app.graph?.change?.();
    };
  },
});
