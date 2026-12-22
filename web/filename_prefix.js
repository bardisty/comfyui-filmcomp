// ComfyUI fills in %date:yyyy-MM-dd% and %Node.widget% in filename_prefix, but only for its own save nodes. Do the same
// for FilmComp's writers. The value is filled in as the prompt is built, so the saved workflow keeps the token.
const { app } = window.comfyAPI.app;
const { applyTextReplacements } = window.comfyAPI.utils;

const WRITERS = new Set(["FilmCompWriteVideo", "FilmCompFinishVideo"]);

app.registerExtension({
  name: "FilmComp.FilenamePrefix",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!WRITERS.has(nodeData.name)) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = created?.apply(this, args);
      const widget = this.widgets?.find((w) => w.name === "filename_prefix");
      if (widget) {
        widget.serializeValue = () =>
          typeof widget.value === "string" ? applyTextReplacements(app, widget.value) : widget.value;
      }
      return result;
    };
  },
});
