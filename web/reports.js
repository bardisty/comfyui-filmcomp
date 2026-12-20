// Every FilmComp node that reports something after a run (crop sizes, fill percentages, grain by tone, warnings)
// shows it in a read-only box at the bottom of the node, sized to the text, so it can be read without wiring a
// Preview Any node. Warnings come first in each report.
import { installMemoryEstimate } from "./working_memory.js";

const { app } = window.comfyAPI.app;

const WIDGET = "report";
const LINE = 15; // px per line at the box's font size
const PAD = 12; // the box's vertical padding
const MAX = 24 * LINE + PAD; // longer reports scroll inside the box
const boxes = new WeakMap(); // node -> { box, text, height }

// before the first layout: lines, with wrapping estimated from the node width (monospace, ~6.6 px per character)
function estimate(node, text) {
  const perLine = Math.max(Math.floor((node.size[0] - 40) / 6.6), 20);
  const lines = text.split("\n").reduce((n, line) => n + Math.max(1, Math.ceil(line.length / perLine)), 0);
  return Math.min(lines * LINE + PAD, MAX);
}

function setHeight(r, h) {
  r.height = h;
  // fixed on all three, so a flex layout (Nodes 2.0) can neither stretch nor squash the box
  r.box.style.height = r.box.style.minHeight = r.box.style.maxHeight = h + "px";
}

// the classic canvas needs the node resized around the box; Nodes 2.0 lays the node out itself, and computeSize there
// would also count the hidden advanced widgets
function fit(node, exact) {
  if (app.extensionManager?.setting?.get?.("Comfy.VueNodes.Enabled")) {
    node.setDirtyCanvas?.(true, true);
    return;
  }
  const size = node.computeSize();
  // Inspect Repair also has a resizable player. Keep the height the user chose for it.
  if (node.type === "FilmCompInspectRepair") {
    exact = false;
    // Classic leaves an extra widget row between the player and its report.
    boxes.get(node).box.style.translate = "0 -15px";
  }
  node.setSize([Math.max(node.size[0], size[0]), exact ? size[1] : Math.max(node.size[1], size[1])]);
  node.setDirtyCanvas?.(true, true);
}

function makeBox() {
  const box = document.createElement("div");
  Object.assign(box.style, {
    flex: "0 0 auto",
    alignSelf: "flex-start",
    width: "100%",
    boxSizing: "border-box",
    overflowY: "auto",
    padding: PAD / 2 + "px 6px",
    borderRadius: "6px",
    background: "var(--comfy-input-bg, #222)",
    color: "var(--input-text, #ddd)",
    cursor: "text",
    userSelect: "text",
  });
  // the text lives in its own element, whose height is the text's whatever the box is stretched to
  const text = document.createElement("div");
  Object.assign(text.style, {
    whiteSpace: "pre-wrap",
    overflowWrap: "anywhere",
    font: `11px/${LINE}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`,
  });
  box.appendChild(text);
  // scrolling a long report must not zoom the canvas
  box.addEventListener("wheel", (e) => {
    if (box.scrollHeight > box.clientHeight) e.stopPropagation();
  }, { passive: true });
  return { box, text, height: 0, message: "" };
}

function reportLine(line) {
  const el = document.createElement("div");
  el.textContent = line || "\u00a0";
  if (line.startsWith("WARNING")) el.style.color = "var(--p-yellow-400, #f5c542)";
  return el;
}

function showReport(node, message, content) {
  let r = boxes.get(node);
  if (!r) {
    r = makeBox();
    const widget = node.addDOMWidget(WIDGET, "filmcomp_report", r.box, {
      serialize: false,
      hideOnZoom: false,
      getValue: () => r.message,
      setValue: () => {},
      getMinHeight: () => r.height,
      getMaxHeight: () => r.height,
    });
    widget.serialize = false;
    boxes.set(node, r);
  }
  r.message = message;
  if (content) r.text.replaceChildren(content);
  else r.text.replaceChildren(...message.split("\n").map(reportLine));
  setHeight(r, estimate(node, message));
  r.box.scrollTop = 0;
  fit(node, false);
  // once laid out at its real width, size the box to the text exactly
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (r.message !== message || !r.text.isConnected || r.text.offsetHeight === 0) return;
    setHeight(r, Math.min(r.text.offsetHeight + PAD, MAX));
    fit(node, true);
  }));
}

app.registerExtension({
  name: "FilmComp.Reports",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!nodeData.name?.startsWith("FilmComp")) return;
    if (nodeData.name === "FilmCompWorkingResolution") installMemoryEstimate(nodeType.prototype, showReport);
    // The classic canvas adds a video player after the first export. Its serialize
    // flag excludes it from the workflow, but prompts check options.serialize.
    // Sending an extra input on the next Run would write the same file again.
    if (["FilmCompWriteVideo", "FilmCompFinishVideo", "FilmCompPreviewVideo"].includes(nodeData.name)) {
      const add = nodeType.prototype.addDOMWidget;
      nodeType.prototype.addDOMWidget = function (name, type, element, options, ...rest) {
        if (name === "video-preview") options = { ...options, serialize: false };
        return add.call(this, name, type, element, options, ...rest);
      };
    }
    // Check Shot has only sockets. The default width leaves room for barely three words per line.
    if (nodeData.name === "FilmCompCheckShot") {
      const created = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function (...args) {
        const result = created?.apply(this, args);
        this.setSize([Math.max(460, this.size[0]), this.size[1]]);
        return result;
      };
    }
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const text = message?.text;
      if (Array.isArray(text) && text.length) showReport(this, text.join("\n"));
    };
  },
});
