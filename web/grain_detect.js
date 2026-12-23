// Share the measurement controls between Film Grain Match and Match Film Optics.
const { app } = window.comfyAPI.app;

const NODE_IDS = new Set(["FilmCompGrainMatch", "FilmCompMatchFilmOptics"]);
const AUTO = "Automatic", ONCE = "Measure once", MANUAL = "Manual";
const panels = new WeakMap();
let requestId = Date.now();

function mode(value) {
  return value === true ? ONCE : value === false ? MANUAL : value;
}

function find(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function setWidget(node, name, value) {
  const widget = find(node, name);
  if (!widget || widget.value === value) return;
  widget.value = value;
  widget.callback?.(value, app.canvas, node);
}

function linked(node) {
  const slot = node.inputs?.findIndex((input) => input.name === "auto_detect");
  return slot >= 0 && node.isInputConnected(slot);
}

function measurementPanel(node, name) {
  const row = document.createElement("div");
  row.className = "filmcomp-measurement";
  const status = document.createElement("span");
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Remeasure";
  row.append(status, button);
  Object.assign(row.style, {
    display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px",
    color: "var(--input-text, #ddd)", font: "12px sans-serif", padding: "0 4px",
  });
  Object.assign(status.style, { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" });
  Object.assign(button.style, {
    cursor: "pointer", border: "1px solid var(--border-color, #666)", borderRadius: "6px",
    background: "var(--comfy-input-bg, #222)", color: "inherit", padding: "4px 10px", font: "inherit",
  });

  // Only the last successful measurement belongs in the saved workflow.
  let record = "", values = null, result = null;
  let attempt = null, pending = false;
  function refresh() {
    const connected = linked(node);
    const current = connected ? result?.mode : mode(find(node, "auto_detect")?.value);
    if (attempt && (connected || current !== attempt.mode)) {
      attempt = null;
      pending = false;
      result = null;
    }
    const adjusted = values && Object.entries(values).some(([k, v]) => find(node, k)?.value !== v);
    button.disabled = connected;
    button.title = button.disabled ? "Measurement is controlled by a connection." :
      "Measure on the next Run. In Manual, update the controls once. In Automatic, keep following the footage.";
    let label;
    if (result?.failed && result.mode === current) label = "Measurement failed";
    else if (pending || (!connected && current === ONCE)) label = "Measure on next run";
    else if (current === AUTO && adjusted) label = "Edits reset on Run";
    else if (current === MANUAL && result?.changed) label = "Inputs changed";
    else if (adjusted) label = "Adjusted";
    else if (values) label = "Measured";
    else label = current === MANUAL ? "Manual values" : "Not measured yet";
    status.textContent = status.title = label;
    status.style.color = (label === "Measurement failed" || label === "Inputs changed" || label === "Edits reset on Run")
      ? "var(--p-yellow-400, #f5c542)" : "inherit";
  }
  const widget = node.addDOMWidget(name, "filmcomp_measurement", row, {
    serialize: true, getMinHeight: () => 30, getMaxHeight: () => 30,
    getValue: () => record,
    setValue: (value) => {
      record = typeof value === "string" ? value.replace(/^!/, "") : "";
      try { values = record ? JSON.parse(record).values : null; }
      catch { record = ""; values = null; }
      refresh();
    },
  });
  // Give each click a distinct prompt. After a bypass or failed measurement keep
  // that prompt stable so another Run can reuse it, including downstream exports.
  widget.serializeValue = () => attempt?.prompt ?? record;
  button.addEventListener("click", () => {
    if (linked(node)) return;
    result = null;
    const current = mode(find(node, "auto_detect")?.value);
    if (current !== AUTO) setWidget(node, "auto_detect", ONCE);
    attempt = {
      mode: current === AUTO ? AUTO : ONCE,
      prompt: JSON.stringify({ ...JSON.parse(record || "{}"), request: ++requestId }),
    };
    pending = true;
    refresh();
    node.setDirtyCanvas?.(true, true);
    node.graph?.change?.();
  });
  // Only wrap the controls that existed before the panel. Keep all native widget callbacks.
  for (const control of node.widgets) {
    if (control === widget) continue;
    const previous = control.callback;
    control.callback = function (...args) {
      const ret = previous?.apply(this, args);
      refresh();
      return ret;
    };
  }
  panels.set(node, { refresh, update(info) {
    result = info;
    pending = false;
    if (info?.state) {
      attempt = null;
      widget.value = info.state;
    }
    refresh();
  } });
  return { widget };
}

app.registerExtension({
  name: "FilmComp.GrainMatchDetect",
  getCustomWidgets() {
    return { FILMCOMP_MEASUREMENT: measurementPanel };
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_IDS.has(nodeData.name)) return;
    const proto = nodeType.prototype;
    const onConnectionsChange = proto.onConnectionsChange;
    proto.onConnectionsChange = function (...args) {
      const ret = onConnectionsChange?.apply(this, args);
      panels.get(this)?.refresh();
      return ret;
    };
    const configure = proto.configure;
    proto.configure = function (data, ...args) {
      // Convert both serialization formats before the combo can replace an old false with its default.
      const index = this.widgets?.findIndex((w) => w.name === "auto_detect");
      const named = data.widgets_values_named;
      if (typeof named?.auto_detect === "boolean") named.auto_detect = mode(named.auto_detect);
      if (typeof data.widgets_values?.[index] === "boolean") {
        data.widgets_values[index] = mode(data.widgets_values[index]);
      }
      const ret = configure.call(this, data, ...args);
      panels.get(this)?.refresh();
      return ret;
    };
    const onExecuted = proto.onExecuted;
    proto.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const info = message?.filmcomp_measurement?.[0];
      const detected = message?.filmcomp_detected?.[0];
      // A cached result from a previous mode must not overwrite a newer manual edit.
      if (info && !linked(this) && mode(find(this, "auto_detect")?.value) !== info.mode) return;
      if (detected) {
        for (const [name, value] of Object.entries(detected)) {
          if (name === "auto_detect" && linked(this)) continue;
          setWidget(this, name, name === "auto_detect" ? mode(value) : value);
        }
      }
      panels.get(this)?.update(info);
      if (detected) {
        this.setDirtyCanvas?.(true, true);
        this.graph?.change?.();
      }
    };
  },
});
