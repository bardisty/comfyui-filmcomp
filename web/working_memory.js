// Show a pre-run estimate in the same space that holds the measured report after Run.
const { api } = window.comfyAPI.api;
const estimates = new WeakMap();
const settings = ["working_resolution", "prevent_upscaling", "start_frame", "frame_count"];
const widget = (node, name) => node.widgets?.find((w) => w.name === name)?.value;
const linked = (node, name) => {
  const slot = node.inputs?.findIndex((input) => input.name === name);
  return slot >= 0 && node.isInputConnected(slot);
};

function selection(node) {
  const slot = node.inputs?.findIndex((input) => input.name === "video");
  const loader = slot >= 0 && node.getInputNode(slot);
  if (loader?.type !== "LoadVideo") return { notice: "Connect Load Video to estimate image RAM." };
  if (linked(loader, "file") || settings.some((key) => linked(node, key))) {
    return { notice: "RAM estimate unavailable for linked settings." };
  }
  const file = widget(loader, "file");
  if (!file || typeof file !== "string") return { notice: "Choose a video to estimate image RAM." };
  const params = new URLSearchParams({ file });
  for (const key of settings) params.set(key, String(widget(node, key)));
  // Only decides whether an odd-sized clip can load, so a linked value doesn't hide the estimate.
  const delivery = "deliver_at_source_resolution";
  if (!linked(node, delivery)) params.set(delivery, String(widget(node, delivery)));
  return { query: params.toString(), loader: loader.id };
}

function panel(data, refresh) {
  const box = document.createElement("div");
  box.className = "filmcomp-working-memory";
  box.setAttribute("role", "status");
  box.title = "Estimate for this image batch only. Audio, other nodes and cached results use additional RAM.";
  Object.assign(box.style, { font: "12px/17px sans-serif", whiteSpace: "normal" });
  const line = (label, value, warn = false) => {
    const row = document.createElement("div");
    row.textContent = label;
    if (warn) row.style.color = "var(--p-yellow-400, #f5c542)";
    if (value) {
      Object.assign(row.style, { display: "flex", justifyContent: "space-between", gap: "6px", flexWrap: "wrap" });
      const amount = document.createElement("span");
      amount.textContent = value;
      row.append(amount);
    }
    box.append(row);
    return row;
  };
  if (refresh) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "↻";
    button.title = "Refresh RAM estimate";
    button.setAttribute("aria-label", button.title);
    Object.assign(button.style, { float: "right", cursor: "pointer", marginLeft: "6px", background: "transparent",
      color: "inherit", border: "0", fontSize: "18px", lineHeight: "18px", padding: "0 2px" });
    button.addEventListener("click", refresh);
    box.append(button);
  }
  if (data.memory) {
    line("Estimated image RAM", data.memory).style.fontWeight = "600";
    line(data.selection, data.available ? data.available + " available" : "").style.opacity = "0.85";
  }
  if (data.notice) line(data.notice);
  if (data.warning) {
    line(data.warning, null, true);
    line(data.suggestion);
  }
  return box;
}

function observe(node, show) {
  let last, request;
  const display = (data, retry) => {
    const content = panel(data, retry ? () => update(true) : null);
    const message = [data.memory, data.selection, data.available, data.notice, data.warning, data.suggestion]
      .filter(Boolean).join("\n");
    show(node, message, content);
  };
  const update = async (force = false) => {
    if (!node.graph) return;
    const current = selection(node);
    const key = JSON.stringify(current);
    if (!force && key === last) return;
    last = key;
    request?.abort();
    if (!current.query) return display(current, false);
    const controller = new AbortController();
    request = controller;
    const timeout = setTimeout(() => controller.abort(), 10000);
    let data;
    try {
      const response = await api.fetchApi("/filmcomp/working-memory?" + current.query,
        { cache: "no-store", signal: controller.signal });
      if (!response.ok) throw new Error();
      data = await response.json();
    } catch {
      data = { notice: "RAM estimate unavailable. Refresh to retry." };
    } finally {
      clearTimeout(timeout);
    }
    if (request === controller && node.graph && key === JSON.stringify(selection(node))) display(data, true);
  };
  // Load Video can change through uploads, undo or a workflow restore without a widget callback.
  // Compare local values only. No server request while the selection stays unchanged.
  const timer = setInterval(update, 350);
  return {
    executed() {
      request?.abort();
      request = null;
      last = JSON.stringify(selection(node));
    },
    stop() {
      clearInterval(timer);
      request?.abort();
      request = null;
    },
  };
}

export function installMemoryEstimate(proto, show) {
  const added = proto.onAdded, executed = proto.onExecuted, removed = proto.onRemoved;
  proto.onAdded = function (...args) {
    const result = added?.apply(this, args);
    estimates.get(this)?.stop();
    estimates.set(this, observe(this, show));
    return result;
  };
  proto.onExecuted = function (...args) {
    estimates.get(this)?.executed();
    return executed?.apply(this, args);
  };
  proto.onRemoved = function (...args) {
    estimates.get(this)?.stop();
    estimates.delete(this);
    return removed?.apply(this, args);
  };
}
