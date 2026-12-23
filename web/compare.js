import { Comparison } from "./compare_view.js";
import { Inspection } from "./inspect_repair.js";

const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;
const style = document.createElement("link");
style.rel = "stylesheet";
style.href = new URL("compare.css", import.meta.url).href;
document.head.append(style);

const icons = {
  play: "M6 4L19 12L6 20Z",
  pause: "M7 5V19M17 5V19",
  prev: "M5 5V19M19 5L9 12L19 19Z",
  next: "M19 5V19M5 5L15 12L5 19Z",
  crop: "M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15M8 12H16M12 8V16",
  expand: "M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15",
};
const icon = name => `<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[name]}"/></svg>`;

function controls() {
  const root = document.createElement("div");
  root.className = "filmcomp-compare";
  root.innerHTML = `
    <div class="fc-empty" role="status">Connect A and B, then run to compare.</div>
    <div class="fc-player" hidden>
      <div class="fc-bar">
        <select aria-label="Comparison mode" data-id="mode">
          <option value="vertical">Vertical wipe</option><option value="horizontal">Horizontal wipe</option>
          <option value="side">Side by side</option><option value="a">A only</option>
          <option value="b">B only</option><option value="difference">Difference</option>
        </select>
        <select data-id="gain" aria-label="Difference gain" hidden>
          <option>1×</option><option>2×</option><option selected>4×</option><option>8×</option>
          <option>16×</option><option>32×</option>
        </select>
        <button type="button" data-id="mask" aria-pressed="false" title="Show mask in yellow">Mask</button>
        <span class="fc-grow"></span>
        <button type="button" data-id="crop" aria-pressed="false" aria-label="Zoom to region" title="Drag a box to zoom. Shift-drag to pan. To zoom at the pointer, click the picture and turn the wheel.">${icon("crop")}</button>
        <select data-id="zoom" aria-label="Zoom">
          <option value="0">Fit</option><option value="1">100%</option><option value="2">200%</option>
          <option value="4">400%</option><option value="8">800%</option><option value="box" hidden>Crop</option>
        </select>
        <button type="button" data-id="expand" aria-label="Full screen" title="Full screen">${icon("expand")}</button>
      </div>
      <div class="fc-screen">
        <canvas tabindex="0" data-capture-wheel="true" aria-label="Drag to wipe. Shift-drag to pan. Click, then turn the wheel to zoom. Double-click to fit."></canvas>
        <span class="fc-tag fc-a">A</span><span class="fc-tag fc-b">B</span>
        <span class="fc-wait" role="status" hidden>Loading…</span>
      </div>
      <div class="fc-bar">
        <button type="button" data-id="prev" aria-label="Previous frame" title="Previous frame (←). Shift+← goes back 10.">${icon("prev")}</button>
        <button type="button" data-id="play" aria-label="Play" title="Play or pause (Space)">${icon("play")}</button>
        <button type="button" data-id="next" aria-label="Next frame" title="Next frame (→). Shift+→ goes forward 10.">${icon("next")}</button>
        <input type="range" min="0" value="0" step="1" aria-label="Frame" title="Home and End go to the first and last frame." data-id="scrub">
        <output data-id="counter" title="Current frame / last frame (starting at 0)"></output>
        <button type="button" data-id="hold" aria-pressed="false" title="Hold to see A (A)">Hold A</button>
      </div>
      <div class="fc-info"></div>
    </div>`;
  const items = Object.fromEntries([...root.querySelectorAll("[data-id]")].map(el => [el.dataset.id, el]));
  return { root, ...items, canvas: root.querySelector("canvas"), player: root.querySelector(".fc-player"),
    empty: root.querySelector(".fc-empty"), info: root.querySelector(".fc-info"), wait: root.querySelector(".fc-wait") };
}

// A zoom that isn't in the menu, from the wheel, a box or Focus, shows as its own percentage.
function showZoom(u, view) {
  const other = u.zoom.querySelector("[value=box]");
  other.textContent = Math.round(100 * view.scale) + "%";
  u.zoom.value = String(view.scale);
  if (!u.zoom.value) u.zoom.value = "box";
}

// Hold just the displayed frame and a small look-ahead window. Evicted and late bitmaps must
// release their decoded pixels, even when a scrub or a fresh execution beats the HTTP response.
class Player {
  constructor(ui, view) {
    this.ui = ui;
    this.view = view;
    this.cache = new Map();
    this.index = 0;
  }

  load(meta, again) {
    this.pause();
    this.retain([]);
    this.view.frame?.close();
    this.view.setFrame(null);
    const invalid = meta && ![meta.count, meta.width, meta.height].every(n => Number.isSafeInteger(n) && n > 0);
    if (invalid) meta = null;
    if (!again && this.meta?.first !== meta?.first) this.index = 0;
    this.meta = meta;
    const u = this.ui;
    u.counter.textContent = "";
    u.empty.hidden = !!meta;
    u.player.hidden = !meta;
    if (!meta) {
      u.empty.textContent = invalid ? "Invalid preview. Check the frame range and run again." :
        u.inspection ? "Inspection disabled." : "Comparison disabled.";
      return;
    }
    const { width, height, first, count, fps, framesA, framesB } = meta;
    this.lookahead = Math.max(1, Math.min(4, Math.floor(32e6 / (width * height * (meta.mask || meta.inspection ? 12 : 8)))));
    this.view.configure?.(meta);
    u.mask.hidden = !meta.mask;
    if (!meta.mask) {
      this.view.mask = false;
      u.mask.setAttribute("aria-pressed", false);
    }
    u.scrub.min = first;
    u.scrub.max = first + count - 1;
    for (const control of [u.prev, u.play, u.next, u.scrub]) control.disabled = count === 1;
    const detail = [...(meta.past == null ? [] : [`start_frame ${meta.past} is past the end, so this starts at 0`]),
      `${width} × ${height}${meta.resized ? " scaled" : ""}`, `${fps} fps`, `${count} frame${count === 1 ? "" : "s"}`];
    if (meta.inspection) detail.push(`${this.view.flags.length} flagged`);
    if (meta.scaled) detail.push(`${meta.scaled.clip} upscaled from ${meta.scaled.width} × ${meta.scaled.height}`);
    if (framesA !== framesB) {
      if (Math.min(framesA, framesB) === 1) detail.push(`${framesA === 1 ? "A" : "B"} held`);
      else detail.push(`A ${framesA} / B ${framesB} (shorter clip)`);
    }
    u.info.textContent = detail.join("  |  ");
    this.seek(Math.min(this.index, count - 1));
  }

  retain(indices) {
    for (const [i, entry] of this.cache) {
      if (indices.includes(i)) continue;
      this.cache.delete(i);
      entry.controller.abort();
      if (entry.image !== this.view.frame) entry.image?.close();
    }
  }

  async fetch(index, entry) {
    const q = new URLSearchParams({ type: "temp", subfolder: this.meta.subfolder, filename: index + ".png" });
    const signal = entry.controller.signal;
    try {
      const response = await api.fetchApi("/view?" + q, { signal });
      if (!response.ok) throw Error(response.statusText);
      const image = await createImageBitmap(await response.blob(), { colorSpaceConversion: "none" });
      if (signal.aborted) return image.close();
      entry.image = image;
    } catch (error) {
      if (signal.aborted) return;
      entry.error = error;
    }
    if (index === this.index) this.present();
  }

  seek(index) {
    const { first, count } = this.meta;
    this.index = (index + count) % count;
    if (this.shown) this.shown.index = this.index;
    this.ui.scrub.value = first + this.index;
    const wanted = Array.from({ length: Math.min(count, this.playing ? this.lookahead + 1 : 1) },
      (_, k) => (this.index + k) % count);
    this.retain(wanted);
    for (const i of wanted) {
      if (this.cache.has(i)) continue;
      const entry = { controller: new AbortController() };
      this.cache.set(i, entry);
      this.fetch(i, entry);
    }
    this.present();
  }

  present() {
    const entry = this.cache.get(this.index);
    if (!entry) return;
    const u = this.ui;
    if (entry.error) {
      console.warn("[FilmComp] Preview unavailable", entry.error);
      // A cached result from an earlier run can refer to a superseded folder.
      this.retry++;
      this.load(null);
      u.empty.textContent = "Frame unavailable. Run the node again to refresh the preview.";
      return;
    }
    u.wait.hidden = !!entry.image || (this.playing && !!this.view.frame);
    if (!entry.image) return;
    if (this.view.frame !== entry.image) {
      // On short loops the previous pair can still be in the look-ahead window.
      const previous = this.view.frame;
      if (previous && !Array.from(this.cache.values()).some(e => e.image === previous)) previous.close();
      this.view.setFrame(entry.image, this.meta, this.index);
    }
    u.counter.textContent = `${this.meta.first + this.index} / ${u.scrub.max}`;
    showZoom(u, this.view);
  }

  toggle() {
    if (!this.meta || this.meta.count < 2) return;
    if (this.playing) return this.pause();
    this.playing = true;
    this.ui.play.innerHTML = icon("pause");
    this.ui.play.setAttribute("aria-label", "Pause");
    this.seek(this.index);
    const interval = 1000 / this.meta.fps;
    let next = performance.now() + interval;
    const tick = now => {
      if (!this.playing) return;
      if (!this.ui.root.isConnected || document.hidden) return this.pause();
      // Never advance past a pair that's still loading.
      if (now >= next && this.cache.get(this.index)?.image) {
        this.seek(this.index + 1);
        next = Math.max(next + interval, now);
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    cancelAnimationFrame(this.raf);
    this.playing = false;
    this.ui.play.innerHTML = icon("play");
    this.ui.play.setAttribute("aria-label", "Play");
    this.retain([this.index]);
    this.ui.wait.hidden = !!this.cache.get(this.index)?.image;
  }
}

function bind(u, view, player, save) {
  const { root, canvas } = u;
  let drag;
  const update = () => {
    const mode = view.hold ? "a" : view.mode;
    root.dataset.mode = mode;
    u.gain.hidden = view.mode !== "difference";
    u.mask.setAttribute("aria-pressed", view.mask);
    u.hold.setAttribute("aria-pressed", view.hold);
    canvas.style.cursor = u.crop.ariaPressed === "true" ? "crosshair" :
      view.wipe ? (mode === "horizontal" ? "ns-resize" : "ew-resize") : "grab";
    showZoom(u, view);
    view.draw();
  };
  // Something the workflow keeps: the mode, the gain or the zoom
  const changed = () => { update(); save(); };
  function jump(index) {
    if (!player.meta) return;
    player.pause();
    player.seek(index);
  }
  view.connect?.(u, jump, update, changed);
  const fit = () => {
    view.zoom(0);
    changed();
  };
  u.mode.onchange = () => { view.mode = u.mode.value; changed(); };
  u.gain.onchange = () => { view.gain = parseInt(u.gain.value, 10); changed(); };
  u.zoom.onchange = () => { view.zoom(Number(u.zoom.value)); changed(); };
  u.mask.onclick = () => { view.mask = !view.mask; update(); };
  u.crop.onclick = () => {
    u.crop.setAttribute("aria-pressed", u.crop.ariaPressed !== "true");
    update();
  };
  u.expand.hidden = !document.fullscreenEnabled;
  u.expand.onclick = async () => {
    try {
      if (document.fullscreenElement === root) await document.exitFullscreen();
      else await root.requestFullscreen();
    } catch (error) {
      console.warn("[FilmComp] Full screen unavailable", error);
    }
  };
  root.onfullscreenchange = () => {
    u.expand.title = document.fullscreenElement === root ? "Exit full screen" : "Full screen";
    u.expand.setAttribute("aria-label", u.expand.title);
    if (document.fullscreenElement === root) canvas.focus();
  };
  u.scrub.oninput = () => jump(Number(u.scrub.value) - player.meta.first);
  u.prev.onclick = () => jump(player.index - 1);
  u.next.onclick = () => jump(player.index + 1);
  u.play.onclick = () => player.toggle();
  u.hold.onpointerdown = e => {
    u.hold.setPointerCapture(e.pointerId);
    view.hold = true;
    update();
  };
  u.hold.onlostpointercapture = () => { view.hold = false; update(); };

  function move(e) {
    if (!drag || drag.id !== e.pointerId) return;
    const p = view.point(e);
    if (drag.action === "crop") view.box = [drag.start, p];
    if (drag.action === "pan") {
      view.x = drag.x - (p.x - drag.start.x) / view.factor;
      view.y = drag.y - (p.y - drag.start.y) / view.factor;
    }
    if (drag.action === "wipe") {
      const d = view.mode === "vertical" ? p.x / canvas.width : p.y / canvas.height;
      view.divide = Math.max(0, Math.min(1, d));
    }
    view.draw();
  }
  canvas.onpointerdown = e => {
    if (!view.frame || drag || e.button > 1) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(e.pointerId);
    const action = u.crop.ariaPressed === "true" ? "crop" :
      e.shiftKey || e.button === 1 || !view.wipe ? "pan" : "wipe";
    drag = { action, start: view.point(e), x: view.x, y: view.y, id: e.pointerId };
    move(e);
  };
  canvas.onpointermove = move;
  canvas.onpointerup = e => {
    if (drag?.id !== e.pointerId || drag.action !== "crop") return;
    view.crop(drag.start, view.point(e));
    u.crop.setAttribute("aria-pressed", false);
  };
  canvas.onlostpointercapture = () => {
    const kept = drag?.action === "crop" || (drag?.action === "pan" && view.scale);
    drag = view.box = null;
    if (kept) changed();
    else update();
  };
  // The wheel zooms the graph, as over any node, until a click gives the picture the focus. Pinches and sideways
  // scrolling always go to the graph. Nodes 2.0 has the same rules, through data-capture-wheel, and passes the wheel on
  // itself. The classic canvas doesn't.
  root.addEventListener("wheel", e => {
    const mine = view.frame && e.target === canvas && document.activeElement === canvas &&
      !e.ctrlKey && !e.metaKey && Math.abs(e.deltaX) <= Math.abs(e.deltaY);
    if (!mine) {
      const vue = app.extensionManager?.setting?.get?.("Comfy.VueNodes.Enabled");
      if (!vue && !document.fullscreenElement) app.canvas.processMouseWheel(e);
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (drag || !e.deltaY) return;
    view.zoomAt(view.point(e), Math.exp(-0.0015 * e.deltaY * (e.deltaMode ? 33 : 1)));
    changed();
  }, { passive: false });
  canvas.ondblclick = fit;

  for (const type of ["pointerdown", "mousedown", "dblclick"]) {
    root.addEventListener(type, e => e.stopPropagation());
  }
  const handled = new Set();
  root.onkeydown = e => {
    if (!player.meta || e.ctrlKey || e.altKey || e.metaKey || e.target.tagName === "SELECT") return;
    const last = player.meta.count - 1;
    if (e.shiftKey) {
      // One frame at a time wraps around. A jump of ten stops at either end.
      if (e.key === "ArrowLeft") jump(Math.max(0, player.index - 10));
      else if (e.key === "ArrowRight") jump(Math.min(last, player.index + 10));
      else return;
    } else if (e.key === "ArrowLeft") jump(player.index - 1);
    else if (e.key === "ArrowRight") jump(player.index + 1);
    else if (e.key === "Home") jump(0);
    else if (e.key === "End") jump(last);
    else if (e.key === " " && e.target.tagName !== "BUTTON") { if (!e.repeat) player.toggle(); }
    else if (!u.hold.hidden && (e.key.toLowerCase() === "a" || (e.target === u.hold && e.key === " "))) {
      view.hold = true;
      update();
    } else if (e.key === "0") fit();
    else return;
    handled.add(e.code || e.key);
    e.stopPropagation();
    e.preventDefault();
  };
  const release = () => { if (view.hold) { view.hold = false; update(); } };
  root.onkeyup = e => {
    if (!handled.delete(e.code || e.key)) return;
    e.stopPropagation();
    if (e.key.toLowerCase() === "a" || e.key === " ") release();
  };
  root.onfocusout = e => {
    if (!root.contains(e.relatedTarget)) {
      handled.clear();
      release();
    }
  };
  update();
}

const viewers = new WeakMap();

// Undo, redo and switching workflow tabs build every node again. Its last preview is still in ComfyUI's temp folder, so
// the new viewer picks it up instead of asking for another run.
const shown = new Map();
const keyOf = node => [node.graph?.id, node.comfyClass, node.id].join("/");

function remember(node, meta) {
  const key = keyOf(node), entry = { meta, index: 0 };
  shown.delete(key);
  if (meta) shown.set(key, entry);
  if (shown.size > 64) shown.delete(shown.keys().next().value);
  return entry;
}

function mount(node, name) {
  const inspection = node.comfyClass === "FilmCompInspectRepair";
  const ui = controls();
  const view = inspection ? new Inspection(ui.canvas) : new Comparison(ui.canvas);
  const player = new Player(ui, view);
  const modes = [...ui.mode.options].map(option => option.value);
  // In the properties, a change of view is saved with the workflow and doesn't run the node again.
  bind(ui, view, player, () => { node.properties.filmcomp_view = view.save(); });
  const restore = () => {
    const saved = node.properties?.filmcomp_view;
    if (saved) {
      view.restore(saved, modes);
      if (modes.includes(view.mode)) ui.mode.value = view.mode;
      ui.gain.value = view.gain + "×";
      ui.gain.hidden = view.mode !== "difference";
    }
    const entry = shown.get(keyOf(node));
    if (!entry || player.meta) return;
    player.index = entry.index;
    player.shown = entry;
    player.load(entry.meta, true);
  };
  const widget = node.addDOMWidget(name, "filmcomp_compare", ui.root, {
    hideOnZoom: false, getMinHeight: () => inspection ? 410 : 320,
    getValue: () => "", setValue: () => {},
  });
  // Two open workflows can have the same node ID. Only the queued prompt
  // needs a viewer identity, so reopening a workflow gets a fresh one.
  const id = crypto.getRandomValues(new Uint32Array(4)).join("-");
  player.retry = 0;
  widget.serializeValue = () => id + ":" + player.retry;
  widget.serialize = false;
  const resize = new ResizeObserver(() => view.draw());
  resize.observe(ui.canvas);
  // ComfyUI zooms the graph with a CSS transform, which doesn't trigger ResizeObserver.
  // Redraw paused frames at the new pixel density without polling while the viewer is idle.
  const transform = new MutationObserver(() => {
    if (!view.frame || player.playing) return;
    const rect = ui.canvas.getBoundingClientRect();
    if (Math.round(rect.width * devicePixelRatio) !== ui.canvas.width) view.draw();
  });
  const visible = new IntersectionObserver(([entry]) => {
    transform.disconnect();
    if (!entry.isIntersecting) return player.pause();
    for (let el = ui.root; el; el = el.parentElement) {
      transform.observe(el, { attributes: true, attributeFilter: ["style"] });
    }
    view.draw();
  });
  visible.observe(ui.root);
  viewers.set(node, { player, resize, visible, transform, restore });
  return { widget };
}

app.registerExtension({
  name: "FilmComp.CompareVideo",
  getCustomWidgets() {
    return { FILMCOMP_VIEWER: mount };
  },
  async beforeRegisterNodeDef(nodeType, data) {
    const inspection = data.name === "FilmCompInspectRepair";
    if (!inspection && data.name !== "FilmCompCompareVideo") return;
    const proto = nodeType.prototype;
    const created = proto.onNodeCreated, executed = proto.onExecuted, removed = proto.onRemoved;
    const configured = proto.onConfigure;
    proto.onConfigure = function (...args) {
      const result = configured?.apply(this, args);
      viewers.get(this)?.restore();
      return result;
    };
    proto.onNodeCreated = function (...args) {
      const result = created?.apply(this, args);
      this.setSize([Math.max(inspection ? 660 : 540, this.size[0]), Math.max(inspection ? 720 : 530, this.size[1])]);
      return result;
    };
    proto.onExecuted = function (message) {
      executed?.apply(this, arguments);
      const player = viewers.get(this)?.player;
      if (!message?.filmcomp_compare || !player) return;
      player.shown = remember(this, message.filmcomp_compare[0]);
      player.load(message.filmcomp_compare[0]);
    };
    proto.onRemoved = function (...args) {
      const viewer = viewers.get(this);
      if (viewer) {
        viewer.resize.disconnect();
        viewer.visible.disconnect();
        viewer.transform.disconnect();
        viewer.player.load(null);
        viewers.delete(this);
      }
      return removed?.apply(this, args);
    };
  },
});
