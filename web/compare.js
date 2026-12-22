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
        <button type="button" data-id="crop" aria-pressed="false" aria-label="Zoom to region" title="Drag a box to zoom. Shift-drag to pan.">${icon("crop")}</button>
        <select data-id="zoom" aria-label="Zoom">
          <option value="0">Fit</option><option value="1">100%</option><option value="2">200%</option>
          <option value="4">400%</option><option value="8">800%</option><option value="box" hidden>Crop</option>
        </select>
        <button type="button" data-id="expand" aria-label="Full screen" title="Full screen">${icon("expand")}</button>
      </div>
      <div class="fc-screen">
        <canvas tabindex="0" aria-label="Drag to wipe. Shift-drag to pan. Double-click to fit."></canvas>
        <span class="fc-tag fc-a">A</span><span class="fc-tag fc-b">B</span>
        <span class="fc-wait" role="status" hidden>Loading…</span>
      </div>
      <div class="fc-bar">
        <button type="button" data-id="prev" aria-label="Previous frame" title="Previous frame (←)">${icon("prev")}</button>
        <button type="button" data-id="play" aria-label="Play" title="Play or pause (Space)">${icon("play")}</button>
        <button type="button" data-id="next" aria-label="Next frame" title="Next frame (→)">${icon("next")}</button>
        <input type="range" min="0" value="0" step="1" aria-label="Frame" data-id="scrub">
        <output data-id="counter" title="Current frame / last frame (starting at 0)"></output>
        <button type="button" data-id="hold" aria-pressed="false" title="Hold to see A (A)">Hold A</button>
      </div>
      <div class="fc-info"></div>
    </div>`;
  const items = Object.fromEntries([...root.querySelectorAll("[data-id]")].map(el => [el.dataset.id, el]));
  return { root, ...items, canvas: root.querySelector("canvas"), player: root.querySelector(".fc-player"),
    empty: root.querySelector(".fc-empty"), info: root.querySelector(".fc-info"), wait: root.querySelector(".fc-wait") };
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

  load(meta) {
    this.pause();
    this.retain([]);
    this.view.frame?.close();
    this.view.setFrame(null);
    const invalid = meta && ![meta.count, meta.width, meta.height].every(n => Number.isSafeInteger(n) && n > 0);
    if (invalid) meta = null;
    if (this.meta?.first !== meta?.first) this.index = 0;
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
    u.zoom.value = this.view.scale ? String(this.view.scale) : "0";
    if (!u.zoom.value) u.zoom.value = "box";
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

function bind(u, view, player) {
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
    view.draw();
  };
  function jump(index) {
    if (!player.meta) return;
    player.pause();
    player.seek(index);
  }
  view.connect?.(u, jump);
  const fit = () => {
    u.zoom.value = "0";
    view.zoom(0);
    update();
  };
  u.mode.onchange = () => { view.mode = u.mode.value; update(); };
  u.gain.onchange = () => { view.gain = parseInt(u.gain.value, 10); update(); };
  u.zoom.onchange = () => { view.zoom(Number(u.zoom.value)); update(); };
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
    u.zoom.value = view.scale ? "box" : "0";
    u.crop.setAttribute("aria-pressed", false);
  };
  canvas.onlostpointercapture = () => { drag = view.box = null; update(); };
  canvas.ondblclick = fit;

  for (const type of ["pointerdown", "mousedown", "wheel", "dblclick"]) {
    root.addEventListener(type, e => e.stopPropagation());
  }
  const handled = new Set();
  root.onkeydown = e => {
    if (!player.meta || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft") jump(player.index - 1);
    else if (e.key === "ArrowRight") jump(player.index + 1);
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

function mount(node, name) {
  const inspection = node.comfyClass === "FilmCompInspectRepair";
  const ui = controls();
  const view = inspection ? new Inspection(ui.canvas) : new Comparison(ui.canvas);
  const player = new Player(ui, view);
  bind(ui, view, player);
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
  viewers.set(node, { player, resize, visible, transform });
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
    proto.onNodeCreated = function (...args) {
      const result = created?.apply(this, args);
      this.setSize([Math.max(inspection ? 660 : 540, this.size[0]), Math.max(inspection ? 720 : 530, this.size[1])]);
      return result;
    };
    proto.onExecuted = function (message) {
      executed?.apply(this, arguments);
      if (message?.filmcomp_compare) viewers.get(this)?.player.load(message.filmcomp_compare[0]);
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
