import { Comparison, maskColor, surface } from "./compare_view.js";

const colors = {
  mask: maskColor, coverage: [65, 232, 203], gaps: [255, 96, 68], outside: [255, 110, 210],
};

// The last tile carries the mask, coverage and two flag bits. The first tiles, if present,
// are the original and repaired images. Keep the same zoom and transport as Compare Video.
export class Inspection extends Comparison {
  connect(ui, jump, update, changed) {
    this.ui = ui;
    this.update = update;
    this.changed = changed;
    ui.inspection = true;
    ui.root.classList.add("fc-inspection");
    ui.empty.textContent = "Connect a mask, then run to inspect it.";
    ui.mode.setAttribute("aria-label", "Inspection view");
    const focus = document.createElement("button");
    focus.type = "button";
    focus.textContent = "Focus";
    focus.title = "Zoom to flagged pixels, or to the mask. Double-click the image to reset.";
    focus.onclick = () => this.focus();
    ui.focus = focus;
    ui.crop.before(focus);

    const bar = document.createElement("div");
    bar.className = "fc-findings";
    bar.innerHTML = `
      <span data-stat="mask" title="Mask area above 1% opacity"></span>
      <span data-stat="coverage" title="Coverage above 1% opacity. The outline follows its boundary."></span>
      <span data-stat="gaps" title="Clean plate pixels with valid below 0.99"></span>
      <span data-stat="outside"></span>
      <strong></strong>
      <span class="fc-grow"></span>
      <button type="button" aria-label="Previous flagged frame" title="Previous flagged frame">‹</button>
      <button type="button" aria-label="Next flagged frame" title="Next flagged frame">Next flag ›</button>`;
    ui.canvas.parentElement.after(bar);
    this.stats = {};
    for (const el of bar.querySelectorAll("[data-stat]")) {
      const name = el.dataset.stat;
      this.stats[name] = el;
      el.style.setProperty("--mark", "rgb(" + colors[name].join(",") + ")");
    }
    this.notice = bar.querySelector("strong");
    this.buttons = bar.querySelectorAll("button");
    this.buttons.forEach((button, i) => {
      button.onclick = () => {
        const next = i ? this.flags.find(f => f > this.index) ?? this.flags[0] :
          this.flags.findLast(f => f < this.index) ?? this.flags.at(-1);
        if (next !== undefined) jump(next);
      };
    });
  }

  configure(meta) {
    const { inputs, stats, pixels } = meta.inspection;
    const ui = this.ui;
    const previous = this.rows && ui.mode.selectedOptions[0]?.text;
    this.rows = stats;
    this.pixels = pixels;
    this.flags = [];
    stats.forEach((row, i) => {
      if (row.empty || row.jump || row.gaps || row.outside) this.flags.push(i);
    });
    const has = key => inputs.includes(key);
    this.images = Number(has("original")) + Number(has("repaired"));
    this.coverage = has("coverage");
    this.stats.coverage.hidden = !this.coverage;
    this.stats.gaps.hidden = !has("valid");
    this.stats.outside.hidden = !this.coverage && this.images < 2;
    this.stats.outside.title = this.coverage ? "Mask or changed pixels outside coverage" : "Changed pixels outside the mask";
    ui.hold.hidden = !this.images;
    ui.hold.textContent = has("original") ? "Hold original" : "Hold repair";
    ui.hold.title = "Hold to see the unmarked image (A)";
    ui.root.classList.toggle("fc-pair", this.images === 2);
    ui.mode.replaceChildren();
    const add = (key, label) => ui.mode.add(new Option(label, key));
    if (this.images || has("valid") || this.coverage) add("overlay", "Overlay");
    add("matte", "Mask only");
    add("edges", "Edges");
    if (this.coverage) add("coverage", "Coverage only");
    if (has("valid") || this.coverage || this.images === 2) add("flags", "Flags only");
    if (has("original")) add("a", "Original");
    if (has("repaired")) add(this.images === 2 ? "b" : "a", "Repaired");
    if (this.images === 2) {
      add("vertical", "Vertical wipe");
      add("side", "Side by side");
      add("difference", "Difference");
    }
    // The first run after the workflow opens takes the saved mode. Later runs keep the one that's chosen.
    const options = [...ui.mode.options];
    const selected = options.find(option => previous ? option.text === previous : option.value === this.savedMode);
    if (selected) ui.mode.value = selected.value;
    this.mode = ui.mode.value;
    this.update();
  }

  restore(view) {
    super.restore(view, []);
    this.savedMode = view.mode;
  }

  setFrame(frame, meta, index) {
    this.layer = null;
    super.setFrame(frame, meta);
    if (!frame) return;
    this.index = index;
    const row = this.rows[index];
    const percent = n => n && n / this.pixels < 0.001 ? "<0.1%" : (100 * n / this.pixels).toFixed(1) + "%";
    this.stats.mask.textContent = "Mask " + percent(row.area);
    this.stats.coverage.textContent = "Coverage " + percent(row.coverage || 0);
    this.stats.gaps.textContent = "Gaps " + row.gaps.toLocaleString() + " px";
    this.stats.outside.textContent = "Outside " + row.outside.toLocaleString() + " px";
    this.notice.textContent = row.empty ? "Empty mask" : row.jump ? "Area jump" : "";
    this.ui.focus.disabled = !row.box[2];
    const available = this.flags.length > 0 && (this.flags.length > 1 || this.flags[0] !== index);
    this.buttons.forEach(button => { button.disabled = !available; });
  }

  focus() {
    if (!this.frame) return;
    const [x, y, w, h] = this.rows[this.index].box;
    if (!w || !h) return;
    this.x = (x + w / 2) * this.width;
    this.y = (y + h / 2) * this.height;
    this.scale = Math.min(16, 0.8 * Math.min(this.pane / (w * this.width), this.canvas.height / (h * this.height)));
    this.changed();
  }

  picture(ctx, which, dest) {
    if (["a", "b", "difference"].includes(which)) return super.picture(ctx, which, dest);
    if (this.images && (which === "overlay" || which === "edges")) {
      super.picture(ctx, this.images === 2 ? "b" : "a", dest);
    }
    if (!this.layer || this.layerMode !== which) {
      this.layer = this.renderLayer(which);
      this.layerMode = which;
    }
    ctx.drawImage(this.layer, ...dest);
  }

  renderLayer(mode) {
    const w = this.width, h = this.height;
    const c = surface(w, h, true);
    c.drawImage(this.frame, -this.images * w, 0);
    const src = c.getImageData(0, 0, w, h).data;
    const image = c.createImageData(w, h);
    const dst = image.data;
    // Keep outlines visible at Fit zoom, without drawing a border around a full-frame mask.
    const radius = Math.max(1, Math.round(Math.max(w, h) / 512));
    const edge = (i, x, y, limit) => src[i] >= limit && (
      (x >= radius && src[i - 4 * radius] < limit) || (x + radius < w && src[i + 4 * radius] < limit) ||
      (y >= radius && src[i - 4 * w * radius] < limit) || (y + radius < h && src[i + 4 * w * radius] < limit));
    for (let y = 0, i = 0; y < h; y++) {
      for (let x = 0; x < w; x++, i += 4) {
        if (mode === "matte" || mode === "coverage") {
          dst[i] = dst[i + 1] = dst[i + 2] = src[mode === "matte" ? i : i + 1];
          dst[i + 3] = 255;
          continue;
        }
        const flags = Math.round(src[i + 2] / 85);
        let color, alpha = 255;
        if (flags && mode !== "edges") {
          // Stripes preserve both meanings where a gap also falls outside coverage.
          color = flags === 1 || (flags === 3 && (x + y) % 8 < 4) ? colors.gaps : colors.outside;
        } else if (mode === "flags") {
          dst[i + 3] = 255;
          continue;
        } else if (this.coverage && edge(i + 1, x, y, 3)) {
          color = colors.coverage;
        } else if (edge(i, x, y, 128)) {
          color = colors.mask;
        } else if (mode === "overlay" && src[i]) {
          color = colors.mask;
          alpha = src[i] * 0.43;
        } else continue;
        dst[i] = color[0];
        dst[i + 1] = color[1];
        dst[i + 2] = color[2];
        dst[i + 3] = alpha;
      }
    }
    c.putImageData(image, 0, 0);
    return c.canvas;
  }
}
