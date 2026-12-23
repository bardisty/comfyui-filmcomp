// Work in source pixels. Only the final display is scaled, including when the node canvas is zoomed.
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
// Match the B label and transport controls in compare.css.
export const maskColor = [255, 212, 64];
const guideColor = `rgb(${maskColor.join(",")})`;

const MAX_ZOOM = 32;

export function surface(width, height, read = false) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext("2d", { willReadFrequently: read });
}

export class Comparison {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.mode = "vertical";
    this.divide = 0.5;
    this.gain = 4;
    this.mask = false;
    this.hold = false;
    this.scale = 0; // 0 fits the whole picture
  }

  setFrame(frame, meta) {
    this.frame = frame;
    this.diff = this.tint = null;
    if (!frame) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      return;
    }
    if (this.width !== meta.width || this.height !== meta.height) {
      this.width = meta.width;
      this.height = meta.height;
      this.zoom(0);
      if (this.saved) {
        this.scale = this.saved.zoom;
        this.x = this.saved.x * this.width;
        this.y = this.saved.y * this.height;
        this.saved = null;
      }
    }
    this.draw();
  }

  // What the workflow keeps: the mode, the gain, and the zoom with the point it's centered on as shares of the picture.
  save() {
    const share = (value, size) => Number((value / size).toFixed(4));
    const view = { mode: this.mode, gain: this.gain };
    if (this.frame && this.scale) {
      Object.assign(view, { zoom: Number(this.scale.toFixed(4)), x: share(this.x, this.width), y: share(this.y, this.height) });
    }
    return view;
  }

  // The zoom waits for the first frame, because the picture's size isn't known before it.
  restore(view, modes) {
    if (modes.includes(view.mode)) this.mode = view.mode;
    if ([1, 2, 4, 8, 16, 32].includes(view.gain)) this.gain = view.gain;
    if (view.zoom > 0 && view.zoom <= MAX_ZOOM && [view.x, view.y].every(n => n >= 0 && n <= 1)) this.saved = view;
  }

  // Compute the absolute channel difference before scaling. Doubling with additive blending
  // gives exact powers of two and clips at white. Cache until the pair or gain changes.
  difference() {
    if (!this.diff || this.diffGain !== this.gain) {
      const w = this.width, h = this.height;
      const c = surface(w, h);
      c.drawImage(this.frame, 0, 0);
      c.globalCompositeOperation = "difference";
      c.drawImage(this.frame, -w, 0);
      c.globalCompositeOperation = "lighter";
      for (let multiplier = 1; multiplier < this.gain; multiplier *= 2) c.drawImage(c.canvas, 0, 0);
      this.diff = c.canvas;
      this.diffGain = this.gain;
    }
    return this.diff;
  }

  overlay() {
    if (!this.tint) {
      const w = this.width, h = this.height;
      const c = surface(w, h, true);
      c.drawImage(this.frame, -2 * w, 0);
      const image = c.getImageData(0, 0, w, h);
      const d = image.data;
      for (let i = 0; i < d.length; i += 4) {
        d[i + 3] = d[i] / 2;
        d[i] = maskColor[0];
        d[i + 1] = maskColor[1];
        d[i + 2] = maskColor[2];
      }
      c.putImageData(image, 0, 0);
      this.tint = c.canvas;
    }
    return this.tint;
  }

  zoom(scale) {
    this.scale = scale;
    if (!scale) {
      this.x = this.width / 2;
      this.y = this.height / 2;
    }
  }

  // Zoom by a factor and keep the source pixel under p where it is. Zooming out stops at Fit.
  zoomAt(p, by) {
    const dx = (p.x >= this.pane ? p.x - this.pane : p.x) - this.pane / 2, dy = p.y - this.canvas.height / 2;
    const scale = Math.min(MAX_ZOOM, this.factor * by);
    if (scale <= Math.min(this.pane / this.width, this.canvas.height / this.height)) return this.zoom(0);
    this.x += dx / this.factor - dx / scale;
    this.y += dy / this.factor - dy / scale;
    this.scale = scale;
  }

  get wipe() {
    return this.mode === "vertical" || this.mode === "horizontal";
  }

  picture(ctx, which, dest) {
    const w = this.width, h = this.height;
    if (which === "difference") ctx.drawImage(this.difference(), ...dest);
    else ctx.drawImage(this.frame, which === "b" ? w : 0, 0, w, h, ...dest);
    if (this.mask) ctx.drawImage(this.overlay(), ...dest);
  }

  point(e) {
    const box = this.canvas.getBoundingClientRect();
    return {
      x: (e.clientX - box.left) * this.canvas.width / box.width,
      y: (e.clientY - box.top) * this.canvas.height / box.height,
    };
  }

  // A rectangle drawn on either picture selects the same source area in both.
  crop(start, end) {
    const offset = start.x >= this.pane ? this.pane : 0;
    const x = p => clamp(p.x - offset, 0, this.pane);
    const y = p => clamp(p.y, 0, this.canvas.height);
    const width = Math.abs(x(end) - x(start)), height = Math.abs(y(end) - y(start));
    if (Math.min(width, height) < 4) return;
    this.x += (x(start) + x(end) - this.pane) / (2 * this.factor);
    this.y += (y(start) + y(end) - this.canvas.height) / (2 * this.factor);
    this.scale = Math.min(MAX_ZOOM, this.factor * Math.min(this.pane / width, this.canvas.height / height));
  }

  draw() {
    if (!this.frame) return;
    const { canvas, ctx, width: w, height: h } = this;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const W = Math.max(2, Math.round(rect.width * devicePixelRatio));
    const H = Math.max(2, Math.round(rect.height * devicePixelRatio));
    if (canvas.width !== W) canvas.width = W;
    if (canvas.height !== H) canvas.height = H;
    const side = this.mode === "side";
    const pane = this.pane = side ? Math.floor(W / 2) : W;
    const factor = this.factor = this.scale || Math.min(pane / w, H / h);
    const dx = Math.min(w / 2, pane / (2 * factor)), dy = Math.min(h / 2, H / (2 * factor));
    this.x = clamp(this.x, dx, w - dx);
    this.y = clamp(this.y, dy, h - dy);
    const left = Math.round(pane / 2 - this.x * factor);
    const top = Math.round(H / 2 - this.y * factor);
    const dest = [left, top, Math.round(w * factor), Math.round(h * factor)];
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = factor < 1;
    const vertical = this.mode === "vertical";
    const split = Math.round(this.divide * (vertical ? W : H));
    const picture = (which, offset, clip) => {
      ctx.save();
      ctx.translate(offset, 0);
      ctx.beginPath();
      ctx.rect(0, 0, clip && vertical ? split : pane, clip && !vertical ? split : H);
      ctx.clip();
      this.picture(ctx, which, dest);
      ctx.restore();
    };
    if (side) {
      picture("a", 0);
      picture(this.hold ? "a" : "b", pane);
    } else if (this.hold) {
      picture("a", 0);
    } else if (this.wipe) {
      picture("b", 0);
      picture("a", 0, true);
    } else {
      picture(this.mode, 0);
    }
    if (this.wipe && !this.hold) {
      ctx.fillStyle = guideColor;
      const line = Math.max(1, Math.round(devicePixelRatio));
      if (vertical) ctx.fillRect(split, 0, line, H);
      else ctx.fillRect(0, split, W, line);
    }
    if (this.box) {
      const [a, b] = this.box;
      ctx.strokeStyle = guideColor;
      ctx.lineWidth = 2 * devicePixelRatio;
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
    }
  }
}
