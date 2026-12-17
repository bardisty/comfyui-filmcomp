// Copies an example's sample footage into ComfyUI's input folder as the example opens, so its Load Video and Load
// Image nodes find their files on the first run. The pack ships the footage in examples/media/, and ComfyUI serves the
// pack's examples folder at /api/workflow_templates/<pack folder>/. Each example lists its samples in
// extra.filmcomp_samples, one entry per loader node:
//   {"nodeId": 1, "widget": "file", "file": "media/traffic.mp4"}
// The file goes straight into input/, and the widget holds its name. An entry is skipped once its widget names
// another file, so a saved copy of an example that loads your own footage never gets the samples back. A file already
// in the input folder is left as it is: nothing is replaced, and the workflow itself isn't changed. ComfyUI's own
// templates fetch their inputs the same way, from GitHub; this reads them from the installed pack, offline.
// The same hook as MiniMax H3 Pro's web/samples.js and Photo Finish's js/samples.js.
const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

const KEY = "filmcomp_samples";
// the pack's folder under custom_nodes, as ComfyUI serves this script: filmcomp for a registry install,
// comfyui-filmcomp for a clone
const PACK = decodeURIComponent(import.meta.url.match(/\/extensions\/([^/?#]+)\//)?.[1] ?? "filmcomp");
// input files found this session, so switching workflow tabs doesn't ask again (one deleted since comes back after a
// page reload)
const present = new Set();
const warned = new Set();

// a relative path with forward slashes, inside its folder: workflows come from anywhere
const isRelative = (p) => typeof p === "string" && p !== "" && !/(^|\/)\.\.(\/|$)|^\/|\\|:/.test(p);
const baseName = (p) => p.slice(p.lastIndexOf("/") + 1);
const timeout = (ms) => AbortSignal.timeout?.(ms);

// the widget's value as saved in the workflow, by name where the workflow has names
function savedValue(node, widget, expected) {
  const named = node.widgets_values_named;
  if (named && typeof named === "object" && widget in named) return named[widget];
  const values = node.widgets_values;
  if (Array.isArray(values)) return values.includes(expected) ? expected : undefined;
  return values && typeof values === "object" ? values[widget] : undefined;
}

async function inInput(name) {
  if (present.has(name)) return true;
  const q = `filename=${encodeURIComponent(name)}&type=input`;
  const r = await api.fetchApi(`/view?${q}`, { method: "HEAD", cache: "no-store", signal: timeout(15000) });
  if (r.ok) present.add(name);
  return r.ok;
}

async function copy(file) {
  const path = [PACK, ...file.split("/")].map(encodeURIComponent).join("/");
  // the clips are a few MB, so allow a slow link to a remote ComfyUI
  const src = await api.fetchApi(`/workflow_templates/${path}`, { signal: timeout(120000) });
  if (!src.ok) throw new Error(`the pack doesn't serve ${file} (HTTP ${src.status})`);
  const body = new FormData();
  body.append("image", new File([await src.blob()], baseName(file)));
  body.append("type", "input");
  // no overwrite: ComfyUI keeps an existing file and saves different bytes under a new name
  const up = await api.fetchApi("/upload/image", { method: "POST", body, signal: timeout(120000) });
  if (!up.ok) throw new Error(`upload refused (HTTP ${up.status})`);
  present.add(baseName(file));
}

// Load Video and Load Image list the input files ComfyUI had when the page loaded, and the frontend calls a file that
// isn't on the list missing media, even once it's there. Reload the lists before the nodes are built, as the frontend
// does after copying its own templates' inputs.
async function refreshInputLists() {
  try {
    if (app.reloadNodeDefs) await app.reloadNodeDefs();
    else await app.refreshComboInNodes?.();
  } catch (err) {
    console.warn("[FilmComp] couldn't refresh the input file lists:", err);
  }
}

// "a.mp4", "a.mp4 and b.jpg", "3 files"
const describe = (names) => (names.length > 2 ? `${names.length} files` : names.join(" and "));

async function prepareSamples(graph, samples) {
  const copied = [];
  const failed = [];
  const jobs = [];
  const queued = new Set(); // two nodes can load the same file
  for (const s of samples) {
    const node = (graph.nodes ?? []).find((n) => String(n?.id) === String(s?.nodeId));
    if (!node || !isRelative(s?.file)) continue;
    const name = baseName(s.file);
    if (savedValue(node, s.widget, name) !== name) continue; // it loads something else now
    if (queued.has(name)) continue;
    queued.add(name);
    jobs.push((async () => {
      try {
        if (await inInput(name)) return;
        await copy(s.file);
        copied.push(name);
      } catch (err) {
        console.warn(`[FilmComp] couldn't copy the sample ${s.file} into the input folder:`, err);
        if (!warned.has(name)) failed.push(name);
        warned.add(name);
      }
    })());
  }
  await Promise.all(jobs);
  if (copied.length) await refreshInputLists();
  // name the files in the example's order, not the order their copies finished
  const inOrder = (names) => [...queued].filter((n) => names.includes(n));
  const toast = app.extensionManager?.toast;
  if (copied.length) {
    toast?.add({ severity: "info", summary: "FilmComp",
      detail: `Copied the example's ${describe(inOrder(copied))} into ComfyUI/input/.`, life: 5000 });
  }
  if (failed.length) {
    toast?.add({ severity: "warn", summary: "FilmComp",
      detail: `Couldn't copy ${describe(inOrder(failed))} into ComfyUI/input/. The pack has the samples in examples/media/.`,
      life: 10000 });
  }
}

app.registerExtension({
  name: "FilmComp.Samples",
  // The frontend waits for this before it builds the nodes, so the loaders find their files on the first draw.
  async beforeConfigureGraph(graph) {
    const samples = graph?.extra?.[KEY];
    if (!Array.isArray(samples) || !samples.length) return;
    try {
      await prepareSamples(graph, samples);
    } catch (err) {
      console.warn("[FilmComp] sample footage:", err);
    }
  },
});
