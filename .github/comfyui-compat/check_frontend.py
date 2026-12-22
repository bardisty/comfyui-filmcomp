"""Check a node pack's frontend scripts in a real browser against a running ComfyUI.

For each node layout (the classic canvas, and Nodes 2.0 where the frontend has it) this:
  1. opens ComfyUI in headless Chromium and waits for the pack's nodes to register
  2. checks the pack's extensions registered
  3. adds every pack node to a graph, checks the custom widgets compat.json lists, and hands each node a fake run
     report through onExecuted, the way ComfyUI does after a run, then checks the report shows on the node
  4. opens every example workflow and checks none of the pack's nodes come up missing, and, with samples_key set,
     that each sample file the examples list under extra.<samples_key> is in ComfyUI's input folder afterwards
  5. runs the smoke prompts and the runnable examples through the frontend, and checks the real reports show
Any uncaught error from one of the pack's scripts fails the run.

usage: python check_frontend.py --url http://127.0.0.1:8188 --pack-dir PATH --config compat.json [--shots DIR]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

MARK = "compat check: report line"


def post_setting(url, key, value):
    req = urllib.request.Request(f"{url}/settings/{key}", json.dumps(value).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()


def history(url, pid):
    with urllib.request.urlopen(f"{url}/history/{pid}", timeout=30) as r:
        return json.loads(r.read()).get(pid)


class Run:
    def __init__(self, args, cfg):
        self.url = args.url.rstrip("/")
        self.pack = Path(args.pack_dir).resolve()
        self.name = args.pack_name or self.pack.name
        self.cfg = cfg
        self.fe = cfg.get("frontend", {})
        self.cfg_dir = Path(args.config).parent
        self.shots = Path(args.shots) if args.shots else None
        self.test_input = Path(args.test_input_dir) if args.test_input_dir else None
        self.fails = []
        self.errors = []  # (mode, text) from the page
        self.warnings = []  # (mode, text), shown when a report goes missing

    def fail(self, mode, msg):
        self.fails.append(f"[{mode}] {msg}")
        print(f"FAIL [{mode}]: {msg}", flush=True)

    def shot(self, page, name):
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(self.shots / f"{name}.png"))

    def page_errors_from_pack(self, since):
        mine = []
        for mode, text in self.errors[since:]:
            if self.name in text or self.cfg.get("node_prefix", "\0") in text:
                mine.append(text)
        return mine

    def open(self, browser, mode):
        post_setting(self.url, "Comfy.TutorialCompleted", True)
        post_setting(self.url, "Comfy.VueNodes.Enabled", mode == "nodes2")
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: self.errors.append((mode, f"page error: {e}\n{getattr(e, 'stack', '')}")))
        page.on("console", lambda m: m.type == "error" and self.errors.append(
            (mode, f"console error: {m.text} @ {m.location.get('url', '')}")))
        page.on("console", lambda m: m.type == "warning" and self.warnings.append(
            (mode, f"console warning: {m.text} @ {m.location.get('url', '')}")))
        page.goto(self.url + "/")
        first = self.nodes[0]
        page.wait_for_function(
            "(t) => window.app && window.LiteGraph && window.LiteGraph.registered_node_types && "
            "window.LiteGraph.registered_node_types[t] && window.app.rootGraph",
            arg=first, timeout=180_000)
        page.wait_for_timeout(1500)
        page.keyboard.press("Escape")
        # note which nodes the server's "executed" messages reach, to explain a missing report, and whether each
        # came before the frontend knew the job: the frontend drops a node's output that arrives that early
        page.evaluate("""() => {
          window.__compat = { executed: {}, jobKnown: true };
          window.comfyAPI.api.api.addEventListener("executed", (e) => {
            const d = e.detail || {};
            window.__compat.executed[String(d.display_node ?? d.node)] =
              { keys: Object.keys(d.output || {}), early: !window.__compat.jobKnown };
          });
        }""")
        return page

    def check_extensions(self, page, mode):
        names = page.evaluate("() => (window.app.extensions || []).map(e => e.name)")
        for want in self.fe.get("extensions", []):
            if want not in names:
                self.fail(mode, f"extension {want} did not register")

    def check_nodes(self, page, mode):
        report = self.fe.get("report_widget") or {}
        result = page.evaluate(
            """async ({nodes, report, mark, created, onExec}) => {
              const raf = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
              const graph = window.app.rootGraph;
              graph.clear();
              const out = [];
              const textOf = (w) => {
                const v = w.value != null ? String(w.value) : "";
                const el = w.element;
                const t = el ? (el.querySelector?.("textarea")?.value ?? el.textContent ?? "") : "";
                return v + "\\n" + t;
              };
              let x = 0;
              for (const type of nodes) {
                const r = { type, problems: [] };
                out.push(r);
                let node;
                try {
                  node = window.LiteGraph.createNode(type);
                  if (!node) { r.problems.push("createNode returned nothing"); continue; }
                  node.pos = [x, 0]; x += 450;
                  graph.add(node);
                } catch (e) { r.problems.push("adding the node threw: " + (e?.stack || e)); continue; }
                await raf();
                for (const [input, wtype] of Object.entries(created[type] || {})) {
                  const w = node.widgets?.find(w => w.name === input);
                  if (!w) r.problems.push(`widget ${input} is missing`);
                  else if (wtype && w.type !== wtype) r.problems.push(`widget ${input} is ${w.type}, expected ${wtype}`);
                }
                if (report.prefix && type.startsWith(report.prefix)) {
                  try {
                    node.onExecuted?.({ text: [mark, "WARNING: " + mark + " 2"] });
                  } catch (e) { r.problems.push("onExecuted threw with a text report: " + (e?.message || e)); }
                  await raf(); await raf();
                  const w = node.widgets?.find(w => w.name === report.widget);
                  if (!w) r.problems.push(`no ${report.widget} widget after a run report`);
                  else if (!textOf(w).includes(mark)) r.problems.push(`the ${report.widget} widget does not show the report text`);
                }
                for (const ex of onExec.filter(e => e.node === type)) {
                  try { node.onExecuted?.(ex.message); }
                  catch (e) { r.problems.push("onExecuted threw: " + (e?.message || e)); continue; }
                  await raf();
                  for (const [name, val] of Object.entries(ex.expect_widget_values || {})) {
                    const w = node.widgets?.find(w => w.name === name);
                    if (!w || w.value !== val) r.problems.push(`widget ${name} is ${w?.value}, expected ${val} after onExecuted`);
                  }
                }
                if (created[type]?.measurement_state === "filmcomp_measurement") {
                  try {
                    const state = node.widgets.find(w => w.name === "measurement_state");
                    const choice = node.widgets.find(w => w.name === "auto_detect");
                    const button = state.element.querySelector("button");
                    const status = () => state.element.querySelector("span").textContent;
                    const select = value => {
                      choice.value = value;
                      choice.callback?.(value, window.app.canvas, node);
                    };
                    select("Automatic");
                    const saved = JSON.stringify({version: 1, inputs: {}, values: {}});
                    state.value = "!" + saved;  // Reopen a workflow saved with an old pending request.
                    if (await state.serializeValue() !== saved) r.problems.push("reopened a stale Remeasure request");
                    let previous = saved;
                    for (const message of [{filmcomp_measurement: [{mode: "Automatic", failed: true}]}, {text: ["bypass"]}]) {
                      button.click();
                      const prompt = await state.serializeValue();
                      if (prompt === previous || prompt === saved) r.problems.push("Remeasure did not request a fresh run");
                      node.onExecuted(message);
                      if (state.value !== saved || status() === "Measure on next run")
                        r.problems.push("Remeasure left a request in the workflow after failure or bypass");
                      if (await state.serializeValue() !== prompt) r.problems.push("repeat Run would invalidate cached exports");
                      previous = prompt;
                    }
                    button.click();
                    select("Manual");
                    select("Automatic");
                    if (await state.serializeValue() !== saved) r.problems.push("Remeasure survived a mode switch");
                    const index = node.widgets.indexOf(choice);
                    for (const enabled of [true, false]) {
                      const data = node.serialize();
                      data.widgets_values[index] = enabled;
                      if (data.widgets_values_named) data.widgets_values_named.auto_detect = enabled;
                      node.configure(data);
                      if (choice.value !== (enabled ? "Measure once" : "Manual"))
                        r.problems.push("legacy auto_detect did not migrate");
                    }
                  } catch (e) { r.problems.push("Remeasure threw: " + (e?.message || e)); }
                }
              }
              return out;
            }""",
            {"nodes": self.nodes, "report": report, "mark": MARK,
             "created": self.fe.get("widgets_on_create", {}), "onExec": self.fe.get("on_executed", [])})
        for r in result:
            for p in r["problems"]:
                self.fail(mode, f"{r['type']}: {p}")
        print(f"[{mode}] {len(result)} nodes added and given a report")

    def in_input(self, name):
        query = urllib.parse.urlencode({"filename": name, "type": "input"})
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{self.url}/view?{query}", method="HEAD"), timeout=30):
                return True
        except urllib.error.HTTPError:
            return False

    def check_examples_load(self, page, mode):
        prefix = self.cfg.get("node_prefix", "\0")
        samples = set()
        for wf in sorted((self.pack / self.cfg.get("examples_dir", "example_workflows")).glob("*.json")):
            data = json.loads(wf.read_text(encoding="utf-8"))
            loaders = (data.get("extra") or {}).get(self.fe.get("samples_key", "\0")) or []
            for s in loaders:
                samples.add((wf.name, s["file"].rpartition("/")[2]))
            try:
                missing = page.evaluate(
                    """async ({data, name, prefix, loaders}) => {
                      await window.app.loadGraphData(data, true, true, name);
                      await new Promise(r => setTimeout(r, 300));
                      const reg = window.LiteGraph.registered_node_types;
                      const nodes = window.app.rootGraph.nodes;
                      const missing = nodes.filter(n => n.type?.startsWith(prefix) && !reg[n.type]).map(n => n.type);
                      for (const s of loaders) {
                        const node = nodes.find(n => String(n.id) === String(s.nodeId));
                        const widget = node?.widgets?.find(w => w.name === s.widget);
                        const file = s.file.split("/").pop();
                        if (widget?.value !== file || !widget.options.values?.includes(file))
                          missing.push(file + " in loader #" + s.nodeId);
                      }
                      return missing;
                    }""", {"data": data, "name": wf.stem, "prefix": prefix, "loaders": loaders})
            except Exception as e:  # noqa: BLE001
                self.fail(mode, f"{wf.name} did not open: {e}")
                continue
            page.keyboard.press("Escape")
            for t in sorted(set(missing)):
                self.fail(mode, f"{wf.name} opens with {t} missing")
        placed = 0
        for example, name in sorted(samples):
            if self.in_input(name):
                placed += 1
            else:
                self.fail(mode, f"{example} opened, but its sample {name} is not in ComfyUI's input folder")
        print(f"[{mode}] example workflows opened" + (f", {placed} of {len(samples)} samples in place" if samples else ""))

    def queue_current(self, page, mode, label, timeout):
        res = page.evaluate(
            """async () => {
              // Queue the way the Run button does, so the frontend ties the job to the open workflow
              // (it ignores results for jobs it can't tie to the open workflow). The api call is
              // wrapped only to read the job id from the server's answer.
              // The frontend ties the job to the workflow as soon as this call answers.
              const api = window.comfyAPI.api.api;
              const original = api.queuePrompt;
              let answer = null, thrown = null;
              window.__compat.executed = {};
              window.__compat.jobKnown = false;
              api.queuePrompt = async function (...args) {
                try { answer = await original.apply(this, args); return answer; }
                catch (e) { thrown = e; throw e; }
                finally { window.__compat.jobKnown = true; }
              };
              try { await window.app.queuePrompt(0, 1); }
              catch (e) { thrown = thrown || e; }
              finally { api.queuePrompt = original; }
              if (thrown) return { id: null, errors: String(thrown?.message || thrown) + " " + JSON.stringify(thrown?.response ?? "") };
              return { id: answer?.prompt_id ?? null, errors: answer?.node_errors ?? (answer ? null : "the frontend did not queue the graph") };
            }""")
        if not res.get("id") or (res.get("errors") and res["errors"] != {}):
            self.fail(mode, f"{label} was refused: {json.dumps(res['errors'])[:600]}")
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            entry = history(self.url, res["id"])
            if entry and entry.get("status"):
                break
            time.sleep(1)
        else:
            self.fail(mode, f"{label} did not finish within {timeout} s")
            return None
        if entry["status"].get("status_str") != "success":
            err = next((m[1] for m in entry["status"].get("messages", []) if m[0] == "execution_error"), {})
            self.fail(mode, f"{label} failed in {err.get('node_type')}: {str(err.get('exception_message', '')).strip()}")
            return None
        page.wait_for_timeout(1000)  # let the executed messages reach the nodes
        return entry

    def check_reports_after_run(self, page, mode, label, entry):
        report = self.fe.get("report_widget") or {}
        if not report.get("prefix"):
            return
        texty = {nid: o for nid, o in entry.get("outputs", {}).items() if o.get("text")}
        result = page.evaluate(
            """({outputs, report}) => {
              const problems = [], raced = [];
              const shown = (node) => {
                const w = node.widgets?.find(w => w.name === report.widget);
                if (!w) return `shows no ${report.widget}`;
                const v = (w.value != null ? String(w.value) : "") + (w.element?.textContent ?? "") + (w.element?.querySelector?.("textarea")?.value ?? "");
                return v.trim() ? null : `has an empty ${report.widget}`;
              };
              for (const [id, output] of Object.entries(outputs)) {
                const node = window.app.rootGraph.getNodeById(isNaN(+id) ? id : +id);
                if (!node || !node.type?.startsWith(report.prefix)) continue;
                const missing = shown(node);
                if (!missing) continue;
                // The frontend drops a node's output when it arrives before the frontend knows the job (a node that
                // finishes within milliseconds of the queue, right after cached ones). That is not the pack's doing:
                // hand the node the same output the way the frontend would have, and check the report shows then.
                if (window.__compat?.executed?.[id]?.early) {
                  let again;
                  try { node.onExecuted?.(output); again = shown(node); }
                  catch (e) { again = "throws " + String(e?.message || e); }
                  if (!again) { raced.push(`${node.type} (#${id})`); continue; }
                  problems.push(`${node.type} (#${id}) ${missing} after the run, and ${again} when handed its output`);
                  continue;
                }
                problems.push(`${node.type} (#${id}) ${missing} after the run`);
              }
              return { problems, raced };
            }""", {"outputs": texty, "report": report})
        for r in result["raced"]:
            print(f"  [{mode}] {label}: {r} finished before the frontend knew the job, so the frontend dropped its "
                  "output; handed the same output, it shows its report")
        problems = result["problems"]
        for p in problems:
            self.fail(mode, f"{label}: {p}")
        if problems:
            self.explain_missing_reports(page, mode, entry, report)

    def explain_missing_reports(self, page, mode, entry, report):
        """Print what the page got for each node, and what happens when its onExecuted is called by hand
        with the run's own output, so a missing report points at the message, the frontend or the script."""
        info = page.evaluate(
            """({outputs, report}) => {
              const out = [];
              for (const [id, output] of Object.entries(outputs)) {
                const node = window.app.rootGraph.getNodeById(isNaN(+id) ? id : +id);
                if (!node || !node.type?.startsWith(report.prefix)) continue;
                const seen = window.__compat?.executed?.[id];
                let manual;
                try {
                  node.onExecuted?.(output);
                  manual = node.widgets?.some(w => w.name === report.widget) ? "report appears" : "still no report";
                } catch (e) { manual = "throws " + String(e?.stack || e).slice(0, 500); }
                const when = seen?.early ? " before the frontend knew the job" : "";
                out.push(`#${id} ${node.type}: executed message ${seen ? "arrived" + when + " with " + seen.keys.join(",") : "never arrived"}; onExecuted by hand: ${manual}`);
              }
              return out;
            }""", {"outputs": entry.get("outputs", {}), "report": report})
        for line in info:
            print(f"  [{mode}] {line}")
        for m, text in self.warnings:
            if m == mode and (self.name in text or "Unhandled" in text or "executed" in text):
                print(f"  [{mode}] {text[:500]}")

    def check_shortcuts(self, viewer, mode):
        """Catch keys just outside the viewer so testing Run and Save never invokes them."""
        problems = viewer.evaluate("""root => {
          const canvas = root.querySelector("canvas");
          const problems = [];
          const check = (target, key, modifiers, local) => {
            for (const type of ["keydown", "keyup"]) {
              let bubbled = false;
              const catchKey = e => { bubbled = true; e.stopPropagation(); e.preventDefault(); };
              const event = new KeyboardEvent(type, {key, ...modifiers, bubbles: true, cancelable: true});
              root.parentElement.addEventListener(type, catchKey);
              target.dispatchEvent(event);
              root.parentElement.removeEventListener(type, catchKey);
              if (local === bubbled) problems.push(key + " " + type + (local ? " escaped" : " was swallowed"));
            }
          };
          check(canvas, "Enter", {ctrlKey: true}, false);
          check(canvas, "s", {metaKey: true}, false);
          check(canvas, "ArrowRight", {altKey: true}, false);
          check(canvas, "z", {}, false);
          check(root.querySelector("select"), "ArrowLeft", {}, false);
          check(canvas, "ArrowRight", {}, true);
          check(canvas, "ArrowLeft", {}, true);
          return problems;
        }""")
        for problem in problems:
            self.fail(mode, f"viewer keyboard handling: {problem}")

    def check_comparison(self, page, mode, entry, node_id):
        """Read the rendered pixels of the smoke prompt's two solid colors in each canvas layout."""
        output = entry["outputs"].get(str(node_id), {})
        if not output.get("filmcomp_compare"):
            self.fail(mode, "Compare Video returned no preview")
            return
        page.evaluate("""({id, output}) => {
          const node = window.app.rootGraph.getNodeById(id);
          window.app.canvas.ds.scale = 1;
          window.app.canvas.centerOnNode(node);
          // As for reports, replay a cached result that beat the queue response.
          if (window.__compat.executed[id]?.early) node.onExecuted(output);
        }""", {"id": node_id, "output": output})
        viewer = page.locator(".filmcomp-compare")
        viewer.locator("output", has_text="1 / 3").wait_for(timeout=10000)
        canvas = viewer.locator("canvas")

        def pixels():
            return canvas.evaluate("""c => {
              const ctx = c.getContext("2d");
              return [-10, 10].map(dx => Array.from(ctx.getImageData(c.width/2 + dx, c.height/2, 1, 1).data).slice(0, 3));
            }""")

        a, b = [80, 80, 80], [138, 105, 102]
        if pixels() != [a, b]:
            self.fail(mode, f"Compare Video wipe shows {pixels()}")
        viewer.get_by_label("Comparison mode").select_option("difference")
        viewer.get_by_label("Difference gain").select_option(label="2×")
        diff = [[2 * abs(x - y) for x, y in zip(a, b)]] * 2
        if pixels() != diff:
            self.fail(mode, f"Compare Video 2× difference shows {pixels()}, expected {diff}")
        viewer.get_by_role("button", name="Mask").click()
        if pixels() == diff:
            self.fail(mode, "Compare Video mask did not tint the frame")
        viewer.get_by_label("Next frame").click()
        viewer.locator("output", has_text="2 / 3").wait_for(timeout=10000)
        # A whole three-frame loop fits in the player's cache. Check that the second
        # pass can still draw those bitmaps after the first pass used them.
        viewer.get_by_label("Play", exact=True).click()
        for frame in (3, 1, 2, 3):
            page.wait_for_function(
                "n => document.querySelector('.filmcomp-compare output').textContent === n + ' / 3'",
                arg=frame, timeout=10000)
        viewer.get_by_label("Pause", exact=True).click()
        self.check_shortcuts(viewer, mode)

    def check_inspection(self, page, mode, entry, node_id):
        """A half-opacity mask and three validity frames. Only the last one has a gap."""
        output = entry["outputs"].get(str(node_id), {})
        page.evaluate("""({id, output}) => {
          const node = window.app.rootGraph.getNodeById(id);
          window.app.canvas.ds.scale = 1;
          window.app.canvas.centerOnNode(node);
          if (window.__compat.executed[id]?.early) node.onExecuted(output);
        }""", {"id": node_id, "output": output})
        viewer = page.locator(".fc-inspection")
        viewer.locator("output", has_text="0 / 2").wait_for(timeout=10000)
        # The report's row takes its height from the viewer's. A viewer that doesn't shrink slides under the report.
        over = viewer.evaluate("""v => {
          const row = v.closest("[data-testid=node-widget]");
          return row ? Math.round(v.getBoundingClientRect().bottom - row.getBoundingClientRect().bottom) : 0;
        }""")
        if over > 1:
            self.fail(mode, f"Inspect Repair's viewer is {over} px taller than its row, under the report")

        def center():
            return viewer.locator("canvas").evaluate("""c => Array.from(c.getContext("2d").getImageData(
              c.width / 2, c.height / 2, 1, 1).data).slice(0, 3)""")

        view = viewer.get_by_label("Inspection view")
        view.select_option("matte")
        if center() != [128, 128, 128]:
            self.fail(mode, f"Inspect Repair lost the soft mask, got {center()}")
        view.select_option("flags")
        if center() != [0, 0, 0]:
            self.fail(mode, "Inspect Repair flagged a valid frame")
        viewer.get_by_label("Next flagged frame").click()
        viewer.locator("output", has_text="2 / 2").wait_for(timeout=10000)
        if center() != [255, 96, 68]:
            self.fail(mode, f"Inspect Repair missed the gap, got {center()}")
        view.select_option("difference")
        viewer.get_by_label("Previous frame", exact=True).click()
        viewer.locator("output", has_text="1 / 2").wait_for(timeout=10000)
        if center() != [255, 255, 255]:
            self.fail(mode, f"Inspect Repair difference is {center()}")
        self.check_shortcuts(viewer, mode)

    def check_memory_estimate(self, page, expected):
        """The estimate must react to a range edit before the workflow has run."""
        node_id = expected["node"]
        count = page.evaluate("id => app.rootGraph.getNodeById(id).widgets.find(w => w.name === 'frame_count').value",
                              node_id)
        for frames, value in [(count, expected["full"]), (count // 2, expected["half"]), (count, expected["full"])]:
            page.evaluate("""([id, frames]) => {
                const node = app.rootGraph.getNodeById(id);
                const w = node.widgets.find(w => w.name === "frame_count");
                w.value = frames;
                w.callback?.(frames, app.canvas, node);
            }""", [node_id, frames])
            page.wait_for_function("""([id, expected]) => {
                const report = app.rootGraph.getNodeById(id).widgets.find(w => w.name === "report");
                return report?.element?.querySelector(".filmcomp-working-memory")?.textContent.includes(expected);
            }""", arg=[node_id, value], timeout=10000)

    def run_graphs(self, page, mode):
        if self.fe.get("run_smoke_prompts"):
            for item in self.cfg.get("smoke_prompts", []):
                prompt = json.loads((self.cfg_dir / item["file"]).read_text(encoding="utf-8"))
                page.evaluate("async ({p, n}) => { await window.app.loadApiJson(p, n); }", {"p": prompt, "n": item["file"]})
                page.keyboard.press("Escape")
                if "expect_memory" in item:
                    self.check_memory_estimate(page, item["expect_memory"])
                entry = self.queue_current(page, mode, item["file"], item.get("timeout", 300))
                if entry:
                    self.check_reports_after_run(page, mode, item["file"], entry)
                    # A preview created after export must not change the next prompt's cache key.
                    if any(out.get("images") for out in entry.get("outputs", {}).values()):
                        extra = page.evaluate("""async () => {
                          const {output} = await window.app.graphToPrompt();
                          return Object.values(output).filter(n => n.class_type.startsWith("FilmComp") &&
                            "video-preview" in n.inputs).map(n => n.class_type);
                        }""")
                        for name in extra:
                            self.fail(mode, f"{name} added its video preview to the next prompt")
                    if "expect_compare" in item:
                        self.check_comparison(page, mode, entry, item["expect_compare"])
                    if "expect_inspection" in item:
                        self.check_inspection(page, mode, entry, item["expect_inspection"])
                    self.shot(page, f"{mode}-{Path(item['file']).stem}")
                    print(f"[{mode}] {item['file']} ran through the frontend")
        for name in self.fe.get("run_examples", []):
            wf = self.pack / self.cfg.get("examples_dir", "example_workflows") / name
            page.evaluate("async ({d, n}) => { await window.app.loadGraphData(d, true, true, n); }",
                          {"d": json.loads(wf.read_text(encoding="utf-8")), "n": wf.stem})
            page.keyboard.press("Escape")
            entry = self.queue_current(page, mode, name, 600)
            if entry:
                self.check_reports_after_run(page, mode, name, entry)
                self.shot(page, f"{mode}-{wf.stem}")
                print(f"[{mode}] {name} ran")

    def main(self):
        with urllib.request.urlopen(self.url + "/object_info", timeout=60) as r:
            info = json.loads(r.read())
        prefix = self.cfg["node_prefix"]
        self.nodes = sorted(k for k in info if k.startswith(prefix))
        if not self.nodes:
            sys.exit(f"no {prefix} nodes are registered; run check_backend.py first")
        modes = self.fe.get("modes", ["classic", "nodes2"])
        # Only the disposable CI install opts in. Keep pre-existing inputs,
        # including media installed separately for the API smoke prompts.
        copies = []
        if self.test_input:
            media = self.pack / self.cfg["examples_dir"] / "media"
            copies = [(src, self.test_input / src.name) for src in media.iterdir()
                      if src.is_file() and not (self.test_input / src.name).exists()]
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for mode in modes:
                if mode != modes[0]:
                    for src, dst in copies:
                        if dst.is_file() and not dst.is_symlink() and src.read_bytes() == dst.read_bytes():
                            dst.unlink()
                since = len(self.errors)
                try:
                    page = self.open(browser, mode)
                except Exception as e:  # noqa: BLE001
                    self.fail(mode, f"ComfyUI did not finish loading in the browser: {e}")
                    continue
                for step in (self.check_extensions, self.check_nodes, self.check_examples_load, self.run_graphs):
                    try:
                        step(page, mode)
                    except Exception as e:  # noqa: BLE001
                        self.fail(mode, f"{step.__name__} stopped: {e}")
                        self.shot(page, f"{mode}-{step.__name__}-error")
                for text in self.page_errors_from_pack(since):
                    self.fail(mode, text[:800])
                page.close()
            browser.close()
        others = [t for _, t in self.errors if t not in " ".join(self.fails)]
        if others:
            print(f"{len(others)} other console error(s) from the page (not failing the run):")
            for t in others[:20]:
                print("  ", t[:300])
        post_setting(self.url, "Comfy.VueNodes.Enabled", False)
        if self.fails:
            print(f"{len(self.fails)} problem(s)")
            sys.exit(1)
        print("Frontend checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shots")
    ap.add_argument("--test-input-dir", help="Disposable CI input directory for testing fresh sample copies per layout")
    ap.add_argument("--pack-name", help="folder name under custom_nodes, if it differs from --pack-dir")
    a = ap.parse_args()
    Run(a, json.loads(Path(a.config).read_text(encoding="utf-8"))).main()
