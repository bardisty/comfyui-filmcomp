"""Check a running ComfyUI server for one node pack, without a browser.

  1. the pack imported cleanly (server log)
  2. every node the pack defines is registered (/object_info)
  3. ComfyUI lists the example workflows and knows their nodes, apart from frontend-only notes and nodes from other packs
     that compat.json lists
  4. the pack's web scripts are served, and so is a help page for every node if the pack has any
  5. the smoke prompts in compat.json run and return their text reports

usage: python check_backend.py --url http://127.0.0.1:8188 --pack-dir PATH --config compat.json [--log server.log]
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

FRONTEND_ONLY = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode("utf8", "ignore")}


def node_types(workflow):
    """node types in a UI-format workflow, subgraphs included"""
    nodes = list(workflow.get("nodes", []))
    for sg in (workflow.get("definitions") or {}).get("subgraphs", []):
        nodes += sg.get("nodes", [])
    return {n.get("type") for n in nodes if n.get("type") and not UUID_RE.match(n["type"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--log")
    ap.add_argument("--pack-name", help="folder name under custom_nodes, if it differs from --pack-dir")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    pack = Path(args.pack_dir).resolve()
    name = args.pack_name or pack.name
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fails, warns = [], []

    def fail(msg):
        fails.append(msg)
        print("FAIL:", msg, flush=True)

    if args.log and Path(args.log).exists():
        log = Path(args.log).read_text("utf8", "ignore")
        for line in log.splitlines():
            if "IMPORT FAILED" in line and name in line:
                fail(f"ComfyUI could not import the pack: {line.strip()}")
        m = re.search(r"Traceback \(most recent call last\):(?:.|\n)*?" + re.escape(name) + r"(?:.|\n)*?\n(\S[^\n]*Error[^\n]*)", log)
        if m:
            fail(f"a traceback in the server log mentions the pack: {m.group(1)}")

    _, body = get(url + "/object_info")
    info = json.loads(body)
    declared = set()
    for py in pack.rglob("*.py"):
        if "tests" in py.parts or ".github" in py.parts:
            continue
        declared |= set(re.findall(r"node_id\s*=\s*[\"']([\w.-]+)[\"']", py.read_text("utf8", "ignore")))
    declared |= set(cfg.get("nodes", []))
    missing = sorted(declared - set(info))
    print(f"{len(declared)} nodes declared in the pack, {len(declared) - len(missing)} registered")
    for t in missing:
        fail(f"node {t} is defined in the pack but ComfyUI did not register it")
    prefix = cfg.get("node_prefix")
    if prefix and not any(k.startswith(prefix) for k in info):
        fail(f"no registered node starts with {prefix}")

    external = set(cfg.get("external_nodes", []))
    ext_prefixes = tuple(cfg.get("external_prefixes", []))
    folder = pack / cfg.get("examples_dir", "example_workflows")
    workflows = sorted(folder.glob("*.json"))
    if not workflows:
        fail(f"No workflow templates found in {folder}")
    _, body = get(url + "/workflow_templates")
    listed = json.loads(body).get(name, [])
    missing = sorted({wf.stem for wf in workflows} - set(listed))
    if missing:
        fail(f"ComfyUI did not list these templates under {name}: {', '.join(missing)}")
    print(f"{len(workflows) - len(missing)} of {len(workflows)} workflow templates listed under {name}")
    # A listing alone does not guarantee that the template browser and the
    # sample loader can fetch the actual files from the installed pack.
    assets = [*workflows, *(wf.with_suffix(".jpg") for wf in workflows)]
    assets.extend(p for p in (folder / "media").iterdir() if p.is_file())
    for asset in assets:
        rel = asset.relative_to(folder).as_posix()
        route = "/api/workflow_templates/" + urllib.parse.quote(f"{name}/{rel}")
        try:
            status, body = get(url + route)
            if status != 200 or body != asset.read_bytes():
                fail(f"{route} did not serve the bundled file")
        except OSError as exc:
            fail(f"{route}: {exc}")
    print(f"Checked {len(assets)} template, thumbnail and media URLs")
    for wf in workflows:
        try:
            types = node_types(json.loads(wf.read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            fail(f"{wf.name} is not readable JSON: {e}")
            continue
        gone = sorted(t for t in types if t not in info and t not in FRONTEND_ONLY)
        for t in gone:
            if t in external or (ext_prefixes and t.startswith(ext_prefixes)):
                warns.append(f"{wf.name}: {t} comes from another pack, not checked")
            else:
                fail(f"{wf.name} uses node {t}, which this ComfyUI does not have (renamed or removed?)")

    _, body = get(url + "/extensions")
    served = json.loads(body)
    web = cfg.get("web_dir")
    if web:
        local = sorted(p.relative_to(pack / web).as_posix() for p in (pack / web).rglob("*.js"))
        for rel in local:
            hits = [s for s in served if s.endswith("/" + rel) and f"/{name}/" in s]
            if not hits:
                fail(f"ComfyUI does not list the pack's script {web}/{rel} under /extensions")
                continue
            status, _ = get(url + hits[0])
            if status != 200:
                fail(f"{hits[0]} answered {status}")
        print(f"{len(local)} web script(s) served")
        if (pack / web / "docs").is_dir():
            for node in sorted(declared):
                try:
                    _, page = get(f"{url}/extensions/{name}/docs/{node}.md")
                    if not page.startswith(b"# "):
                        fail(f"the help page of {node} doesn't start with a title")
                except urllib.error.URLError as exc:
                    fail(f"ComfyUI does not serve the help page of {node}: {exc}")
            print(f"{len(declared)} help pages served")

    for item in cfg.get("smoke_prompts", []):
        path = cfg_path.parent / item["file"]
        prompt = json.loads(path.read_text(encoding="utf-8"))
        client = str(uuid.uuid4())
        res = post(url + "/prompt", {"prompt": prompt, "client_id": client})
        if "prompt_id" not in res or res.get("node_errors"):
            fail(f"{path.name} was refused: {json.dumps(res)[:600]}")
            continue
        pid, deadline, entry = res["prompt_id"], time.time() + item.get("timeout", 300), None
        while time.time() < deadline:
            _, body = get(f"{url}/history/{pid}")
            entry = json.loads(body).get(pid)
            if entry and entry.get("status"):  # history gets the entry once the run has ended
                break
            time.sleep(1)
        else:
            fail(f"{path.name} did not finish within {item.get('timeout', 300)} s")
            continue
        status = entry["status"]
        if status.get("status_str") != "success":
            err = next((m[1] for m in status.get("messages", []) if m[0] == "execution_error"), {})
            fail(f"{path.name} failed in {err.get('node_type')}: {err.get('exception_message', '').strip()}")
            continue
        outputs = entry.get("outputs", {})
        for nid in item.get("expect_text", []):
            text = outputs.get(str(nid), {}).get("text")
            if not text or not any(str(t).strip() for t in text):
                fail(f"{path.name}: node {nid} ({prompt[str(nid)]['class_type']}) returned no report text")
        print(f"{path.name} ran")

    for w in warns:
        print("note:", w)
    if fails:
        print(f"{len(fails)} problem(s)")
        sys.exit(1)
    print("Backend checks passed.")


if __name__ == "__main__":
    main()
