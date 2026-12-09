"""Check that every frontend API a pack's JavaScript uses still exists in the installed ComfyUI frontend.

Runs without a browser. It reads the pack's web files and the installed comfyui-frontend-package, and fails when a
name the pack reaches for (an import from ../../scripts/*.js or ../../extensions/core/*.js, or a member of
window.comfyAPI.<module>) is no longer exported. This is the kind of break that happens when the frontend renames or
drops a helper, like updateTextPreviewWidgets in frontend 1.61.

usage: python check_js_api.py --pack-dir PATH [--frontend-dir PATH]
"""
import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

IMPORT_RE = re.compile(r"import\s*\{([^}]*)\}\s*from\s*[\"']((?:\.\./)+(scripts|extensions/core)/([\w/.-]+?)\.js)[\"']")
# const X = window.comfyAPI.mod  /  const X = window.comfyAPI?.mod
ALIAS_RE = re.compile(r"(?:const|let|var)\s+(\w+)\s*=\s*window\.comfyAPI\??\.(\w+)\s*(?:;|\n|$)")
# const { a, b: c } = window.comfyAPI.mod
DESTRUCT_RE = re.compile(r"(?:const|let|var)\s*\{([^}]*)\}\s*=\s*window\.comfyAPI\??\.(\w+)")
DIRECT_RE = re.compile(r"window\.comfyAPI\??\.(\w+)\??\.(\w+)")


def frontend_dir(given):
    if given:
        return Path(given)
    spec = importlib.util.find_spec("comfyui_frontend_package")
    if not spec or not spec.submodule_search_locations:
        sys.exit("comfyui-frontend-package is not installed in this Python; pass --frontend-dir")
    return Path(list(spec.submodule_search_locations)[0]) / "static"


def frontend_exports(static):
    """module -> set of names the frontend puts on window.comfyAPI.<module>"""
    exports = {}
    pat = re.compile(r"window\.comfyAPI\.(\w+)\.(\w+)=")
    for js in (static / "assets").glob("*.js"):
        for mod, name in pat.findall(js.read_text("utf8", "ignore")):
            exports.setdefault(mod, set()).add(name)
    return exports


def shim_exports(static, kind, path):
    """names a shim like scripts/app.js exports, and whether the shim calls itself internal"""
    shim = static / kind / (path + ".js")
    if not shim.exists():
        return None, False
    text = shim.read_text("utf8", "ignore")
    names = set(re.findall(r"export\s+const\s+(\w+)\s*=", text))
    return names, "internal module" in text


def names_in(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.append(re.split(r"\s+as\s+|\s*:\s*", part)[0].strip())
    return out


def guarded(text, mod, member, aliases):
    """True when the script checks the name exists before using it (if (x.name), x.name &&, typeof x.name, x.name?.())"""
    owners = [re.escape(a) for a in aliases] + [rf"window\.comfyAPI\??\.{re.escape(mod)}"]
    for owner in owners:
        ref = rf"{owner}\??\.{re.escape(member)}\b"
        if re.search(rf"(?:if\s*\(\s*!?\s*|typeof\s+|&&\s*|\|\|\s*){ref}", text) or \
                re.search(rf"{ref}\s*(?:&&|\?\s*[^.?]|\?\.\()", text):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--frontend-dir")
    args = ap.parse_args()
    static = frontend_dir(args.frontend_dir)
    exports = frontend_exports(static)
    pack = Path(args.pack_dir)
    problems, notes, checked = [], [], 0
    files = [p for p in pack.rglob("*.js") if "node_modules" not in p.parts and ".git" not in p.parts]
    for js in sorted(files):
        rel = js.relative_to(pack)
        text = js.read_text("utf8", "ignore")
        for spec, _full, kind, path in IMPORT_RE.findall(text):
            have, internal = shim_exports(static, kind, path)
            if have is None:
                problems.append(f"{rel}: imports from {kind}/{path}.js, which this frontend no longer serves")
                continue
            if internal:
                notes.append(f"{rel}: {kind}/{path}.js is marked internal by the frontend and may change without notice")
            for name in names_in(spec):
                checked += 1
                if name not in have:
                    problems.append(f"{rel}: imports {name} from {kind}/{path}.js, which no longer exports it")
        uses = []  # (module, member)
        aliases = {}
        for alias, mod in ALIAS_RE.findall(text):
            aliases.setdefault(mod, []).append(alias)
        for alias, mod in ALIAS_RE.findall(text):
            if mod not in exports:
                problems.append(f"{rel}: uses window.comfyAPI.{mod}, which this frontend no longer has")
                continue
            for member in set(re.findall(rf"\b{re.escape(alias)}\??\.(\w+)", text)):
                uses.append((mod, member))
        for spec, mod in DESTRUCT_RE.findall(text):
            uses += [(mod, n) for n in names_in(spec)]
        uses += DIRECT_RE.findall(text)
        for mod, member in sorted(set(uses)):
            checked += 1
            if mod not in exports:
                problems.append(f"{rel}: uses window.comfyAPI.{mod}, which this frontend no longer has")
            elif member not in exports[mod]:
                if guarded(text, mod, member, aliases.get(mod, [])):
                    notes.append(f"{rel}: window.comfyAPI.{mod}.{member} is gone from this frontend, but the script "
                                 "checks for it first (the browser check tests the fallback)")
                else:
                    problems.append(f"{rel}: uses window.comfyAPI.{mod}.{member}, which this frontend no longer exports")
    print(f"Checked {checked} frontend names used by {len(files)} script(s) in {pack.name} against {static}")
    for n in sorted(set(notes)):
        print("note:", n)
    for p in sorted(set(problems)):
        print("FAIL:", p)
    if problems:
        sys.exit(1)
    print("All frontend names the pack uses are still there.")


if __name__ == "__main__":
    main()
