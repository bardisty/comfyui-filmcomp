"""The help pages that ComfyUI shows under Node Info, in web/docs/. Each page has the node's part of docs/nodes.md and a
list of its inputs and outputs, because ComfyUI hides its own table once a page exists.

Run `python tests/node_help.py` after changing docs/nodes.md, a tooltip, an input or an output. test_node_help.py fails
while a page is out of date."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "web" / "docs"
GITHUB = "https://github.com/bardisty/comfyui-filmcomp/blob/main/"
IMAGES = "https://raw.githubusercontent.com/bardisty/comfyui-filmcomp/main/docs/"
# sockets that only the pack's own scripts use
INTERNAL = {"comparison", "measurement_state"}

FRAME_GRID = "Choose the frame count rule in `frame_grid`."
CANVAS = "Person Crop and Inpaint Crop size the canvas"
HOLDOUTS = "Both **Replacement Composite** and **Detail Composite** accept"
# What a page needs beyond the node's own entry: paragraphs by how they start, and sections by their heading
PARAGRAPHS = {
    "FilmCompPersonCrop": [FRAME_GRID, CANVAS],
    "FilmCompInpaintCrop": [FRAME_GRID, CANVAS],
    "FilmCompFixedBoxCrop": [FRAME_GRID],
    "FilmCompReplacementComposite": [HOLDOUTS],
    "FilmCompDetailComposite": [HOLDOUTS],
    "FilmCompMatchFilmLook": ["**Match Film Look** applies `color_strength`", "The cast comes from", "The node limits cast",
                              "For black-and-white scans, `monochrome_print`"],
    "FilmCompGrainMatch": ["**Film Grain Match** matches moving grain by default."],
    "FilmCompFilmGrain": ["Both nodes live under `FilmComp/Grain`"],
}
SECTIONS = {
    "FilmCompMatchFilmOptics": ["Measurement modes"],
    "FilmCompGrainMatch": ["Measurement modes"],
    "FilmCompFilmGrain": ["Film grain presets"],
}


def _section(guide, heading):
    """The text under a heading, up to the next one of its level or above."""
    found = re.search(r"^(#{2,3}) %s\n(.*?)(?=^#{2,3} |\Z)" % re.escape(heading), guide, re.M | re.S)
    return found and found[2].strip()


def _entry(guide, name):
    """A node's own text: its section, its item in a list, or its row in the table of film profiles or grain nodes."""
    section = _section(guide, name)
    if section:
        return section
    item = re.search(r"^- (\*\*%s\*\* .*)$" % re.escape(name), guide, re.M)
    if item:
        return item[1]
    for heading in ("Film profiles", "Choose a grain node"):
        row = re.search(r"^\|.* ?\*\*%s\*\* \| (.*) \|$" % re.escape(name), _section(guide, heading), re.M)
        if row:
            return row[1]
    raise LookupError("docs/nodes.md doesn't describe %s" % name)


def _links(text):
    """Pages are served from the pack's web folder, where the repository's other files don't exist."""
    text = re.sub(r"\]\(\.\./", "](" + GITHUB, text)
    text = re.sub(r"\]\(#", "](" + GITHUB + "docs/nodes.md#", text)
    text = re.sub(r"\]\((?=images/)", "](" + IMAGES, text)
    return re.sub(r'(src|href)="(?=images/)', r'\1="' + IMAGES, text)


def _default(record):
    value = getattr(record, "default", None)
    if value is None or getattr(record, "force_input", False):
        return ", optional" if record.optional else ""
    if isinstance(value, bool):
        return ", on by default" if value else ", off by default"
    return ", default `%s`" % value if value != "" else ", empty by default"


def _sockets(schema):
    """The inputs and outputs as lists. A table would push the explanations out of ComfyUI's narrow panel."""
    lines = ["## Inputs", ""]
    for i in schema.inputs:
        if i.id not in INTERNAL:
            lines.append("- **%s** (%s%s). %s" % (i.display_name or i.id, i.kind, _default(i), i.tooltip))
    if schema.outputs:
        lines += ["", "## Outputs", ""]
        lines += ["- **%s** (%s). %s" % (o.display_name, o.kind, o.tooltip) for o in schema.outputs]
    return "\n".join(lines)


def build():
    """{file name: text} for every node."""
    from schemas import schemas
    guide = (ROOT / "docs" / "nodes.md").read_text(encoding="utf-8")
    pages = {}
    for node_id, schema in schemas().items():
        name = schema.display_name.removeprefix("FilmComp: ")
        parts = ["# " + name, _entry(guide, name)]
        for start in PARAGRAPHS.get(node_id, []):
            parts.append(next(line for line in guide.splitlines() if line.startswith(start)))
        for heading in SECTIONS.get(node_id, []):
            parts += ["## " + heading, _section(guide, heading)]
        text = re.sub(r"^#### ", "## ", _links("\n\n".join(parts)), flags=re.M)
        more = "The [node reference](%sdocs/nodes.md) on GitHub covers every node, with screenshots." % GITHUB
        pages[node_id + ".md"] = "\n\n".join([text, _sockets(schema), more]) + "\n"
    return pages


if __name__ == "__main__":
    import conftest  # noqa: F401  (stand-ins for ComfyUI)

    PAGES.mkdir(exist_ok=True)
    pages = build()
    for old in PAGES.glob("*.md"):
        if old.name not in pages:
            old.unlink()
    for name, text in pages.items():
        (PAGES / name).write_text(text, encoding="utf-8", newline="\n")
    print("wrote %d pages to %s" % (len(pages), PAGES.relative_to(ROOT)))
