"""Links between groups in the bigger examples are hidden behind a name, in ComfyUI's own format: no KJNodes Set and Get."""
import json
import pathlib

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "example_workflows"
HIDDEN = [path for path in sorted(EXAMPLES.glob("*.json"))
          if "linkPresentation" in json.loads(path.read_text(encoding="utf8")).get("extra", {})]


def _group(workflow, node):
    x, y = node["pos"][0] + node["size"][0] / 2, node["pos"][1] + node["size"][1] / 2
    return next(i for i, group in enumerate(workflow["groups"])
                if 0 <= x - group["bounding"][0] <= group["bounding"][2] and 0 <= y - group["bounding"][1] <= group["bounding"][3])


def test_the_examples_with_named_links():
    assert [path.stem[:2] for path in HIDDEN] == ["05", "06"]


@pytest.mark.parametrize("path", HIDDEN, ids=lambda p: p.stem[:2])
def test_links_to_another_group_have_a_name(path):
    workflow = json.loads(path.read_text(encoding="utf8"))
    nodes, hidden = {n["id"]: n for n in workflow["nodes"]}, workflow["extra"]["linkPresentation"]
    assert not {"SetNode", "GetNode"} & {n["type"] for n in workflow["nodes"]}
    assert {int(i) for i in hidden} <= {link[0] for link in workflow["links"]}
    outputs = {}
    for link, source, slot, target, _, _ in workflow["links"]:
        between = _group(workflow, nodes[source]) != _group(workflow, nodes[target])
        assert between == (str(link) in hidden), f"{nodes[source]['title']} to {nodes[target]['title']}"
        if between:
            assert hidden[str(link)]["hidden"] is True
            outputs.setdefault(hidden[str(link)]["label"], set()).add((source, slot))
    # ComfyUI (frontend 1.62.3 and later) names the output after the label, and a name can only be used once
    assert all(name and len(places) == 1 for name, places in outputs.items()), outputs
