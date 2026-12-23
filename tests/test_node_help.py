"""ComfyUI's Node Info shows web/docs/<node>.md in place of its own table, so every node needs a page that is up to date."""

import re

import pytest
from node_help import INTERNAL, PAGES, build
from schemas import schemas

BUILT = build()


def test_every_node_has_a_page_and_no_page_is_left_over():
    assert {p.name for p in PAGES.iterdir()} == set(BUILT) == {name + ".md" for name in schemas()}


@pytest.mark.parametrize("name", BUILT)
def test_pages_are_up_to_date(name):
    assert (PAGES / name).read_text(encoding="utf-8") == BUILT[name], "Run python tests/node_help.py and commit web/docs."


@pytest.mark.parametrize("name", BUILT)
def test_pages_stand_on_their_own(name):
    page, schema = BUILT[name], schemas()[name[:-3]]
    for record in [i for i in schema.inputs if i.id not in INTERNAL] + schema.outputs:
        assert "\n- **%s** (%s" % (record.display_name or record.id, record.kind) in page
    targets = re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', page)
    assert targets and all((a or b).startswith("https://") for a, b in targets)      # nothing else is in the package
    assert page.count("<details>") == page.count("</details>")
