"""What people read before they run anything: the tooltips in Node Info and the words that find a node."""

import pytest
from schemas import schemas

NODES = schemas()
# sockets that only the pack's own scripts use
INTERNAL = {"comparison", "measurement_state"}


def test_every_node_is_read():
    assert len(NODES) == 36 and all(name.startswith("FilmComp") for name in NODES)


@pytest.mark.parametrize("name", NODES)
def test_every_input_and_output_has_a_tooltip_and_every_node_has_search_words(name):
    node = NODES[name]
    assert not [i.id for i in node.inputs if not i.tooltip and i.id not in INTERNAL]
    assert not [o.display_name for o in node.outputs if not o.tooltip]
    assert len(node.search_aliases) >= 3

