"""Tests for .github/scripts/plan_release.py, which decides what a push to main releases."""
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, Mock
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("plan_release", ROOT / ".github" / "scripts" / "plan_release.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)

DRY, NO_COMPAT = "dry run (check and build the notes, publish nothing)", "release without the ComfyUI tests"


@pytest.mark.parametrize("mode, on_registry, on_github, publish, check, skip_compat", [
    ("release", False, False, True, True, False),  # a new version
    ("release", True, True, False, False, False),  # only the notes or the metadata changed
    ("release", True, False, False, True, False),  # the upload worked and the GitHub release didn't
    (NO_COMPAT, False, False, True, True, True),   # the other tests still run
    (DRY, False, False, False, True, False),
    (DRY, True, True, False, True, False),
])
def test_plan(mode, on_registry, on_github, publish, check, skip_compat):
    assert pr.plan(mode, on_registry, on_github) == {"publish": publish, "check": check, "skip_compat": skip_compat}


def test_release_yml_offers_the_modes_the_plan_knows():
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert f"- {DRY}\n" in text and f"- {NO_COMPAT}\n" in text


def test_reads_this_packs_name_and_version():
    name, version = pr.read_project((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert name and version.count(".") == 2
    with pytest.raises(SystemExit):
        pr.read_project('[tool.other]\nname = "x"\nversion = "1.0.0"\n')


def test_a_version_awaiting_review_counts_as_published(monkeypatch):
    lookup = MagicMock()
    monkeypatch.setattr(pr, "urlopen", lookup)
    assert pr.published("pack", "1.0.0")
    assert lookup.call_args.args[0].full_url == "https://api.comfy.org/nodes/pack/versions/1.0.0"


def test_a_missing_version_is_not_published(monkeypatch):
    monkeypatch.setattr(pr, "urlopen", Mock(side_effect=HTTPError("", 404, "Missing", {}, None)))
    assert not pr.published("pack", "1.0.0")


@pytest.mark.parametrize("error", [HTTPError("", 503, "Unavailable", {}, None), URLError("offline")])
def test_a_failed_lookup_stops_the_release(monkeypatch, error):
    monkeypatch.setattr(pr, "urlopen", Mock(side_effect=error))
    with pytest.raises(type(error)):
        pr.published("pack", "1.0.0")
