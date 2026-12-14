"""The README quotes the pipeline, not hand-typed numbers.

``python -m deliveryexp.run all`` writes ``results/headline.json`` (see ``deliveryexp.tables``):
every number the README quotes in prose and every README table, generated from the other results
files. This test fails if the README drifts from those strings, e.g. after a rerun changes a number.
"""

import json
from pathlib import Path

import pytest

from deliveryexp.tables import build

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# the README, plus docs/RESULTS.md for the tables moved out of the first page
README = (ROOT / "README.md").read_text(encoding="utf-8") + (ROOT / "docs" / "RESULTS.md").read_text(
    encoding="utf-8"
)
HEADLINE = json.loads((RESULTS / "headline.json").read_text(encoding="utf-8"))


def test_headline_json_is_current_with_the_results_files():
    assert build(RESULTS) == HEADLINE


@pytest.mark.parametrize("name", sorted(HEADLINE["tables"]))
def test_readme_contains_every_generated_table(name):
    assert HEADLINE["tables"][name] in README, f"README table '{name}' differs from results/headline.json"


@pytest.mark.parametrize("name", sorted(HEADLINE["numbers"]))
def test_readme_quotes_every_generated_number(name):
    assert HEADLINE["numbers"][name] in README, f"README number '{name}' differs from results/headline.json"
