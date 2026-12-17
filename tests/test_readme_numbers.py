"""The README quotes the pipeline, not hand-typed numbers.

``python -m deliveryexp.run all`` writes ``results/headline.json`` (see ``deliveryexp.tables``): the
README tables and the numbers its prose quotes, generated from the other results files. These tests
fail if the README (or docs/RESULTS.md) drifts from those strings, or if the memo differs from a
fresh rebuild from the saved files. Numbers that describe the setup rather than results (e.g. 500
replications, 16 zones, 14 days, the guardrail margins) are not in headline.json.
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


def test_memo_is_regenerated_exactly_from_the_results_files(tmp_path):
    # the memo's numbers are generated, not typed: rebuilding it from the saved files gives the same text
    import shutil

    from deliveryexp.report import write_memo

    for name in ("memo_replication0.json", "ground_truth.json", "design_comparison.json", "cuped.json"):
        shutil.copy(RESULTS / name, tmp_path / name)
    write_memo(tmp_path)
    assert (tmp_path / "memo_fee_cut.md").read_text(encoding="utf-8") == (
        RESULTS / "memo_fee_cut.md"
    ).read_text(encoding="utf-8")
