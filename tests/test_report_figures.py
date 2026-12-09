"""Figure check for research reports: figures the sources do not state."""

import pytest

from src.report_figures import parse_number, unsupported_figures

EVIDENCE = """
Revenue grew to $4.2 billion in 2024, up from $3.5 billion in 2023.
The company employs 12,400 people across 38 countries.
Customer satisfaction reached 87.4% in the annual survey.
"""


@pytest.mark.parametrize("token,value", [
    ("1,234.56", "1234.56"), ("1.234,56", "1234.56"), ("1,000", "1000"),
    ("0,125", "0.125"), ("12.5", "12.5"), ("-7", "7"),
])
def test_parse_number_reads_either_locale(token, value):
    assert str(parse_number(token)) == value


@pytest.mark.parametrize("token", ["3.11.2", "1,2,3", "abc"])
def test_parse_number_refuses_what_is_not_one_number(token):
    with pytest.raises(ValueError):
        parse_number(token)


def test_figures_stated_or_rounded_from_the_evidence_pass():
    report = (
        "## 1. Overview\n"
        "Revenue reached $4.2 billion in 2024 (from $3.5 billion in 2023) [1].\n"
        "About 87% of customers are satisfied, and the 12.400 staff work in 38 countries.\n"
        "1. First point\n2. Second point\n"
        "See [the filing](https://example.com/report-2019/page/77) and `v3.11.2`.\n"
    )
    assert unsupported_figures(report, EVIDENCE) == []


def test_figures_computed_from_established_ones_pass():
    # 4.2 - 3.5 = 0.7 billion; 0.7 / 3.5 = 20% growth; 4.2 + 3.5 = 7.7; the
    # operands have to be shown in the report itself
    report = (
        "Revenue rose from $3.5 billion to $4.2 billion: $0.7 billion more, a 20% "
        "increase. Both years total $7.7 billion."
    )
    assert unsupported_figures(report, EVIDENCE) == []


def test_invented_figures_are_flagged_once_with_context():
    report = (
        "Revenue reached $4.2 billion. Market share climbed to 31.5% and the firm "
        "plans 250 new stores. Market share of 31.5% leads the sector."
    )
    flagged = unsupported_figures(report, EVIDENCE)

    assert [w["figure"] for w in flagged] == ["31.5", "250"]
    assert "Market share climbed to 31.5%" in flagged[0]["context"]


def test_small_counts_are_not_flagged_but_small_percentages_are():
    report = "We compare 7 options and the top 9 vendors. Churn fell to 6%."
    assert [w["figure"] for w in unsupported_figures(report, EVIDENCE)] == ["6"]


def test_small_counts_from_the_evidence_still_work_as_operands():
    evidence = "Each lot holds 8 units. The order has 3 lots."
    assert unsupported_figures("3 lots of 8 units: 24 units in all.", evidence) == []


def test_support_depends_on_the_precision_written():
    # 12.4 rounds to "12" but not to "12.0"
    flagged = unsupported_figures("Roughly 12%, or 12.0% exactly.", "Share: 12.4%.")
    assert [w["figure"] for w in flagged] == ["12.0"]


def test_a_number_used_as_a_count_elsewhere_is_still_checked_as_a_percentage():
    flagged = unsupported_figures("We compare 7 options. Churn fell to 7%.", "Churn was 25%.")
    assert [w["figure"] for w in flagged] == ["7"]
    assert "Churn fell to 7%" in flagged[0]["context"]


def test_researcher_records_figures_its_findings_do_not_state():
    from types import SimpleNamespace

    from src.deep_research import DeepResearcher

    researcher = SimpleNamespace(
        findings=[{"title": "Annual report", "evidence": EVIDENCE, "summary": "Revenue up."}],
        figure_warnings=[],
    )
    report = "Revenue reached $4.2 billion while margins hit 41.3%."

    assert DeepResearcher._check_figures(researcher, "How did the company do?", report) == report
    assert [w["figure"] for w in researcher.figure_warnings] == ["41.3"]


def test_figure_warnings_are_saved_shown_in_the_report_and_noted_in_chat(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from bs4 import BeautifulSoup

    import src.research_handler as rh
    from src.visual_report import generate_visual_report

    warnings = [{"figure": "41.3", "context": "margins hit 41.3%"}]
    monkeypatch.setattr(rh, "RESEARCH_DATA_DIR", tmp_path)
    monkeypatch.setattr("src.event_bus.fire_event", lambda *a, **k: None)
    researcher = SimpleNamespace(
        findings=[], analyzed_urls=[], navigation_trace=[], action_trace=[],
        _source_state_summary=lambda: "", _source_coverage=lambda: {}, figure_warnings=warnings,
    )
    handler = rh.ResearchHandler.__new__(rh.ResearchHandler)
    handler._save_result("rp-figures00001", {
        "query": "q", "status": "done", "result": "r", "raw_report": "Margins hit 41.3%.",
        "researcher": researcher, "started_at": 1.0, "owner": "alice",
    })
    assert json.loads((tmp_path / "rp-figures00001.json").read_text())["figure_warnings"] == warnings

    soup = BeautifulSoup(generate_visual_report(
        "q", "Margins hit 41.3%.", figure_warnings=warnings, session_id="rp-x",
    ), "html.parser")
    assert "1 figure in this report was not found" in soup.select_one(".figure-check").get_text(" ", strip=True)

    chat = handler._format_research_report("q", "Margins hit 41.3%.", {}, 1.0, figure_warnings=warnings)
    assert "**Figure check:** 1 figure in this report was not found in the research sources: 41.3." in chat
