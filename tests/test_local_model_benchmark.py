"""Regression checks for the local model benchmark's grading rules."""

from scripts._lib.local_model_benchmark_cases import CASES, WEB_SOURCES, score


def test_semantic_grading_accepts_nonbreaking_hyphens_and_12_hour_times():
    case = next(case for case in CASES if case.id == "email-read")
    answer = "Reference LX‑6419. The revised window is 1:10–2:20 PM UTC."
    assert score(case, answer, None, [])["answer matches reference"]
    assert not score(case, answer.replace("2:20", "2:30"), None, [])["answer matches reference"]


def test_web_citation_must_match_returned_source():
    case = next(case for case in CASES if case.id == "web-grounding")
    alder, juniper = WEB_SOURCES
    sources = [{"url": alder, "citation": 1}, {"url": juniper, "citation": 2}]
    answer = "The ferry leaves at 09:25 and takes bicycles without a reservation 【1】."
    assert all(score(case, answer, None, sources).values())
    assert not score(case, answer.replace("【1】", "[2]"), None, sources)["Alder source cited"]
    assert not score(case, answer, None, [])["Alder source cited"]


def test_a_markdown_fence_does_not_pass_plain_json_contract():
    case = next(case for case in CASES if case.id == "chat-instructions")
    answer = '{"owner":"Nerea","units":60}'
    assert score(case, answer, None, [])["exact JSON object"]
    assert not score(case, f"```json\n{answer}\n```", None, [])["exact JSON object"]
