"""Forgiving keyword matching used by the calendar, note and document search."""

import pytest

from src.text_match import fold_text, keywords_match


def test_fold_text_drops_case_accents_and_punctuation_in_any_script():
    assert fold_text("Reunión, Équipe_TIC!") == "reunion equipe tic"
    assert fold_text("Привет, МИР") == "привет мир"


@pytest.mark.parametrize("text,query", [
    ("Reunión de equipo", "reunion"),
    ("Reuniones semanales", "reunion"),
    ("Reunión de equipo", "reuniones"),
    ("Meeting with the team", "team meeting"),
    ("ClústerTIC kickoff", "cluster tic"),
    ("Встреча с командой", "встреча"),
    ("Q3-budget review", "q3 budget"),
    ("Birthday party", "parties"),
    ("Birthday parties", "party"),
    ("Yoga classes", "class"),
    ("Yoga class", "classes"),
])
def test_keywords_match_is_forgiving(text, query):
    assert keywords_match(text, query)


@pytest.mark.parametrize("text,query", [
    ("Reunión de equipo", "dentist"),
    ("Meeting with the team", "team lunch"),
    ("Anything", ""),
    ("Anything", " -- "),
])
def test_keywords_match_still_requires_every_word(text, query):
    assert not keywords_match(text, query)


def test_document_search_ignores_case_accents_and_punctuation_inside_words():
    from types import SimpleNamespace

    from src.agent_tools.document_tools import _rank_document_search

    docs = [
        SimpleNamespace(title="Contrato O’Connor", current_content="Cláusulas de reunión"),
        SimpleNamespace(title="Japan trip", current_content="unrelated"),
    ]

    for query in ("oconnor", "CONTRATO reunion", "clausulas"):
        assert [d.title for d in _rank_document_search(docs, query)] == ["Contrato O’Connor"]
