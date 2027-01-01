"""manage_calendar list_events should honor common range aliases.

The agent prompt and schema prefer start/end, but model calls can emit
start_date/end_date or from/to. Those aliases used to be ignored, causing the
tool to fall back to its default 14-day window.
"""

import json
import sys
import tempfile
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests.helpers.import_state import clear_fake_database_modules

clear_fake_database_modules()

import core.database as cdb

_TMPDB = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_ENGINE = create_engine(
    f"sqlite:///{_TMPDB.name}",
    connect_args={"check_same_thread": False},
    poolclass=NullPool,
)
cdb.Base.metadata.create_all(_ENGINE)
_TS = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False)


@pytest.fixture(autouse=True)
def _bind_temp_db(monkeypatch):
    monkeypatch.setitem(sys.modules, "core.database", cdb)
    parent = sys.modules.get("core")
    if parent is not None:
        monkeypatch.setattr(parent, "database", cdb, raising=False)
    monkeypatch.setattr(cdb, "SessionLocal", _TS)
    yield


@pytest.mark.parametrize(
    ("start_key", "end_key"),
    [
        ("start_date", "end_date"),
        ("from", "to"),
        ("range_start", "range_end"),
    ],
)
async def test_list_events_honors_range_aliases(start_key, end_key):
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-alias-" + uuid.uuid4().hex[:8]

    inside = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Late June planning",
        "dtstart": "2126-06-25T10:00:00Z",
    }), owner=owner)
    assert inside.get("exit_code", 0) == 0, inside

    outside = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Outside July planning",
        "dtstart": "2126-07-10T10:00:00Z",
    }), owner=owner)
    assert outside.get("exit_code", 0) == 0, outside

    res = await do_manage_calendar(json.dumps({
        "action": "list_events",
        start_key: "2126-06-01T00:00:00Z",
        end_key: "2126-07-01T00:00:00Z",
    }), owner=owner)

    assert res.get("exit_code", 0) == 0, res
    summaries = [event["summary"] for event in res["events"]]
    assert summaries == ["Late June planning"]
    assert "between 2126-06-01 and 2126-07-01" in res["response"]


async def test_list_events_query_filters_when_explicit_range_is_present():
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-query-" + uuid.uuid4().hex[:8]
    marker = "ODY-EVAL-CALENDAR-" + uuid.uuid4().hex[:8]

    matching = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": marker,
        "dtstart": "2126-06-25T10:00:00Z",
        "description": "temporary fixture",
    }), owner=owner)
    assert matching.get("exit_code", 0) == 0, matching

    nonmatching = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Different fixture",
        "dtstart": "2126-06-25T12:00:00Z",
    }), owner=owner)
    assert nonmatching.get("exit_code", 0) == 0, nonmatching

    listed = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "start": "2126-06-01",
        "end": "2126-07-01",
        "query": marker,
    }), owner=owner)

    assert listed.get("exit_code", 0) == 0, listed
    assert [event["summary"] for event in listed["events"]] == [marker]


@pytest.mark.parametrize("query", ["reunion", "Reuniones", "equipo reunión", "REUNION-EQUIPO"])
async def test_list_events_query_ignores_case_accents_plurals_and_word_order(query):
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-fold-" + uuid.uuid4().hex[:8]
    for summary, hour in (("Reunión de equipo", 10), ("Different fixture", 12)):
        created = await do_manage_calendar(json.dumps({
            "action": "create_event",
            "summary": summary,
            "dtstart": f"2126-06-25T{hour}:00:00Z",
        }), owner=owner)
        assert created.get("exit_code", 0) == 0, created

    listed = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "start": "2126-06-01",
        "end": "2126-07-01",
        "query": query,
    }), owner=owner)

    assert listed.get("exit_code", 0) == 0, listed
    assert [event["summary"] for event in listed["events"]] == ["Reunión de equipo"]


async def test_list_events_rejects_partial_loose_range():
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-partial-" + uuid.uuid4().hex[:8]

    # Partial: has query and start, but no end
    res = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "query": "July",
        "start_time": "2126-07-01T00:00:00Z",
    }), owner=owner)

    assert res.get("exit_code", 1) == 1, res
    assert "list_events needs explicit start/end" in res.get("error", "")

    # Partial: has query and end, but no start
    res2 = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "query": "July",
        "end_time": "2126-07-31T23:59:59Z",
    }), owner=owner)

    assert res2.get("exit_code", 1) == 1, res2
    assert "list_events needs explicit start/end" in res2.get("error", "")


async def test_list_events_ignores_default_calendar_filter_placeholder():
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-default-filter-" + uuid.uuid4().hex[:8]
    created = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Maple safety briefing",
        "dtstart": "2126-06-25T10:00:00Z",
    }), owner=owner)
    assert created.get("exit_code", 0) == 0, created

    listed = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "start": "2126-06-01T00:00:00Z",
        "end": "2126-07-01T00:00:00Z",
        "query": "Maple",
        "calendar": "default",
    }), owner=owner)
    assert listed.get("exit_code", 0) == 0, listed
    assert [event["summary"] for event in listed["events"]] == ["Maple safety briefing"]


async def test_list_events_ignores_query_title_copied_into_calendar_filter():
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-query-calendar-" + uuid.uuid4().hex[:8]
    created = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Maple safety briefing",
        "dtstart": "2126-06-25T10:00:00Z",
    }), owner=owner)
    assert created.get("exit_code", 0) == 0, created

    listed = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "start": "2126-06-01T00:00:00Z",
        "end": "2126-07-01T00:00:00Z",
        "query": "Maple safety briefing",
        "calendar": "Maple safety briefing",
    }), owner=owner)
    assert listed.get("exit_code", 0) == 0, listed
    assert [event["summary"] for event in listed["events"]] == ["Maple safety briefing"]


async def test_list_events_query_title_fallback_is_owner_scoped():
    from src.tool_implementations import do_manage_calendar
    from core.database import CalendarCal, SessionLocal

    owner = "calendar-owner-scope-" + uuid.uuid4().hex[:8]
    foreign_owner = "calendar-other-" + uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        db.add(CalendarCal(
            id="foreign-" + uuid.uuid4().hex[:8], owner=foreign_owner,
            name="Maple safety briefing",
        ))
        db.commit()
    created = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Maple safety briefing",
        "dtstart": "2126-06-25T10:00:00Z",
    }), owner=owner)
    assert created.get("exit_code", 0) == 0, created
    listed = await do_manage_calendar(json.dumps({
        "action": "list_events",
        "start": "2126-06-01T00:00:00Z",
        "end": "2126-07-01T00:00:00Z",
        "query": "Maple safety briefing",
        "calendar": "Maple safety briefing",
    }), owner=owner)
    assert listed.get("exit_code", 0) == 0, listed
    assert [event["summary"] for event in listed["events"]] == ["Maple safety briefing"]


async def test_list_events_keeps_real_default_named_calendar_filter():
    from src.tool_implementations import do_manage_calendar
    from core.database import CalendarCal, SessionLocal

    owner = "calendar-real-default-" + uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        db.add(CalendarCal(
            id="default-" + uuid.uuid4().hex[:8], owner=owner, name="Default",
        ))
        db.add(CalendarCal(
            id="other-" + uuid.uuid4().hex[:8], owner=owner, name="Other",
        ))
        db.commit()
    matching = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Default calendar meeting",
        "calendar": "Default",
        "dtstart": "2126-06-25T10:00:00Z",
    }), owner=owner)
    assert matching.get("exit_code", 0) == 0, matching
    other = await do_manage_calendar(json.dumps({
        "action": "create_event",
        "summary": "Other calendar meeting",
        "calendar": "Other",
        "dtstart": "2126-06-25T12:00:00Z",
    }), owner=owner)
    assert other.get("exit_code", 0) == 0, other
    for calendar_value in ("Default", "default"):
        listed = await do_manage_calendar(json.dumps({
            "action": "list_events",
            "start": "2126-06-01T00:00:00Z",
            "end": "2126-07-01T00:00:00Z",
            "calendar": calendar_value,
        }), owner=owner)
        assert listed.get("exit_code", 0) == 0, listed
        assert [event["summary"] for event in listed["events"]] == ["Default calendar meeting"]


async def test_list_events_calendar_filter_matches_exact_and_strips_whitespace():
    from src.tool_implementations import do_manage_calendar
    from core.database import CalendarCal, SessionLocal

    owner = "calendar-escape-" + uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        db.add(CalendarCal(
            id="q1-planning-" + uuid.uuid4().hex[:8], owner=owner, name="Q1_Planning",
        ))
        db.add(CalendarCal(
            id="q1x-planning-" + uuid.uuid4().hex[:8], owner=owner, name="Q1XPlanning",
        ))
        db.add(CalendarCal(
            id="default-" + uuid.uuid4().hex[:8], owner=owner, name="Default",
        ))
        db.commit()
    for summary, calendar_name in (
        ("Underscore meeting", "Q1_Planning"),
        ("Wildcard decoy", "Q1XPlanning"),
        ("Default meeting", "Default"),
    ):
        created = await do_manage_calendar(json.dumps({
            "action": "create_event",
            "summary": summary,
            "calendar": calendar_name,
            "dtstart": "2126-06-25T10:00:00Z",
        }), owner=owner)
        assert created.get("exit_code", 0) == 0, created
    for calendar_value, expected in (
        ("Q1_Planning", ["Underscore meeting"]),
        ("%", []),
        (" default ", ["Default meeting"]),
        (True, []),
        (1, []),
    ):
        listed = await do_manage_calendar(json.dumps({
            "action": "list_events",
            "start": "2126-06-01T00:00:00Z",
            "end": "2126-07-01T00:00:00Z",
            "calendar": calendar_value,
        }), owner=owner)
        assert listed.get("exit_code", 0) == 0, listed
        assert [event["summary"] for event in listed["events"]] == expected
    for invalid in ([], {"name": "Default"}):
        listed = await do_manage_calendar(json.dumps({
            "action": "list_events",
            "start": "2126-06-01T00:00:00Z",
            "end": "2126-07-01T00:00:00Z",
            "calendar": invalid,
        }), owner=owner)
        assert listed.get("exit_code", 0) == 0, listed
        assert sorted(event["summary"] for event in listed["events"]) == [
            "Default meeting", "Underscore meeting", "Wildcard decoy",
        ]


async def test_list_events_calendar_filter_resolves_short_id_prefix():
    from src.tool_implementations import do_manage_calendar
    from core.database import CalendarCal, SessionLocal

    owner = "calendar-prefix-" + uuid.uuid4().hex[:8]
    target_id = "62e545d8-" + uuid.uuid4().hex[:24]
    other_id = "a1b2c3d4-" + uuid.uuid4().hex[:24]
    with SessionLocal() as db:
        db.add(CalendarCal(id=target_id, owner=owner, name="Operations"))
        db.add(CalendarCal(id=other_id, owner=owner, name="Other"))
        db.commit()
    for summary, calendar_id in (
        ("Operations meeting", target_id),
        ("Other meeting", other_id),
    ):
        created = await do_manage_calendar(json.dumps({
            "action": "create_event",
            "summary": summary,
            "calendar": calendar_id,
            "dtstart": "2126-06-25T10:00:00Z",
        }), owner=owner)
        assert created.get("exit_code", 0) == 0, created
    for calendar_value, expected in (
        ("62e545d8", ["Operations meeting"]),
        ("A1B2C3D4", ["Other meeting"]),
        ("a1b2c3d4", ["Other meeting"]),
    ):
        listed = await do_manage_calendar(json.dumps({
            "action": "list_events",
            "start": "2126-06-01T00:00:00Z",
            "end": "2126-07-01T00:00:00Z",
            "calendar": calendar_value,
        }), owner=owner)
        assert listed.get("exit_code", 0) == 0, listed
        assert [event["summary"] for event in listed["events"]] == expected


async def test_list_events_ambiguous_short_id_prefix_returns_no_events():
    from src.tool_implementations import do_manage_calendar
    from core.database import CalendarCal, SessionLocal

    owner = "calendar-caldav-prefix-" + uuid.uuid4().hex[:8]
    first_id = "caldav-a111" + uuid.uuid4().hex[:18]
    second_id = "caldav-a222" + uuid.uuid4().hex[:18]
    with SessionLocal() as db:
        db.add(CalendarCal(id=first_id, owner=owner, name="Remote A"))
        db.add(CalendarCal(id=second_id, owner=owner, name="Remote B"))
        db.commit()
    for summary, calendar_id in (
        ("Remote A meeting", first_id),
        ("Remote B meeting", second_id),
    ):
        created = await do_manage_calendar(json.dumps({
            "action": "create_event",
            "summary": summary,
            "calendar": calendar_id,
            "dtstart": "2126-06-25T10:00:00Z",
        }), owner=owner)
        assert created.get("exit_code", 0) == 0, created
    for calendar_value, expected in (
        ("caldav", []),
        ("caldav-", []),
        ("caldav-a", []),
        (first_id[:12], ["Remote A meeting"]),
    ):
        listed = await do_manage_calendar(json.dumps({
            "action": "list_events",
            "start": "2126-06-01T00:00:00Z",
            "end": "2126-07-01T00:00:00Z",
            "calendar": calendar_value,
        }), owner=owner)
        assert listed.get("exit_code", 0) == 0, listed
        assert [event["summary"] for event in listed["events"]] == expected


async def test_a_date_as_the_query_does_not_hide_the_events_of_that_day():
    from src.tool_implementations import do_manage_calendar

    owner = "calendar-date-query-" + uuid.uuid4().hex[:8]
    await do_manage_calendar(json.dumps({
        "action": "create_event", "summary": "Dentist", "dtstart": "2126-06-25T10:00:00Z"}), owner=owner)
    day = {"action": "list_events", "start": "2126-06-25T00:00:00", "end": "2126-06-25T23:59:59"}

    listed = await do_manage_calendar(json.dumps({**day, "query": "2126-06-25"}), owner=owner)
    assert [event["summary"] for event in listed["events"]] == ["Dentist"]

    missed = await do_manage_calendar(json.dumps({**day, "query": "lunch"}), owner=owner)
    assert missed["events"] == [] and "1 other event(s)" in missed["response"]
