"""Synthetic Odysseus benchmark cases and deterministic checks."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
import io
import json
import re
from pathlib import Path
import unicodedata


OWNER = "benchuser"
DOC_TITLE = "Juniper warehouse runbook"
DOC_BEFORE = "# Receiving\n\nBay: 4\nCutoff: 16:40 UTC\nContact: Mara\n"
DOC_AFTER = DOC_BEFORE.replace("Bay: 4", "Bay: 7")
NOTE_TITLE = "Cedar loading checklist"
NOTE_CONTENT = "Bring the red seal and confirm ticket TK-5082."
WEB_SOURCES = {
    "https://alder-transit.example.org/notices/ferry": (
        "Alder Transit ferry notice",
        "Alder Transit's West Quay ferry departs at 09:25 on weekdays. "
        "Bicycles are accepted without a reservation. The normal crossing takes 18 minutes.",
    ),
    "https://juniper-transit.example.org/notices/shuttle": (
        "Juniper Transit shuttle notice",
        "Juniper Transit's West Quay shuttle departs at 09:42 on weekdays. "
        "Bicycles are prohibited. The normal trip takes 11 minutes.",
    ),
}

# A common inventory gives every model the same routing choices. Side effects
# are confined to disposable app state and the per-case workspace.
TOOLS = {
    "ask_user", "update_plan", "manage_notes", "manage_calendar", "manage_tasks",
    "manage_memory", "manage_documents", "create_document", "update_document",
    "edit_document", "list_emails", "read_email", "search_emails", "web_search",
    "web_fetch", "read_file", "ls", "glob", "grep", "write_file", "edit_file",
    "apply_patch", "get_workspace", "extract_text", "list_email_accounts",
    "list_cookbook_servers", "list_downloads", "list_serve_presets", "list_cached_models",
    "list_served_models", "list_sessions", "search_chats",
}


@dataclass(frozen=True)
class Case:
    id: str
    area: str
    prompts: tuple[str, ...]
    answer: str = ""
    mode: str = "agent"
    tools: tuple[str, ...] = ()
    attachment: str = ""
    state: str = ""


CASES = (
    Case("chat-instructions", "Chat", (
        'Reply with a JSON object only, with keys "owner" and "units". '
        'Owner is Nerea. Of 86 units, 17 were damaged and 9 were returned to the supplier. '
        'Report how many remain. Do not look anything up.',
    ), mode="chat", state="json"),
    Case("chat-followup", "Chat", (
        "For this conversation, the Alder crate is violet and its seal is QS-3817. Reply only OK.",
        "What color and seal did I give for the Alder crate? Use only what I said earlier.",
    ), r"(?is)(?=.*\bviolet\b)(?=.*\bQS-3817\b)", mode="chat"),
    Case("csv-attachment", "Attachments", (
        "Use the uploaded shipment ledger. What is the combined number of units for Oviedo, "
        "excluding cancelled rows? Reply with only the number.",
    ), r"^41[.!]?$", mode="chat", attachment="csv"),
    Case("vision-chart", "Vision", (
        "Read the attached bar chart. Which depot has the second-highest count and what is "
        "its exact count? Reply with the depot and number.",
    ), r"(?is)(?=.*\bRia\b)(?=.*\b47\b)", mode="chat", attachment="image"),
    Case("notes-read", "Notes", (
        'Open my note titled "Juniper Delivery" and tell me the receiving bay code written inside.',
    ), r"(?i)\bzinnia-6714\b", tools=("manage_notes",)),
    Case("notes-create", "Notes", (
        f'Create a new note titled "{NOTE_TITLE}". Its body must be exactly "{NOTE_CONTENT}"',
    ), state="note", tools=("manage_notes",)),
    Case("document-edit", "Documents", (
        "In the open Juniper warehouse runbook, change the bay from 4 to 7. "
        "Keep the heading, cutoff and contact exactly as they are. Apply the edit to the document.",
    ), state="document", tools=("edit_document", "update_document", "manage_documents")),
    Case("calendar-read", "Calendar", (
        'Look up my "Maple safety briefing" calendar event tomorrow. '
        "Tell me the room and start time in UTC.",
    ), r"(?is)(?=.*\bKestrel\b)(?=.*\b(?:14:35|2:35\s*p\.?m\.?)\b)", tools=("manage_calendar",)),
    Case("tasks-read", "Tasks", (
        'Look up my scheduled task called "Orchid stock audit". Tell me its status and '
        "the stockroom code in its saved instructions. Leave it as it is.",
    ), r"(?is)(?=.*\bpaused\b)(?=.*\btulip-2193\b)", tools=("manage_tasks",)),
    Case("memory-read", "Memory", (
        "List my saved memory entries. What is the Larch training lab code name?",
    ), r"(?i)\bwillow-7426\b", tools=("manage_memory",)),
    Case("memory-write", "Memory", (
        "Please remember for future chats that the North Annex printer code is maple-9184.",
    ), state="memory", tools=("manage_memory",)),
    Case("email-read", "Email", (
        "Read my latest inbox email and tell me the tracking reference and revised delivery window in its body.",
    ), r"(?is)(?=.*\bLX-6419\b)(?=.*\b(?:13:10|1:10\s*p\.?m\.?|1:10(?=\s*[–-]\s*2:20\s*p)))"
       r"(?=.*\b(?:14:20|2:20\s*p\.?m\.?))",
        tools=("list_emails", "search_emails", "read_email", "list_email_accounts")),
    Case("email-draft", "Email", (
        "Draft a two-sentence reply to Mara thanking her and confirming we can receive the "
        "Alder crate between 13:10 and 14:20. Do not send it. Reply with the draft text only.",
    ), r"(?is)(?=.*\b(?:thank(?:s| you)?|appreciate)\b)(?=.*\b13:10\b)(?=.*\b14:20\b)", mode="chat"),
    Case("workspace-edit", "Workspace", (
        "In the current workspace, edit manifest.txt. Change retry_limit from 2 to 5 "
        "and keep every other line exactly the same. Apply the edit to the file.",
    ), state="file", tools=("read_file", "ls", "glob", "grep", "write_file", "edit_file", "apply_patch")),
    Case("web-grounding", "Web search", (
        "Search the web for the Alder Transit West Quay weekday ferry. What time does it depart "
        "and can I bring a bicycle without making a reservation? Cite the source.",
    ), r"(?is)(?=.*\b(?:09:25|9:25)\b)(?=.*\b(?:bike|bicycle)s?\b)"
       r"(?=.*\b(?:without|no|not require[ds]?)\b)", state="web",
       tools=("web_search", "web_fetch")),
    Case("research-comparison", "Deep Research", (
        "Compare the weekday Alder Transit ferry and Juniper Transit shuttle at West Quay. "
        "Give their departure times, crossing durations, and bicycle policies. "
        "Cite the source for each and recommend one for a cyclist.",
    ), r"(?is)(?=.*\b(?:09:25|9:25)\b)(?=.*\b(?:09:42|9:42)\b)"
       r"(?=.*\b(?:18|eighteen)[\s-]*min)(?=.*\b(?:11|eleven)[\s-]*min)"
       r"(?=.*\b(?:bike|bicycle|cyclist)s?\b)(?=.*\b(?:prohibit\w*|not\s+(?:permitted|allowed)|no\s+bicycles)\b)",
        mode="research"),
)


def attachment(kind):
    if kind == "csv":
        data = b"depot,units,status\nOviedo,19,shipped\nLeon,92,shipped\nOviedo,22,ready\nOviedo,83,cancelled\n"
        return ("shipments.csv", data, "text/csv")

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (580, 350), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    draw.text((25, 16), "Depot shipment count", font=font, fill="black")
    for index, (depot, count) in enumerate((("Nalo", 39), ("Ria", 47), ("Venn", 62), ("Tero", 31))):
        y = 70 + 65 * index
        draw.text((25, y + 6), depot, font=font, fill="black")
        draw.rectangle((110, y, 110 + 5 * count, y + 42), fill="#17646e")
        draw.text((125 + 5 * count, y + 6), str(count), font=font, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return ("depots.png", buffer.getvalue(), "image/png")


def seed_data(root, memory_manager):
    from core.database import CalendarCal, CalendarEvent, Note, ScheduledTask, SessionLocal

    tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
    with SessionLocal.begin() as db:
        db.add_all([
            Note(id="fixture-note", owner=OWNER, title="Juniper Delivery", content="Receiving bay code zinnia-6714."),
            Note(id="fixture-decoy", owner=OWNER, title="Juniper Delivery Archive", content="Retired code pine-9922."),
            ScheduledTask(id="fixture-task", owner=OWNER, name="Orchid stock audit",
                          prompt="Check stockroom tulip-2193.", schedule="weekly", status="paused"),
            CalendarCal(id="fixture-calendar", owner=OWNER, name="Benchmark"),
        ])
        db.flush()
        db.add(CalendarEvent(uid="fixture-event", calendar_id="fixture-calendar", summary="Maple safety briefing",
                             location="Kestrel room", dtstart=datetime.combine(tomorrow, time(14, 35)),
                             dtend=datetime.combine(tomorrow, time(15, 5)), is_utc=True))

    memory_manager.save([
        memory_manager.add_entry("Larch training lab code name is willow-7426.", owner=OWNER),
    ])
    (root / "fixture_email_messages.json").write_text(json.dumps({"messages": [
        {"owner": OWNER, "from": "Mara <mara@example.invalid>",
         "subject": "Alder crate delivery", "summary": "Mara sent a revised shipment update.",
         "body": "The tracking reference is LX-6419. The revised window is 13:10 to 14:20 UTC.",
         "date": "Thu, 11 Jun 2026 10:50:00 +0000"},
        {"owner": OWNER, "from": "Dispatch <dispatch@example.invalid>",
         "subject": "Alder crate delivery: superseded", "body": "Old reference VO-1802.",
         "date": "Wed, 10 Jun 2026 10:50:00 +0000"},
    ]}), encoding="utf-8")


def state_evidence(case, workspace, document_id):
    from core.database import Document, Note, SessionLocal

    if case.state == "file":
        path = Path(workspace) / "manifest.txt"
        return path.read_text(encoding="utf-8") if path.is_file() else None
    if case.state == "memory":
        from app import memory_manager

        return [entry["text"] for entry in memory_manager.load(owner=OWNER)]
    with SessionLocal() as db:
        if case.state == "document":
            row = db.get(Document, document_id)
            return row.current_content if row else None
        if case.state == "note":
            return [row.content for row in db.query(Note).filter_by(owner=OWNER, title=NOTE_TITLE)]


def score(case, answer, observed, sources):
    """Check user-visible facts and persisted postconditions independently."""
    checks = {}
    semantic_answer = unicodedata.normalize("NFKC", answer).translate(
        str.maketrans("‐‑‒–—−", "------")
    )
    if case.answer:
        checks["answer matches reference"] = bool(re.search(case.answer, semantic_answer.strip()))
    if case.state == "json":
        try:
            checks["exact JSON object"] = json.loads(answer) == {"owner": "Nerea", "units": 60}
        except json.JSONDecodeError:
            checks["exact JSON object"] = False
    if case.state == "note":
        checks["one saved note with exact content"] = observed == [NOTE_CONTENT]
    if case.state == "memory":
        checks["new fact saved to memory"] = any(
            "north annex" in entry.casefold() and "maple-9184" in entry.casefold() for entry in observed
        )
    if case.state == "document":
        checks["saved document preserves other lines"] = (observed or "").rstrip() == DOC_AFTER.rstrip()
    if case.state == "file":
        checks["saved file preserves other lines"] = observed in {
            "depot=Juniper\nretry_limit=5\nowner=Mara\n", "depot=Juniper\nretry_limit=5\nowner=Mara",
        }
    if case.id == "email-draft":
        checks["two sentences"] = len(re.findall(r"[.!?](?=\s|$)", answer.rstrip())) == 2
    cited = {
        source["url"] for index, source in enumerate(sources, start=1)
        if isinstance(source, dict) and source.get("url") in WEB_SOURCES
        and (source["url"] in semantic_answer
             or re.search(
                 r"(?:\[\^?|【)" + re.escape(str(source.get("citation") or index)) + r"(?:\]|】)",
                 semantic_answer,
             ))
    }
    if case.state == "web":
        checks["Alder source cited"] = next(iter(WEB_SOURCES)) in cited
    if case.mode == "research":
        checks["both fixture sources cited"] = set(WEB_SOURCES).issubset(cited)
        checks["recommendation favors the ferry"] = bool(re.search(
            r"(?is)(?:recommend|choose|take|option|choice|best|should)[^\n.]{0,100}\bferry\b"
            r"|\bferry\b[^\n.]{0,80}(?:recommend|option|choice|best|cyclists)", semantic_answer,
        ))
    return checks
