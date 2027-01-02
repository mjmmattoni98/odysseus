"""Lightweight routing hints for chat requests that need tools.

These patterns are intentionally conservative. They only promote plain chat
to agent mode when the user asks the assistant to take an action, not when the
user asks how a feature works.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern


@dataclass(frozen=True)
class ToolIntent:
    """A cheap, deterministic chat-to-agent routing decision."""

    needs_tools: bool
    category: str = ""
    reason: str = ""


_ACTION_QUESTION = r"\b(?:can|could|would|will)\s+you\s+"
_ACTION_FOLLOWUP = (
    r"\b(?:you\s+should\s+be\s+able\s+to|"
    r"(?:can|could|would|will|should)\s+you|"
    r"you\s+(?:can|could|would|will|should|need\s+to|have\s+to))\s+"
)
_PLEASE = r"^\s*(?:(?:please|ok(?:ay)?|alright|right|sure|cool|great|thanks)[\s,.!-]+)*"

_CALENDAR_ACTION = (
    r"(?:add|adding|create|creating|recreate|recreating|schedule|scheduling|"
    r"reschedule|rescheduling|book|booking|put|set\s+up|make|making|"
    r"delete|deleting|remove|removing|cancel|cancelling|canceling)"
)
_CALENDAR_THING = r"(?:calendar|calendar\s+(?:entry|item)|event|meeting|appointment|entry|call)"
_CALENDAR_READ_THING = r"(?:calendar|schedule|events?|meetings?|appointments?|classes?)"
_EXPLANATORY_PREFIX = re.compile(
    r"^\s*(?:¿\s*)?(?:how\s+(?:do|can)\s+i|can\s+you\s+explain|what\s+about|"
    r"tell\s+me\s+how|show\s+me\s+how|"
    r"c[oó]mo\s+(?:hago|puedo|se\s+(?:hace|usa|crea|env[ií]a|responde|agrega|a[ñn]ade)|"
    r"funciona(?:n)?|agrego|a[ñn]ado|creo|env[ií]o|respondo|programo|borro|elimino)|"
    r"qu[eé]\s+es(?:\s+un[ao]?)?\b|expl[ií]came|me\s+explicas|cu[eé]ntame\s+c[oó]mo)\b",
    re.I,
)

_SPANISH_PLEASE = (
    r"^\s*[¿¡]?\s*(?:(?:por\s+favor|oye|hola|ok(?:ay)?|vale|bueno|entonces|tambi[eé]n)"
    r"[\s,.!?¡-]+)*"
)
_SPANISH_DATE_OR_TIME = (
    r"(?:"
    r"\b(?:hoy|ma[ñn]ana|pasado\s+ma[ñn]ana|esta\s+noche|anoche|"
    r"(?:el\s+)?(?:pr[oó]xim[oa]|este|esta|la\s+pr[oó]xima|el\s+pr[oó]ximo)\s+"
    r"(?:semana|mes|a[ñn]o|lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)|"
    r"(?:el\s+)?(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo))\b"
    r"|\b(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|"
    r"octubre|noviembre|diciembre)\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|"
    r"septiembre|octubre|noviembre|diciembre)\b"
    r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"
    r"|\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?|h|hrs?)\b"
    r"|\ba\s+las\s+\d{1,2}(?::\d{2})?\b"
    r")"
)

_PANEL = (
    r"(?:cal|calendar|notes?|inbox|email|mail|documents?|docs|library|gallery|"
    r"settings|cookbook|sessions?|chats?|skills|memories|memory|brain)"
)
_DATE_OR_TIME = (
    r"(?:"
    r"\b(?:today|tomorrow|tonight|tonite|next\s+(?:week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"this\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)\b"
    r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"
    r"|\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b"
    r")"
)
_SHELL_COMMAND = (
    r"(?:deploy|build|install|restart|reboot|kill|tail|grep|cat|ls|find|cd|cp|mv|rm|"
    r"pwd|lsblk|df|du|free|uname|uptime|whoami|id|env|printenv|ps|top|htop|lsof|"
    r"ss|netstat|ip|ifconfig|ping|traceroute|dig|nslookup|curl|wget|nvidia-smi|"
    r"nvcc|docker|systemctl|journalctl|tmux|git)"
)
_BENCHMARK_COMMAND = r"(?:[a-z][a-z0-9_-]*bench(?:mark)?s?|bench(?:mark)?s?)"
# A terminal can also be a place. Only use it as a workspace hint when
# the user asks to operate one, names it as the command target or gives a command.
_TERMINAL = r"(?:(?:a|the|my|your)\s+)?(?:new\s+)?terminal\b(?!\s+\d)"
_TERMINAL_TARGET = rf"(?:in|inside|via|using|with|through|from)\s+{_TERMINAL}"
_TERMINAL_INSPECTION = (
    r"(?:check|show|list|inspect)\b[^.?!\n]{0,80}\b"
    r"(?:disks?|memory|server|installed|ip|cpu|gpu|ram|usage|uptime|processes|commands?|output|files?|folders?|director(?:y|ies))\b"
)
_TERMINAL_REQUEST = (
    rf"(?:{_PLEASE}|(?<=[.!?,])\s*|{_ACTION_QUESTION}|\b(?:i|we)\s+need\s+you\s+to\s+)"
    rf"(?:(?:just|please)\s+)?(?:"
    rf"(?:open(?:\s+up)?|use|launch|start)\s+{_TERMINAL}(?=\s+(?:to|and|window|tool|please)\b|\s*(?:[.,!?:]|$))"
    rf"|(?:run|execute|exec|launch|type)\s+(?:(?:\w+\s+){{0,3}}terminal\s+commands?\b|{_TERMINAL_TARGET}\s*:\s*\S"
    rf"|\S[^\n]{{0,120}}\s+{_TERMINAL_TARGET})"
    rf"|{_TERMINAL_INSPECTION}[^.?!\n]{{0,60}}\b{_TERMINAL_TARGET}"
    rf"|(?:{_TERMINAL_TARGET}[\s,:]+|terminal\s*:\s*)(?:please\s+)?"
    rf"(?:{_TERMINAL_INSPECTION}|(?:run|execute|exec|echo|npm|date)\b|[\w./-]+\s+--?\w"
    rf"|(?!(?:free|find)\s+[a-z]){_SHELL_COMMAND}\b))"
)
# "on <word>" and "from <word>" alone describe people, companies, and topics
# ("Jensen Huang from NVIDIA", "a book on Rome") as often as hosts, so a target
# only counts as a computer next to wording that describes work on a machine.
_NAMED_COMPUTER = (
    r"(?!this\b|my\b|the\b|a\b|an\b|that\b|it\b|same\b|current\b)"
    r"[a-z][a-z0-9_.-]{1,31}\b"
)
NAMED_COMPUTER_TASK = (
    r"\b(?:disks?|uptime|processes|logs?|files?|folders?|director(?:y|ies)|running|installed|"
    r"(?:storage|memory|ram|vram|cpu|gpu)\s+(?:usage|space|utili[sz]ation|load|temp(?:erature)?))\b"
    rf"[^.?!\n]{{0,80}}\bon\s+{_NAMED_COMPUTER}"
    r"|\b(?:copy|fetch|get|grab|pull|download|scp|rsync|sync|read|show|list|tail|check)\b"
    r"[^.?!\n]{0,60}\b(?:files?|logs?|folders?|director(?:y|ies)|configs?|checkpoints?|backups?)\b"
    rf"[^.?!\n]{{0,40}}\bfrom\s+{_NAMED_COMPUTER}"
)
# A note-store item. "to-do" and plurals count; "note-taking" does not.
_NOTE_THING = r"(?:to-?dos?|tasks?|reminders?|notes?|checklists?)(?!-)"
# Up to two qualifiers between the article and the noun ("a new note", "a
# quick shopping checklist"). Prepositions end the run so "a summary of the
# notes" and "a list of tasks" are not read as a note being created.
_NOTE_QUALIFIERS = (
    r"(?:(?!(?:about|for|on|of|with|from|to|in|into|that|which|and)\b)[a-z]+\s+){0,2}?"
)
# A note or todo followed by one of these names software, not a note.
_NOTE_SOFTWARE = (
    r"(?:apps?|application|website|web\s*app|page|component|tool|system|manager|"
    r"tracker|template|script|program|module|class|function|api|schema|table|"
    r"model|feature|widget|extension|plugin|clone)"
)
_CODE_ACTION = r"(?:write|create|add|edit|modify|code|program|implement|build)"
_CODE_ARTIFACT = (
    r"(?:code|function|class|script|module|component|snippet|program|app|feature|file|"
    r"command[- ]line|"
    r"python|javascript|typescript|html|css|sql|rust|java|go)"
)
_CODE_FILE_TARGET = (
    r"\b[A-Za-z0-9_./-]+\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs|vue|svelte|html|css|"
    r"scss|sass|less|sql|rs|go|java|kt|kts|swift|rb|php|sh|bash|zsh|fish|c|h|"
    r"cc|cpp|cxx|hpp|json|jsonl|yaml|yml|toml|xml|graphql|proto)\b"
)
# Words after "on"/"from" that are ordinary grammar, never a machine name.
# Without these, "from where can I download X" or "news on Monday" routed a
# web question to the shell/file workspace and withheld the web tools.
_NOT_A_MACHINE_NAME = (
    r"(?:this|that|these|those|my|our|your|his|her|their|its|it|them|the|a|an|"
    r"same|current|where|which|what|who|whom|whose|when|why|how|here|there|"
    r"now|then|today|tomorrow|tonight|yesterday|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|weekends?|scratch|top|time|home|"
    r"average|behalf|purpose)\b"
)
_CODE_WORKSPACE_TARGET = (
    r"(?:repo(?:sitory)?|codebase|project|application|app|website|webs+app|"
    r"source(?:s+code)?|file|component|module|feature)"
)

_ROUTING_PATTERNS: tuple[tuple[str, str, Pattern[str]], ...] = tuple(
    (category, reason, re.compile(pattern, re.I))
    for category, reason, pattern in (
        # Calendar/event creation. Covers "Can you add an entry to my
        # calendar?", imperatives like "add lunch to my calendar", and
        # follow-ups such as "you should be able to create that event now".
        ("calendar", "assistant calendar action request", rf"{_ACTION_QUESTION}{_CALENDAR_ACTION}\b.{{0,120}}\b{_CALENDAR_THING}\b"),
        ("calendar", "calendar follow-up action request", rf"{_ACTION_FOLLOWUP}{_CALENDAR_ACTION}\b.{{0,120}}\b{_CALENDAR_THING}\b"),
        ("calendar", "calendar imperative action request", rf"{_PLEASE}{_CALENDAR_ACTION}\b.{{0,120}}\b{_CALENDAR_THING}\b"),
        ("calendar", "calendar target action request", rf"{_PLEASE}{_CALENDAR_ACTION}\b.{{0,120}}\b(?:to|on|in|into|for)\s+(?:my\s+|the\s+|this\s+)?calendar\b"),
        ("calendar", "calendar item action request", rf"{_PLEASE}{_CALENDAR_ACTION}\s+(?:it\s+)?(?:a\s+|an\s+)?(?:calendar\s+)?(?:event|meeting|appointment|entry|item|call)\b"),
        ("calendar", "calendar target action request", rf"\b{_CALENDAR_ACTION}\b.{{0,120}}\b(?:to|on|in|into|for)\s+(?:my\s+|the\s+|this\s+)?calendar\b"),
        ("calendar", "put item on calendar request", r"\bput\s+.+\bon\s+(?:my\s+)?calendar\b"),
        ("calendar", "dated calendar action request", rf"{_PLEASE}{_CALENDAR_ACTION}\b.{{0,120}}{_DATE_OR_TIME}"),
        ("calendar", "terse calendar follow-up action", rf"{_PLEASE}{_CALENDAR_ACTION}\s+(?:that|this|it|them|those)(?:\s+(?:actually|instead|please|now))?\s*$"),

        # Calendar/event lookup. A question such as "Do I have Taekwondo
        # classes this week?" needs the calendar tool; plain chat cannot know.
        ("calendar", "calendar lookup request", rf"\b(?:list|show|check|find)\b.{{0,120}}\b(?:my\s+|the\s+)?(?:upcoming|next|latest|recent|today'?s?|tomorrow'?s?|this\s+week'?s?)\b.{{0,120}}\b{_CALENDAR_READ_THING}\b"),
        ("calendar", "calendar lookup question", rf"\b(?:what|which)\b.{{0,120}}\b(?:upcoming|next|latest|recent|today'?s?|tomorrow'?s?|this\s+week'?s?)\b.{{0,120}}\b{_CALENDAR_READ_THING}\b"),
        ("calendar", "calendar availability question", rf"\bdo\s+i\s+have\b.{{0,120}}\b(?:upcoming|next|today|tomorrow|this\s+week)\b.{{0,120}}\b{_CALENDAR_READ_THING}\b"),
        ("calendar", "calendar agenda question", r"\bwhat(?:'s| is)\s+on\s+(?:my\s+)?calendar\b"),
        ("calendar", "next calendar item question", r"\bwhen\s+(?:is|are)\s+(?:my\s+)?next\s+(?:event|meeting|appointment|class)\b"),

        # Notes, todos, checklists, and reminders.
        ("notes", "reminder request", r"\bremind\s+me\b"),
        ("notes", "assistant note/todo action request", rf"{_ACTION_QUESTION}(?:add|create|make|take|jot|write\s+down|set)\b.{{0,120}}\b(?:note|todo|task|checklist|reminder)\b"),
        ("notes", "note/todo imperative request", rf"{_PLEASE}(?:add|create|make)\s+(?:a\s+|an\s+|another\s+|some\s+)?{_NOTE_QUALIFIERS}{_NOTE_THING}\b(?!\s+(?:list\s+)?{_NOTE_SOFTWARE}\b)"),
        ("notes", "named notes tool request", r"\b(?:use|using|with|via|through)\s+(?:the\s+|my\s+|your\s+)?(?:notes?|to-?dos?|checklists?)\s+(?:tool|feature)\b"),
        ("notes", "save as note request", rf"{_PLEASE}(?:save|store|keep|turn|convert|make)\b.{{0,80}}\b(?:as|into)\s+(?:a\s+|an\s+)?{_NOTE_QUALIFIERS}(?:notes?|to-?dos?(?:\s+list)?|checklists?|task\s+lists?)\b(?!-)"),
        ("notes", "take note request", rf"{_PLEASE}(?:take|jot|write\s+down)\s+(?:a\s+|an\s+)?note\b"),
        ("notes", "add item to notes/todo request", rf"{_PLEASE}(?:add|jot|write\s+down|save|put|store)\b.{{0,120}}\b(?:to|in|into)\s+(?:my\s+|the\s+)?(?:todo(?:\s+list)?|task\s+list|notes?|checklist)\b"),
        ("notes", "set reminder request", rf"{_PLEASE}set\s+(?:a\s+)?reminder\b"),
        ("notes", "assistant reminder request", rf"{_ACTION_QUESTION}set\s+(?:a\s+)?reminder\b"),

        # Email actions.
        ("email", "assistant email action request", rf"{_ACTION_QUESTION}(?:send|write|reply|email|message|archive|delete|mark)\b.{{0,120}}\b(?:emails?|mail|messages?|inbox|unread|read)\b"),
        ("email", "send/write/reply email request", rf"{_PLEASE}(?:send|write|reply)\b.{{0,120}}\b(?:emails?|mail|messages?)\b"),
        ("email", "archive/delete/mark email request", rf"{_PLEASE}(?:archive|delete|mark)\b.{{0,120}}\b(?:emails?|mail|messages?|inbox)\b"),
        ("email", "email composition request", r"\b(?:send|write|reply)\s+(?:an?\s+)?(?:email|message|mail)\b"),
        ("email", "email contact request", r"\bemail\s+\w+\b"),
        ("email", "check inbox request", r"\bcheck\s+(?:my\s+)?(?:email|inbox|mail)\b"),
        ("email", "unread email request", r"\bunread\s+(?:email|mail)s?\b"),

        # UI/control-plane actions that should open panels or flip toggles.
        ("ui", "open/show panel request", rf"{_PLEASE}(?:open|show|bring\s+up)\s+(?:me\s+)?(?:my\s+|the\s+)?{_PANEL}\b"),
        ("ui", "tool or feature toggle request", r"\b(?:disable|enable|turn\s+(?:on|off))\s+(?:the\s+)?(?:shell|search|web|browser|documents?|memory|skills|images?|calendar|email|mail|research|incognito)\b"),

        # Deep research jobs, not quick conceptual mentions of research.
        ("web", "explicit web search request", rf"{_PLEASE}(?:do|run|use|perform|make)\s+(?:a\s+)?(?:web\s+search|search\s+the\s+web)\b.+"),
        ("web", "generic search request", rf"{_PLEASE}search\s+(?!(?:my\s+)?(?:chats?|history|sessions?|notes?|todos?|emails?|mail|inbox|documents?|docs|gallery|images?|files?)\b).+"),
        ("web", "web lookup imperative request", rf"{_PLEASE}(?:web\s+search|search\s+the\s+web|search\s+online|look\s+(?:this|that|it|them|these|those)?\s*up|google(?:\s+it)?)\b.*"),
        ("web", "short web lookup follow-up", rf"{_PLEASE}(?:just\s+)?(?:look\s+it\s+up|look\s+up|search\s+(?:online|web|now)|search\s+it)\b\s*$"),
        ("web", "assistant short web lookup request", rf"{_ACTION_QUESTION}(?:search|look\s+(?:this|that|it|them|these|those)?\s*up|google)(?:\s+(?:online|web|now|it))?\b.*"),
        ("web", "assistant web lookup request", rf"{_ACTION_QUESTION}(?:web\s+search|search\s+the\s+web|search\s+online|look\s+(?:this|that|it|them|these|those)?\s*up|google(?:\s+it)?)\b.*"),
        ("web", "assistant weather check request", rf"{_ACTION_QUESTION}(?:check|find|get|look\s+up)\b.{{0,100}}\b(?:weather|forecast)\b.*"),
        ("web", "news lookup request", r"\b(?:news|headlines)\s+(?:in|from|about|for)\s+[\w\s.-]{2,80}\??\s*$"),
        ("web", "forecast lookup request", r"\b(?:hourly|daily|weekly|local)\s+(?:weather\s+)?forecast\b|\b(?:weather\s+)?forecast\s+(?:for|today|tomorrow|now|hourly)\b"),
        ("web", "weather lookup request", r"\bweather\b.{0,80}\b(?:hourly|rain|raining|rin|today|tomorrow|update|current|now)\b|\b(?:hourly|rain|raining|rin)\b.{0,80}\bweather\b"),
        ("web", "rain lookup request", r"\b(?:hourly|daily|weekly|local|today|tomorrow|current|now|update)\b.{0,100}\b(?:rain|raining|rainy|precipitation|showers?)\b|\b(?:rain|raining|rainy|precipitation|showers?)\b.{0,100}\b(?:hourly|daily|weekly|local|today|tomorrow|current|now|update|in|for|at)\b"),
        ("web", "bare weather lookup request", r"\b(?:weather|forecast)\s+(?:in|for|at)?\s*[\w\s.-]{2,80}\??\s*$|\b[\w\s.-]{2,80}\s+(?:weather|forecast)\??\s*$"),
        ("web", "nearest place lookup request", r"\b(?:where|what|which|find|show)\b.{0,100}\b(?:nearest|closest|nearby)\b.{0,100}\b(?:parking|car\s+park|garage|p-?hus|station|address|restaurant|hotel|store|shop|pharmacy|atm|bank|hospital|clinic)\b"),
        ("web", "from place proximity lookup request", r"\bfrom\s+[\w\s,.-]{2,80}\b.{0,100}\b(?:nearest|closest|nearby)\b.{0,100}\b(?:parking|car\s+park|garage|p-?hus|station|address|restaurant|hotel|store|shop|pharmacy|atm|bank|hospital|clinic)\b"),
        ("web", "latest info lookup request", r"\b(?:latest|current|newest|recent|up(?: |-)?to(?: |-)?date)\s+(?:info|information|updates?|details?|developments?)\s+(?:on|about|for|in)\s+[\w\s.,:'\"/-]{2,120}\??\s*$"),
        ("web", "current/latest lookup request", r"\b(?:current|latest|today'?s?|right\s+now|live|online)\b.{0,120}\b(?:rate|price|news|weather|forecast|score|exchange|market|status)\b"),
        ("web", "rate/price/news lookup request", r"\b(?:rate|rates|price|prices|news|weather|forecast|score|exchange|currency|market)\b.{0,120}\b(?:now|today|current|latest|online|live|search|look\s+up|find)\b"),
        ("web", "conversion-rate lookup request", r"\b(?:convert|conversion|exchange)\b.{0,120}\b(?:rate|rates|currency|currencies|price|prices)\b"),
        ("web", "Chinese explicit web lookup request", r"(?:帮我|请|麻烦)?(?:在网上|上网|网络)?(?:查一下|查询|搜索|搜一下|查找)(?:一下)?"),
        ("research", "deep research imperative request", rf"{_PLEASE}(?:research|deep\s+dive|look\s+into|investigate)\s+.+"),
        ("research", "assistant deep research request", rf"{_ACTION_QUESTION}(?:research|do\s+research|deep\s+dive|look\s+into|investigate)\s+.+"),

        # Workspace / coding-agent intent. These should promote to the agent
        # workspace with shell/file tools available, not the "light" typed-tool
        # path used for notes/calendar/email.
        ("workspace", "repo implementation request", rf"{_PLEASE}(?:fix|debug|implement|change|update|refactor|patch|review|test)\b.{{0,160}}\b(?:repo|repository|codebase|project|app|server|api|frontend|backend|tests?|bug|issue|pr)\b"),
        ("workspace", "assistant repo implementation request", rf"{_ACTION_QUESTION}(?:fix|debug|implement|change|update|refactor|patch|review|test)\b.{{0,160}}\b(?:repo|repository|codebase|project|app|server|api|frontend|backend|tests?|bug|issue|pr)\b"),
        # Direct coding requests often omit "repo" or "codebase" entirely,
        # especially from a fresh TUI/WebUI chat. Keep the artifact check so
        # ordinary prose such as "write an email" remains on the email path.
        ("workspace", "direct code creation request", rf"(?:{_PLEASE}|{_ACTION_QUESTION}|\b(?:i|we)\s+(?:want|need)\s+(?:you\s+to\s+)?){_CODE_ACTION}\b.{{0,160}}\b{_CODE_ARTIFACT}\b"),
        ("workspace", "direct code file request", rf"(?:{_PLEASE}|{_ACTION_QUESTION}|\b(?:i|we)\s+(?:want|need)\s+(?:you\s+to\s+)?){_CODE_ACTION}\b.{{0,160}}{_CODE_FILE_TARGET}"),
        ("workspace", "direct repository coding request", rf"(?:{_ACTION_QUESTION}|\b(?:i|we)\s+(?:want|need)\s+(?:you\s+to\s+)?){_CODE_ACTION}\b.{{0,120}}\b{_CODE_WORKSPACE_TARGET}\b"),
        ("workspace", "test/build command request", rf"{_PLEASE}(?:run|execute|start|launch)\b.{{0,80}}\b(?:tests?|pytest|npm\s+test|pnpm\s+test|yarn\s+test|build|lint|typecheck|{_BENCHMARK_COMMAND}|eval(?:uation)?s?)\b"),
        ("workspace", "file/code inspection request", rf"{_PLEASE}(?:find|inspect|look\s+at|open|read|check)\b.{{0,120}}\b(?:file|folder|directory|repo|repository|code|source|logs?|trace|stack|diff)\b"),
        ("workspace", "server/process debugging request", rf"{_PLEASE}(?:check|debug|fix|restart|start|stop|kill|tail|inspect)\b.{{0,120}}\b(?:server|service|process|port|docker|container|tmux|endpoint|logs?)\b"),
        ("workspace", "local computer task request", r"\b(?:on|from|in|using|with)\s+(?:this|my|the)\s+(?:computer|machine|pc|laptop|device|system)\b|\b(?:local|host)\s+(?:computer|machine|files?|system)\b"),
        ("workspace", "named computer task request", NAMED_COMPUTER_TASK),
        ("workspace", "explicit terminal request", _TERMINAL_REQUEST),
        ("workspace", "terminal workspace request", rf"\b(?:workspace|tmux|docker|git|pytest|stacktrace|traceback|{_BENCHMARK_COMMAND})\b"),
        # These are everyday words too ("a bank branch", "Ghost in the Shell"), so they only count in a request.
        ("workspace", "repository or container request", rf"(?:{_PLEASE}|{_ACTION_QUESTION})(?:(?:commit|diff)\b|(?:show|list|create|make|switch|check|merge|rebase|push|pull|compare|review|open|use|run|start|stop|restart|inspect|delete|remove|build)\b.{{0,80}}\b(?:shell|container|branch|commit|diff|eval(?:uation)?)s?\b)"),

        # Shell / remote-host intent.
        ("shell", "ssh request", r"\bssh\s+(?:in)?to\b"),
        ("shell", "ssh target request", r"\bssh\s+\w+"),
        ("shell", "remote command request", r"\b(run|execute)\s+.{1,40}\bon\s+\w+"),
        ("shell", "assistant command execution request", r"\b(can|could|please|would)\s+you\s+(run|execute|exec)\b"),
        # Shell verbs only count in imperative position (start of message,
        # optionally after "please") or as a "can you ..." request. A bare
        # word match promoted informational questions ("What does the grep
        # command do?") and incidental uses ("My cat ate my homework").
        ("shell", "run shell command request", rf"{_PLEASE}(?:run|execute|exec)\s+{_SHELL_COMMAND}\b(?:\s+\S.*)?$"),
        ("shell", "bare shell command request", rf"{_PLEASE}{_SHELL_COMMAND}\b(?:\s+\S.*)?$"),
        ("shell", "assistant shell command request", rf"{_ACTION_QUESTION}{_SHELL_COMMAND}\b(?:\s+\S.*)?$"),
        ("shell", "system/file check request", r"\b(check|see)\s+(if|whether|what)\s+.{1,40}\b(running|process|service|port|file|exists?)\b"),

        # Spanish equivalents. The local embedding model is multilingual, but
        # chat→agent promotion relies on these deterministic lexical patterns;
        # without them a Spanish tool request in Chat mode stays plain chat.
        ("calendar", "spanish calendar action request", rf"{_SPANISH_PLEASE}(?:a[ñn]ad\w*|agreg\w*|cre[ae]\w*|program\w*|agend\w*|reserv\w*|pon\w*|haz|hacer|elimin\w*|borr\w*|cancel\w*|muev\w*|mover|reprogram\w*)\b.{{0,160}}\b(?:calendario|eventos?|reuni[oó]n(?:es)?|citas?|comidas?|cenas?|almuerzos?|llamadas?)\b"),
        ("calendar", "spanish dated calendar action request", rf"{_SPANISH_PLEASE}(?:a[ñn]ad\w*|agreg\w*|cre[ae]\w*|program\w*|agend\w*|reserv\w*|pon\w*|haz|hacer|elimin\w*|borr\w*|cancel\w*|muev\w*|mover|reprogram\w*)\b.{{0,160}}{_SPANISH_DATE_OR_TIME}"),
        ("calendar", "spanish calendar lookup request", rf"{_SPANISH_PLEASE}(?:qu[eé]|cu[aá]l(?:es)?|cu[aá]ndo|muestra|mu[eé]strame|ens[eé][ñn]a(?:me)?|lista|listar|revisa|revisar|ver|dime)\b.{{0,160}}\b(?:calendario|agenda|eventos?|reuni[oó]n(?:es)?|citas?)\b"),
        ("calendar", "spanish calendar availability question", r"\b(?:tengo|tienes|hay|tendr[eé]|tendr[aá]s)\b.{0,100}\b(?:eventos?|reuni[oó]n(?:es)?|citas?)\b.{0,100}\b(?:hoy|ma[ñn]ana|esta\s+semana|pr[oó]xim[oa]s?)\b"),

        ("notes", "spanish reminder request", rf"{_SPANISH_PLEASE}(?:recu[eé]rd\w*|ponme\s+un\s+recordatorio|cre[ae]\w*\s+un\s+recordatorio)\b"),
        ("notes", "spanish note action request", rf"{_SPANISH_PLEASE}(?:apunt\w*|anot\w*|toma\s+(?:una\s+)?nota|cre[ae]\w*|a[ñn]ad\w*|agreg\w*|guard\w*|escrib\w*|pon\w*)\b.{{0,140}}\b(?:notas?|recordatorios?|checklist|lista\s+de\s+(?:la\s+)?compra|pendientes?|tareas?)\b"),

        ("email", "spanish email action request", rf"{_SPANISH_PLEASE}(?:env[ií]\w*|mand\w*|escrib\w*|redact\w*|comp[oó]n\w*|respond\w*|reenv[ií]\w*|archiv\w*|elimin\w*|borr\w*|marc\w*|le[ea]r?|revis\w*|mir\w*|muestr\w*|abr\w*|busc\w*|list\w*|consult\w*)\b.{{0,140}}\b(?:correos?|e-?mails?|bandeja(?:\s+de\s+entrada)?|buz[oó]n|inbox|mensajes?)\b"),
        ("email", "spanish email attention request", r"\b(?:f[ií]jate|fijate|revisa|mira|consulta)\b.{0,100}\b(?:correos?|e-?mails?|bandeja(?:\s+de\s+entrada)?|buz[oó]n|inbox|mensajes?)\b"),
        ("email", "spanish unread email request", r"\b(?:correos?|e-?mails?|mensajes?)\b.{0,80}\b(?:sin\s+leer|no\s+le[ií]dos?|nuevos?|pendientes?|urgentes?)\b|\b(?:sin\s+leer|no\s+le[ií]dos?|nuevos?|pendientes?|urgentes?)\b.{0,80}\b(?:correos?|e-?mails?|mensajes?)\b"),

        ("ui", "spanish open panel request", rf"{_SPANISH_PLEASE}(?:abre|abrir|muestra|mostrar|ens[eé][ñn]a(?:me)?|ve|ir|entra|entrar)\s+(?:el\s+|la\s+|los\s+|las\s+|mis?\s+|tu\s+)?(?:panel|ventana|pesta[ñn]a|secci[oó]n|ajustes|configuraci[oó]n|calendario|notas?|tareas?|documentos?|galer[ií]a|memoria|habilidades|skills|sesiones|chats?|correo|bandeja|inbox)\b"),
        ("ui", "spanish toggle request", r"\b(?:activa|activar|desactiva|desactivar|enciende|encender|apaga|apagar|habilita|habilitar|deshabilita|deshabilitar|cambia(?:r)?\s+(?:el\s+|de\s+)?modelo)\b"),

        ("web", "spanish explicit web search request", r"\b(?:busca|buscar|b[uú]sca|b[uú]squeda|encuentra|encontrar|mira|mirar|consulta|consultar|googlea|googlear|revisa|revisar)\b.{0,120}\b(?:en\s+internet|internet|en\s+la\s+web|la\s+web|online|en\s+l[ií]nea|web)\b"),
        ("web", "spanish web lookup request", r"\b(?:busca|buscar|b[uú]sca|encuentra|encontrar|consulta|consultar|mira|mirar)\b.{0,100}\b(?:noticias|precios?|cotizaci[oó]n|clima|tiempo|pron[oó]stico|p[aá]gina|sitio|resultados?|informaci[oó]n|datos?)\b|\b(?:qu[eé]\s+tiempo\s+hace|c[oó]mo\s+est[aá]\s+el\s+tiempo|el\s+tiempo\s+(?:en|para|hoy)|el\s+clima\s+(?:en|para|hoy)|noticias\s+(?:de|sobre|en)|[uú]ltimas\s+noticias|precio\s+(?:de|del))\b"),
        ("web", "spanish generic search request", rf"{_SPANISH_PLEASE}(?:busca|buscar|encuentra|encontrar|averigua|averiguar|indaga|indagar)\b(?!\s+(?:en\s+)?(?:mi|mis|el|la|los|las)?\s*(?:correo|correos|bandeja|buz[oó]n|notas?|calendario|tareas?|contactos?|archivos?|documentos?|memoria))"),
        ("research", "spanish deep research request", rf"{_SPANISH_PLEASE}(?:investiga|investigar|haz\s+una\s+investigaci[oó]n|realiza\s+una\s+investigaci[oó]n)\b.{{0,200}}(?:sobre|acerca\s+de|de)\b.+|\b(?:investigaci[oó]n\s+(?:profunda|a\s+fondo)|investiga\s+a\s+fondo)\b"),

        ("workspace", "spanish repo implementation request", r"\b(?:arregla|arreglar|corrige|corregir|depura|depurar|implementa|implementar|refactoriza|refactorizar|cambia|cambiar|actualiza|actualizar|revisa|revisar|prueba|probar)\b.{0,160}\b(?:repo(?:sitorio)?|c[oó]digo|proyecto|aplicaci[oó]n|app|servidor|backend|frontend|tests?|pruebas?|bug|error|issue|pr)\b"),
        ("workspace", "spanish test command request", r"\b(?:ejecuta|ejecutar|corre|correr|lanza|lanzar|inicia|iniciar)\b.{0,80}\b(?:tests?|pruebas?|pytest|build|compilaci[oó]n|lint|benchmark|benchmarks?)\b"),
        ("workspace", "spanish terminal workspace request", r"\b(?:(?:abre|abrir|usa|usar|ejecuta|ejecutar)\s+(?:la |una )?terminal(?!\s+\d)|consola|repositorio|pytest|docker|contenedor|git|rama|commit|diff|traza|traceback|benchmark|benchmarks?)\b"),

        ("shell", "spanish shell command request", rf"{_SPANISH_PLEASE}(?:ejecuta|ejecutar|corre|correr|lanza|lanzar)\s+{_SHELL_COMMAND}\b(?:\s+\S.*)?$"),
    )
)


def classify_tool_intent(text: str) -> ToolIntent:
    """Classify whether a chat message should be promoted to agent mode."""
    if not text:
        return ToolIntent(False, reason="empty message")
    if _EXPLANATORY_PREFIX.search(text):
        return ToolIntent(False, reason="explanatory feature question")
    for category, reason, pattern in _ROUTING_PATTERNS:
        if pattern.search(text):
            return ToolIntent(True, category=category, reason=reason)
    return ToolIntent(False, reason="no tool-action pattern matched")
