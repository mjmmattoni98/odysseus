"""Spanish requests reach domain tools through keyword routes.

The tool index embeds English descriptions with MiniLM, so Spanish requests
score like unrelated tools; both the legacy agent classifier and the
turn-contract classifier must route them before tool selection.
"""
import pytest

from src.action_intents import classify_tool_intent
from src.agent_loop import (
    _classify_agent_request,
    _email_immediate_send_requested,
    _email_send_requested,
    _looks_like_explicit_browser_interaction,
    _looks_like_explicit_email_action_turn,
)
from src.tool_policy import ToolPolicy
from src.tool_schemas import FUNCTION_TOOL_SCHEMAS
from src.turn_contract import requested_capabilities, resolve_turn_contract


def _domains(text):
    result = _classify_agent_request([{"role": "user", "content": text}], text)
    return result["domains"], result["low_signal"]


@pytest.mark.parametrize(
    "text,domain",
    [
        ("recuérdame mañana a las 9 llamar al dentista", "notes_calendar_tasks"),
        ("apunta en una nota la lista de la compra", "notes_calendar_tasks"),
        ("añade una reunión a mi calendario el viernes", "notes_calendar_tasks"),
        ("cada mañana resume mis correos", "notes_calendar_tasks"),
        ("revisa mi bandeja de entrada por correos de Ana", "email"),
        ("redacta un correo para el casero", "email"),
        ("busca en internet el precio de la RX 9070", "web"),
        ("¿qué tiempo hace hoy en Madrid?", "web"),
        ("escribe un poema sobre el mar", "documents"),
        ("lee el archivo config.yaml de la carpeta del proyecto", "files"),
        ("guarda el teléfono de Luis en mis contactos", "contacts"),
        ("¿qué modelos tengo instalados?", "cookbook"),
    ],
)
def test_spanish_requests_select_domain(text, domain):
    domains, low_signal = _domains(text)
    assert domain in domains
    assert not low_signal


def test_spanish_reminder_is_not_routed_to_documents():
    domains, _ = _domains("escribe un recordatorio para el lunes")
    assert "notes_calendar_tasks" in domains
    assert "documents" not in domains


def test_plain_spanish_chat_stays_low_signal():
    domains, low_signal = _domains("¿por qué el cielo es azul?")
    assert domains == set()
    assert low_signal


@pytest.mark.parametrize(
    "text,family",
    [
        ("revisa mi bandeja de entrada por correos de Ana", "email"),
        ("redacta un correo para el casero", "email"),
        ("cada día revisa mi correo", "email"),
        ("cada día revisa mi correo", "tasks"),
        ("Tengo hoy la película, entradas para ver la película Dune 3. "
         "Fíjate en mi correo a qué hora era exactamente la película", "email"),
        ("apunta en una nota la lista de la compra", "notes"),
        ("añade una reunión a mi calendario el viernes", "calendar"),
        ("abre mi calendario", "ui"),
        ("muestra mi calendario", "calendar"),
        ("busca en internet el precio de la RX 9070", "search_browser"),
        ("¿qué tiempo hace hoy en Madrid?", "search_browser"),
        ("escribe un poema sobre el mar", "documents"),
        ("lee el archivo config.yaml de la carpeta del proyecto", "shell_files"),
        ("guarda el teléfono de Luis en mis contactos", "contacts"),
        ("¿qué modelos tengo instalados?", "cookbook_admin"),
    ],
)
def test_spanish_requests_route_through_turn_contract(text, family):
    assert family in requested_capabilities(text)


def test_bare_spanish_email_definition_does_not_request_mailbox_access():
    assert "email" not in requested_capabilities("¿Qué es un correo?")


def test_spanish_explanatory_calendar_question_does_not_request_tools():
    assert requested_capabilities(
        "¿Cómo añado una reunión a mi calendario?"
    ) == frozenset()


def test_web_always_keeps_spanish_email_family_in_turn_contract():
    text = (
        "Tengo hoy la película, entradas para ver la película Dune 3. "
        "Fíjate en mi correo a qué hora era exactamente la película"
    )
    capabilities = requested_capabilities(text) | {"search_browser"}
    contract = resolve_turn_contract(
        capabilities=capabilities,
        schemas=FUNCTION_TOOL_SCHEMAS,
        policy=ToolPolicy(),
        message=text,
    )
    assert not contract.unavailable
    assert "email" in contract.capabilities
    assert {"list_emails", "read_email", "search_emails"} <= set(contract.offered)


@pytest.mark.parametrize(
    "text,category",
    [
        ("revisa mi bandeja de entrada por correos de Ana", "email"),
        ("redacta un correo para el casero", "email"),
        ("Tengo hoy la película, entradas para ver la película Dune 3. "
         "Fíjate en mi correo a qué hora era exactamente la película", "email"),
        ("apunta en una nota la lista de la compra", "notes"),
        ("añade una reunión a mi calendario el viernes", "calendar"),
        ("busca en internet el precio de la RX 9070", "web"),
        ("busca la receta de pizza", "web"),
        ("¿qué tiempo hace hoy en Madrid?", "web"),
        ("abre mi calendario", "ui"),
        ("arregla el bug en este repo", "workspace"),
        ("ejecuta los tests del proyecto", "workspace"),
        ("investiga sobre modelos locales", "research"),
    ],
)
def test_spanish_requests_promote_chat_to_agent_with_category(text, category):
    intent = classify_tool_intent(text)
    assert intent.needs_tools
    assert intent.category == category


def test_spanish_explanatory_questions_stay_plain_chat():
    for text in (
        "¿Cómo añado una reunión a mi calendario?",
        "¿Qué es un correo?",
        "¿por qué el cielo es azul?",
    ):
        intent = classify_tool_intent(text)
        assert not intent.needs_tools


@pytest.mark.parametrize(
    "text,family",
    [
        ("muéstrame el primero", "email"),
        ("responde al último", "email"),
        ("¿Quién lo envió?", "email"),
        ("archívalo", "email"),
        ("márcalo como leído", "email"),
        ("lo mismo", "email"),
        ("¿Qué dice?", "email"),
    ],
)
def test_spanish_email_followups_inherit_recent_email_context(text, family):
    history = [
        {"role": "user", "content": "revisa mi correo de Ana"},
        {"role": "assistant", "content": "ok", "metadata": {
            "tool_events": [{"tool": "mcp__email__list_emails", "exit_code": 0, "error": False}],
        }},
    ]
    assert family in requested_capabilities(text, history)


def test_spanish_email_and_browser_intent_helpers():
    assert _looks_like_explicit_email_action_turn("Fíjate en mi correo")
    assert _looks_like_explicit_email_action_turn("redacta un correo para el casero")
    assert _email_send_requested("envía un correo a Juan diciendo que llegamos")
    assert _email_immediate_send_requested("envía el correo ahora")
    assert _email_immediate_send_requested("mándalo ya")
    assert _looks_like_explicit_browser_interaction("abre https://example.com y pulsa el botón")
    assert _looks_like_explicit_browser_interaction("navega a la página del banco")


def test_spanish_tool_index_keyword_hints():
    from src.tool_index import ToolIndex

    assert {"manage_calendar"} <= ToolIndex.keyword_tools_for_query(
        "añade una reunión a mi calendario"
    )
    assert {"manage_notes"} <= ToolIndex.keyword_tools_for_query(
        "apunta en una nota la lista de la compra"
    )
    assert {"web_search", "web_fetch"} <= ToolIndex.keyword_tools_for_query(
        "busca en internet el precio de la RX 9070"
    )
    assert {"list_email_accounts", "list_emails"} <= ToolIndex.keyword_tools_for_query(
        "revisa mi bandeja de entrada por correos"
    )


def test_spanish_chat_route_web_and_browser_helpers():
    from routes import chat_routes

    assert chat_routes._is_explicit_browser_automation_request(
        "abre https://example.com y pulsa el botón"
    )
    assert chat_routes._is_external_discovery_request(
        "encuentra la página oficial del fabricante"
    )
    assert chat_routes._explicitly_denies_web_lookup(
        "no busques en internet, responde desde tu memoria"
    )
    assert chat_routes._is_personal_data_search_without_web_target(
        "busca en mi correo la reserva"
    )
    assert not chat_routes._is_personal_data_search_without_web_target(
        "busca en internet noticias de hoy"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,requires_content",
    [
        ("¿Cuál es el asunto del último correo?", False),
        ("¿Qué dice mi último correo?", True),
    ],
)
async def test_spanish_email_task_classification_keeps_mailbox_dependency(
    text, requires_content,
):
    import json

    from src.email_task_intent import classify_email_task

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "operation": "read",
                "dependencies": [],
                "requires_content": requires_content,
                "summary": "Consultar el correo.",
            })}}], "usage": {}}

    class Client:
        async def post(self, *args, **kwargs):
            return Response()

    result = await classify_email_task(
        Client(),
        endpoint_url="http://fixture",
        headers={},
        model="fixture",
        history=[{"role": "user", "content": text}],
    )
    assert result.operation == "read"
    assert "email" in result.dependencies
    assert result.requires_content is requires_content
