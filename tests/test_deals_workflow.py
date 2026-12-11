"""Сквозная проверка сделок через Streamlit и Excel MCP на временной книге."""

import asyncio
import json
import os
from dataclasses import replace

import httpx2
import pytest
from dotenv import dotenv_values
from openai import AsyncOpenAI
from streamlit.testing.v1 import AppTest

from agent import deals_agent
from config.settings import PROJECT_ROOT, load_settings
from scripts.init_excel import initialize_workbook
from services.deals_seed import INITIAL_DEALS
from services.deals_service import DEALS_SHEET, deals_session, read_deals
from services.requests_service import RequestsController


_ASSIGNMENT = "Разбери открытые сделки, найди те, которым нужно внимание, и подготовь план по согласованным правилам."


def _mock_model(monkeypatch):
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert [tool["name"] for tool in payload["tools"]] == ["read_range"]
        if payload["tool_choice"] == "required":
            output = [{"type": "function_call", "name": "read_range", "call_id": "call_1", "arguments": "{}"}]
        else:
            feedback = json.loads(payload["input"][-1]["output"])
            assert [deal["name"] for deal in feedback["deals"]] == [row[0] for row in INITIAL_DEALS]
            changes = [
                {"row": 2, "priority": "Высокий", "next_step": None},
                {"row": 3, "priority": "Высокий", "next_step": "Связаться с клиентом"},
                {"row": 6, "priority": "Высокий", "next_step": "Связаться с клиентом"},
            ]
            output = [{
                "id": "msg_test", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps({"changes": changes}), "annotations": []}],
            }]
        return httpx2.Response(200, json={
            "id": f"resp_{len(requests)}", "object": "response", "status": "completed", "output": output,
        })

    def client(**options):
        return AsyncOpenAI(**options, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))

    monkeypatch.setattr(deals_agent, "AsyncOpenAI", client)
    return requests


@pytest.mark.parametrize("live_model", [
    pytest.param(False, id="mock-model"),
    pytest.param(True, id="live-model", marks=pytest.mark.skipif(
        os.getenv("EXCEL_AGENT_LIVE_DEALS_TEST") != "1", reason="Запуск с реальной моделью включается отдельно.",
    )),
])
def test_deals_streamlit_workflow(tmp_path, monkeypatch, live_model):
    requests = None
    if not live_model:
        interpreter = os.environ.get(
            "MCP_PYTHON_PATH", dotenv_values(PROJECT_ROOT / ".env.example")["MCP_PYTHON_PATH"],
        )
        if not interpreter or not (PROJECT_ROOT / interpreter).is_file():
            pytest.skip("Для сквозной проверки нужен Excel MCP Server (MCP_PYTHON_PATH).")
        monkeypatch.setenv("MCP_PYTHON_PATH", interpreter)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
        requests = _mock_model(monkeypatch)

    path = tmp_path / "deals-workflow.xlsx"
    monkeypatch.setenv("EXCEL_FILE_PATH", str(path))
    monkeypatch.setenv("EXCEL_SHEET_NAME", "Заявки")
    monkeypatch.setenv("MCP_MAX_TOOL_CALLS", "10")
    monkeypatch.setenv("DEALS_MAX_MODEL_CALLS", "10")
    settings = load_settings()
    sheet = {"workbook_path": str(path), "sheet_name": DEALS_SHEET}

    async def snapshot():
        async with deals_session(settings) as operation:
            deals = await read_deals(operation, settings)
        async with RequestsController(settings).operation() as operation:
            return deals, await operation.read_table()

    async def change_days():
        async with deals_session(settings) as operation:
            assert (await operation.call_tool("write_cell", sheet | {"cell": "C2", "value": 11})).ok

    assert asyncio.run(initialize_workbook(settings))
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=150).run()
    assert not app.exception and not app.error
    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert not app.exception and "отсутствует лист" in app.error[0].value
    app.button(key="reset_deals").click().run()
    app.button(key=f"confirm_reset_deals_{app.session_state.deals_reset_id}").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state.journal[-1].events) == 7
    original_deals, original_requests = asyncio.run(snapshot())
    assert [
        (deal.name, deal.status, deal.days_without_contact, deal.next_step, deal.priority) for deal in original_deals
    ] == list(INITIAL_DEALS)
    baseline = path.read_bytes()

    def prepare():
        app.chat_input(key="deals_assignment").set_value(_ASSIGNMENT).run()
        assert not app.exception and not app.error, [element.value for element in app.error]
        pending = app.session_state.deals_pending
        assert [change.original.name for change in pending.changes] == ["Альфа", "Бета", "Эпсилон"]
        assert app.dataframe[1].value["Сделка"].tolist() == ["Альфа", "Бета", "Эпсилон"]
        entry = app.session_state.journal[-1]
        assert entry.status == "pending"
        assert entry.events and all(event.name == "read_range" for event in entry.events)
        assert path.read_bytes() == baseline
        return pending

    first = prepare()
    app.button(key=f"cancel_deals_{first.plan_id}").click().run()
    assert not app.exception and app.session_state.deals_pending is None
    assert app.session_state.journal[-1].status == "cancelled"
    assert all(event.name == "read_range" for event in app.session_state.journal[-1].events)
    assert path.read_bytes() == baseline

    pending = prepare()
    entry_index = len(app.session_state.journal) - 1
    prepare_events = len(app.session_state.journal[entry_index].events)
    asyncio.run(change_days())
    before_confirmation = path.read_bytes()
    app.button(key=f"confirm_deals_{pending.plan_id}").click().run()
    replacement = app.session_state.deals_pending
    assert not app.exception
    assert replacement.plan_id != pending.plan_id and replacement.journal_id == pending.journal_id
    assert replacement.changes[0].original.days_without_contact == 11
    assert path.read_bytes() == before_confirmation
    entry = app.session_state.journal[entry_index]
    assert entry.status == "pending"
    assert [event.name for event in entry.events[prepare_events:]] == ["read_range"]

    app.button(key=f"confirm_deals_{replacement.plan_id}").click().run()
    assert not app.exception and not app.error and app.session_state.deals_pending is None
    assert len(app.session_state.journal) == entry_index + 1
    entry = app.session_state.journal[entry_index]
    confirm_events = entry.events[prepare_events + 1:]
    assert entry.status == "completed" and len(entry.decisions) == 2
    assert [event.name for event in confirm_events] == ["read_range", *["write_cell"] * 5, "read_range"]
    assert [event.arguments["cell"] for event in confirm_events[1:-1]] == ["E2", "E3", "D3", "E6", "D6"]
    for event in entry.events:
        assert (event.arguments["workbook_path"], event.arguments["sheet_name"]) == (str(path), DEALS_SHEET)

    expected_deals = (
        replace(original_deals[0], days_without_contact=11, priority="Высокий"),
        replace(original_deals[1], priority="Высокий", next_step="Связаться с клиентом"),
        original_deals[2],
        original_deals[3],
        replace(original_deals[4], priority="Высокий", next_step="Связаться с клиентом"),
    )
    assert asyncio.run(snapshot()) == (expected_deals, original_requests)
    assert app.dataframe[0].value["Приоритет"].tolist() == [deal.priority for deal in expected_deals]
    saved = path.read_bytes()
    app.session_state.workspace_tab = "Журнал"
    app.run()
    assert not app.exception
    journal = app.get("tab")[2]
    assert [element.label.split(" · ")[1] for element in journal.expander if "write\\_cell" in element.label] == [
        "E2", "E3", "D3", "E6", "D6",
    ]
    assert len(journal.dataframe) == 2
    assert entry.model_calls is not None and entry.model_calls > 0
    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert not any(button.key.startswith("confirm_deals_") for button in app.button if button.key)
    assert app.session_state.journal[entry_index] == entry
    assert path.read_bytes() == saved

    async def add_manual_data():
        async with deals_session(settings) as operation:
            assert (await operation.call_tool("write_range", sheet | {
                "start_cell": "A7", "data": [["Ручная сделка", "Открыта", 2, None, "Обычный"]],
            })).ok
            assert (await operation.call_tool("write_cell", sheet | {"cell": "F1202", "value": "Лишнее"})).ok

    asyncio.run(add_manual_data())
    before_reset = path.read_bytes()
    app.button(key="reset_deals").click().run()
    reset_id = app.session_state.deals_reset_id
    assert app.warning and path.read_bytes() == before_reset
    app.button(key=f"cancel_reset_deals_{reset_id}").click().run()
    assert app.session_state.journal[-1].status == "cancelled"
    assert not app.session_state.journal[-1].events and path.read_bytes() == before_reset

    app.session_state.workspace_tab = "Журнал"
    app.run()
    app.button(key="clear_journal").click().run()
    app.button(key="confirm_clear_journal").click().run()
    assert not app.exception and not app.session_state.journal
    assert path.read_bytes() == before_reset
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.button(key="reset_deals").click().run()
    reset_id = app.session_state.deals_reset_id
    app.button(key=f"confirm_reset_deals_{reset_id}").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state.journal) == 1
    reset = app.session_state.journal[-1]
    assert reset.status == "completed"
    assert [event.name for event in reset.events] == [
        "list_sheets", "create_sheet", "write_range", "read_range", "rename_sheet",
        "rename_sheet", "read_range", "delete_sheet", "list_sheets",
    ]
    assert asyncio.run(snapshot()) == (original_deals, original_requests)
    assert app.dataframe[0].value["Сделка"].tolist() == [row[0] for row in INITIAL_DEALS]

    async def verify_empty_cell():
        async with deals_session(settings) as operation:
            return await operation.call_tool("read_cell", sheet | {"cell": "F1202"})

    checked = asyncio.run(verify_empty_cell())
    assert checked.ok and checked.data["value"] is None
    app.run()
    assert app.session_state.deals_reset_id is None and app.session_state.journal[-1] == reset
    if requests is not None:
        assert len(requests) == 4
