import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, Implementation, Tool
from openai.types.responses import ResponseFunctionToolCall

from agent import deals_agent
from config.settings import Settings
from mcp_client.client import McpSession
from services.deals_service import (
    CONTACT_CLIENT, DEALS_HEADERS, DEALS_RANGE, HIGH_PRIORITY, Deal, DealsError, validate_plan,
)


_SEED = [
    ["Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный"],
    ["Бета", "Открыта", 2, None, "Обычный"],
    ["Гамма", "Открыта", 3, "Отправить предложение", "Обычный"],
    ["Дельта", "Закрыта", 20, None, "Обычный"],
    ["Эпсилон", "Открыта", 8, None, "Обычный"],
]
_CHANGES = [
    {"row": 2, "priority": HIGH_PRIORITY, "next_step": None},
    {"row": 3, "priority": HIGH_PRIORITY, "next_step": CONTACT_CLIENT},
    {"row": 6, "priority": HIGH_PRIORITY, "next_step": CONTACT_CLIENT},
]


def _call(name="read_range", arguments=None, call_id="read-1"):
    return SimpleNamespace(status="completed", output=[ResponseFunctionToolCall(
        type="function_call", name=name, call_id=call_id,
        arguments=json.dumps({} if arguments is None else arguments),
    )])


def _plan(changes):
    return SimpleNamespace(status="completed", output=[], output_text=json.dumps({"changes": changes}))


def _records():
    rows = [list(DEALS_HEADERS), *_SEED, *[[None] * 5 for _ in range(996)]]
    return CallToolResult(content=[], structured_content={"success": True, "data": rows})


@pytest.fixture
def mock_integrations(tmp_path, monkeypatch):
    book = tmp_path / "workbook.xlsx"

    def run(responses, *, mcp_result=None, model_limit=10, mcp_limit=10):
        settings = Settings(
            excel_file_path=book, excel_sheet_name="Заявки", mcp_python_path=Path("python"),
            mcp_max_tool_calls=mcp_limit, mcp_tool_timeout_seconds=10, mcp_connect_timeout_seconds=10,
            openai_api_key="key", openai_base_url="https://example.invalid/v1", openai_model="test-model",
            deals_max_model_calls=model_limit,
        )
        model = AsyncMock(side_effect=responses)
        sdk = AsyncMock()
        sdk.call_tool.return_value = mcp_result if mcp_result is not None else _records()
        schema = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in ("workbook_path", "sheet_name", "range_ref")},
            "required": ["workbook_path", "sheet_name", "range_ref"],
        }
        session = McpSession(
            sdk, Implementation(name="MCP", version="1"),
            (Tool(name="read_range", input_schema=schema), Tool(name="write_cell", input_schema=schema)), 1,
        )

        @asynccontextmanager
        async def mcp_session(_):
            yield session

        @asynccontextmanager
        async def ai_client(**options):
            assert options["max_retries"] == 0
            yield SimpleNamespace(responses=SimpleNamespace(create=model))

        monkeypatch.setattr(deals_agent, "deals_session", mcp_session)
        monkeypatch.setattr(deals_agent, "AsyncOpenAI", ai_client)
        reply = asyncio.run(deals_agent.prepare_deals_plan(settings, "Разбери открытые сделки."))
        return reply, model, sdk, book

    return run


def test_plan_uses_live_sheet_and_only_read_tools(mock_integrations):
    reply, model, sdk, book = mock_integrations([_call(), _plan(_CHANGES)])

    assert not reply.error
    assert [item.original.name for item in reply.plan] == ["Альфа", "Бета", "Эпсилон"]
    assert [item.next_step for item in reply.plan] == [None, CONTACT_CLIENT, CONTACT_CLIENT]
    assert len(reply.plan[-1].reasons) == 2
    assert [event.name for event in reply.events] == ["read_range"]
    sdk.call_tool.assert_awaited_once_with("read_range", arguments={
        "workbook_path": str(book), "sheet_name": "Сделки", "range_ref": DEALS_RANGE,
    })
    assert reply.model_calls == model.await_count == 2
    first, final = [call.kwargs for call in model.await_args_list]
    assert first["tool_choice"] == "required"
    assert [tool["name"] for tool in first["tools"]] == ["read_range"]
    assert first["tools"][0]["parameters"]["properties"] == {}
    feedback = json.loads(final["input"][-1]["output"])
    assert [deal["name"] for deal in feedback["deals"]] == [row[0] for row in _SEED]


@pytest.mark.parametrize("changes", [
    _CHANGES[:-1],
    [*_CHANGES, {"row": 5, "priority": HIGH_PRIORITY, "next_step": CONTACT_CLIENT}],
    [{**_CHANGES[0], "next_step": CONTACT_CLIENT}, *_CHANGES[1:]],
    [*_CHANGES, _CHANGES[0]],
    [{**_CHANGES[0], "status": "Закрыта"}, *_CHANGES[1:]],
])
def test_rejects_incomplete_or_unauthorized_plan(mock_integrations, changes):
    reply, model, sdk, _ = mock_integrations([_call(), _plan(changes)])

    assert reply.error and not reply.plan
    assert reply.deals is not None
    assert "План изменений не подготовлен" in reply.text
    assert model.await_count == 2
    sdk.call_tool.assert_awaited_once()


def test_stops_at_model_limit_without_retrying(mock_integrations):
    reply, model, sdk, _ = mock_integrations([_call()], model_limit=1)

    assert reply.error and not reply.plan
    assert "Достигнут лимит обращений к модели (1)" in reply.text
    assert "Актуальные сделки прочитаны" in reply.text
    assert reply.model_calls == 1
    model.assert_awaited_once()
    sdk.call_tool.assert_awaited_once()


def test_stops_at_mcp_limit_without_making_another_call(mock_integrations):
    reply, model, sdk, _ = mock_integrations([_call(), _call(call_id="read-2")], mcp_limit=1)

    assert reply.error and not reply.plan
    assert "Достигнут лимит рабочих вызовов MCP" in reply.text
    assert model.await_count == 2
    sdk.call_tool.assert_awaited_once()


def test_stops_on_tool_error_without_calling_model_again(mock_integrations):
    failure = CallToolResult(content=[], structured_content={"success": False, "message": "read failed"})
    reply, model, sdk, _ = mock_integrations([_call()], mcp_result=failure)

    assert reply.error and not reply.plan
    assert "Чтение сделок не завершено" in reply.text
    assert [event.result.status for event in reply.events] == ["tool_error"]
    model.assert_awaited_once()
    sdk.call_tool.assert_awaited_once()


@pytest.mark.parametrize(("name", "arguments"), [
    ("write_cell", {}),
    ("read_range", {"sheet_name": "Заявки"}),
])
def test_denies_unlisted_calls_and_overrides(mock_integrations, name, arguments):
    reply, model, sdk, _ = mock_integrations([_call(name, arguments)])

    assert reply.error and len(reply.events) == 1
    assert reply.events[0].name == name
    model.assert_awaited_once()
    sdk.call_tool.assert_not_awaited()


def test_boundary_and_already_current_deals():
    deals = (
        Deal(2, "Ровно семь", "Открыта", 7, "Звонок", "Обычный"),
        Deal(3, "Шесть", "Открыта", 6, "Звонок", "Обычный"),
        Deal(4, "Пробелы", "Открыта", 0, "  ", HIGH_PRIORITY),
        Deal(5, "Уже обработана", "Открыта", 7, "Звонок", HIGH_PRIORITY),
    )
    changes = [_CHANGES[0], {"row": 4, "priority": None, "next_step": CONTACT_CLIENT}]

    assert [item.original.row for item in validate_plan({"changes": changes}, deals)] == [2, 4]
    assert validate_plan({"changes": []}, (deals[1], deals[-1])) == ()
    with pytest.raises(DealsError, match="пропустил"):
        validate_plan({"changes": []}, deals)
