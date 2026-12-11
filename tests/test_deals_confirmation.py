import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, Implementation, Tool

from config.settings import ExcelSettings
from mcp_client.client import McpSession
from services import deals_confirmation
from services.deals_confirmation import PendingDealsPlan, apply_deals_plan
from services.deals_service import CONTACT_CLIENT, DEALS_HEADERS, HIGH_PRIORITY, Deal, plan_for_deals
from services.workbook_access import exclusive_workbook_write


@pytest.fixture
def workbook(tmp_path, monkeypatch):
    path = tmp_path / "requests.xlsx"
    settings = ExcelSettings(path, "Заявки", tmp_path / "python.exe", 10, 10, 10)
    deals = (
        Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный"),
        Deal(3, "Бета", "Открыта", 2, None, "Обычный"),
        Deal(4, "Гамма", "Открыта", 3, "Отправить предложение", "Обычный"),
        Deal(5, "Дельта", "Закрыта", 20, None, "Обычный"),
        Deal(6, "Эпсилон", "Открыта", 8, None, "Обычный"),
    )
    pending = PendingDealsPlan.create(path, plan_for_deals(deals))
    rows = [
        list(DEALS_HEADERS),
        *[[deal.name, deal.status, deal.days_without_contact, deal.next_step, deal.priority] for deal in deals],
        *[[None] * 5 for _ in range(996)],
    ]
    written = []
    failures = set()
    ignore = set()
    state = {"fail_verification": False, "alter_unapproved": False}

    async def call(name, arguments):
        assert arguments["workbook_path"] == str(path)
        assert arguments["sheet_name"] == "Сделки"
        if name == "read_range":
            if written and state["fail_verification"]:
                return CallToolResult(content=[], is_error=True)
            return CallToolResult(content=[], structured_content={"data": [row.copy() for row in rows]})
        assert name == "write_cell"
        cell = arguments["cell"]
        written.append(cell)
        if cell in failures:
            return CallToolResult(content=[], structured_content={"success": False})
        if cell not in ignore:
            rows[int(cell[1:]) - 1]["DE".index(cell[0]) + 3] = arguments["value"]
        if state["alter_unapproved"]:
            rows[4][3] = "Несогласованное изменение"
        return CallToolResult(content=[], structured_content={"success": True})

    mcp = AsyncMock(side_effect=call)

    @asynccontextmanager
    async def session(_):
        tools = tuple(Tool(name=name, input_schema={"type": "object"}) for name in ("read_range", "write_cell"))
        yield McpSession(SimpleNamespace(call_tool=mcp), Implementation(name="MCP", version="1"), tools, 1)

    monkeypatch.setattr(deals_confirmation, "deals_session", session)
    return settings, pending, rows, written, mcp, failures, ignore, state


def _apply(settings, pending):
    return asyncio.run(apply_deals_plan(settings, pending, confirmed_id=pending.plan_id))


def test_applies_only_the_confirmed_cells_and_verifies_once(workbook):
    settings, pending, rows, written, mcp, *_ = workbook
    outcome = _apply(settings, pending)

    assert not outcome.error and not outcome.replacement
    assert written == ["E2", "E3", "D3", "E6", "D6"]
    assert [event.name for event in outcome.events] == ["read_range", *["write_cell"] * 5, "read_range"]
    assert rows[1][3:] == ["Позвонить клиенту", HIGH_PRIORITY]
    assert rows[2][3:] == [CONTACT_CLIENT, HIGH_PRIORITY]
    assert rows[3][3:] == ["Отправить предложение", "Обычный"]
    assert rows[4][3:] == [None, "Обычный"]
    assert "Подтверждено контрольным чтением" in outcome.text

    assert _apply(settings, pending).error
    assert mcp.await_count == 7


def test_rejects_incorrect_confirmation_id_without_mcp(workbook):
    settings, pending, _, _, mcp, *_ = workbook
    outcome = asyncio.run(apply_deals_plan(settings, pending, confirmed_id="wrong"))
    assert outcome.error
    mcp.assert_not_awaited()


def test_stale_plan_stops_before_the_first_write_and_returns_new_plan(workbook):
    settings, pending, rows, written, mcp, *_ = workbook
    rows[1][1] = "Закрыта"
    rows[3][2] = 7
    outcome = _apply(settings, pending)

    assert outcome.error
    assert [change.original.row for change in outcome.replacement] == [3, 4, 6]
    assert "строках 2, 4" in outcome.text
    assert not written
    mcp.assert_awaited_once()
    assert _apply(settings, pending).error
    mcp.assert_awaited_once()


def test_tool_error_stops_further_writes_and_reports_partial_result(workbook):
    settings, pending, _, written, _, failures, *_ = workbook
    failures.add("D3")
    outcome = _apply(settings, pending)

    assert outcome.error
    assert written == ["E2", "E3", "D3"]
    assert outcome.events[-1].name == "read_range"
    assert "Подтверждено контрольным чтением — «Альфа» (E2, Приоритет), «Бета» (E3, Приоритет)" in outcome.text
    assert "Сохранённые значения отличаются от плана — «Бета» (D3, Следующий шаг)" in outcome.text
    assert "Запись не выполнялась — «Эпсилон» (E6, Приоритет), «Эпсилон» (D6, Следующий шаг)" in outcome.text


def test_verification_error_reports_unknown_values(workbook):
    settings, pending, _, written, _, failures, _, state = workbook
    failures.add("E3")
    state["fail_verification"] = True
    outcome = _apply(settings, pending)

    assert outcome.error and outcome.deals is None
    assert written == ["E2", "E3"]
    assert "Результат неизвестен — «Альфа» (E2, Приоритет), «Бета» (E3, Приоритет)" in outcome.text
    assert "Запись не выполнялась — «Бета» (D3, Следующий шаг)" in outcome.text


def test_read_back_detects_missing_write_and_unapproved_change(workbook):
    settings, pending, _, written, _, _, ignore, state = workbook
    ignore.add("E2")
    state["alter_unapproved"] = True
    outcome = _apply(settings, pending)

    assert outcome.error
    assert len(written) == 5
    assert "Сохранённые значения отличаются от плана — «Альфа» (E2, Приоритет)" in outcome.text
    assert "изменения за пределами выполненных вызовов записи" in outcome.text


def test_reserves_mcp_budget_for_every_cell_and_verification(workbook):
    settings, pending, _, written, mcp, *_ = workbook
    outcome = _apply(replace(settings, mcp_max_tool_calls=6), pending)

    assert outcome.error and "Лимита MCP-вызовов не хватает" in outcome.text
    assert not written
    mcp.assert_awaited_once()


def test_deal_write_respects_shared_workbook_lock(workbook):
    settings, pending, _, _, mcp, *_ = workbook
    with exclusive_workbook_write():
        outcome = _apply(settings, pending)
    assert outcome.error and "Другая операция" in outcome.text
    mcp.assert_not_awaited()
