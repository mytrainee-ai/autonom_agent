"""Чтение сделок через Excel MCP и проверка плана изменений."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from mcp.types import Tool

from config.settings import ExcelSettings
from mcp_client.client import McpClient, McpSession


DEALS_SHEET = "Сделки"
DEALS_HEADERS = ("Сделка", "Статус", "Дней без контакта", "Следующий шаг", "Приоритет")
DEALS_RANGE = "A1:E1002"
HIGH_PRIORITY = "Высокий"
CONTACT_CLIENT = "Связаться с клиентом"
ATTENTION_DAYS = 7


class DealsError(RuntimeError):
    """Работу со сделками остановили до получения проверенного результата."""


@dataclass(frozen=True)
class Deal:
    row: int
    name: str
    status: str
    days_without_contact: int
    next_step: str | None
    priority: str


@dataclass(frozen=True)
class DealChange:
    original: Deal
    reasons: tuple[str, ...]
    priority: str | None
    next_step: str | None


@asynccontextmanager
async def deals_session(settings: ExcelSettings) -> AsyncIterator[McpSession]:
    if not settings.excel_file_path.is_file():
        raise DealsError("Книга сделок отсутствует. Проверьте EXCEL_FILE_PATH.")
    client = McpClient(
        settings.mcp_python_path,
        connect_timeout_seconds=settings.mcp_connect_timeout_seconds,
        tool_timeout_seconds=settings.mcp_tool_timeout_seconds,
    )
    async with client.operation() as session:
        yield session


def read_tool(session: McpSession) -> Tool:
    for tool in session.tools:
        if tool.name == "read_range":
            return tool
    raise DealsError("Excel MCP Server не предоставил инструмент read_range.")


async def read_deals(session: McpSession, settings: ExcelSettings) -> tuple[Deal, ...]:
    if len(session.calls) >= settings.mcp_max_tool_calls:
        raise DealsError("Достигнут лимит рабочих вызовов MCP.")
    result = await session.call_tool("read_range", {
        "workbook_path": str(settings.excel_file_path),
        "sheet_name": DEALS_SHEET,
        "range_ref": DEALS_RANGE,
    })
    if not result.ok:
        if isinstance(result.data, dict):
            detail = result.data.get("message")
            if isinstance(detail, str) and "not found" in detail and DEALS_SHEET in detail:
                raise DealsError("В рабочей книге отсутствует лист «Сделки».")
        raise DealsError("MCP не смог прочитать лист «Сделки». Подробности в журнале.")
    data = result.data.get("data") if isinstance(result.data, dict) else None
    return parse_deals(data)


def parse_deals(data: Any) -> tuple[Deal, ...]:
    if (
        not isinstance(data, list)
        or len(data) != 1002
        or any(not isinstance(row, list) or len(row) != len(DEALS_HEADERS) for row in data)
    ):
        raise DealsError("MCP вернул некорректный диапазон для листа «Сделки».")
    if data[0] != list(DEALS_HEADERS):
        raise DealsError("Заголовки листа «Сделки» не совпадают с ожидаемыми.")
    if any(value is not None for value in data[-1]):
        raise DealsError("Данные сделок выходят за пределы учебной таблицы (строка 1002).")

    deals = []
    for number, (name, status, days, step, priority) in enumerate(data[1:-1], start=2):
        if all(value is None for value in (name, status, days, step, priority)):
            continue
        if (
            not isinstance(name, str) or not name.strip()
            or status not in ("Открыта", "Закрыта")
            or type(days) is not int or days < 0
            or (step is not None and not isinstance(step, str))
            or not isinstance(priority, str) or not priority.strip()
        ):
            raise DealsError(f"Некорректные поля сделки в строке {number}.")
        deals.append(Deal(number, name, status, days, step, priority))
    return tuple(deals)


def plan_for_deals(deals: tuple[Deal, ...]) -> tuple[DealChange, ...]:
    changes = []
    for deal in deals:
        if deal.status != "Открыта":
            continue
        reasons = []
        if deal.days_without_contact >= ATTENTION_DAYS:
            reasons.append(f"Дней без контакта — {deal.days_without_contact}")
        step = None
        if not (deal.next_step or "").strip():
            reasons.append("Следующий шаг пуст")
            step = CONTACT_CLIENT
        priority = HIGH_PRIORITY if deal.priority != HIGH_PRIORITY else None
        if reasons and (priority is not None or step is not None):
            changes.append(DealChange(deal, tuple(reasons), priority, step))
    return tuple(changes)


def validate_plan(proposal: Any, deals: tuple[Deal, ...]) -> tuple[DealChange, ...]:
    expected = plan_for_deals(deals)
    changes = proposal.get("changes") if isinstance(proposal, dict) and set(proposal) == {"changes"} else None
    if not isinstance(changes, list):
        raise DealsError("Модель не вернула корректную структуру плана.")
    unseen = {item.original.row: item for item in expected}
    for change in changes:
        if not isinstance(change, dict) or set(change) != {"row", "priority", "next_step"}:
            raise DealsError("Модель предложила недопустимые поля плана.")
        number = change["row"]
        item = unseen.pop(number, None) if type(number) is int else None
        if item is None or change["priority"] != item.priority or change["next_step"] != item.next_step:
            raise DealsError("План модели содержит недопустимое изменение или повтор строки.")
    if unseen:
        raise DealsError("План модели пропустил сделки, для которых нужны изменения.")
    return expected
