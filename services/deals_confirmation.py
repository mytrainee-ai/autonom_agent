"""Применение и контрольное чтение подтверждённого плана сделок."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from config.settings import ExcelSettings
from mcp_client.client import McpConnectionError, McpSession, ToolCall
from services.deals_service import (
    DEALS_SHEET, Deal, DealChange, DealsError, deals_session, plan_for_deals, read_deals, read_tool,
)
from services.workbook_access import WorkbookBusy, exclusive_workbook_write


@dataclass
class _PlanUse:
    used: bool = False


@dataclass(frozen=True)
class PendingDealsPlan:
    plan_id: str
    journal_id: str
    workbook: Path
    changes: tuple[DealChange, ...]
    _use: _PlanUse = field(default_factory=_PlanUse, repr=False, compare=False)

    @classmethod
    def create(
        cls, workbook: Path, changes: tuple[DealChange, ...], *, journal_id: str | None = None,
    ) -> "PendingDealsPlan":
        plan_id = uuid4().hex
        return cls(plan_id, journal_id or plan_id, workbook, changes)


@dataclass(frozen=True)
class DealsOutcome:
    text: str
    error: bool
    events: tuple[ToolCall, ...] = ()
    deals: tuple[Deal, ...] | None = None
    replacement: tuple[DealChange, ...] = ()


@dataclass(frozen=True)
class _CellChange:
    deal: Deal
    field_name: Literal["next_step", "priority"]
    value: str

    @property
    def address(self) -> str:
        column = "D" if self.field_name == "next_step" else "E"
        return f"{column}{self.deal.row}"

    @property
    def label(self) -> str:
        heading = "Следующий шаг" if self.field_name == "next_step" else "Приоритет"
        return f"«{self.deal.name}» ({self.address}, {heading})"


async def apply_deals_plan(
    settings: ExcelSettings, pending: PendingDealsPlan, *, confirmed_id: str,
) -> DealsOutcome:
    if confirmed_id != pending.plan_id or settings.excel_file_path != pending.workbook or not pending.changes:
        return DealsOutcome("Подтверждение не относится к этому плану и книге. Запись не выполнялась.", True)

    session = None
    try:
        with exclusive_workbook_write():
            if pending._use.used:
                return DealsOutcome("Это подтверждение уже использовано. Запись не повторялась.", True)
            pending._use.used = True
            async with deals_session(settings) as session:
                return await _apply(session, settings, pending.changes)
    except (DealsError, McpConnectionError, WorkbookBusy) as error:
        return DealsOutcome(
            f"{error} Запись не выполнялась. Все изменения остались неприменёнными.",
            True,
            session.calls if session is not None else (),
        )


async def _apply(
    session: McpSession, settings: ExcelSettings, approved: tuple[DealChange, ...],
) -> DealsOutcome:
    read_tool(session)
    before = await read_deals(session, settings)
    fresh_plan = plan_for_deals(before)
    if fresh_plan != approved:
        old = {change.original.row: change for change in approved}
        new = {change.original.row: change for change in fresh_plan}
        changed_rows = ", ".join(str(row) for row in sorted(old.keys() | new.keys()) if old.get(row) != new.get(row))
        text = f"План устарел. Изменилась выборка или данные в строках {changed_rows}. Запись не выполнялась."
        text += " Проверьте и подтвердите обновлённый план." if fresh_plan else " Сейчас изменения не требуются."
        return DealsOutcome(text, True, session.calls, before, fresh_plan)

    cells = []
    for change in approved:
        if change.priority is not None:
            cells.append(_CellChange(change.original, "priority", change.priority))
        if change.next_step is not None:
            cells.append(_CellChange(change.original, "next_step", change.next_step))
    if not any(tool.name == "write_cell" for tool in session.tools):
        raise DealsError("Excel MCP Server не предоставил инструмент write_cell.")
    if len(session.calls) + len(cells) + 1 > settings.mcp_max_tool_calls:
        raise DealsError("Лимита MCP-вызовов не хватает на запись всего плана и контрольное чтение.")

    attempted = 0
    write_error = ""
    for cell in cells:
        attempted += 1
        result = await session.call_tool("write_cell", {
            "workbook_path": str(settings.excel_file_path),
            "sheet_name": DEALS_SHEET,
            "cell": cell.address,
            "value": cell.value,
        })
        if not result.ok:
            write_error = f"MCP сообщил об ошибке записи в {cell.address}. Дальнейшая запись остановлена."
            break

    try:
        after = await read_deals(session, settings)
    except DealsError as error:
        return DealsOutcome(
            "\n".join(filter(None, (write_error, f"Контрольное чтение не удалось. {error}",
                _summary("Результат неизвестен", cells[:attempted]),
                _summary("Запись не выполнялась", cells[attempted:])))),
            True,
            session.calls,
        )

    return _verify(session, before, after, cells, attempted, write_error)


def _summary(title: str, cells: list[_CellChange]) -> str:
    return f"{title} — {', '.join(cell.label for cell in cells)}." if cells else ""


def _verify(
    session: McpSession, before: tuple[Deal, ...], after: tuple[Deal, ...],
    cells: list[_CellChange], attempted: int, write_error: str,
) -> DealsOutcome:
    saved = {deal.row: deal for deal in after}
    approved_fields: dict[int, dict[str, str | None]] = {}
    confirmed = []
    different = []
    unknown = []
    for cell in cells[:attempted]:
        approved_fields.setdefault(cell.deal.row, {})[cell.field_name] = getattr(cell.deal, cell.field_name)
        row = saved.get(cell.deal.row)
        if row is None or (row.name, row.status, row.days_without_contact) != (
            cell.deal.name, cell.deal.status, cell.deal.days_without_contact,
        ):
            unknown.append(cell)
        elif getattr(row, cell.field_name) == cell.value:
            confirmed.append(cell)
        else:
            different.append(cell)

    unexpected = tuple(replace(deal, **approved_fields.get(deal.row, {})) for deal in after) != before
    messages = [
        write_error,
        _summary("Подтверждено контрольным чтением", confirmed),
        _summary("Сохранённые значения отличаются от плана", different),
        _summary("Результат неизвестен", unknown),
        _summary("Запись не выполнялась", cells[attempted:]),
    ]
    if unexpected:
        messages.append("Контрольное чтение обнаружило изменения за пределами выполненных вызовов записи.")
    return DealsOutcome(
        "\n".join(filter(None, messages)),
        bool(write_error or different or unknown or unexpected),
        session.calls,
        after,
    )
