"""Восстановление учебного листа «Сделки» после явного подтверждения."""

from typing import Any

from config.settings import ExcelSettings
from mcp_client.client import McpConnectionError
from services.deals_confirmation import DealsOutcome
from services.deals_seed import INITIAL_DEALS
from services.deals_service import DEALS_HEADERS, DEALS_RANGE, DEALS_SHEET, Deal, DealsError, deals_session, parse_deals
from services.sheet_reset import REQUIRED_TOOLS, ResetError, SheetReset
from services.workbook_access import WorkbookBusy, exclusive_workbook_write


def _verify_seed(data: Any) -> tuple[Deal, ...]:
    try:
        records = parse_deals(data)
    except DealsError as error:
        raise ResetError(str(error)) from error
    if records != tuple(Deal(number, *row) for number, row in enumerate(INITIAL_DEALS, start=2)):
        raise ResetError("Содержимое листа не совпало с исходными сделками.")
    return records


async def reset_deals(settings: ExcelSettings, *, confirmed: bool = False) -> DealsOutcome:
    if confirmed is not True:
        return DealsOutcome("Для сброса сделок требуется явное подтверждение.", True)
    session = None
    try:
        with exclusive_workbook_write():
            async with deals_session(settings) as session:
                missing = REQUIRED_TOOLS - {tool.name for tool in session.tools}
                if missing:
                    raise ResetError(f"MCP-сервер не предоставил инструменты {', '.join(sorted(missing))}.")
                records = await SheetReset(session, settings).run(
                    DEALS_SHEET, [list(row) for row in (DEALS_HEADERS, *INITIAL_DEALS)], DEALS_RANGE, _verify_seed,
                )
    except (DealsError, McpConnectionError, ResetError, WorkbookBusy) as error:
        return DealsOutcome(f"Сброс сделок остановлен. {error}", True, session.calls if session is not None else ())
    return DealsOutcome("Пять исходных сделок восстановлены и проверены через MCP.", False, session.calls, records)
