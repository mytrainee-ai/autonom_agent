"""Возвращает учебный лист к исходным трём заявкам после подтверждения."""

import asyncio
import sys
from typing import Any

from config.settings import ExcelSettings, SettingsError, load_excel_settings
from mcp_client.client import McpClient, McpConnectionError, McpSession
from scripts.init_excel import INITIAL_REQUESTS
from services.sheet_reset import REQUIRED_TOOLS, ResetError, SheetReset
from services.validation import HEADERS, TABLE_RANGE, TableError, parse_table


async def _reset_requests(operation: McpSession, settings: ExcelSettings) -> None:
    def verify(data: Any) -> None:
        try:
            records = parse_table(data)
        except TableError as error:
            raise ResetError(str(error)) from error
        if records != dict(enumerate(INITIAL_REQUESTS, start=2)):
            raise ResetError("Содержимое листа заявок не совпало с исходными данными.")

    await SheetReset(operation, settings).run(
        settings.excel_sheet_name, [list(row) for row in (HEADERS, *INITIAL_REQUESTS)], TABLE_RANGE, verify,
    )


async def reset_workbook(settings: ExcelSettings, *, confirmed: bool = False) -> None:
    if confirmed is not True:
        raise ResetError("Для сброса требуется явное подтверждение.")
    if not settings.excel_file_path.is_file():
        raise ResetError("Книга заявок отсутствует. Запустите python -m scripts.init_excel.")

    client = McpClient(
        settings.mcp_python_path,
        connect_timeout_seconds=settings.mcp_connect_timeout_seconds,
        tool_timeout_seconds=settings.mcp_tool_timeout_seconds,
    )
    async with client.operation() as operation:
        missing = REQUIRED_TOOLS - {tool.name for tool in operation.tools}
        if missing:
            raise ResetError(f"MCP-сервер не предоставил инструменты {', '.join(sorted(missing))}.")
        await _reset_requests(operation, settings)


def main() -> int:
    try:
        settings = load_excel_settings()
        print(f"Будут восстановлены исходные заявки на листе «{settings.excel_sheet_name}».")
        print(f"Книга {settings.excel_file_path}")
        try:
            confirmed = input("Для подтверждения введите СБРОС. ").strip() == "СБРОС"
        except (EOFError, KeyboardInterrupt):
            confirmed = False
        if not confirmed:
            print("Сброс отменён.")
            return 0
        asyncio.run(reset_workbook(settings, confirmed=True))
    except (SettingsError, McpConnectionError, ResetError, OSError) as error:
        print(f"Сброс завершился ошибкой. {error}", file=sys.stderr)
        return 1

    print("Три исходные заявки восстановлены и проверены через MCP.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
