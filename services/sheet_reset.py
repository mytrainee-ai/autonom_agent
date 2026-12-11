"""Замена учебного листа через MCP с контрольным чтением и резервной копией."""

from collections.abc import Callable
from typing import Any
from uuid import uuid4

from config.settings import ExcelSettings
from mcp_client.client import McpSession, ToolResult


REQUIRED_TOOLS = {"list_sheets", "create_sheet", "rename_sheet", "delete_sheet", "write_range", "read_range"}


class ResetError(RuntimeError):
    """Сброс книги остановлен."""


class SheetReset:
    def __init__(self, operation: McpSession, settings: ExcelSettings) -> None:
        self.operation = operation
        self.path = str(settings.excel_file_path)
        self.limit = settings.mcp_max_tool_calls

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if len(self.operation.calls) >= self.limit:
            raise ResetError("Исчерпан лимит MCP-вызовов при сбросе.")
        return await self.operation.call_tool(name, arguments)

    async def sheets(self) -> list[str]:
        result = await self.call("list_sheets", {"file_path": self.path})
        sheets = result.data.get("sheets") if isinstance(result.data, dict) else None
        if not result.ok or not isinstance(sheets, list) or not all(isinstance(name, str) for name in sheets):
            raise ResetError(f"Не удалось проверить список листов ({result.status}).")
        return sheets

    async def rename(self, source: str, destination: str) -> None:
        result = await self.call(
            "rename_sheet", {"workbook_path": self.path, "old_name": source, "new_name": destination}
        )
        if not result.ok:
            sheets = await self.sheets()
            if source in sheets or destination not in sheets:
                raise ResetError(f"Не удалось подтвердить переименование «{source}» в «{destination}».")

    async def verify_seed[T](self, name: str, range_ref: str, verify: Callable[[Any], T]) -> T:
        result = await self.call("read_range", {
            "workbook_path": self.path, "sheet_name": name, "range_ref": range_ref,
        })
        if not result.ok or not isinstance(result.data, dict):
            raise ResetError(f"Не удалось перечитать лист «{name}» ({result.status}).")
        return verify(result.data.get("data"))

    async def run[T](
        self, target: str, rows: list[list[Any]], range_ref: str, verify: Callable[[Any], T],
    ) -> T:
        original = await self.sheets()
        has_target = target in original
        needed = 9 if has_target else 7
        if len(self.operation.calls) + needed - 1 > self.limit:
            raise ResetError(f"Для сброса и контрольного чтения требуется MCP_MAX_TOOL_CALLS не меньше {needed}.")

        suffix = uuid4().hex[:12]
        staged, backup = f"__reset_new_{suffix}", f"__reset_old_{suffix}"
        index = original.index(target) if has_target else len(original)
        staged_args = {"workbook_path": self.path, "sheet_name": staged}
        try:
            created = await self.call("create_sheet", staged_args | {"index": index})
            if not created.ok and staged not in await self.sheets():
                raise ResetError("Не удалось подтвердить создание временного листа.")

            written = await self.call("write_range", staged_args | {"start_cell": "A1", "data": rows})
            if written.status == "tool_error":
                raise ResetError("MCP сообщил об ошибке записи на временный лист.")
            await self.verify_seed(staged, range_ref, verify)

            if has_target:
                await self.rename(target, backup)
            await self.rename(staged, target)
            saved = await self.verify_seed(target, range_ref, verify)

            if has_target:
                await self.call("delete_sheet", {"workbook_path": self.path, "sheet_name": backup})
            expected = original if has_target else [*original, target]
            if await self.sheets() != expected:
                raise ResetError("Итоговый список листов не совпал с ожидаемым.")
        except ResetError as error:
            raise ResetError(
                f"{error} При проверке книги ищите временные листы «{staged}» и «{backup}»."
            ) from error
        return saved
