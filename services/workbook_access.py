"""Общая блокировка записи книги в процессе приложения."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock


_WRITE_LOCK = Lock()


class WorkbookBusy(RuntimeError):
    """Другая операция приложения удерживает блокировку записи."""


@contextmanager
def exclusive_workbook_write() -> Iterator[None]:
    if not _WRITE_LOCK.acquire(blocking=False):
        raise WorkbookBusy("Другая операция уже записывает данные. Повторите запрос после её завершения.")
    try:
        yield
    finally:
        _WRITE_LOCK.release()
