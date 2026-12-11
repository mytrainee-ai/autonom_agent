"""Просмотр последовательности действий в журнале Streamlit."""

import re
from collections import defaultdict
from collections.abc import Callable

import streamlit as st

from mcp_client.client import ToolCall
from services.operation_log import JournalEntry, JournalStep
from services.requests_service import DeniedCall


_OPERATION_LABELS = {
    "completed": "Завершено", "error": "Ошибка", "pending": "Ожидает подтверждения",
    "cancelled": "Отменено", "recorded": "Вызовы сохранены",
    "waiting": "Ожидает", "running": "Выполняется",
}

ACTIVE_JOURNAL_STATUSES = {"waiting", "running", "pending"}
_CALL_LABELS = {
    "success": "успех", "tool_error": "ошибка инструмента", "invalid_response": "некорректный ответ",
    "timeout": "тайм-аут", "request_error": "ошибка запроса", "cancelled": "вызов прерван",
}


def _escape_label(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|<>&~:])", r"\\\1", value)


def _entry_label(entry: JournalEntry, *, max_chars: int) -> str:
    request = " ".join(entry.request.split())
    if len(request) > max_chars:
        request = f"{request[:max_chars - 1]}…"
    return f"{_OPERATION_LABELS[entry.status]} · {request}"


def _call_details(event: ToolCall) -> None:
    st.json({"Аргументы": event.arguments, "Ответ MCP": event.result.data}, expanded=False)


def show_sidebar_journal(entries: list[JournalEntry]) -> None:
    with st.sidebar:
        st.subheader("Журнал MCP")
        for entry in reversed(entries):
            with st.expander(_escape_label(_entry_label(entry, max_chars=48))):
                st.text(entry.request, width="stretch")
                for decision in entry.decisions:
                    st.text(decision, width="stretch")
                st.caption("Итог")
                st.text(entry.outcome, width="stretch")
                if not entry.events:
                    st.caption("Рабочих MCP-вызовов нет.")
                for event in entry.events:
                    if isinstance(event, DeniedCall):
                        st.text(f"{event.name} · отклонён контроллером", width="stretch")
                        st.text(event.reason, width="stretch")
                    else:
                        duration = f"{event.duration_seconds * 1000:.0f} мс"
                        st.text(f"{event.name} · {_CALL_LABELS[event.result.status]} · {duration}", width="stretch")
                        _call_details(event)


def _show_clear_journal(entries: list[JournalEntry], on_clear: Callable[[], int]) -> None:
    state = st.session_state
    confirming = state.get("journal_clear_pending", False)
    if st.button(
        "Очистить журнал", key="clear_journal",
        disabled=confirming or not any(entry.status not in ACTIVE_JOURNAL_STATUSES for entry in entries),
    ):
        state.journal_clear_pending = True
        st.rerun()
    if confirming:
        st.warning(
            "Удалить историю выполненных, отменённых и ошибочных операций во всех разделах этой сессии? "
            "Активные запуски и записи, ожидающие подтверждения, сохранятся."
        )
        confirm, cancel = st.columns(2)
        if confirm.button("Подтвердить очистку", key="confirm_clear_journal"):
            state.journal_clear_pending = False
            state.journal_cleared_count = on_clear()
            state.pop("journal_operation", None)
            st.rerun()
        if cancel.button("Отмена", key="cancel_clear_journal"):
            state.journal_clear_pending = False
            st.rerun()
    removed = state.pop("journal_cleared_count", None)
    if removed is not None:
        st.success(f"Журнал очищен. Удалено записей — {removed}.")


def show_journal(entries: list[JournalEntry], *, on_clear: Callable[[], int]) -> None:
    _show_clear_journal(entries, on_clear)
    section = st.radio("Раздел", ("Все", "Заявки", "Сделки"), horizontal=True, key="journal_section")
    matching = [index for index in reversed(range(len(entries))) if section in ("Все", entries[index].section)]
    if not matching:
        st.info("В этом разделе пока нет записей журнала.")
        return
    selected = st.selectbox(
        "Операция",
        matching,
        format_func=lambda index: f"{entries[index].section} · {_entry_label(entries[index], max_chars=96)}",
        key="journal_operation",
    )
    entry = entries[selected]
    st.text(entry.request, width="stretch")
    limit = getattr(entry, "model_call_limit", None)
    if limit is not None:
        used = entry.model_calls if entry.model_calls is not None else "—"
        model_calls = f"{used}/{limit}"
    else:
        model_calls = entry.model_calls if entry.model_calls is not None else "нет данных"
    mcp_calls = sum(isinstance(event, ToolCall) for event in entry.events)
    st.caption(f"Обращения к модели — {model_calls} · Вызовы MCP — {mcp_calls}")
    st.subheader("Ход операции")

    steps: dict[int, list[JournalStep]] = defaultdict(list)
    for step in entry.steps:
        steps[step.after_events].append(step)
    call_number = 0
    for position, event in enumerate(entry.events, start=1):
        for step in steps[position - 1]:
            _show_step(step)
        if isinstance(event, DeniedCall):
            with st.expander(_escape_label(f"{event.name} · отклонён контроллером")):
                st.text(event.reason, width="stretch")
        else:
            call_number += 1
            address = event.arguments.get("cell") or event.arguments.get("range_ref") or event.arguments.get("start_cell")
            target = f" · {address}" if address else ""
            duration = f"{event.duration_seconds * 1000:.0f} мс"
            label = f"{call_number}. {event.name}{target} · {_CALL_LABELS[event.result.status]} · {duration}"
            with st.expander(_escape_label(label)):
                _call_details(event)
    for step in steps[len(entry.events)]:
        _show_step(step)
    if not entry.steps:
        if entry.decisions:
            st.caption("Решения из прежней записи")
        for decision in entry.decisions:
            st.text(decision, width="stretch")
    if not entry.events:
        st.caption("Рабочих MCP-вызовов нет.")
    st.subheader("Итог")
    st.text(entry.outcome, width="stretch")


def _show_step(step: JournalStep) -> None:
    st.text(step.text, width="stretch")
    if step.plan:
        with st.expander("Снимок плана"):
            st.dataframe(list(step.plan), hide_index=True, width="stretch")
