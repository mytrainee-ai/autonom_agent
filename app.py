"""Страница Streamlit приложения Excel AI Agent."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from uuid import uuid4

import streamlit as st

from agent.agent import AgentReply, run_turn
from agent.deals_agent import DealsReply, load_deals, prepare_deals_plan
from config.settings import Settings, SettingsError, load_settings
from journal_view import ACTIVE_JOURNAL_STATUSES, show_journal, show_sidebar_journal
from mcp_client.client import McpConnectionError, ToolCall
from services.confirmations import PendingConfirmation, confirm_status, confirmation_text
from services.deals_confirmation import PendingDealsPlan, apply_deals_plan
from services.deals_reset import reset_deals
from services.deals_schedule import (
    SCHEDULE_ZONE, DealsScheduler, PendingActivity, plan_row, plan_step, schedule_time, scheduler_for,
)
from services.deals_service import DEALS_HEADERS
from services.operation_log import JournalEntry, JournalStep, OperationStatus
from services.requests_service import DeniedCall, RequestsController, RequestsError, filter_records
from services.validation import HEADERS, TableError


async def _refresh_table(settings: Settings) -> None:
    operation = None
    status: OperationStatus = "error"
    outcome = "Обновление таблицы прервано."
    try:
        async with RequestsController(settings).operation() as operation:
            records = await operation.read_table()
    except (McpConnectionError, RequestsError, TableError) as error:
        outcome = str(error)
        st.session_state.table_error = outcome
    else:
        st.session_state.records = records
        st.session_state.table_error = None
        status = "completed"
        outcome = f"Прочитано заявок — {len(records)}."
    finally:
        st.session_state.journal.append(JournalEntry.start(
            "Обновление таблицы", operation.events if operation is not None else (), status, outcome,
            api_key=settings.openai_api_key, model_calls=0,
        ))


def _chat_outcome(reply: AgentReply) -> tuple[OperationStatus, str]:
    if reply.error:
        return "error", reply.text
    if reply.confirmation is not None:
        return "pending", f"Подготовлена смена статуса заявки №{reply.confirmation.request_id}."
    if reply.request_id is not None:
        return "completed", reply.text
    if reply.filter_status is not None and reply.records is not None:
        count = len(filter_records(reply.records, reply.filter_status))
        return "completed", f"Найдено заявок со статусом «{reply.filter_status}» — {count}."
    return "completed", "Ответ агента показан в чате."


def _handle_message(settings: Settings, message: str) -> None:
    state = st.session_state
    history = [(role, text) for role, text, error in state.messages if not error]
    state.messages.append(("user", message, False))
    with st.spinner("Выполняю запрос…"):
        reply = asyncio.run(run_turn(
            settings, message, allow_add=True, history=history, last_request_id=state.last_request_id
        ))
    journal_index = len(state.journal)
    status, outcome = _chat_outcome(reply)
    steps = (JournalStep(0, "Модель обрабатывает поручение."),) if reply.model_calls else ()
    if reply.confirmation is not None:
        steps += (JournalStep(len(reply.events), confirmation_text(reply.confirmation)),)
    state.journal.append(JournalEntry.start(
        message, reply.events, status, outcome, api_key=settings.openai_api_key,
        model_calls=reply.model_calls, steps=steps,
    ))
    if reply.records is not None:
        state.records = reply.records
        state.table_error = None
    if reply.filter_status is not None and reply.records is not None and not reply.error:
        state.filter_status = reply.filter_status
    if reply.request_id is not None:
        state.last_request_id = reply.request_id
    if reply.confirmation is not None:
        state.pending_confirmation = PendingConfirmation.create(reply.confirmation, journal_index)
    state.messages.append(("assistant", reply.text, reply.error))


def _resolve_confirmation(settings: Settings, pending: PendingConfirmation, *, confirmed: bool) -> None:
    state = st.session_state
    current = state.pending_confirmation
    if current is None or current.operation_id != pending.operation_id:
        return
    if pending.operation_id in state.completed_operation_ids:
        return

    # Снимаем предложение до обращения к MCP, чтобы перезапуск не повторил запись.
    state.completed_operation_ids.add(pending.operation_id)
    state.pending_confirmation = None
    entry = state.journal[pending.journal_index]
    if not confirmed:
        text = f"Смена статуса заявки №{pending.change.request_id} отменена."
        state.journal[pending.journal_index] = entry.update(
            "cancelled", text, api_key=settings.openai_api_key, decision="Смена статуса отклонена.",
        )
        state.messages.append(("assistant", text, False))
        return

    with st.spinner("Проверяю и меняю статус через MCP…"):
        outcome = asyncio.run(confirm_status(settings, pending.change))
    status: OperationStatus = "error" if outcome.error else "completed"
    if outcome.replacement is not None:
        status = "pending"
    steps = _verification_step(entry, outcome.events)
    if outcome.replacement is not None:
        steps += (JournalStep(len(entry.events) + len(outcome.events), confirmation_text(outcome.replacement)),)
    state.journal[pending.journal_index] = entry.update(
        status, outcome.text, api_key=settings.openai_api_key, events=outcome.events,
        decision="Смена статуса подтверждена.", steps=steps,
    )
    if outcome.records is not None:
        state.records = outcome.records
        state.table_error = None
    if not outcome.error:
        state.last_request_id = pending.change.request_id
    state.messages.append(("assistant", outcome.text, outcome.error))
    if outcome.replacement is not None:
        state.pending_confirmation = PendingConfirmation.create(outcome.replacement, pending.journal_index)
        state.messages.append(("assistant", confirmation_text(outcome.replacement), False))


def _show_confirmation(settings: Settings) -> None:
    pending = st.session_state.pending_confirmation
    if pending is None:
        return
    confirm, cancel = st.columns(2)
    if confirm.button("Подтвердить", key=f"confirm_{pending.operation_id}", type="primary"):
        _resolve_confirmation(settings, pending, confirmed=True)
        st.rerun()
    if cancel.button("Отмена", key=f"cancel_{pending.operation_id}"):
        _resolve_confirmation(settings, pending, confirmed=False)
        st.rerun()


def _show_table() -> None:
    state = st.session_state
    if state.table_error:
        st.error(state.table_error)
        if state.records is not None:
            st.caption("Показаны данные последнего успешного чтения.")
    if state.records is None:
        return

    rows = filter_records(state.records, state.filter_status)
    if state.filter_status is not None:
        st.caption(f"Статус «{state.filter_status}» · {len(rows)} из {len(state.records)}")
    st.dataframe(
        {label: [row[index] for row in rows] for index, label in enumerate(HEADERS)},
        hide_index=True,
        width="stretch",
    )


def _upgrade_journal() -> None:
    state = st.session_state
    pending = state.get("pending_confirmation")
    api_key = None
    for index, entry in enumerate(state.journal):
        if isinstance(entry, tuple):
            if api_key is None:
                api_key = load_settings().openai_api_key
            request, events = entry
            waiting = pending is not None and pending.journal_index == index
            state.journal[index] = JournalEntry.start(
                request, events, "pending" if waiting else "recorded",
                "Ожидается подтверждение." if waiting else "Запись из предыдущей версии журнала.",
                api_key=api_key,
            )
        elif type(entry) is not JournalEntry or "section" not in vars(entry):
            events = tuple(
                DeniedCall(event.name, event.reason) if hasattr(event, "reason") else
                ToolCall(event.name, event.arguments, event.result, event.duration_seconds)
                for event in entry.events
            )
            state.journal[index] = JournalEntry(
                entry.request, events, entry.status, entry.outcome,
                operation_id=getattr(entry, "operation_id", None),
                decisions=getattr(entry, "decisions", ()),
                section=vars(entry).get("section", "Сделки" if entry.request.startswith("Сделки. ") else "Заявки"),
                model_calls=getattr(entry, "model_calls", None),
                steps=getattr(entry, "steps", ()),
                model_call_limit=getattr(entry, "model_call_limit", None),
            )


def _clear_journal() -> int:
    state = st.session_state
    entries = state.get("journal", [])
    request = state.get("pending_confirmation")
    deals = state.get("deals_pending")
    kept = []
    for index, entry in enumerate(entries):
        request_pending = request is not None and index == request.journal_index
        deals_pending = deals is not None and entry.operation_id == deals.journal_id
        if request_pending:
            state.pending_confirmation = replace(request, journal_index=len(kept))
        if entry.status in ACTIVE_JOURNAL_STATUSES or request_pending or deals_pending:
            kept.append(entry)
    state.journal = kept
    return len(entries) - len(kept)


def _show_requests() -> None:
    try:
        settings = load_settings()
    except SettingsError as error:
        st.error(str(error))
        return

    state = st.session_state
    source = (settings.excel_file_path, settings.excel_sheet_name)
    initial = state.get("source") != source
    defaults = {
        "records": None, "filter_status": None, "messages": [], "table_error": None,
        "last_request_id": None, "pending_confirmation": None, "completed_operation_ids": set(),
    }
    if state.get("source") is not None and initial:
        state.journal = []
    state.setdefault("journal", [])
    if initial:
        state.update(source=source, **defaults)
    else:
        for key, default in defaults.items():
            state.setdefault(key, default)

    refresh, show_all = st.columns(2)
    reload_table = refresh.button("Обновить", key="refresh_table")
    if show_all.button("Показать все", key="show_all"):
        state.filter_status = None
    table = st.container()

    st.subheader("Чат")
    messages = st.container()
    confirmation = st.container()
    pending = state.pending_confirmation is not None
    message = (
        st.chat_input("Напишите запрос по заявкам", submit_mode="disable", disabled=pending) or ""
    ).strip()

    if initial or reload_table:
        with table, st.spinner("Читаю заявки через MCP…"):
            asyncio.run(_refresh_table(settings))
    if message and not pending:
        with messages:
            _handle_message(settings, message)
        if state.pending_confirmation is not None:
            st.rerun()

    with table:
        _show_table()
    with messages:
        for role, text, error in state.messages:
            with st.chat_message(role):
                if error:
                    st.error(text)
                else:
                    st.text(text, width="stretch")
    with confirmation:
        _show_confirmation(settings)


def _deals_journal_index(journal_id: str) -> int | None:
    return next((
        index for index, entry in enumerate(st.session_state.get("journal", []))
        if isinstance(entry, JournalEntry) and entry.operation_id == journal_id
    ), None)


def _put_deals_entry(entry: JournalEntry) -> None:
    assert entry.operation_id is not None
    state = st.session_state
    state.setdefault("journal", [])
    index = _deals_journal_index(entry.operation_id)
    if index is None:
        state.journal.append(entry)
    else:
        state.journal[index] = entry


def _sync_deals_schedule(scheduler: DealsScheduler) -> None:
    state = st.session_state
    run, manual, busy = scheduler.snapshot()
    previous = state.get("deals_schedule_snapshot")
    if run is not None and (
        run is not previous or run.status in ACTIVE_JOURNAL_STATUSES
        and _deals_journal_index(run.id) is None
    ):
        _put_deals_entry(run.entry)
        if run.reply is not None and (previous is None or run.reply is not previous.reply):
            state.deals_reply = run.reply
            if run.reply.deals is not None:
                state.deals_records = run.reply.deals
    if manual is not None and (
        state.get("deals_pending") is not manual.plan or _deals_journal_index(manual.plan.journal_id) is None
    ):
        _put_deals_entry(manual.entry)
        state.deals_reply = manual.reply
        if manual.reply.deals is not None:
            state.deals_records = manual.reply.deals
    state.deals_pending = manual.plan if manual is not None else run.plan if run is not None else None
    state.deals_schedule_snapshot = run
    state.deals_schedule_busy = busy


@st.fragment(run_every=2)
def _watch_deals_schedule(scheduler: DealsScheduler) -> None:
    run, manual, busy = scheduler.snapshot()
    state = st.session_state
    plan = manual.plan if manual is not None else run.plan if run is not None else None
    if (
        run is not state.get("deals_schedule_snapshot") or plan is not state.get("deals_pending")
        or busy != state.get("deals_schedule_busy")
    ):
        st.rerun()


def _show_deals_schedule(settings: Settings, scheduler: DealsScheduler) -> None:
    state = st.session_state
    run = state.get("deals_schedule_snapshot")
    st.subheader("Анализ по расписанию")
    if run is not None:
        labels = {
            "waiting": "Ожидает", "running": "Выполняется", "pending": "Ожидает подтверждения",
            "completed": "Завершён", "error": "Ошибка",
        }
        st.text(f"{labels[run.status]} · {schedule_time(run.due)} ({SCHEDULE_ZONE.key})")
        planned_limit = getattr(run.entry, "model_call_limit", None)
        if (
            run.status in ACTIVE_JOURNAL_STATUSES and planned_limit is not None
            and planned_limit != settings.deals_max_model_calls
        ):
            st.caption(f"Лимит этого запуска — {planned_limit} обращений к модели.")
        if run.status == "waiting" and state.get("deals_pending") is not None:
            st.caption("Анализ начнётся после решения по текущему плану, когда наступит назначенное время.")
        if run.status in ("completed", "error") and run.reply is not None and run.reply is not state.get("deals_reply"):
            st.caption(run.reply.text)
        if run.status in ACTIVE_JOURNAL_STATUSES:
            return
    now = datetime.now(SCHEDULE_ZONE)
    default = now + timedelta(minutes=2)
    with st.form("schedule_deals"):
        date_col, time_col = st.columns(2)
        day = date_col.date_input("Дата анализа", min_value=now.date(), value=default.date(), key="deals_schedule_date")
        when = time_col.time_input("Время анализа", value=default.time().replace(second=0, microsecond=0),
                                  step=60, key="deals_schedule_time")
        st.caption(f"Часовой пояс — {SCHEDULE_ZONE.key}. Запуск разовый.")
        if st.form_submit_button("Запланировать анализ"):
            if day is None or when is None:
                st.error("Укажите дату и время анализа.")
                return
            try:
                scheduler.schedule(settings, datetime.combine(day, when, tzinfo=SCHEDULE_ZONE))
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()


def _verification_step(entry: JournalEntry, events: tuple[ToolCall | DeniedCall, ...]) -> tuple[JournalStep, ...]:
    if (
        events and isinstance(events[-1], ToolCall) and events[-1].name == "read_range"
        and any(isinstance(event, ToolCall) and event.name in {"write_cell", "write_range"} for event in events[:-1])
    ):
        return (JournalStep(len(entry.events) + len(events) - 1, "Приложение проверяет сохранённые данные."),)
    return ()


def _resolve_deals_plan(settings: Settings, plan_id: str, *, confirmed: bool) -> None:
    state = st.session_state
    scheduler = state.deals_scheduler
    pending = state.deals_pending
    if pending is None or pending.plan_id != plan_id:
        return
    entry_index = _deals_journal_index(pending.journal_id)
    if entry_index is None:
        state.deals_reply = DealsReply("Запись журнала этого плана недоступна. Подготовьте новый план.", error=True)
        return
    if not scheduler.begin(plan_id=plan_id):
        return
    entry = state.journal[entry_index]
    run, manual, _ = scheduler.snapshot()
    scheduled = run is not None and run.id == pending.journal_id
    state.deals_pending = None
    if not confirmed:
        text = "План отменён. Запись не выполнялась."
        state.deals_reply = DealsReply(text)
        entry = entry.update(
            "cancelled", text, api_key=settings.openai_api_key, decision=f"План {plan_id[:8]} отклонён.",
        )
        state.journal[entry_index] = entry
        scheduler.finish(journal=entry if scheduled else None, reply=state.deals_reply)
        return

    try:
        with st.spinner("Проверяю план, сохраняю и перечитываю сделки…"):
            outcome = asyncio.run(apply_deals_plan(settings, pending, confirmed_id=plan_id))
    except BaseException:
        scheduler.finish(manual=manual)
        raise
    state.deals_reply = DealsReply(outcome.text, deals=outcome.deals, error=outcome.error)
    if outcome.deals is not None:
        state.deals_records = outcome.deals
    status: OperationStatus = "error" if outcome.error else "completed"
    decision = f"План {plan_id[:8]} подтверждён."
    steps = _verification_step(entry, outcome.events)
    if outcome.replacement:
        replacement = PendingDealsPlan.create(
            settings.excel_file_path, outcome.replacement, journal_id=pending.journal_id,
        )
        state.deals_pending = replacement
        status = "pending"
        steps += (plan_step(len(entry.events) + len(outcome.events), replacement, replacement=True),)
    entry = entry.update(
        status, outcome.text, api_key=settings.openai_api_key, events=outcome.events, decision=decision, steps=steps,
    )
    state.journal[entry_index] = entry
    replacement = state.deals_pending
    scheduler.finish(
        manual=PendingActivity(replacement, entry, state.deals_reply) if replacement and not scheduled else None,
        journal=entry if scheduled else None, reply=state.deals_reply, plan=replacement,
    )


def _resolve_deals_reset(settings: Settings, reset_id: str, *, confirmed: bool) -> None:
    state = st.session_state
    scheduler = state.deals_scheduler
    if state.deals_reset_id != reset_id:
        return
    if confirmed and not scheduler.begin(reset=True):
        return
    state.deals_reset_id = None
    state.setdefault("journal", [])
    if confirmed:
        run, manual, _ = scheduler.snapshot()
        try:
            with st.spinner("Восстанавливаю исходные сделки через MCP…"):
                outcome = asyncio.run(reset_deals(settings, confirmed=True))
        except BaseException:
            scheduler.finish(manual=manual)
            raise
        reply = DealsReply(outcome.text, deals=outcome.deals, error=outcome.error, events=outcome.events)
        status: OperationStatus = "error" if outcome.error else "completed"
        decision = "Сброс подтверждён."
        scheduled_entry = None
        if outcome.deals is not None and not outcome.error:
            state.deals_records = outcome.deals
            pending = state.deals_pending
            state.deals_pending = None
            if pending is not None:
                index = _deals_journal_index(pending.journal_id)
                if index is not None:
                    state.journal[index] = state.journal[index].update(
                        "cancelled", "План снят после восстановления учебных сделок.",
                        api_key=settings.openai_api_key, decision="Приложение сняло план после сброса.",
                    )
                    if run is not None and run.id == pending.journal_id:
                        scheduled_entry = state.journal[index]
            manual = None
        scheduler.finish(
            manual=manual, journal=scheduled_entry,
            reply=DealsReply(scheduled_entry.outcome, deals=outcome.deals) if scheduled_entry else None,
        )
    else:
        reply = DealsReply("Сброс отменён.")
        status = "cancelled"
        decision = "Сброс отклонён."
    state.deals_reply = reply
    state.journal.append(JournalEntry.start(
        "Сделки. Сброс учебных данных", reply.events, status, reply.text,
        api_key=settings.openai_api_key, decision=decision, section="Сделки", model_calls=0,
    ))


def _show_deals() -> None:
    try:
        settings = load_settings()
    except SettingsError as error:
        st.error(str(error))
        return

    state = st.session_state
    initial = state.get("deals_source") != settings.excel_file_path
    if initial:
        state.update(
            deals_source=settings.excel_file_path, deals_records=None, deals_reply=None,
            deals_pending=None, deals_reset_id=None, deals_schedule_snapshot=None,
        )
    scheduler = scheduler_for(settings.excel_file_path)
    state.deals_scheduler = scheduler
    _sync_deals_schedule(scheduler)
    state.setdefault("deals_reset_id", None)
    pending = state.deals_pending
    reset_id = state.deals_reset_id
    busy = state.deals_schedule_busy

    default_limit = state.get("deals_model_limit", settings.deals_max_model_calls)
    limit = st.number_input(
        "Лимит обращений к модели на поручение",
        min_value=1, step=1, value=default_limit,
        key="deals_model_limit_input",
        help="Действует на новые поручения и при назначении нового запуска по расписанию.",
    )
    if limit is None:
        st.caption(f"Используется предыдущий предел — {default_limit}.")
    state.deals_model_limit = default_limit if limit is None else int(limit)
    settings = replace(settings, deals_max_model_calls=state.deals_model_limit)

    refresh_column, reset_column = st.columns(2)
    refresh = refresh_column.button(
        "Обновить", key="refresh_deals", disabled=pending is not None or reset_id is not None,
    )
    if reset_column.button("Сбросить учебные сделки", key="reset_deals", disabled=reset_id is not None or busy):
        state.deals_reset_id = uuid4().hex
        st.rerun()
    if reset_id is not None:
        st.warning(
            "Восстановить пять исходных сделок? Текущие данные листа «Сделки», "
            "включая добавленные вручную строки, будут заменены."
        )
        confirm_reset, cancel_reset = st.columns(2)
        if confirm_reset.button(
            "Подтвердить сброс", key=f"confirm_reset_deals_{reset_id}", type="primary", disabled=busy,
        ):
            _resolve_deals_reset(settings, reset_id, confirmed=True)
            st.rerun()
        if cancel_reset.button("Отмена", key=f"cancel_reset_deals_{reset_id}"):
            _resolve_deals_reset(settings, reset_id, confirmed=False)
            st.rerun()

    _show_deals_schedule(settings, scheduler)
    table = st.container()
    result = st.container()
    assignment = (st.chat_input(
        "Напишите поручение по сделкам", key="deals_assignment", submit_mode="disable",
        disabled=pending is not None or reset_id is not None or busy,
    ) or "").strip()

    reply: DealsReply | None = None
    manual_started = False
    if assignment and pending is None and reset_id is None:
        manual_started = scheduler.begin()
        if manual_started:
            try:
                with result, st.spinner("Готовлю план по сделкам…"):
                    reply = asyncio.run(prepare_deals_plan(settings, assignment))
            except BaseException:
                scheduler.finish()
                raise
        else:
            with result:
                st.warning("Агент уже выполняет анализ или ждёт подтверждения. Поручение не отправлено.")
    elif pending is None and (initial or refresh):
        with table, st.spinner("Читаю сделки через MCP…"):
            reply = asyncio.run(load_deals(settings))

    if reply is not None:
        state.deals_reply = reply
        if reply.deals is not None:
            state.deals_records = reply.deals
        if reply.plan:
            state.deals_pending = PendingDealsPlan.create(settings.excel_file_path, reply.plan)
        pending = state.deals_pending
        steps = (JournalStep(0, "Модель обрабатывает поручение."),) if reply.model_calls else ()
        if pending is not None:
            steps += (plan_step(len(reply.events), pending),)
        entry = JournalEntry.start(
            f"Сделки. {assignment or 'Обновление таблицы'}",
            reply.events,
            "error" if reply.error else "pending" if pending else "completed",
            reply.text,
            api_key=settings.openai_api_key,
            operation_id=pending.journal_id if pending else None,
            section="Сделки", model_calls=reply.model_calls, steps=steps,
            model_call_limit=settings.deals_max_model_calls if manual_started else None,
        )
        state.setdefault("journal", []).append(entry)
        if manual_started:
            scheduler.finish(manual=PendingActivity(pending, entry, reply) if pending else None)
        if pending is not None:
            st.rerun()

    if state.deals_records is not None:
        with table:
            rows = [
                (deal.name, deal.status, deal.days_without_contact, deal.next_step, deal.priority)
                for deal in state.deals_records
            ]
            st.dataframe(
                {heading: [row[index] for row in rows] for index, heading in enumerate(DEALS_HEADERS)},
                hide_index=True,
                width="stretch",
            )
    last_reply = state.deals_reply
    if last_reply is not None:
        with result:
            if last_reply.error:
                st.error(last_reply.text)
                if last_reply.deals is None and state.deals_records is not None:
                    st.caption("Показаны данные последнего успешного чтения.")
            else:
                st.text(last_reply.text)
            if pending is not None:
                st.subheader("План изменений")
                st.dataframe([plan_row(change) for change in pending.changes], hide_index=True, width="stretch")
                if reset_id is None:
                    confirm, cancel = st.columns(2)
                    if confirm.button(
                        "Подтвердить весь план", key=f"confirm_deals_{pending.plan_id}", type="primary", disabled=busy,
                    ):
                        _resolve_deals_plan(settings, pending.plan_id, confirmed=True)
                        st.rerun()
                    if cancel.button("Отмена", key=f"cancel_deals_{pending.plan_id}", disabled=busy):
                        _resolve_deals_plan(settings, pending.plan_id, confirmed=False)
                        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Excel AI Agent")
    st.title("Excel AI Agent")
    requests_tab, deals_tab, journal_tab = st.tabs(
        ["Заявки", "Сделки", "Журнал"], key="workspace_tab", on_change="rerun",
    )
    if "journal" in st.session_state:
        try:
            _upgrade_journal()
        except SettingsError as error:
            st.error(str(error))
            return
    if scheduler := st.session_state.get("deals_scheduler"):
        _sync_deals_schedule(scheduler)
    if requests_tab.open:
        with requests_tab:
            _show_requests()
    if deals_tab.open:
        with deals_tab:
            _show_deals()
    if journal_tab.open:
        with journal_tab:
            show_journal(st.session_state.get("journal", []), on_clear=_clear_journal)
    elif "journal" in st.session_state:
        show_sidebar_journal(st.session_state.journal)
    run = st.session_state.get("deals_schedule_snapshot")
    if run is not None and run.status in ACTIVE_JOURNAL_STATUSES:
        _watch_deals_schedule(st.session_state.deals_scheduler)


main()
