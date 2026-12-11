import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from streamlit.testing.v1 import AppTest

from agent import agent, deals_agent
from agent.agent import AgentReply
from agent.deals_agent import DealsReply
from config.settings import PROJECT_ROOT
from mcp_client.client import ToolCall, ToolResult
from services import confirmations, deals_confirmation, deals_reset, deals_schedule, requests_service
from services.confirmations import ConfirmationOutcome
from services.deals_confirmation import DealsOutcome
from services.deals_service import Deal, DealChange, HIGH_PRIORITY
from services.requests_service import DeniedCall, RequestsError, StatusChange, _SessionScope


_SEED = {
    2: (101, "Иван Петров", "Принтер", "Новый"),
    3: (102, "Елена Кузнецова", "Wi-Fi", "Закрыт"),
    4: (103, "Мария Соколова", "Почта", "В работе"),
}


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    path = tmp_path / "requests.xlsx"
    for key, value in {
        "OPENAI_API_KEY": "test-key",
        "OPENAI_MODEL": "test-model",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
        "DEALS_MAX_MODEL_CALLS": "10",
        "MCP_PYTHON_PATH": sys.executable,
        "MCP_MAX_TOOL_CALLS": "10",
        "MCP_TOOL_TIMEOUT_SECONDS": "15",
        "MCP_CONNECT_TIMEOUT_SECONDS": "30",
        "EXCEL_FILE_PATH": str(path),
        "EXCEL_SHEET_NAME": "Заявки",
    }.items():
        monkeypatch.setenv(key, value)

    read = AsyncMock(return_value=_SEED)
    run_turn = AsyncMock()
    event = ToolCall("read_range", {"range_ref": "A1:D1002"}, ToolResult("success"), 0.01)

    @asynccontextmanager
    async def operation():
        yield SimpleNamespace(read_table=read, events=(event,))

    monkeypatch.setattr(
        requests_service, "RequestsController", lambda settings: SimpleNamespace(operation=operation)
    )
    monkeypatch.setattr(agent, "run_turn", run_turn)
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15), read, run_turn


def _ids(app):
    assert not app.exception
    return app.dataframe[0].value["ID"].tolist()


def test_chat_filter_refresh_and_reset(dashboard):
    app, read, run_turn = dashboard
    app.run()
    assert _ids(app) == [101, 102, 103]
    assert read.await_count == 1

    run_turn.return_value = AgentReply(
        "Найдено заявок со статусом «В работе» — 1.\n№103",
        records=_SEED,
        filter_status="В работе",
    )
    app.chat_input[0].set_value("Покажи заявки в работе.").run()
    assert _ids(app) == [103]
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert "№103" in app.chat_message[1].text[0].value
    assert read.await_count == 1

    read.return_value = _SEED | {5: (104, "Анна Смирнова", "Ноутбук", "В работе")}
    app.button(key="refresh_table").click().run()
    assert _ids(app) == [103, 104]
    assert read.await_count == 2

    app.button(key="show_all").click().run()
    assert _ids(app) == [101, 102, 103, 104]
    assert run_turn.await_count == 1
    assert read.await_count == 2
    assert len(app.session_state.journal) == 3


def test_verified_addition_updates_table_and_rerun_does_not_repeat_request(dashboard):
    app, read, run_turn = dashboard
    app.run()
    run_turn.return_value = AgentReply(
        "Заявка №104 добавлена.",
        records=_SEED | {5: (104, "Анна Смирнова", "Ноутбук", "Новый")},
    )

    app.chat_input[0].set_value("Добавь заявку Анны. Ноутбук тормозит.").run()
    assert _ids(app) == [101, 102, 103, 104]
    assert run_turn.await_args.kwargs == {"allow_add": True, "history": [], "last_request_id": None}
    app.run()

    assert read.await_count == 1
    assert run_turn.await_count == 1
    assert len(app.chat_message) == 2


def test_errors_preserve_last_table_history_and_journal(dashboard):
    app, read, run_turn = dashboard
    app.run()
    read.side_effect = RequestsError("Не удалось прочитать книгу.")
    app.button(key="refresh_table").click().run()
    assert _ids(app) == [101, 102, 103]
    assert "последнего успешного чтения" in app.caption[0].value

    run_turn.return_value = AgentReply("OpenAI недоступен.", error=True)
    app.chat_input[0].set_value("Есть новые заявки?").run()
    assert _ids(app) == [101, 102, 103]
    assert "OpenAI недоступен." in app.chat_message[1].error[0].value
    assert len(app.session_state.journal) == 3
    assert app.session_state.journal[0].events[0].name == "read_range"
    assert app.session_state.journal[1].status == app.session_state.journal[2].status == "error"


def _change(record=_SEED[4]):
    return StatusChange(record, "Закрыт", PROJECT_ROOT / "data/requests.xlsx", "Заявки", _SessionScope(True))


def _open_confirmation(app, run_turn, change):
    event = ToolCall("read_range", {}, ToolResult("success"), 0.01)
    run_turn.return_value = AgentReply(
        confirmations.confirmation_text(change), confirmation=change, events=(event,)
    )
    app.chat_input[0].set_value("Закрой заявку.").run()
    assert not app.exception
    return app.session_state.pending_confirmation


def test_switching_tabs_preserves_requests_state(dashboard, monkeypatch):
    app, read, run_turn = dashboard
    execute = AsyncMock()
    monkeypatch.setattr(confirmations, "confirm_status", execute)
    monkeypatch.setattr(deals_agent, "load_deals", AsyncMock(return_value=DealsReply("Таблица прочитана.", ())))
    app.run()

    requests, deals, journal = app.get("tab")
    assert (requests.label, deals.label, journal.label) == ("Заявки", "Сделки", "Журнал")
    assert app.session_state.workspace_tab == "Заявки"
    assert not deals.children

    run_turn.return_value = AgentReply("Заявка №103 в работе.", records=_SEED, filter_status="В работе")
    app.chat_input[0].set_value("Покажи заявки в работе.").run()
    pending = _open_confirmation(app, run_turn, _change())
    history = list(app.session_state.messages)

    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert not app.exception
    assert app.get("tab")[1].dataframe
    assert app.chat_input[0].key == "deals_assignment"
    assert not any(button.label == "Подтвердить" for button in app.button)
    assert any(entry.label.startswith("Ожидает подтверждения") for entry in app.sidebar.expander)

    app.session_state.workspace_tab = "Заявки"
    app.run()
    assert _ids(app) == [103]
    assert app.session_state.messages == history
    assert len(app.chat_message) == len(history)
    assert app.session_state.pending_confirmation == pending
    assert app.button(key=f"confirm_{pending.operation_id}").label == "Подтвердить"
    assert app.chat_input[0].proto.disabled
    read.assert_awaited_once()
    assert run_turn.await_count == 2
    execute.assert_not_awaited()


@pytest.mark.parametrize("confirmed", [True, False])
def test_deals_keeps_plan_across_tabs_and_records_decision(dashboard, monkeypatch, confirmed):
    app, _, run_requests = dashboard
    deals = (Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный"),)
    plan = (DealChange(deals[0], ("Дней без контакта — 10",), HIGH_PRIORITY, None),)
    load = AsyncMock(return_value=DealsReply("Прочитано сделок — 1.", deals))
    event = ToolCall("read_range", {"sheet_name": "Сделки"}, ToolResult("success"), 0.01)
    prepare = AsyncMock(return_value=DealsReply("План подготовлен.", deals, plan, events=(event,)))
    write = ToolCall("write_cell", {"cell": "E2"}, ToolResult("success"), 0.02)
    saved = (replace(deals[0], priority=HIGH_PRIORITY),)
    execute = AsyncMock(return_value=DealsOutcome("Проверено.", False, (event, write, event), saved))
    monkeypatch.setattr(deals_agent, "load_deals", load)
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", prepare)
    monkeypatch.setattr(deals_confirmation, "apply_deals_plan", execute)
    app.run()
    app.session_state.workspace_tab = "Сделки"
    app.run()
    assignment = "Разбери открытые сделки."
    app.chat_input[0].set_value(assignment).run()

    assert not app.exception
    assert app.dataframe[0].value["Приоритет"].tolist() == ["Обычный"]
    assert app.dataframe[1].value["Приоритет"].tolist() == ["Обычный → Высокий"]
    assert app.dataframe[1].value["Следующий шаг"].tolist() == ["Позвонить клиенту"]
    operation_index = len(app.session_state.journal) - 1
    assert app.session_state.journal[operation_index].request == f"Сделки. {assignment}"
    assert app.session_state.journal[operation_index].status == "pending"
    assert [item.name for item in app.session_state.journal[operation_index].events] == ["read_range"]

    app.session_state.workspace_tab = "Заявки"
    app.run()
    assert _ids(app) == [101, 102, 103]
    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert len(app.dataframe) == 2
    pending = app.session_state.deals_pending
    execute.assert_not_awaited()
    prefix = "confirm" if confirmed else "cancel"
    app.button(key=f"{prefix}_deals_{pending.plan_id}").click().run()
    app.run()

    assert not app.exception and app.session_state.deals_pending is None
    assert len(app.session_state.journal) == operation_index + 1
    entry = app.session_state.journal[operation_index]
    if confirmed:
        assert app.dataframe[0].value["Приоритет"].tolist() == [HIGH_PRIORITY]
        assert entry.status == "completed"
        assert [item.name for item in entry.events] == ["read_range", "read_range", "write_cell", "read_range"]
        assert "подтверждён" in entry.decisions[-1]
        execute.assert_awaited_once()
        assert execute.await_args.args[1] == pending
        assert execute.await_args.kwargs == {"confirmed_id": pending.plan_id}
    else:
        assert app.dataframe[0].value["Приоритет"].tolist() == ["Обычный"]
        assert entry.status == "cancelled"
        assert [item.name for item in entry.events] == ["read_range"]
        assert "отклонён" in entry.decisions[-1]
        execute.assert_not_awaited()
    assert prepare.await_args.args[1] == assignment
    prepare.assert_awaited_once()
    load.assert_awaited_once()
    run_requests.assert_not_awaited()


def test_deals_stale_plan_gets_new_button_in_same_journal_entry(dashboard, monkeypatch):
    app, _, _ = dashboard
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный")
    change = DealChange(deal, ("Дней без контакта — 10",), HIGH_PRIORITY, None)
    updated = replace(deal, days_without_contact=11)
    replacement = replace(change, original=updated, reasons=("Дней без контакта — 11",))
    event = ToolCall("read_range", {"sheet_name": "Сделки"}, ToolResult("success"), 0.01)
    execute = AsyncMock(side_effect=[
        DealsOutcome("План устарел.", True, (event,), (updated,), (replacement,)),
        DealsOutcome("Проверено.", False, (), (replace(updated, priority=HIGH_PRIORITY),)),
    ])
    monkeypatch.setattr(deals_agent, "load_deals", AsyncMock(return_value=DealsReply("Загружено.", (deal,))))
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", AsyncMock(
        return_value=DealsReply("План подготовлен.", (deal,), (change,)),
    ))
    monkeypatch.setattr(deals_confirmation, "apply_deals_plan", execute)
    app.run()
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.chat_input[0].set_value("Подготовь план.").run()
    first = app.session_state.deals_pending
    app.button(key=f"confirm_deals_{first.plan_id}").click().run()

    second = app.session_state.deals_pending
    assert not app.exception
    assert second.plan_id != first.plan_id and second.journal_id == first.journal_id
    assert "11" in app.dataframe[1].value["Причина"].tolist()[0]
    assert not any(button.key == f"confirm_deals_{first.plan_id}" for button in app.button)
    assert app.session_state.journal[-1].status == "pending"
    assert "План устарел" in app.session_state.journal[-1].steps[-1].text
    execute.assert_awaited_once()
    app.button(key=f"confirm_deals_{second.plan_id}").click().run()

    assert app.session_state.deals_pending is None
    assert app.session_state.journal[-1].status == "completed"
    assert len(app.session_state.journal[-1].decisions) == 2
    assert execute.await_count == 2


def test_deals_reset_requires_confirmation_and_clears_pending_plan_after_success(dashboard, monkeypatch):
    app, _, _ = dashboard
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный")
    change = DealChange(deal, ("Дней без контакта — 10",), HIGH_PRIORITY, None)
    reset = AsyncMock(return_value=DealsOutcome("Учебные сделки восстановлены.", False, deals=(deal,)))
    monkeypatch.setattr(deals_reset, "reset_deals", reset)
    monkeypatch.setattr(deals_agent, "load_deals", AsyncMock(return_value=DealsReply("Загружено.", (deal,))))
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", AsyncMock(
        return_value=DealsReply("План подготовлен.", (deal,), (change,)),
    ))
    app.run()
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.chat_input[0].set_value("Подготовь план.").run()
    pending = app.session_state.deals_pending

    app.button(key="reset_deals").click().run()
    reset_id = app.session_state.deals_reset_id
    assert not any(button.key == f"confirm_deals_{pending.plan_id}" for button in app.button)
    reset.assert_not_awaited()
    app.button(key=f"cancel_reset_deals_{reset_id}").click().run()
    assert app.session_state.deals_pending == pending
    reset.assert_not_awaited()

    app.button(key="reset_deals").click().run()
    new_id = app.session_state.deals_reset_id
    assert new_id != reset_id
    app.button(key=f"confirm_reset_deals_{new_id}").click().run()
    app.run()

    assert not app.exception and app.session_state.deals_pending is None
    assert app.session_state.deals_reset_id is None
    entry = next(entry for entry in app.session_state.journal if entry.operation_id == pending.journal_id)
    assert entry.status == "cancelled" and "после восстановления" in entry.outcome
    assert app.session_state.journal[-1].status == "completed"
    assert reset.await_args.kwargs == {"confirmed": True}
    reset.assert_awaited_once()


def test_confirm_consumes_operation_and_updates_same_journal(dashboard, monkeypatch):
    app, read, run_turn = dashboard
    change = _change()
    records = _SEED | {4: (*change.original[:3], change.target_status)}
    write = ToolCall("write_cell", {}, ToolResult("success"), 0.02)
    execute = AsyncMock(return_value=ConfirmationOutcome("Статус заявки №103 изменён.", False, (write,), records))
    monkeypatch.setattr(confirmations, "confirm_status", execute)
    app.run()

    pending = _open_confirmation(app, run_turn, change)
    assert "№103" in app.chat_message[1].text[0].value
    assert app.session_state.journal[pending.journal_index].status == "pending"
    execute.assert_not_awaited()
    app.button(key=f"confirm_{pending.operation_id}").click().run()
    app.run()

    assert not app.exception and app.session_state.pending_confirmation is None
    assert pending.operation_id in app.session_state.completed_operation_ids
    assert app.dataframe[0].value["Статус"].tolist()[-1] == "Закрыт"
    entry = app.session_state.journal[pending.journal_index]
    assert entry.status == "completed"
    assert [event.name for event in entry.events] == ["read_range", "write_cell"]
    assert "Статус заявки №103 изменён." in entry.outcome
    execute.assert_awaited_once()
    assert run_turn.await_count == read.await_count == 1


def test_cancel_does_not_run_confirmation(dashboard, monkeypatch):
    app, _, run_turn = dashboard
    execute = AsyncMock()
    monkeypatch.setattr(confirmations, "confirm_status", execute)
    app.run()
    pending = _open_confirmation(app, run_turn, _change())

    app.button(key=f"cancel_{pending.operation_id}").click().run()

    assert not app.exception and app.session_state.pending_confirmation is None
    assert app.dataframe[0].value["Статус"].tolist()[-1] == "В работе"
    assert "отменена" in app.chat_message[-1].text[0].value
    assert app.session_state.journal[pending.journal_index].status == "cancelled"
    assert len(app.session_state.journal[pending.journal_index].events) == 1
    execute.assert_not_awaited()


def test_stale_confirmation_requires_new_click(dashboard, monkeypatch):
    app, _, run_turn = dashboard
    replacement = _change((103, "Мария Соколова", "Новое описание", "В работе"))
    execute = AsyncMock(side_effect=[
        ConfirmationOutcome("Данные заявки изменились.", True, (), replacement=replacement),
        ConfirmationOutcome("Статус заявки №103 изменён.", False, ()),
    ])
    monkeypatch.setattr(confirmations, "confirm_status", execute)
    app.run()
    first = _open_confirmation(app, run_turn, _change())
    app.button(key=f"confirm_{first.operation_id}").click().run()

    second = app.session_state.pending_confirmation
    assert second.operation_id != first.operation_id
    assert second.journal_index == first.journal_index
    assert app.session_state.journal[second.journal_index].status == "pending"
    assert "Новое описание" in app.chat_message[-1].text[0].value
    execute.assert_awaited_once()
    app.button(key=f"confirm_{second.operation_id}").click().run()
    assert execute.await_count == 2


def test_followup_passes_verified_id_and_visible_messages(dashboard):
    app, _, run_turn = dashboard
    app.run()
    run_turn.return_value = AgentReply("Заявка №104 добавлена.", request_id=104)
    app.chat_input[0].set_value("Добавь заявку Анны. Ноутбук тормозит.").run()
    run_turn.return_value = AgentReply("Укажите новый статус.")

    app.chat_input[0].set_value("Измени её статус.").run()

    assert run_turn.await_args.kwargs["last_request_id"] == 104
    assert run_turn.await_args.kwargs["history"] == [
        ("user", "Добавь заявку Анны. Ноутбук тормозит."),
        ("assistant", "Заявка №104 добавлена."),
    ]


def test_sidebar_displays_actual_calls_and_distinguishes_denials(dashboard):
    app, _, run_turn = dashboard
    app.run()
    events = (
        DeniedCall("delete_sheet", "Инструмент запрещён."),
        ToolCall("read_cell", {"cell": "D2"}, ToolResult("success", {"value": "Новый"}), 0.012),
    )
    run_turn.return_value = AgentReply("Новый", events=events)
    app.chat_input[0].set_value("Какой статус у №101?").run()

    assert not app.exception
    assert app.sidebar.subheader[0].value == "Журнал MCP"
    entry = app.sidebar.expander[0]
    texts = [element.value for element in entry.text]
    assert texts[0] == "Какой статус у №101?"
    assert "delete_sheet · отклонён контроллером" in texts
    assert "read_cell · успех · 12 мс" in texts
    payload, = entry.get("json")
    assert json.loads(payload.proto.body) == {
        "Аргументы": {"cell": "D2"},
        "Ответ MCP": {"value": "Новый"},
    }


def test_sidebar_conceals_credentials_and_ignores_fabricated_mcp_text(dashboard):
    app, _, run_turn = dashboard
    app.run()
    events = (
        ToolCall(
            "read_cell", {"cell": "A1"},
            ToolResult("tool_error", {"message": "test-key", "Authorization": "another-secret"}), 0.012,
        ),
    )
    run_turn.return_value = AgentReply("Дополнительно вызван delete_sheet.", events=events)
    app.chat_input[0].set_value("Покажи ячейку.").run()

    assert not app.exception
    entry = app.sidebar.expander[0]
    assert all("delete_sheet" not in element.value for element in entry.text)
    assert "read_cell · ошибка инструмента · 12 мс" in [element.value for element in entry.text]
    payload, = entry.get("json")
    assert json.loads(payload.proto.body)["Ответ MCP"] == {
        "message": "[скрыто]",
        "Authorization": "[скрыто]",
    }
    assert "test-key" not in repr(app.session_state.journal[-1])


def test_sidebar_preserves_earlier_journal_entries_on_rerun(dashboard):
    app, read, _ = dashboard
    app.run()
    events = app.session_state.journal[0].events
    app.session_state.journal = [("Запрос из открытой сессии", events)]

    app.run()

    assert not app.exception and read.await_count == 1
    assert app.session_state.journal[0].status == "recorded"
    assert app.session_state.journal[0].events == events
    assert "Запрос из открытой сессии" in app.sidebar.expander[0].text[0].value


def test_journal_shows_tools_plan_decision_and_verification_in_order(dashboard, monkeypatch):
    app, read_requests, _ = dashboard
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный")
    plan = (DealChange(deal, ("Дней без контакта — 10",), HIGH_PRIORITY, None),)
    read = ToolCall("read_range", {"range_ref": "A1:E1002"}, ToolResult("success"), 0.01)
    write = ToolCall("write_cell", {"cell": "E2", "value": HIGH_PRIORITY}, ToolResult("success"), 0.02)
    prepare = AsyncMock(return_value=DealsReply("План подготовлен.", (deal,), plan, events=(read,), model_calls=2))
    apply = AsyncMock(return_value=DealsOutcome("Проверено.", False, (read, write, read), (deal,)))
    load = AsyncMock(return_value=DealsReply("Таблица прочитана.", (deal,)))
    monkeypatch.setattr(deals_agent, "load_deals", load)
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", prepare)
    monkeypatch.setattr(deals_confirmation, "apply_deals_plan", apply)
    app.run()
    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert app.number_input(key="deals_model_limit_input").value == 10
    app.number_input(key="deals_model_limit_input").set_value(7).run()
    app.chat_input[0].set_value("Разбери открытые сделки.").run()
    pending = app.session_state.deals_pending
    app.session_state.workspace_tab = "Журнал"
    app.run()
    assert not app.exception
    assert "Ожидает подтверждения" in app.selectbox(key="journal_operation").options[0]
    assert app.dataframe[0].value["Приоритет"].tolist() == ["Обычный → Высокий"]
    apply.assert_not_awaited()

    app.session_state.workspace_tab = "Сделки"
    app.run()
    assert app.number_input(key="deals_model_limit_input").value == 7
    app.number_input(key="deals_model_limit_input").set_value(8).run()
    app.button(key=f"confirm_deals_{pending.plan_id}").click().run()
    app.session_state.workspace_tab = "Журнал"
    app.run()
    assert not app.exception
    journal = app.get("tab")[2]
    assert "Обращения к модели — 2/7 · Вызовы MCP — 4" in [caption.value for caption in journal.caption]
    timeline = [
        element.label if element.type == "expander" else element.value
        for element in journal if element.type in ("expander", "text")
    ]
    expected = [
        "Модель обрабатывает", "read\\_range", "Показан план", "Снимок плана", "подтверждён",
        "read\\_range", "write\\_cell", "Приложение проверяет", "read\\_range", "Проверено.",
    ]
    position = 0
    for item in timeline:
        if position < len(expected) and expected[position] in item:
            position += 1
    assert position == len(expected), timeline
    saved_arguments = json.loads(journal.expander[3].get("json")[0].proto.body)["Аргументы"]
    assert saved_arguments == {"cell": "E2", "value": HIGH_PRIORITY}

    app.radio(key="journal_section").set_value("Заявки").run()
    assert app.selectbox(key="journal_operation").options == ["Заявки · Завершено · Обновление таблицы"]
    app.radio(key="journal_section").set_value("Сделки").run()
    assert all(option.startswith("Сделки") for option in app.selectbox(key="journal_operation").options)
    read_requests.assert_awaited_once()
    load.assert_awaited_once()
    prepare.assert_awaited_once()
    assert prepare.await_args.args[0].deals_max_model_calls == 7
    apply.assert_awaited_once()


def test_journal_can_read_entries_from_before_decisions_and_sections(dashboard):
    app, _, _ = dashboard
    app.run()
    old_event = SimpleNamespace(name="read_range", arguments={}, result=ToolResult("success"), duration_seconds=0.01)
    old = SimpleNamespace(request="Сделки. Старая запись", status="completed", events=(old_event,), outcome="Сохранено.")
    app.session_state.journal = [old]
    app.session_state.workspace_tab = "Журнал"
    app.run()
    assert not app.exception
    assert "Старая запись" in app.selectbox(key="journal_operation").options[0]
    assert any("Обращения к модели — нет данных · Вызовы MCP — 1" == caption.value for caption in app.caption)


def test_clear_journal_requires_confirmation_and_preserves_both_pending_actions(dashboard, monkeypatch):
    app, read_requests, run_requests = dashboard
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный")
    change = DealChange(deal, ("Дней без контакта — 10",), HIGH_PRIORITY, None)
    load = AsyncMock(return_value=DealsReply("Таблица прочитана.", (deal,)))
    prepare = AsyncMock(return_value=DealsReply("План подготовлен.", (deal,), (change,)))
    confirm_deal = AsyncMock(return_value=DealsOutcome("Сделка проверена.", False, deals=(deal,)))
    confirm_request = AsyncMock(return_value=ConfirmationOutcome("Статус изменён.", False, (), _SEED))
    monkeypatch.setattr(deals_agent, "load_deals", load)
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", prepare)
    monkeypatch.setattr(deals_confirmation, "apply_deals_plan", confirm_deal)
    monkeypatch.setattr(confirmations, "confirm_status", confirm_request)

    app.run()
    request = _open_confirmation(app, run_requests, _change())
    assert request.journal_index == 1
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.chat_input[0].set_value("Подготовь план.").run()
    deals = app.session_state.deals_pending
    original = list(app.session_state.journal)
    app.session_state.workspace_tab = "Журнал"
    app.run()
    app.radio(key="journal_section").set_value("Сделки").run()
    app.button(key="clear_journal").click().run()
    assert "во всех разделах" in app.warning[0].value
    assert app.session_state.journal == original

    app.button(key="cancel_clear_journal").click().run()
    assert app.session_state.journal == original
    assert not app.warning
    app.button(key="clear_journal").click().run()
    app.button(key="confirm_clear_journal").click().run()

    assert not app.exception
    assert app.session_state.journal == [original[1], original[3]]
    assert app.session_state.pending_confirmation == replace(request, journal_index=0)
    assert app.session_state.deals_pending == deals
    assert "Удалено записей — 2" in app.success[0].value
    assert app.button(key="clear_journal").proto.disabled
    confirm_request.assert_not_awaited()
    confirm_deal.assert_not_awaited()
    read_requests.assert_awaited_once()
    load.assert_awaited_once()

    app.session_state.workspace_tab = "Заявки"
    app.run()
    app.button(key=f"confirm_{request.operation_id}").click().run()
    assert app.session_state.journal[0].status == "completed"
    assert app.session_state.journal[1].status == "pending"
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.button(key=f"confirm_deals_{deals.plan_id}").click().run()
    assert not app.exception
    assert [entry.status for entry in app.session_state.journal] == ["completed", "completed"]
    confirm_request.assert_awaited_once()
    confirm_deal.assert_awaited_once()


def test_schedule_waits_for_manual_plan_and_uses_normal_confirmation(dashboard, monkeypatch):
    app, _, _ = dashboard
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный")
    change = DealChange(deal, ("Дней без контакта — 10",), HIGH_PRIORITY, None)
    event = ToolCall("read_range", {"sheet_name": "Сделки"}, ToolResult("success"), 0.01)
    reply = DealsReply("План подготовлен.", (deal,), (change,), events=(event,), model_calls=2)
    scheduled, finished = Event(), Event()
    schedule = deals_schedule.DealsScheduler.schedule

    def schedule_soon(scheduler, settings, due):
        assert due.tzinfo == deals_schedule.SCHEDULE_ZONE
        schedule(scheduler, settings, datetime.now(timezone.utc) + timedelta(milliseconds=100))
        scheduled.set()

    async def analyze(*_):
        finished.set()
        return reply

    background = AsyncMock(side_effect=analyze)
    apply = AsyncMock(return_value=DealsOutcome("Проверено.", False, (), (deal,)))
    monkeypatch.setattr(deals_schedule.DealsScheduler, "schedule", schedule_soon)
    monkeypatch.setattr(deals_schedule, "prepare_deals_plan", background)
    monkeypatch.setattr(deals_agent, "load_deals", AsyncMock(return_value=DealsReply("Сделки прочитаны.", (deal,))))
    monkeypatch.setattr(deals_agent, "prepare_deals_plan", AsyncMock(return_value=reply))
    monkeypatch.setattr(deals_confirmation, "apply_deals_plan", apply)

    app.run()
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.chat_input[0].set_value("Подготовь ручной план.").run()
    manual = app.session_state.deals_pending
    app.number_input(key="deals_model_limit_input").set_value(3).run()
    next(button for button in app.button if button.label == "Запланировать анализ").click().run()
    assert not app.exception and scheduled.is_set()
    assert app.session_state.deals_schedule_snapshot.status == "waiting"
    assert app.session_state.deals_schedule_snapshot.entry.model_call_limit == 3
    app.number_input(key="deals_model_limit_input").set_value(6).run()
    background.assert_not_awaited()

    app.session_state.workspace_tab = "Журнал"
    app.run()
    assert any("0/3" in caption.value for caption in app.caption)
    app.button(key="clear_journal").click().run()
    app.button(key="confirm_clear_journal").click().run()
    assert [entry.status for entry in app.session_state.journal] == ["pending", "waiting"]
    app.session_state.workspace_tab = "Сделки"
    app.run()
    app.button(key=f"cancel_deals_{manual.plan_id}").click().run()
    assert finished.wait(5)
    deadline = monotonic() + 5
    while app.session_state.deals_scheduler.snapshot()[0].status == "running" and monotonic() < deadline:
        sleep(0.01)
    app.run()

    pending = app.session_state.deals_pending
    assert not app.exception and pending.plan_id != manual.plan_id
    run = app.session_state.deals_schedule_snapshot
    assert run.status == "pending" and run.id == pending.journal_id
    assert run.entry.events == (event,)
    apply.assert_not_awaited()
    app.button(key=f"confirm_deals_{pending.plan_id}").click().run()
    assert app.session_state.deals_schedule_snapshot.status == "completed"
    entry = next(entry for entry in app.session_state.journal if entry.operation_id == run.id)
    assert entry.status == "completed" and "подтверждён" in entry.decisions[0]
    assert (entry.model_calls, entry.model_call_limit) == (2, 3)
    background.assert_awaited_once()
    assert background.await_args.args[0].deals_max_model_calls == 3
    apply.assert_awaited_once()
