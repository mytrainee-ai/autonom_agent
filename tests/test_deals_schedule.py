from datetime import datetime, timedelta, timezone
from threading import Event
from time import monotonic, sleep
from unittest.mock import AsyncMock

import pytest

from agent.deals_agent import DealsReply
from config.settings import Settings
from mcp_client.client import ToolCall, ToolResult
from services import deals_schedule
from services.deals_confirmation import PendingDealsPlan
from services.deals_schedule import ASSIGNMENT, DealsScheduler, PendingActivity
from services.deals_service import Deal, plan_for_deals
from services.operation_log import JournalEntry


@pytest.fixture
def settings(tmp_path):
    return Settings(
        tmp_path / "requests.xlsx", "Заявки", tmp_path / "python.exe", 10, 15, 30,
        "test-key", "https://example.invalid/v1", "test-model",
    )


def wait_for_run(scheduler, status):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        run, _, _ = scheduler.snapshot()
        if run is not None and run.status == status:
            return run
        sleep(0.01)
    pytest.fail(f"Запуск не перешёл в состояние {status}.")


def test_timer_runs_once_without_streamlit_and_prepares_read_only_plan(settings, monkeypatch):
    started, release = Event(), Event()
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить", "Обычный")
    read = ToolCall("read_range", {"sheet_name": "Сделки"}, ToolResult("success"), 0.01)

    async def analyze(*_):
        started.set()
        assert release.wait(5)
        return DealsReply("План подготовлен.", (deal,), plan_for_deals((deal,)), events=(read,), model_calls=2)

    mocked = AsyncMock(side_effect=analyze)
    monkeypatch.setattr(deals_schedule, "prepare_deals_plan", mocked)
    scheduler = DealsScheduler()
    due = datetime.now(timezone.utc) + timedelta(milliseconds=120)
    scheduler.schedule(settings, due)
    assert scheduler.snapshot()[0].status == "waiting"
    try:
        assert started.wait(5)
        running = wait_for_run(scheduler, "running")
        assert running.started >= due
        assert running.plan is None
    finally:
        release.set()

    prepared = wait_for_run(scheduler, "pending")
    assert prepared.plan.journal_id == running.id == prepared.entry.operation_id
    assert [item.name for item in prepared.entry.events] == ["read_range"]
    assert prepared.entry.model_calls == 2
    assert not scheduler.begin()
    assert not scheduler.begin(plan_id="wrong")
    mocked.assert_awaited_once_with(settings, ASSIGNMENT)


def test_due_run_waits_for_pending_manual_plan(settings, monkeypatch):
    mocked = AsyncMock(return_value=DealsReply("Изменения не требуются.", ()))
    monkeypatch.setattr(deals_schedule, "prepare_deals_plan", mocked)
    scheduler = DealsScheduler()
    deal = Deal(2, "Альфа", "Открыта", 10, "Позвонить", "Обычный")
    plan = PendingDealsPlan.create(settings.excel_file_path, plan_for_deals((deal,)))
    assert scheduler.begin()
    scheduler.finish(manual=PendingActivity(
        plan, JournalEntry.start("Ручной анализ", (), "pending", "", api_key=""), DealsReply("План.", (deal,)),
    ))
    due = datetime.now(timezone.utc) + timedelta(milliseconds=50)
    scheduler.schedule(settings, due)
    while datetime.now(timezone.utc) <= due:
        sleep(0.01)
    assert scheduler.snapshot()[0].status == "waiting"
    mocked.assert_not_awaited()
    assert scheduler.begin(plan_id=plan.plan_id)
    scheduler.finish()

    assert wait_for_run(scheduler, "completed").plan is None
    mocked.assert_awaited_once()


def test_invalid_time_and_background_error(settings, monkeypatch):
    mocked = AsyncMock(return_value=DealsReply("Ошибка чтения.", error=True))
    monkeypatch.setattr(deals_schedule, "prepare_deals_plan", mocked)
    scheduler = DealsScheduler()
    with pytest.raises(ValueError, match="будущем"):
        scheduler.schedule(settings, datetime.now(timezone.utc) - timedelta(seconds=1))
    assert scheduler.begin()
    due = datetime.now(timezone.utc) + timedelta(milliseconds=50)
    scheduler.schedule(settings, due)
    with pytest.raises(ValueError, match="текущего запуска"):
        scheduler.schedule(settings, due + timedelta(minutes=1))
    scheduler.finish()
    run = wait_for_run(scheduler, "error")
    assert run.entry.outcome == "Ошибка чтения."
    assert run.plan is None
    mocked.assert_awaited_once()
