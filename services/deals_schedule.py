"""Разовый анализ сделок в процессе приложения и координация подтверждений."""

import asyncio
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from threading import Lock, Timer
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from agent.deals_agent import DealsReply, prepare_deals_plan
from config.settings import Settings
from services.deals_confirmation import PendingDealsPlan
from services.deals_service import DealChange
from services.operation_log import JournalEntry, JournalStep


SCHEDULE_ZONE = ZoneInfo("Asia/Yekaterinburg")
ASSIGNMENT = "Проверь открытые сделки по заданным правилам и подготовь план изменений."
_LOG = logging.getLogger(__name__)


def schedule_time(when: datetime) -> str:
    return when.astimezone(SCHEDULE_ZONE).strftime("%d.%m.%Y %H:%M:%S")


def plan_row(change: DealChange) -> dict[str, str | int]:
    deal = change.original
    step = deal.next_step if (deal.next_step or "").strip() else "Пусто"
    return {
        "Строка Excel": deal.row,
        "Сделка": deal.name,
        "Причина": ", ".join(change.reasons),
        "Приоритет": f"{deal.priority} → {change.priority}" if change.priority else deal.priority,
        "Следующий шаг": f"{step} → {change.next_step}" if change.next_step else step,
    }


def plan_step(position: int, pending: PendingDealsPlan, *, replacement: bool = False) -> JournalStep:
    title = "План устарел. Показан обновлённый план" if replacement else "Показан план"
    count = sum(int(change.priority is not None) + int(change.next_step is not None) for change in pending.changes)
    return JournalStep(
        position, f"{title} {pending.plan_id[:8]}. Сделок — {len(pending.changes)}, ячеек — {count}.",
        tuple(plan_row(change) for change in pending.changes),
    )


@dataclass(frozen=True)
class PendingActivity:
    plan: PendingDealsPlan
    entry: JournalEntry
    reply: DealsReply


@dataclass(frozen=True)
class ScheduledRun:
    id: str
    due: datetime
    status: Literal["waiting", "running", "pending", "completed", "error"]
    entry: JournalEntry
    started: datetime | None = None
    reply: DealsReply | None = None
    plan: PendingDealsPlan | None = None


class DealsScheduler:
    def __init__(self) -> None:
        self._lock = Lock()
        self._timer: Timer | None = None
        self._settings: Settings | None = None
        self._run: ScheduledRun | None = None
        self._manual: PendingActivity | None = None
        self._busy = False

    def snapshot(self) -> tuple[ScheduledRun | None, PendingActivity | None, bool]:
        with self._lock:
            return self._run, self._manual, self._busy

    def schedule(self, settings: Settings, due: datetime) -> None:
        if due.utcoffset() is None or due <= datetime.now(timezone.utc):
            raise ValueError("Выберите дату и время в будущем.")
        with self._lock:
            if self._run is not None and self._run.status in {"waiting", "running", "pending"}:
                raise ValueError("Дождитесь завершения текущего запуска.")
            run_id = uuid4().hex
            self._settings = settings
            self._run = ScheduledRun(run_id, due, "waiting", JournalEntry.start(
                f"Сделки. По расписанию: {ASSIGNMENT}", (), "waiting", "Ожидается запуск.",
                api_key=settings.openai_api_key, operation_id=run_id, section="Сделки", model_calls=0,
                steps=(JournalStep(0, f"Назначено на {schedule_time(due)} ({SCHEDULE_ZONE.key})."),),
                model_call_limit=settings.deals_max_model_calls,
            ))
            self._arm()

    def _arm(self) -> None:
        run = self._run
        if (
            run is None or run.status != "waiting" or self._timer is not None
            or self._manual is not None or self._busy
        ):
            return
        delay = max(0, (run.due.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds())
        self._timer = Timer(min(delay, 86400), self._launch, args=(run.id,))
        self._timer.daemon = True
        self._timer.start()

    def _launch(self, run_id: str) -> None:
        with self._lock:
            self._timer = None
            run = self._run
            settings = self._settings
            if run is None or run.id != run_id or run.status != "waiting" or settings is None:
                return
            if self._manual is not None or self._busy:
                return
            started = datetime.now(timezone.utc)
            if started < run.due:
                self._arm()
                return
            self._busy = True
            entry = run.entry.update(
                "running", "Анализ выполняется.", api_key=settings.openai_api_key,
                steps=(JournalStep(0, f"Анализ начат в {schedule_time(started)}."),),
            )
            self._run = replace(run, started=started, status="running", entry=replace(entry, model_calls=None))

        try:
            reply = asyncio.run(prepare_deals_plan(settings, ASSIGNMENT))
        except Exception:
            _LOG.error("Необработанная ошибка запланированного анализа сделок.")
            reply = DealsReply("Не удалось выполнить запланированный анализ.", error=True)
            model_calls = None
        else:
            model_calls = reply.model_calls
        with self._lock:
            run = self._run
            assert run is not None
            plan = None
            if reply.plan and not reply.error:
                plan = PendingDealsPlan.create(settings.excel_file_path, reply.plan, journal_id=run.id)
            status = "error" if reply.error else "pending" if plan else "completed"
            entry = run.entry.update(
                status, reply.text, api_key=settings.openai_api_key, events=reply.events,
                steps=(plan_step(len(reply.events), plan),) if plan else (),
            )
            self._run = replace(
                run, status=status, reply=reply, plan=plan, entry=replace(entry, model_calls=model_calls),
            )
            self._busy = False
            self._settings = None

    def begin(self, *, plan_id: str | None = None, reset: bool = False) -> bool:
        with self._lock:
            current = self._manual.plan if self._manual is not None else self._run.plan if self._run else None
            if self._busy or (not reset and (current.plan_id if current else None) != plan_id):
                return False
            self._busy = True
            return True

    def finish(
        self, *, manual: PendingActivity | None = None,
        journal: JournalEntry | None = None, reply: DealsReply | None = None,
        plan: PendingDealsPlan | None = None,
    ) -> None:
        with self._lock:
            self._manual = manual
            if journal is not None and self._run is not None and journal.operation_id == self._run.id:
                status = "pending" if plan else "error" if journal.status == "error" else "completed"
                self._run = replace(self._run, entry=journal, status=status, reply=reply, plan=plan)
            self._busy = False
            self._arm()


@cache
def scheduler_for(workbook: Path) -> DealsScheduler:
    return DealsScheduler()
