from __future__ import annotations

from datetime import datetime


class ReminderAgent:
    def build_reminders(self, renewal_date: str | None) -> list[str]:
        reminders = []
        if not renewal_date:
            return ["Renewal date was not clearly extracted from the uploaded policy."]
        reminders.append(f"Policy renewal detected: {renewal_date}")
        reminders.append("Set reminders at 30 days, 14 days, and 7 days before renewal.")
        reminders.append("Review premium, exclusions, and deductible before renewal.")
        return reminders
