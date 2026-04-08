from __future__ import annotations

from collections import defaultdict

from .environment import SupportOpsEnv
from .models import Ticket


def _tickets_for(env: SupportOpsEnv, difficulty: str) -> list[Ticket]:
    return [ticket for ticket in env.tickets if ticket.difficulty == difficulty]


def _logs_by_ticket(env: SupportOpsEnv) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for entry in env.action_log:
        grouped[entry["ticket_id"]].append(entry)
    return grouped


def _response_keyword_score(ticket: Ticket) -> float:
    response = (ticket.response or "").strip().lower()
    if not response:
        return 0.0
    if not ticket.expected_keywords:
        return 1.0 if len(response) >= 20 else 0.0

    hits = sum(1 for keyword in ticket.expected_keywords if keyword.lower() in response)
    return round(hits / len(ticket.expected_keywords), 3)


def grade_easy(env: SupportOpsEnv) -> float:
    tickets = _tickets_for(env, "easy")
    if not tickets:
        return 0.0

    correct = sum(1 for ticket in tickets if ticket.category == ticket.true_category)
    return round(correct / len(tickets), 3)


def grade_medium(env: SupportOpsEnv) -> float:
    tickets = _tickets_for(env, "medium")
    if not tickets:
        return 0.0

    total = 0.0
    for ticket in tickets:
        checks = [
            ticket.category == ticket.true_category,
            ticket.priority == ticket.true_priority,
            ticket.assigned_to == ticket.true_team,
        ]
        total += sum(checks) / len(checks)
    return round(total / len(tickets), 3)


def grade_hard(env: SupportOpsEnv) -> float:
    tickets = _tickets_for(env, "hard")
    if not tickets:
        return 0.0

    logs_by_ticket = _logs_by_ticket(env)
    total = 0.0
    for ticket in tickets:
        ticket_logs = logs_by_ticket.get(ticket.id, [])
        invalid_actions = sum(1 for entry in ticket_logs if not entry["action_valid"])
        sla_breaches = sum(1 for entry in ticket_logs if entry["sla_breached"])
        response_score = _response_keyword_score(ticket)

        weighted_score = 0.0
        weighted_score += 0.25 if ticket.category == ticket.true_category else 0.0
        weighted_score += 0.20 if ticket.priority == ticket.true_priority else 0.0
        weighted_score += 0.20 if ticket.assigned_to == ticket.true_team else 0.0
        weighted_score += 0.15 * response_score
        weighted_score += 0.10 if ticket.resolved else 0.0
        weighted_score += 0.05 if invalid_actions == 0 else 0.0
        weighted_score += 0.05 if sla_breaches == 0 else 0.0
        total += weighted_score
    return round(total / len(tickets), 3)
