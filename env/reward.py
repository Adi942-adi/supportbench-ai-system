from __future__ import annotations

from .models import Action, Reward, Ticket


def _reason_from_breakdown(breakdown: dict[str, float]) -> str:
    if not breakdown:
        return "neutral step"

    top_reason = max(breakdown.items(), key=lambda item: abs(item[1]))[0]
    return top_reason.replace("_", " ")


def compute_reward(
    ticket: Ticket,
    action: Action,
    *,
    action_valid: bool,
    expected_action: str | None,
    invalid_reason: str | None,
    idle_loop: bool,
    sla_breached: bool,
) -> Reward:
    breakdown: dict[str, float] = {}

    if not action_valid:
        if invalid_reason == "invalid_value":
            breakdown["invalid_value"] = -0.15
        elif action.action_type == "resolve" and expected_action != "resolve":
            breakdown["early_resolve"] = -0.3
        else:
            breakdown["wrong_sequence"] = -0.1
        if idle_loop:
            breakdown["idle_loop"] = -0.2
    elif action.action_type == "classify":
        if ticket.category == ticket.true_category:
            breakdown["classification"] = 0.2
        else:
            breakdown["classification_error"] = -0.05
    elif action.action_type == "prioritize":
        if ticket.priority == ticket.true_priority:
            breakdown["priority"] = 0.2
        else:
            breakdown["priority_error"] = -0.05
    elif action.action_type == "assign":
        if ticket.assigned_to == ticket.true_team:
            breakdown["routing"] = 0.2
        else:
            breakdown["routing_error"] = -0.05
    elif action.action_type == "respond":
        response = (ticket.response or "").strip().lower()
        if len(response) >= 20:
            breakdown["response_quality"] = 0.12
        else:
            breakdown["response_quality"] = -0.05

        if not ticket.expected_keywords:
            breakdown["response_relevance"] = 0.08 if response else -0.05
        else:
            keyword_hits = sum(1 for keyword in ticket.expected_keywords if keyword.lower() in response)
            coverage = keyword_hits / len(ticket.expected_keywords)
            breakdown["response_relevance"] = round((coverage * 0.08) - (0.02 if keyword_hits == 0 else 0.0), 3)
    elif action.action_type == "resolve":
        ready_to_resolve = all(
            [
                ticket.category,
                ticket.priority,
                ticket.assigned_to,
                ticket.response,
                ticket.resolved,
            ]
        )
        breakdown["resolution"] = 0.2 if ready_to_resolve else -0.3

    if sla_breached:
        breakdown["sla_breach"] = breakdown.get("sla_breach", 0.0) - 0.05

    total = round(sum(breakdown.values()), 3)
    total = max(-1.0, min(1.0, total))

    return Reward(value=total, reason=_reason_from_breakdown(breakdown), breakdown=breakdown)
