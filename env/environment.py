from __future__ import annotations

from typing import Iterable

from .models import (
    Action,
    Observation,
    Ticket,
    VALID_CATEGORIES,
    VALID_PRIORITIES,
    VALID_TEAMS,
)
from .reward import compute_reward


class SupportOpsEnv:
    def __init__(
        self,
        tickets: Iterable[Ticket | dict],
        *,
        max_steps_per_ticket: int = 8,
        minute_cost: int = 10,
    ) -> None:
        self._source_tickets = [Ticket.model_validate(ticket) for ticket in tickets]
        self.max_steps_per_ticket = max_steps_per_ticket
        self.minute_cost = minute_cost
        self.reset()

    def reset(self) -> Observation | None:
        self.tickets = [ticket.model_copy(deep=True) for ticket in self._source_tickets]
        self.index = 0
        self.history: list[str] = []
        self.action_log: list[dict] = []
        self.total_reward = 0.0
        return self.state()

    def _current_ticket(self) -> Ticket:
        return self.tickets[self.index]

    def _expected_action(self, ticket: Ticket) -> str | None:
        available = self._available_actions(ticket)
        if "resolve" in available:
            return "resolve"
        if "respond" in available:
            return "respond"
        if "assign" in available:
            return "assign"
        if "prioritize" in available:
            return "prioritize"
        if "classify" in available:
            return "classify"
        return None

    def _available_actions(self, ticket: Ticket) -> list[str]:
        if ticket.resolved:
            return []

        actions: list[str] = []
        if not ticket.category:
            actions.append("classify")
        if not ticket.priority:
            actions.append("prioritize")
        if not ticket.assigned_to:
            actions.append("assign")
        if ticket.category and ticket.assigned_to and not ticket.response:
            actions.append("respond")
        if ticket.category and ticket.priority and ticket.assigned_to and ticket.response:
            actions.append("resolve")
        return actions

    def _validation_hints(self) -> dict[str, list[str]]:
        return {
            "classify": list(VALID_CATEGORIES),
            "prioritize": list(VALID_PRIORITIES),
            "assign": list(VALID_TEAMS),
        }

    def _normalize_value(self, action: Action) -> str | None:
        return action.value.strip().lower() if isinstance(action.value, str) else action.value

    def state(self) -> Observation | None:
        if self.index >= len(self.tickets):
            return None

        ticket = self._current_ticket()
        return Observation(
            current_ticket=ticket.model_copy(deep=True),
            remaining_tickets=max(len(self.tickets) - self.index - 1, 0),
            history=self.history[-12:],
            available_actions=self._available_actions(ticket),
            validation_hints=self._validation_hints(),
        )

    def _apply_action(self, ticket: Ticket, action: Action) -> None:
        value = self._normalize_value(action)
        if action.action_type == "classify":
            ticket.category = value
        elif action.action_type == "prioritize":
            ticket.priority = value
        elif action.action_type == "assign":
            ticket.assigned_to = value
        elif action.action_type == "respond":
            ticket.response = action.value.strip() if isinstance(action.value, str) else action.value
        elif action.action_type == "resolve":
            ticket.resolved = True

    def _validate_action(self, ticket: Ticket, action: Action) -> tuple[bool, str | None]:
        available_actions = self._available_actions(ticket)
        if action.action_type not in available_actions:
            return False, "invalid_sequence"

        value = self._normalize_value(action)
        if action.action_type == "classify" and value not in VALID_CATEGORIES:
            return False, "invalid_value"
        if action.action_type == "prioritize" and value not in VALID_PRIORITIES:
            return False, "invalid_value"
        if action.action_type == "assign" and value not in VALID_TEAMS:
            return False, "invalid_value"
        if action.action_type == "respond":
            if not isinstance(action.value, str) or len(action.value.strip()) < 10:
                return False, "invalid_value"

        return True, None

    def _update_satisfaction(self, ticket: Ticket, *, reward_value: float, action_valid: bool, sla_breached: bool) -> None:
        delta = 0.04 if reward_value > 0 else -0.08
        if not action_valid:
            delta -= 0.05
        if sla_breached:
            delta -= 0.08
        if ticket.resolved and reward_value > 0:
            delta += 0.08
        ticket.satisfaction = round(min(1.0, max(0.0, ticket.satisfaction + delta)), 3)

    def step(self, action: Action):
        if self.index >= len(self.tickets):
            raise RuntimeError("Episode already completed. Call reset() to start a new run.")

        ticket = self._current_ticket()
        expected_action = self._expected_action(ticket)
        idle_loop = bool(
            self.action_log
            and self.action_log[-1]["ticket_id"] == ticket.id
            and self.action_log[-1]["action"]["action_type"] == action.action_type
            and self.action_log[-1]["action"].get("value") == action.value
        )

        action_valid, invalid_reason = self._validate_action(ticket, action)
        ticket.steps_taken += 1
        if action_valid:
            self._apply_action(ticket, action)

        ticket.elapsed_minutes += self.minute_cost
        sla_breached = ticket.elapsed_minutes > ticket.sla_minutes
        reward = compute_reward(
            ticket,
            action,
            action_valid=action_valid,
            expected_action=expected_action,
            invalid_reason=invalid_reason,
            idle_loop=idle_loop,
            sla_breached=sla_breached,
        )
        self.total_reward = round(self.total_reward + reward.value, 3)
        self._update_satisfaction(ticket, reward_value=reward.value, action_valid=action_valid, sla_breached=sla_breached)

        history_entry = f"ticket:{ticket.id} | {action.action_type}:{action.value}"
        self.history.append(history_entry)

        done_ticket = ticket.resolved or ticket.steps_taken >= self.max_steps_per_ticket
        if ticket.steps_taken >= self.max_steps_per_ticket and not ticket.resolved:
            self.history.append(f"ticket:{ticket.id} | auto-stop:max_steps")

        self.action_log.append(
            {
                "ticket_id": ticket.id,
                "split": ticket.split,
                "difficulty": ticket.difficulty,
                "channel": ticket.channel,
                "customer_tier": ticket.customer_tier,
                "text": ticket.text,
                "step": ticket.steps_taken,
                "action": action.model_dump(),
                "action_valid": action_valid,
                "invalid_reason": invalid_reason,
                "available_actions": self._available_actions(ticket),
                "expected_action": expected_action,
                "reward": reward.model_dump(),
                "elapsed_minutes": ticket.elapsed_minutes,
                "sla_minutes": ticket.sla_minutes,
                "sla_breached": sla_breached,
                "satisfaction": ticket.satisfaction,
                "resolved": ticket.resolved,
            }
        )

        if done_ticket:
            self.index += 1

        done = self.index >= len(self.tickets)
        return self.state(), reward, done, {
            "done_ticket": done_ticket,
            "action_valid": action_valid,
            "invalid_reason": invalid_reason,
        }

    def close(self) -> None:
        return None
