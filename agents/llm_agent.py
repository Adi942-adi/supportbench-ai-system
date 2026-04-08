from __future__ import annotations

import json
import os
from typing import Any

from env.models import Action, Observation

from .rule_agent import RuleAgent

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]


class LLMAgent:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        fallback_to_rule: bool = True,
        max_retries: int = 2,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.model = model
        self.fallback_to_rule = fallback_to_rule
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._fallback_agent = RuleAgent()
        self._client = None
        self.status = "ready"

        api_key = os.getenv("OPENAI_API_KEY")
        if OpenAI and api_key:
            self._client = OpenAI(api_key=api_key)
        elif fallback_to_rule:
            self.status = "fallback: missing OpenAI client or OPENAI_API_KEY"
        else:
            raise RuntimeError("OPENAI_API_KEY is required to run the LLM agent without fallback.")

    @property
    def display_name(self) -> str:
        if self._client is None:
            return f"{self.model}-fallback"
        return self.model

    def _prompt(self, obs: Observation) -> str:
        ticket = obs.current_ticket
        return f"""
You are operating a customer support workflow benchmark.

Choose exactly one next action for the ticket.
Only select from available_actions.
If the action requires a value, use one of the allowed labels when provided.
Return JSON only with this shape:
{{"action_type": "classify|prioritize|assign|respond|resolve", "value": "optional string or null"}}

Ticket text:
{ticket.text}

Difficulty: {ticket.difficulty}
Channel: {ticket.channel}
Customer tier: {ticket.customer_tier}
Current state:
- category: {ticket.category}
- priority: {ticket.priority}
- assigned_to: {ticket.assigned_to}
- response: {ticket.response}
- resolved: {ticket.resolved}
- available_actions: {obs.available_actions}
- validation_hints: {obs.validation_hints}
""".strip()

    def _extract_payload(self, content: str) -> dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or start >= end:
                raise
            return json.loads(content[start : end + 1])

    def _validated_action(self, payload: dict[str, Any], obs: Observation) -> Action | None:
        try:
            action = Action.model_validate(payload)
        except Exception:
            return None

        if action.action_type not in obs.available_actions:
            return None

        if action.action_type in obs.validation_hints and isinstance(action.value, str):
            action.value = action.value.strip().lower()
            if action.value not in obs.validation_hints[action.action_type]:
                return None

        return action

    def act(self, obs: Observation) -> Action:
        if self._client is None:
            return self._fallback_agent.act(obs)

        last_error = "unknown_error"
        for _ in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    timeout=self.timeout_seconds,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a deterministic support operations agent. Output valid JSON only.",
                        },
                        {"role": "user", "content": self._prompt(obs)},
                    ],
                )

                content = response.choices[0].message.content or "{}"
                payload = self._extract_payload(content)
                action = self._validated_action(payload, obs)
                if action is not None:
                    return action
                last_error = "llm_returned_invalid_action"
            except Exception as exc:
                last_error = str(exc)

        if self.fallback_to_rule:
            self.status = f"fallback after llm error: {last_error[:80]}"
            return self._fallback_agent.act(obs)

        raise RuntimeError(f"LLM agent failed: {last_error}")
