from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ActionType = Literal["classify", "prioritize", "assign", "respond", "resolve"]
Difficulty = Literal["easy", "medium", "hard"]
SplitType = Literal["train", "dev", "test"]

VALID_CATEGORIES = ("account", "billing", "compliance", "general", "technical")
VALID_PRIORITIES = ("low", "medium", "high", "critical")
VALID_TEAMS = ("support", "billing", "engineering", "compliance")
VALID_CHANNELS = ("email", "chat", "phone", "portal")
VALID_TIERS = ("free", "pro", "enterprise")


class Ticket(BaseModel):
    id: int
    split: SplitType = "train"
    difficulty: Difficulty
    channel: str = "email"
    customer_tier: str = "free"
    text: str
    true_category: str
    true_priority: str
    true_team: str
    expected_keywords: list[str] = Field(default_factory=list)
    customer_name: str | None = None
    category: str | None = None
    priority: str | None = None
    assigned_to: str | None = None
    response: str | None = None
    resolved: bool = False
    sla_minutes: int = 60
    elapsed_minutes: int = 0
    satisfaction: float = 1.0
    steps_taken: int = 0


class Observation(BaseModel):
    current_ticket: Ticket
    remaining_tickets: int
    history: list[str] = Field(default_factory=list)
    available_actions: list[ActionType] = Field(default_factory=list)
    validation_hints: dict[str, list[str]] = Field(default_factory=dict)


class Action(BaseModel):
    action_type: ActionType
    value: str | None = None


class Reward(BaseModel):
    value: float
    reason: str
    breakdown: dict[str, float] = Field(default_factory=dict)
