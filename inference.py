from __future__ import annotations

import json
import os
import textwrap
from typing import Optional

from openai import OpenAI

from benchmark import load_tickets
from env.environment import SupportOpsEnv
from env.graders import grade_easy, grade_hard, grade_medium
from env.models import Action, Observation

# Required inference variables.
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

TASK_NAME = os.getenv("SUPPORTBENCH_TASK", "easy").lower()
DATA_SPLIT = os.getenv("SUPPORTBENCH_SPLIT", "test").lower()
BENCHMARK = os.getenv("SUPPORTBENCH_BENCHMARK", "supportbench")
MAX_STEPS = int(os.getenv("SUPPORTBENCH_MAX_STEPS", "32"))
TEMPERATURE = float(os.getenv("SUPPORTBENCH_TEMPERATURE", "0"))
MAX_TOKENS = int(os.getenv("SUPPORTBENCH_MAX_TOKENS", "180"))
REQUEST_TIMEOUT = float(os.getenv("SUPPORTBENCH_REQUEST_TIMEOUT", "20"))
SUCCESS_SCORE_THRESHOLD = float(os.getenv("SUPPORTBENCH_SUCCESS_THRESHOLD", "0.5"))

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a support operations agent acting inside the SupportBench benchmark.

    Choose exactly one next action for the current ticket.
    You must only select from the available_actions list.
    Return JSON only:
    {"action_type": "classify|prioritize|assign|respond|resolve", "value": "string or null"}

    Rules:
    - Use one of the allowed labels from validation_hints for classify, prioritize, and assign.
    - For respond, write a concise but useful customer-facing support message.
    - For resolve, use null as the value.
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_value = error if error else "null"
    safe_action = action.replace("\n", " ").strip()
    print(
        f"[STEP] step={step} action={safe_action} reward={reward:.2f} done={str(done).lower()} error={error_value}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_str = ",".join(f"{reward:.2f}" for reward in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def load_episode_tickets(task_name: str, split: str) -> list[dict]:
    if task_name not in {"easy", "medium", "hard"}:
        raise ValueError("SUPPORTBENCH_TASK must be one of: easy, medium, hard")
    if split not in {"train", "dev", "test"}:
        raise ValueError("SUPPORTBENCH_SPLIT must be one of: train, dev, test")

    tickets = load_tickets()
    filtered = [ticket for ticket in tickets if ticket["difficulty"] == task_name and ticket.get("split", "train") == split]
    if not filtered:
        raise ValueError(f"No tickets found for task={task_name} split={split}")
    return filtered


def score_episode(env: SupportOpsEnv, task_name: str) -> float:
    if task_name == "easy":
        score = grade_easy(env)
    elif task_name == "medium":
        score = grade_medium(env)
    else:
        score = grade_hard(env)
    return max(0.0, min(1.0, float(score)))


def build_user_prompt(obs: Observation, step: int, history: list[str]) -> str:
    ticket = obs.current_ticket
    history_block = " | ".join(history[-5:]) if history else "None"
    return textwrap.dedent(
        f"""
        Step: {step}
        Ticket ID: {ticket.id}
        Difficulty: {ticket.difficulty}
        Channel: {ticket.channel}
        Customer tier: {ticket.customer_tier}
        Ticket text: {ticket.text}
        Current state:
        - category: {ticket.category}
        - priority: {ticket.priority}
        - assigned_to: {ticket.assigned_to}
        - response: {ticket.response}
        - resolved: {ticket.resolved}
        Available actions: {obs.available_actions}
        Validation hints: {obs.validation_hints}
        Recent history: {history_block}
        Return the next action as JSON.
        """
    ).strip()


def heuristic_action(obs: Observation) -> Action:
    ticket = obs.current_ticket
    text = ticket.text.lower()

    if "classify" in obs.available_actions:
        if any(keyword in text for keyword in ("privacy", "gdpr", "delete")):
            return Action(action_type="classify", value="compliance")
        if any(keyword in text for keyword in ("refund", "invoice", "charge", "billing", "tax")):
            return Action(action_type="classify", value="billing")
        if any(keyword in text for keyword in ("login", "password", "sign in", "locked out", "account")):
            return Action(action_type="classify", value="account")
        if any(keyword in text for keyword in ("crash", "error", "timeout", "sync", "integration", "upload", "download")):
            return Action(action_type="classify", value="technical")
        return Action(action_type="classify", value="general")

    if "prioritize" in obs.available_actions:
        if any(keyword in text for keyword in ("urgent", "deadline", "outage", "locked out", "blocked")):
            return Action(action_type="prioritize", value="critical")
        if any(keyword in text for keyword in ("crash", "failing", "timeout", "charge")):
            return Action(action_type="prioritize", value="high")
        if ticket.difficulty == "easy":
            return Action(action_type="prioritize", value="low")
        return Action(action_type="prioritize", value="medium")

    if "assign" in obs.available_actions:
        category = ticket.category or "general"
        team_map = {
            "billing": "billing",
            "technical": "engineering",
            "account": "support",
            "compliance": "compliance",
            "general": "support",
        }
        return Action(action_type="assign", value=team_map.get(category, "support"))

    if "respond" in obs.available_actions:
        if (ticket.category or "") == "compliance":
            message = "We have started the privacy review and will confirm the required compliance steps shortly."
        elif (ticket.category or "") == "technical":
            message = "We have routed this issue to engineering and are reviewing the failure details to restore service."
        elif (ticket.category or "") == "billing":
            message = "We have opened a billing review and will confirm the charge or invoice correction steps shortly."
        else:
            message = "We are reviewing your request and will send the next support step as soon as possible."
        return Action(action_type="respond", value=message)

    return Action(action_type="resolve", value=None)


def parse_action_content(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or start >= end:
            raise
        return json.loads(content[start : end + 1])


def validate_candidate(obs: Observation, payload: dict) -> Optional[Action]:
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

    if action.action_type == "respond":
        if not isinstance(action.value, str) or len(action.value.strip()) < 10:
            return None

    return action


def choose_action(client: OpenAI, obs: Observation, step: int, history: list[str]) -> Action:
    user_prompt = build_user_prompt(obs, step, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            timeout=REQUEST_TIMEOUT,
        )
        content = (completion.choices[0].message.content or "").strip()
        payload = parse_action_content(content)
        action = validate_candidate(obs, payload)
        if action is not None:
            return action
    except Exception:
        pass

    return heuristic_action(obs)


def action_to_log_string(action: Action) -> str:
    if action.value is None:
        return f"{action.action_type}(null)"
    safe_value = str(action.value).replace("\n", " ").strip()
    return f"{action.action_type}({safe_value})"


def main() -> None:
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN must be set for inference.py")

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env = None
    rewards: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: list[str] = []

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        tickets = load_episode_tickets(TASK_NAME, DATA_SPLIT)
        env = SupportOpsEnv(tickets, max_steps_per_ticket=MAX_STEPS)
        obs = env.reset()
        done = False

        while not done and obs is not None and steps_taken < (MAX_STEPS * len(tickets)):
            step_number = steps_taken + 1
            action = choose_action(client, obs, step_number, history)
            next_obs, reward, done, info = env.step(action)

            rewards.append(reward.value)
            steps_taken = step_number
            error = info.get("invalid_reason")
            log_step(
                step=step_number,
                action=action_to_log_string(action),
                reward=reward.value,
                done=done,
                error=error,
            )

            history.append(
                f"ticket={obs.current_ticket.id} action={action.action_type} reward={reward.value:.2f} error={error or 'null'}"
            )
            obs = next_obs

        score = score_episode(env, TASK_NAME)
        success = score >= SUCCESS_SCORE_THRESHOLD
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    main()
