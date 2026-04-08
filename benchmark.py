from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from agents.llm_agent import LLMAgent
from agents.rule_agent import RuleAgent
from env.environment import SupportOpsEnv
from env.graders import grade_easy, grade_hard, grade_medium

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "tickets.json"
LEADERBOARD_PATH = BASE_DIR / "leaderboard.json"
VALID_SPLITS = ("train", "dev", "test")


def load_tickets(path: str | Path = DATASET_PATH) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def filter_tickets(tickets: list[dict], split: str) -> list[dict]:
    filtered = [ticket for ticket in tickets if ticket.get("split", "train") == split]
    if not filtered:
        raise ValueError(f"No tickets found for split '{split}'.")
    return filtered


def dataset_version(tickets: list[dict]) -> str:
    digest = hashlib.sha256(json.dumps(tickets, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:12]


def ticket_distribution(tickets: list[dict]) -> dict[str, int]:
    distribution = {difficulty: 0 for difficulty in ("easy", "medium", "hard")}
    for ticket in tickets:
        distribution[ticket["difficulty"]] += 1
    return distribution


def instantiate_agent(agent_type: str, model: str = "gpt-4o-mini"):
    if agent_type == "rule":
        return RuleAgent()
    if agent_type == "llm":
        return LLMAgent(model=model)
    raise ValueError(f"Unsupported agent type: {agent_type}")


def _score_for_difficulty(env: SupportOpsEnv, difficulty: str) -> float:
    if difficulty == "easy":
        return grade_easy(env)
    if difficulty == "medium":
        return grade_medium(env)
    if difficulty == "hard":
        return grade_hard(env)
    raise ValueError(f"Unknown difficulty: {difficulty}")


def _step_metrics(action_log: list[dict]) -> dict[str, float]:
    steps = len(action_log)
    if steps == 0:
        return {"invalid_action_rate": 0.0, "sla_breach_rate": 0.0}

    invalid_actions = sum(1 for entry in action_log if not entry["action_valid"])
    sla_breaches = sum(1 for entry in action_log if entry["sla_breached"])
    return {
        "invalid_action_rate": round(invalid_actions / steps, 3),
        "sla_breach_rate": round(sla_breaches / steps, 3),
    }


def run_benchmark(agent, tickets: list[dict], difficulty: str) -> dict:
    filtered = [ticket for ticket in tickets if ticket["difficulty"] == difficulty]
    env = SupportOpsEnv(filtered)
    obs = env.reset()
    done = False

    while not done and obs is not None:
        action = agent.act(obs)
        obs, reward, done, _ = env.step(action)

    rewards = [entry["reward"]["value"] for entry in env.action_log]
    step_metrics = _step_metrics(env.action_log)
    return {
        "difficulty": difficulty,
        "score": _score_for_difficulty(env, difficulty),
        "tickets": len(filtered),
        "steps": len(env.action_log),
        "average_reward": round(mean(rewards), 3) if rewards else 0.0,
        "average_satisfaction": round(mean(ticket.satisfaction for ticket in env.tickets), 3) if env.tickets else 0.0,
        "average_elapsed_minutes": round(mean(ticket.elapsed_minutes for ticket in env.tickets), 3) if env.tickets else 0.0,
        "average_steps_per_ticket": round(mean(ticket.steps_taken for ticket in env.tickets), 3) if env.tickets else 0.0,
        **step_metrics,
        "logs": env.action_log,
        "final_tickets": [ticket.model_dump() for ticket in env.tickets],
    }


def run_suite(agent, tickets: list[dict], *, split: str = "test") -> dict:
    split_tickets = filter_tickets(tickets, split)
    results = {difficulty: run_benchmark(agent, split_tickets, difficulty) for difficulty in ("easy", "medium", "hard")}
    overall = round(mean(result["score"] for result in results.values()), 3)
    metadata = {
        "split": split,
        "dataset_version": dataset_version(split_tickets),
        "ticket_count": len(split_tickets),
        "ticket_distribution": ticket_distribution(split_tickets),
        "average_invalid_action_rate": round(mean(result["invalid_action_rate"] for result in results.values()), 3),
        "average_sla_breach_rate": round(mean(result["sla_breach_rate"] for result in results.values()), 3),
        "average_steps_per_ticket": round(mean(result["average_steps_per_ticket"] for result in results.values()), 3),
        "average_elapsed_minutes": round(mean(result["average_elapsed_minutes"] for result in results.values()), 3),
    }
    return {
        "model": getattr(agent, "display_name", agent.__class__.__name__),
        "agent_status": getattr(agent, "status", "ready"),
        "easy": results["easy"]["score"],
        "medium": results["medium"]["score"],
        "hard": results["hard"]["score"],
        "overall": overall,
        "metadata": metadata,
        "details": results,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def save_score(result: dict, path: str | Path = LEADERBOARD_PATH) -> list[dict]:
    leaderboard_path = Path(path)
    if leaderboard_path.exists():
        with leaderboard_path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
    else:
        data = []

    summary = {
        "model": result["model"],
        "agent_status": result["agent_status"],
        "split": result["metadata"]["split"],
        "dataset_version": result["metadata"]["dataset_version"],
        "ticket_count": result["metadata"]["ticket_count"],
        "easy": result["easy"],
        "medium": result["medium"],
        "hard": result["hard"],
        "overall": result["overall"],
        "average_invalid_action_rate": result["metadata"]["average_invalid_action_rate"],
        "average_sla_breach_rate": result["metadata"]["average_sla_breach_rate"],
        "timestamp": result["timestamp"],
    }

    data.append(summary)
    data.sort(key=lambda item: item["overall"], reverse=True)

    with leaderboard_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the SupportBench benchmark suite.")
    parser.add_argument("--agent", choices=["rule", "llm"], default="rule", help="Agent type to evaluate.")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name for the LLM agent.")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="Path to the ticket dataset.")
    parser.add_argument("--split", choices=VALID_SPLITS, default="test", help="Dataset split to evaluate.")
    parser.add_argument(
        "--save-leaderboard",
        action="store_true",
        help="Append the result to leaderboard.json.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tickets = load_tickets(args.dataset)
    agent = instantiate_agent(args.agent, args.model)
    result = run_suite(agent, tickets, split=args.split)

    print(json.dumps(result, indent=2))

    if args.save_leaderboard:
        save_score(result)
        print("\nSaved result to leaderboard.json")


if __name__ == "__main__":
    main()
