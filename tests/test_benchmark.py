from pathlib import Path

from benchmark import load_tickets, run_suite, save_score
from agents.rule_agent import RuleAgent


def test_run_suite_returns_metadata_for_selected_split():
    tickets = load_tickets()
    result = run_suite(RuleAgent(), tickets, split="test")

    assert result["metadata"]["split"] == "test"
    assert result["metadata"]["ticket_count"] > 0
    assert set(result["metadata"]["ticket_distribution"]) == {"easy", "medium", "hard"}
    assert 0 <= result["overall"] <= 1

    leaderboard_path = Path("test_leaderboard.json")
    if leaderboard_path.exists():
        leaderboard_path.unlink()

    data = save_score(result, leaderboard_path)

    assert data[0]["split"] == "test"
    assert "details" not in data[0]

    leaderboard_path.unlink()


def test_run_suite_on_dev_split_has_per_difficulty_results():
    tickets = load_tickets()
    result = run_suite(RuleAgent(), tickets, split="dev")

    assert set(result["details"]) == {"easy", "medium", "hard"}
    assert result["details"]["hard"]["tickets"] > 0
