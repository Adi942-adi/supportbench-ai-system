from env.environment import SupportOpsEnv
from env.models import Action


def sample_ticket():
    return {
        "id": 100,
        "split": "test",
        "difficulty": "medium",
        "channel": "chat",
        "customer_tier": "pro",
        "text": "Login is failing after our company email change.",
        "true_category": "account",
        "true_priority": "medium",
        "true_team": "support",
        "expected_keywords": ["account", "access"],
        "sla_minutes": 60,
    }


def test_environment_allows_multiple_valid_next_actions():
    env = SupportOpsEnv([sample_ticket()])
    obs = env.reset()

    assert set(obs.available_actions) == {"classify", "prioritize", "assign"}

    next_obs, reward, done, info = env.step(Action(action_type="prioritize", value="medium"))

    assert info["action_valid"] is True
    assert reward.value > 0
    assert done is False
    assert next_obs.current_ticket.priority == "medium"


def test_environment_rejects_invalid_action_values():
    env = SupportOpsEnv([sample_ticket()])
    env.reset()

    _, reward, _, info = env.step(Action(action_type="classify", value="sales"))

    assert info["action_valid"] is False
    assert info["invalid_reason"] == "invalid_value"
    assert reward.value < 0


def test_environment_requires_prerequisites_before_resolve():
    env = SupportOpsEnv([sample_ticket()])
    env.reset()

    _, reward, _, info = env.step(Action(action_type="resolve", value=None))

    assert info["action_valid"] is False
    assert reward.reason == "early resolve"
