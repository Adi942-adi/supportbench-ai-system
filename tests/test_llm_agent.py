from agents.llm_agent import LLMAgent
from env.environment import SupportOpsEnv


def test_llm_agent_falls_back_without_api_key():
    env = SupportOpsEnv(
        [
            {
                "id": 200,
                "split": "test",
                "difficulty": "easy",
                "channel": "email",
                "customer_tier": "free",
                "text": "Please refund the duplicate charge.",
                "true_category": "billing",
                "true_priority": "medium",
                "true_team": "billing",
                "expected_keywords": ["refund", "charge"],
                "sla_minutes": 60,
            }
        ]
    )
    obs = env.reset()
    agent = LLMAgent()

    action = agent.act(obs)

    assert action.action_type in obs.available_actions
