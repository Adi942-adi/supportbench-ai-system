from __future__ import annotations

from env.models import Action, Observation


class RuleAgent:
    display_name = "rule-based"
    status = "ready"

    CATEGORY_KEYWORDS = {
        "billing": {"refund": 3, "charged": 3, "invoice": 2, "payment": 2, "renewal": 1, "tax": 2},
        "account": {"password": 3, "login": 3, "locked out": 4, "access": 2, "account": 2, "sign in": 3},
        "compliance": {"privacy": 4, "gdpr": 4, "delete their data": 5, "delete my data": 5, "compliance": 3},
        "technical": {
            "crash": 3,
            "error": 3,
            "outage": 4,
            "sync": 2,
            "integration": 3,
            "upload": 2,
            "failing": 2,
            "timeout": 2,
            "download": 1,
        },
        "general": {"how do i": 1, "where can i": 1, "help": 1},
    }

    PRIORITY_KEYWORDS = {
        "critical": ("urgent", "outage", "deadline", "cannot slip", "locked out", "payroll", "all regions"),
        "high": ("charged twice", "crash", "failing", "not working", "down", "fails"),
        "medium": ("invoice", "review", "change", "cannot log in", "renewal", "tax"),
    }

    def _classify(self, text: str) -> str:
        text = text.lower()
        scores = {category: 0 for category in self.CATEGORY_KEYWORDS}
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            for keyword, weight in keywords.items():
                if keyword in text:
                    scores[category] += weight

        if max(scores.values()) == 0:
            return "general"

        return max(scores.items(), key=lambda item: (item[1], item[0] != "general"))[0]

    def _prioritize(self, text: str, difficulty: str, customer_tier: str, category: str | None) -> str:
        text = text.lower()
        if any(keyword in text for keyword in self.PRIORITY_KEYWORDS["critical"]):
            return "critical"
        if any(keyword in text for keyword in self.PRIORITY_KEYWORDS["high"]):
            return "high"
        if category == "billing" and any(keyword in text for keyword in ("invoice", "refund", "tax", "charge")):
            return "medium"
        if category == "account" and difficulty == "easy":
            return "low"
        if customer_tier == "enterprise" or difficulty == "hard":
            return "high" if "urgent" in text else "medium"
        if any(keyword in text for keyword in self.PRIORITY_KEYWORDS["medium"]):
            return "medium"
        if difficulty == "easy":
            return "low"
        return "medium"

    def _assign_team(self, category: str) -> str:
        mapping = {
            "billing": "billing",
            "technical": "engineering",
            "account": "support",
            "compliance": "compliance",
            "general": "support",
        }
        return mapping.get(category, "support")

    def _response(self, obs: Observation) -> str:
        ticket = obs.current_ticket
        category = ticket.category or self._classify(ticket.text)
        templates = {
            "billing": "We have opened a billing review and will verify the charges before sharing the refund or invoice steps.",
            "technical": "We have routed this to engineering, captured the failure details, and will update you as soon as service is stabilized.",
            "account": "We are verifying the account access issue and will guide you through the safest recovery steps shortly.",
            "compliance": "We have started the privacy and compliance review and will confirm the required data handling action.",
            "general": "We have logged your request and will send the next support action after reviewing the account details.",
        }
        response = templates.get(category, templates["general"])

        if category == "billing" and "invoice" in ticket.text.lower():
            response = "We are checking the invoice request and will send the billing document details after verification."
        if "privacy" in ticket.text.lower() or "delete" in ticket.text.lower():
            response = "We have started the privacy review and will confirm the required data deletion and compliance steps."
        if "deadline" in ticket.text.lower() or "urgent" in ticket.text.lower():
            response += " We are treating this as urgent and have escalated the review timeline."
        return response

    def act(self, obs: Observation) -> Action:
        ticket = obs.current_ticket
        text = ticket.text

        if not ticket.category:
            return Action(action_type="classify", value=self._classify(text))
        if not ticket.priority:
            return Action(
                action_type="prioritize",
                value=self._prioritize(text, ticket.difficulty, ticket.customer_tier, ticket.category),
            )
        if not ticket.assigned_to:
            return Action(action_type="assign", value=self._assign_team(ticket.category))
        if not ticket.response:
            return Action(action_type="respond", value=self._response(obs))
        return Action(action_type="resolve", value=None)
