from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from benchmark import (
    LEADERBOARD_PATH,
    dataset_version,
    instantiate_agent,
    load_tickets,
    run_suite,
    save_score,
    ticket_distribution,
)

app = FastAPI(title="SupportBench AI System", version="1.0.0")
INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class RunRequest(BaseModel):
    agent_type: Literal["rule", "llm"] = "rule"
    model: str = "gpt-4o-mini"
    split: Literal["train", "dev", "test"] = "test"
    save_to_leaderboard: bool = False


def _load_leaderboard() -> list[dict]:
    if Path(LEADERBOARD_PATH).exists():
        with Path(LEADERBOARD_PATH).open("r", encoding="utf-8-sig") as file:
            return json.load(file)
    return []


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/tickets")
def tickets() -> list[dict]:
    rows = []
    for ticket in load_tickets():
        rows.append(
            {
                "id": ticket["id"],
                "split": ticket["split"],
                "difficulty": ticket["difficulty"],
                "channel": ticket["channel"],
                "customer_tier": ticket["customer_tier"],
                "text": ticket["text"],
                "sla_minutes": ticket["sla_minutes"],
            }
        )
    return rows


@app.get("/dataset-meta")
def dataset_meta() -> dict:
    tickets = load_tickets()
    return {
        "dataset_version": dataset_version(tickets),
        "ticket_count": len(tickets),
        "ticket_distribution": ticket_distribution(tickets),
        "splits": {
            split: len([ticket for ticket in tickets if ticket["split"] == split])
            for split in ("train", "dev", "test")
        },
    }


@app.get("/leaderboard")
def leaderboard() -> list[dict]:
    return _load_leaderboard()


@app.post("/run")
def run_endpoint(request: RunRequest) -> JSONResponse:
    tickets = load_tickets()
    agent = instantiate_agent(request.agent_type, request.model)
    result = run_suite(agent, tickets, split=request.split)
    if request.save_to_leaderboard:
        save_score(result)
    return JSONResponse(result)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return INDEX_PATH.read_text(encoding="utf-8-sig")


if __name__ == "__main__":
    print("Open the web app at http://127.0.0.1:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
