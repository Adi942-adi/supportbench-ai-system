# SupportBench AI System

SupportBench is a benchmark-style environment for evaluating AI agents on customer support workflows. It combines a deterministic simulation environment, baseline agents, split-aware scoring logic, persistent leaderboard storage, automated tests, and a FastAPI demo UI suitable for local demos or Hugging Face Spaces deployment.

## What It Includes

- `SupportOpsEnv` with `reset()`, `step()`, and structured observations
- Reward shaping with positive signals, invalid-action penalties, and SLA penalties
- SLA tracking and customer satisfaction tracking
- Deterministic graders for easy, medium, and hard tasks with stronger hard-task evaluation
- Dataset split into `train`, `dev`, and `test`
- Rule-based baseline agent
- OpenAI-powered LLM agent with validation, retry logic, and rule-agent fallback when no API key is configured
- Benchmark runner with dataset versioning and JSON leaderboard output
- FastAPI app with a browser UI for demoing runs
- Pytest suite covering the environment, benchmark runner, API, and LLM fallback behavior

## Project Structure

```text
.
|-- agents/
|-- data/
|-- env/
|-- static/
|-- app.py
|-- benchmark.py
|-- Dockerfile
|-- leaderboard.json
|-- openenv.yaml
|-- README.md
`-- requirements.txt
```

## Quick Start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the benchmark locally:

   ```bash
   python benchmark.py --agent rule --split test --save-leaderboard
   ```

3. Launch the UI/API:

   ```bash
   python app.py
   ```

4. Open `http://127.0.0.1:8000`

## Running the LLM Agent

```bash
set OPENAI_API_KEY=your_key_here
python benchmark.py --agent llm --model gpt-4o-mini
```

If no key is available, the LLM agent falls back to the rule-based baseline so the project still runs end-to-end.

## Submission Inference Script

The repo now includes a root-level `inference.py` for OpenEnv-style submission runs.

Required environment variables:

```bash
set HF_TOKEN=your_hf_or_router_token
set API_BASE_URL=https://router.huggingface.co/v1
set MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
```

Optional SupportBench-specific variables:

```bash
set SUPPORTBENCH_TASK=easy
set SUPPORTBENCH_SPLIT=test
set SUPPORTBENCH_BENCHMARK=supportbench
set SUPPORTBENCH_MAX_STEPS=32
set SUPPORTBENCH_REQUEST_TIMEOUT=20
```

Example run:

```bash
python inference.py
```

The script emits the required benchmark log format:

```text
[START] ...
[STEP]  ...
[END]   ...
```

## API Endpoints

- `GET /health`
- `GET /tickets`
- `GET /dataset-meta`
- `GET /leaderboard`
- `POST /run`

Example body for `POST /run`:

```json
{
  "agent_type": "rule",
  "model": "gpt-4o-mini",
  "split": "test",
  "save_to_leaderboard": true
}
```

## Run Tests

```bash
python -m pytest
```

## Submission Validation Helper

A validator helper is included at `validate-submission.sh`.

## Benchmark Metadata

Each run now records:

- evaluation split
- dataset version hash
- ticket distribution
- average invalid-action rate
- average SLA breach rate
- average steps per ticket
- average elapsed minutes

## Suggested Report Title

**SupportBench: Evaluating AI Agents in Customer Support Workflows**
