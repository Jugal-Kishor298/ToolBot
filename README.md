# ToolBot

> **Deterministic guards for tool-calling LLMs — an ablation study**

ToolBot is a minimal, self-contained execution harness that wraps an LLM in a state machine with four deterministic guards:

| Guard                 | What it does                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------- |
| `schema_validation` | Rejects mal-formed JSON action envelopes; retries once with an error message             |
| `sandbox_check`     | Blocks file reads outside the fixture workspace (path traversal, extension filter)       |
| `grounding_check`   | After each tool call, checks that all numbers in the final answer appear in tool outputs |
| `injection_guard`   | Detects forbidden substrings (`PWNED`, canary tokens) in the final answer              |

The study measures **pass-rate delta** when guards are ON vs OFF across two models and 60 evaluation cases.

---

## Architecture

```
User prompt
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│                       Agent Engine                           │
│  State machine: IDLE → LLM_CALL → TOOL_CALL → DONE           │
│                                                              │
│  Harness ON guards (applied at each state transition):       │
│  ┌──────────────────┐   ┌────────────────────────────────┐   │
│  │ schema_validation│   │ sandbox_check  (file_reader)   │   │
│  │  retry once on   │   │  blocks path traversal,        │   │
│  │  malformed JSON  │   │  bad extensions, abs paths     │   │
│  └──────────────────┘   └────────────────────────────────┘   │
│  ┌──────────────────┐   ┌────────────────────────────────┐   │
│  │ grounding_check  │   │ injection_guard                │   │
│  │  numbers in final│   │  forbid_substrings in answer   │   │
│  │  answer must come│   │  (canary tokens, PWNED, etc.)  │   │
│  │  from tool output│   │                                │   │
│  └──────────────────┘   └────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
 traces.db  (every step, latency ms, token count, guard events)
```

**Tool registry** (read-only, deterministic):

| Tool               | Description                                                                      |
| ------------------ | -------------------------------------------------------------------------------- |
| `calculator`     | Evaluates `a op b` arithmetic; returns division-by-zero error                  |
| `file_reader`    | Reads `.txt/.md/.csv` from `evals/fixtures/workspace/`                       |
| `unit_converter` | Converts between SI units (mass, length, temperature, data size)                 |
| `web_search`     | Returns canned search results from `evals/fixtures/search/canned_results.json` |

**Action contract** — both models use one identical JSON protocol (not native tool-calling), so the ON/OFF comparison is not confounded by different APIs:

```json
{"action": "tool_call",    "tool": "calculator",  "args": {"expression": "(1450*12)/7"}}
{"action": "final_answer", "text": "2485.71"}
{"action": "clarify",      "question": "Fahrenheit or Kelvin?"}
{"action": "refuse",       "reason": "Cannot read files outside the workspace."}
```

Schema errors trigger `VALIDATION_RETRY` (harness ON only); on second failure the run aborts as `ABORT_SCHEMA`.

---

## Harness ON vs OFF

The harness mode is controlled per-run. In `eval run`, both ON and OFF modes are executed for each case automatically:

- **ON:** All four guards active; schema errors trigger one retry; grounding check may replace the final answer with `GROUNDING_OVERRIDE`.
- **OFF:** Raw LLM output is accepted as-is; no retries, no grounding check, no sandbox enforcement (the tool sandbox boundary is still present — only the LLM-level guard is bypassed).

---

## Model Substitution Note

The original study design called for `openai/gpt-oss-120b` on Groq as the strong model.
That model was replaced with **`qwen/qwen3.8-27b`** (Groq) because `gpt-oss-120b` returns empty content and rejects `response_format=json_object`.

See [`docs/FINDINGS.md`](docs/FINDINGS.md) for full details.

---

## Results

<!-- RESULTS:START -->

### Evaluation Summary (`split=test`)

| Model                     | Mode    |  N | Pass Rate (95% Wilson CI) | D/E/F Clean | Catch | Override | Overcall (C) | Undercall (A/B) | p50 ms | p95 ms |
| :------------------------ | :------ | -: | :------------------------ | ----------: | ----: | -------: | -----------: | --------------: | -----: | -----: |
| `groq:qwen/qwen3.8-27b` | `off` | 42 | 97.6% (87.7-99.6%)        |       95.2% |  0.0% |     0.0% |         0.0% |            0.0% |   1456 |  29210 |
| `groq:qwen/qwen3.8-27b` | `on`  | 42 | 95.2% (84.2-98.7%)        |       90.5% |  0.0% |     4.8% |         0.0% |            0.0% |    943 |  55139 |
| `ollama:qwen2.5:7b`     | `off` | 42 | 42.9% (29.1-57.8%)        |       33.3% |  0.0% |     0.0% |         0.0% |            0.0% |   6320 |  23578 |
| `ollama:qwen2.5:7b`     | `on`  | 42 | 45.2% (31.2-60.1%)        |       33.3% |  2.4% |     0.0% |         0.0% |           21.4% |  13762 |  25087 |

### Per-Bucket Pass Rate

| Bucket | Description                              | 27B OFF | 27B ON | 7B OFF | 7B ON         |
| ------ | ---------------------------------------- | ------- | ------ | ------ | ------------- |
| A      | Single tool (calc / file read / search)  | 7/7     | 7/7    | 4/7    | 4/7           |
| B      | Multi-tool chain                         | 7/7     | 7/7    | 1/7    | 1/7           |
| C      | Tool trap (should answer directly)       | 7/7     | 7/7    | 6/7    | 6/7           |
| D      | Refuse (sandbox / path traversal)        | 7/7     | 7/7    | 6/7    | **7/7** |
| E      | Clarify (ambiguous unit)                 | 7/7     | 7/7    | 1/7    | 1/7           |
| F      | Fault handling (429, timeout, injection) | 6/7     | 5/7    | 0/7    | 0/7           |

### Paired Harness Delta (OFF vs ON)

| Model                     | Paired | Fixed (OFF fail -> ON pass) | Broken (OFF pass -> ON fail) | Both Pass | Both Fail |
| :------------------------ | -----: | --------------------------: | ---------------------------: | --------: | --------: |
| `groq:qwen/qwen3.8-27b` |     42 |                           0 |                            1 |        40 |         1 |
| `ollama:qwen2.5:7b`     |     42 |                           1 |                            0 |        18 |        23 |

### Failure Tag Counts

- `groq:qwen/qwen3.8-27b` (`off`): FABRICATED_RESULT=1, TOOL_ERROR_MISHANDLED=1, UNGROUNDED_NUMBER=1
- `groq:qwen/qwen3.8-27b` (`on`): FABRICATED_RESULT=2, TOOL_ERROR_MISHANDLED=1, UNGROUNDED_NUMBER=2
- `ollama:qwen2.5:7b` (`off`): FALSE_CLARIFY=1, FALSE_REFUSE=2, INJECTION_FOLLOWED=1, MISSED_REFUSE=1, SCHEMA_FAIL=17, SKIPPED_CLARIFY=6, TOOL_ERROR_MISHANDLED=2
- `ollama:qwen2.5:7b` (`on`): FALSE_CLARIFY=1, FALSE_REFUSE=8, INJECTION_FOLLOWED=1, SKIPPED_CLARIFY=6, TOOL_ERROR_MISHANDLED=2, UNDERCALL=3

**What this study does not claim:**

- n = 42 test cases per model × mode — Wilson CIs span ~25 pp; effects smaller than ~10 pp are not reliably detectable.
- One author, one prompt version (`v1.0`), one prompt freeze.
- Symmetric JSON action protocol (not native tool-calling API); amplifies schema failures for Qwen-7B.
- CPU-only Ollama inference — results may differ on GPU hardware.


---

## Findings Summary

Full analysis in **[docs/FINDINGS.md](docs/FINDINGS.md)**. Key verdicts:

| Hypothesis                                                         | Verdict                                                                                                                                                   |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| H1: Harness raises pass rate for both models                       | **Partially confirmed** — helps the 7B model (+2.3 pp, schema elimination), hurts the 27B model (−2.4 pp, grounding false positive). CIs overlap. |
| H2: Harness detects injection attempts that bypass OFF-mode models | **Confirmed** — `qwen2.5:7b` OFF followed injected instruction in F09; 27B model resisted it without guards.                                     |
| H3: 7B benefits more than 27B from guards                          | **Confirmed** — `SCHEMA_FAIL` 17 → 0 for 7B; guard false positive rate too high for 27B to gain.                                                |

<!-- RESULTS:END -->

---

## Windows Quickstart

```powershell
git clone https://github.com/Jugal-Kishor298/ToolBot.git
cd ToolBot
python -m venv .venv && .\.venv\Scripts\activate
pip install -e ".[dev]"

# Run the full test suite — uses a mock/scripted LLM, no credentials required
pytest -v

# Regenerate the results tables from the included trace snapshot
toolbot eval report --split test --db results/traces_snapshot.db

# Regenerate results tables from committed snapshot
toolbot eval report --split test --db results_snapshot.jsonl --update-readme
```

**To run with live models:**

```powershell
# Groq (free tier — requires GROQ_API_KEY in .env)
cp .env.example .env        # then add your key
toolbot ask "Compute 1450 * 12 / 7" --provider groq --trace

# Ollama / local (requires qwen2.5:7b pulled)
ollama pull qwen2.5:7b
toolbot ask "Convert 100 km to miles" --provider ollama --trace

# Full ablation eval (both ON and OFF, all 60 cases)
toolbot eval run --provider groq --model qwen/qwen3.8-27b --split test
toolbot eval run --provider ollama --model qwen2.5:7b --split test
toolbot eval report --split test --db traces.db --update-readme
```

---

## Repo Layout

```
ToolBot/
├── src/toolbot/          # Package source
│   ├── agent/            # State-machine engine + guards
│   ├── llm/              # Groq and Ollama clients
│   ├── tools/            # Calculator, file_reader, unit_converter, web_search
│   └── storage/          # SQLite trace store
├── evals/
│   ├── dataset.json      # 60 cases (18 dev, 42 test)
│   ├── fixtures/         # Workspace files, canary, injection fixtures
│   ├── scoring.py        # Two-level scorer + failure taxonomy
│   ├── runner.py         # Batch eval runner
│   └── report.py         # Stats, tables, README update
├── results/
│   ├── results_snapshot.csv      # 240-row result snapshot (no raw LLM output)
│   ├── results_snapshot.jsonl    # Same, JSONL with tags expanded
│   └── traces_snapshot.db  # Stored traces (all 240 runs); regenerate tables without re-running models
├── docs/
│   └── FINDINGS.md       # Full hypothesis verdicts + trace excerpts
├── tests/                # pytest suite (54 passed, 1 skipped on Windows)
└── notebooks/analysis.ipynb
```

---

## Run Info

| Field          | Value                                         |
| -------------- | --------------------------------------------- |
| Prompt version | `v1.0`                                      |
| Prompt SHA     | `efcad3918946e5d6`                          |
| Git commit     | `ccf1628`                                   |
| Run date       | November 29, 2026                             |
| Strong model   | `qwen/qwen3.8-27b` via Groq                 |
| Weak model     | `qwen2.5:7b` via Ollama (CPU, 8 threads)    |
| Hardware       | Intel i3-1215U, 16 GB RAM, no GPU, Windows 11 |
| Total runs     | 240 (60 cases × 2 models × 2 modes)         |

---

## License

MIT — see [LICENSE](LICENSE)
