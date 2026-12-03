# Results Snapshot

Pre-computed results from the November 2026 ablation study. All 240 runs (60 cases × 2 models × 2 modes).

| File                       | Description                                                               |
| -------------------------- | ------------------------------------------------------------------------- |
| `traces_snapshot.db`     | Full SQLite trace store — every step, latency, token count, guard events |
| `results_snapshot.jsonl` | One JSON line per run: outcome, tags, latency, tokens                     |
| `results_snapshot.csv`   | Same as above in CSV format                                               |

## Regenerating Tables

```powershell
# From the repo root — no API key or GPU required
toolbot eval report --split test --db results/traces_snapshot.db
```

## Provenance

- Prompt version: `v1.0`
- Prompt SHA: `efcad3918946e5d6`
- Git commit: `ccf1628`
- Run date: November 29, 2026
- Strong model: `qwen/qwen3.8-27b` via Groq
- Weak model: `qwen2.5:7b` via Ollama · `sha256:845dbda0ea48...` · Q4_K_M
