# Multi Agent Benchmark Tool

A lightweight, asynchronous benchmark to emulate multiple autonomous “Hermes-style” agents sending requests to a single OpenAI-compatible endpoint (such as vLLM or llama.cpp). It measures request-level experience (TTFT), throughput (prefill/decode tokens per second), and simulates realistic tool-calling flows with optional follow-up requests. If you want multiple agents locally powered, this benchmark tool can help you tune your inference stack.

## Why this tool?

- Request-level metrics that matter for agents:
  - Time-To-First-Token (TTFT)
  - Time-Per-Output-Token (TPOT)
  - Request latency distributions (including $p95$)
- Realistic agent behaviors:
  - Optional tool calls with proper streamed aggregation and message reconstruction
  - Optional follow-up assistant request after tool outputs (common agent pattern)
  - Optional multimodal user inputs (image URLs)
- Robustness:
  - Usage-based token counts during streaming when supported (vllm tested)
  - Fallback token estimators when not supported
  - Pacing controls with jitter to avoid synchronized spikes
  - Timeouts and limited retries

## Key metrics

- TTFT: time from request start until the first streamed event (content or tool-calls).
- TPOT: time per output token, computed as $(T_{\mathrm{total}} - T_{\mathrm{TTFT}}) / \mathrm{completion\_tokens}$.
- Prefill throughput: $\mathrm{prefill\_tokens} / T_{\mathrm{wall}}$.
- Decode throughput: $\mathrm{completion\_tokens} / T_{\mathrm{wall}}$.
- Requests per second (RPS): $\mathrm{completed\_requests} / T_{\mathrm{wall}}$.

Note on pacing and achieved RPS:
- With $N$ agents, per-agent pacing interval $\Delta = 1/\lambda$ and average service time $S$, achieved per-agent throughput is approximately $1/(S+\Delta)$, so aggregate RPS is $\approx \frac{N}{S+\Delta}$.
- This benchmark reports achieved RPS; set `--target-total-rps` and `--min-per-agent-rps` to guide pacing, understanding the service-time dependency.

## Installation

- Python 3.9+
- `openai` Python SDK

```bash
pip install --upgrade openai

# Streaming usage (optional)

If your server supports streaming usage:
- Use `--include-usage` for accurate token counts.
- If not, the tool will fall back to a rough estimator.

## Quick start

```bash
python hermes_benchmark.py \
  --base-url http://localhost:9876/v1 \
  --model qwen2.5-7b-instruct \
  -n 8 \
  --max-turns 15 \
  --target-total-rps 3.0 \
  --min-per-agent-rps 0.35 \
  --enable-tools \
  --tool-followup \
  --include-usage
```

This runs 8 concurrent agents against the endpoint, enabling tools on some turns, and issuing a follow-up assistant request when tool calls appear (to emulate agent frameworks). I use nonstandard port 9876 which you can set in the --base-url flag.

## CLI options

- `-n, --agents`: number of concurrent agents (default: 8)
- `--base-url`: API base URL (default: `http://localhost:9876/v1`)
- `--model`: model name (default: `qwen2.5-7b-instruct`)
- `--max-turns`: number of user prompts per agent (default: 15)
- `--compaction-trigger`: token-estimate threshold for prompt compaction (default: 20000)
- `--target-total-rps`: soft target for aggregate RPS (default: 3.0)
- `--min-per-agent-rps`: floor for per-agent RPS (default: 0.35)
- `--jitter-frac`: pacing jitter fraction (default: 0.2 → ±20%)
- `--temperature`: sampling temperature (default: 0.7)
- `--max-tokens`: max generated tokens (default: 512)
- `--timeout`: request timeout seconds (default: 120)
- `--api-key`: API key (default: `EMPTY`)
- `--enable-tools`: enable tool declarations and `tool_choice=auto` on some turns
- `--tool-followup`: after a tool-call, send a follow-up assistant request that consumes tool outputs
- `--enable-images`: occasionally include an image URL in user inputs
- `--include-usage`: ask the server to include token usage in the final streamed chunk

## Output

- Console summary:
  - Overall throughput and totals
  - Per-agent TTFT/TPOT/latency
  - “High Quality” agent counts vs. thresholds (configurable in code)
- JSON artifact:
  - `mabt_benchmark_results.json` with complete aggregates and per-agent stats

## Notes on tool-calling accuracy

- Tool calls are reconstructed from streamed deltas and preserved in the conversation history.
- When `--tool-followup` is set, synthetic tool outputs are inserted and a follow-up assistant request is issued. This mirrors how agent frameworks increase load after tools.
- If your endpoint does not support tool calls, omit `--enable-tools`.

## Caveats

- If `--include-usage` is not supported by your endpoint, token counts are estimates and TPOT/throughput may be off.
- The default image URL format follows OpenAI Chat Completions multimodal conventions; to disable omit `--enable-images` if your server/model is text-only.
- The benchmark measures achieved RPS (completed requests per wall time); actual pacing depends on service times.

## License

MIT - see `LICENSE`.