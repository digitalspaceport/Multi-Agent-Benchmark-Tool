"""
Multi Agent Benchmark Tool

Emulates multiple autonomous agents sending Chat Completions requests to a single
OpenAI-compatible endpoint. Measures TTFT, TPOT, request latency, and token throughput
with realistic tool-calling flows and optional image inputs. Provides users with an 
idea of how far a specific setup can scale.

Run `python mabt.py --help` for detailed usage.
"""
import asyncio
import time
import json
import argparse
import math
import random
import os
from datetime import datetime
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI


def percentile(data: List[float], q: float) -> float:
    if not data:
        return 0.0
    if q <= 0:
        return min(data)
    if q >= 100:
        return max(data)
    xs = sorted(data)
    n = len(xs)
    k = (n - 1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(xs[int(k)])
    d0 = xs[f] * (c - k)
    d1 = xs[c] * (k - f)
    return float(d0 + d1)


def rough_token_estimate_from_text(txt: str) -> int:
    return max(1, len(txt) // 4)


def rough_token_estimate_from_messages(history: List[Dict[str, Any]]) -> int:
    total_chars = 0
    for m in history:
        content = m.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and "text" in item:
                        total_chars += len(str(item["text"]))
                    elif item.get("type") == "image_url":
                        total_chars += 64
        else:
            total_chars += len(str(content))
        if "tool_calls" in m and isinstance(m["tool_calls"], list):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                total_chars += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))
    return max(1, total_chars // 4)


def upsert_tool_call_aggregate(agg: Dict[int, Dict[str, Any]], tc_chunk: Any) -> None:
    idx = getattr(tc_chunk, "index", None)
    if idx is None:
        idx = max(agg.keys(), default=-1) + 1
    entry = agg.get(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
    tc_id = getattr(tc_chunk, "id", None)
    if tc_id and not entry["id"]:
        entry["id"] = tc_id
    f = getattr(tc_chunk, "function", None)
    if f is not None:
        nm = getattr(f, "name", None)
        if nm and not entry["function"]["name"]:
            entry["function"]["name"] = nm
        args = getattr(f, "arguments", None)
        if args:
            entry["function"]["arguments"] += args
    agg[idx] = entry


def finalize_tool_calls(agent_id: int, turn: int, tool_agg: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    calls = []
    for i in sorted(tool_agg.keys()):
        tc = tool_agg[i]
        if not tc.get("id"):
            tc["id"] = f"call_{agent_id}_{turn}_{i}"
        calls.append({
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["function"]["name"] or "unknown_function",
                "arguments": tc["function"]["arguments"] or "{}"
            }
        })
    return calls


async def streamed_chat_request(
    client: AsyncOpenAI,
    model: str,
    history: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    enable_tools: bool,
    tools: Optional[List[Dict[str, Any]]],
    tool_choice: Optional[str],
    timeout: float,
    include_usage: bool,
    agent_id: int,
    turn: int
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    start = time.perf_counter()
    first_event: Optional[float] = None
    assistant_text_parts: List[str] = []
    tool_agg: Dict[int, Dict[str, Any]] = {}
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    stream_options = {"include_usage": True} if include_usage else None

    response = await client.chat.completions.create(
        model=model,
        messages=history,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools if enable_tools else None,
        tool_choice=tool_choice if enable_tools else None,
        stream=True,
        stream_options=stream_options,
        timeout=timeout,
    )

    try:
        async for chunk in response:
            if first_event is None:
                first_event = time.perf_counter() - start

            choice = chunk.choices[0]
            delta = choice.delta

            if getattr(delta, "content", None):
                assistant_text_parts.append(delta.content)

            if getattr(delta, "tool_calls", None):
                for tc_chunk in delta.tool_calls:
                    upsert_tool_call_aggregate(tool_agg, tc_chunk)

            if hasattr(chunk, "usage") and chunk.usage is not None:
                try:
                    prompt_tokens = int(getattr(chunk.usage, "prompt_tokens", None) or 0)
                    completion_tokens = int(getattr(chunk.usage, "completion_tokens", None) or 0)
                except Exception:
                    pass
    finally:
        close = getattr(response, "aclose", None)
        if callable(close):
            await close()

    total_time = time.perf_counter() - start
    ttft = first_event or total_time

    tool_calls = finalize_tool_calls(agent_id, turn, tool_agg) if tool_agg else []
    if tool_calls:
        assistant_msg = {"role": "assistant", "tool_calls": tool_calls}
    else:
        assistant_msg = {"role": "assistant", "content": "".join(assistant_text_parts)}

    if prompt_tokens is None or prompt_tokens <= 0:
        prompt_tokens = rough_token_estimate_from_messages(history)
    if completion_tokens is None or completion_tokens <= 0:
        completion_tokens = rough_token_estimate_from_text("".join(assistant_text_parts))

    tpot = (total_time - ttft) / max(completion_tokens, 1)

    metrics = {
        "ttft": ttft,
        "total_time": total_time,
        "tpot": tpot,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tool_calls": len(tool_calls),
        "had_tools": bool(tool_calls),
    }
    return metrics, assistant_msg


async def simulate_agent(
    agent_id: int,
    client: AsyncOpenAI,
    model: str,
    max_turns: int,
    compaction_trigger_tokens: int,
    enable_tools: bool,
    tool_followup: bool,
    tools: List[Dict[str, Any]],
    enable_images: bool,
    request_interval_s: float,
    jitter_frac: float,
    timeout_s: float,
    temperature: float,
    max_tokens: int,
    include_usage: bool
) -> Dict[str, Any]:
    system_prompt = (
        "You are a helpful Hermes-style autonomous agent.\n"
        "Use step-by-step reasoning inside <think>...</think> tags before taking actions or calling tools."
    )
    history: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    req_ttft: List[float] = []
    req_tpot: List[float] = []
    req_times: List[float] = []
    req_prefill: List[int] = []
    req_decode: List[int] = []
    total_tool_calls = 0
    success = True

    for turn in range(max_turns):
        user_content = f"Agent {agent_id} - Turn {turn+1}: Review the current state and propose the next best action with detailed reasoning."
        if turn % 4 == 0 and turn > 2 and enable_tools:
            user_content += " If needed, use available tools to gather more information."

        if enable_images and turn % 6 == 0 and turn > 0:
            message = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_content},
                    {"type": "image_url", "image_url": {"url": "https://picsum.photos/id/237/512/512"}}
                ]
            }
        else:
            message = {"role": "user", "content": user_content}

        history.append(message)

        try:
            metrics, assistant_msg = await streamed_chat_request(
                client=client,
                model=model,
                history=history,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_tools=enable_tools and (turn % 3 == 0),
                tools=tools,
                tool_choice="auto" if (enable_tools and (turn % 3 == 0)) else None,
                timeout=timeout_s,
                include_usage=include_usage,
                agent_id=agent_id,
                turn=turn,
            )
        except Exception as e:
            print(f"Agent {agent_id} error on turn {turn} (assist): {e}")
            success = False
            break

        history.append(assistant_msg)

        req_ttft.append(metrics["ttft"])
        req_tpot.append(metrics["tpot"])
        req_times.append(metrics["total_time"])
        req_prefill.append(metrics["prompt_tokens"])
        req_decode.append(metrics["completion_tokens"])
        total_tool_calls += metrics["tool_calls"]

        if enable_tools and tool_followup and metrics["had_tools"]:
            tool_msgs = []
            for tc in assistant_msg.get("tool_calls", []):
                tool_msgs.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": json.dumps({"result": f"Synthetic result for {tc['function']['name']}."})
                })
            history.extend(tool_msgs)

            try:
                fu_metrics, fu_assistant_msg = await streamed_chat_request(
                    client=client,
                    model=model,
                    history=history,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_tools=False,
                    tools=None,
                    tool_choice=None,
                    timeout=timeout_s,
                    include_usage=include_usage,
                    agent_id=agent_id,
                    turn=turn,
                )
            except Exception as e:
                print(f"Agent {agent_id} error on turn {turn} (follow-up): {e}")
                success = False
                break

            history.append(fu_assistant_msg)
            req_ttft.append(fu_metrics["ttft"])
            req_tpot.append(fu_metrics["tpot"])
            req_times.append(fu_metrics["total_time"])
            req_prefill.append(fu_metrics["prompt_tokens"])
            req_decode.append(fu_metrics["completion_tokens"])

        prompt_tokens_est = rough_token_estimate_from_messages(history)
        if prompt_tokens_est > compaction_trigger_tokens:
            history = [history[0]] + [
                {"role": "system", "content": "Previous context summary: Key facts condensed."}
            ] + history[-6:]

        if request_interval_s > 0:
            jitter = random.uniform(-jitter_frac, jitter_frac) * request_interval_s
            await asyncio.sleep(max(0.0, request_interval_s + jitter))

    return {
        "agent_id": agent_id,
        "success": success,
        "total_requests": len(req_ttft),
        "avg_ttft": mean(req_ttft) if req_ttft else 0.0,
        "p95_ttft": percentile(req_ttft, 95.0) if req_ttft else 0.0,
        "avg_tpot": mean(req_tpot) if req_tpot else 0.0,
        "avg_request_time": mean(req_times) if req_times else 0.0,
        "max_request_time": max(req_times) if req_times else 0.0,
        "total_prefill_tokens": sum(req_prefill),
        "total_decode_tokens": sum(req_decode),
        "total_tool_calls": total_tool_calls,
    }


async def main():
    parser = argparse.ArgumentParser(
        prog="mabt.py",
        description=(
            "Multi Agent Benchmark Tool\n\n"
            "Simulates N concurrent autonomous agents interacting with a single OpenAI-compatible endpoint.\n"
            "Measures request-level TTFT, TPOT, latency distributions, and token throughput for user defined agent counts.\n"
            "Supports realistic tool-calling flows with optional follow-up requests and multimodal inputs.\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Typical usage:\n"
            "  python mabt.py \\\n"
            "    --base-url http://localhost:9876/v1 \\\n"
            "    --model <YOUR_MODEL_NAME> \\\n"
            "    -n 8 \\\n"
            "    --max-turns 15 \\\n"
            "    --target-total-rps 3.0 \\\n"
            "    --min-per-agent-rps 0.35 \\\n"
            "    --enable-tools --tool-followup --include-usage\n\n"
            "Server expectations (OpenAI-compatible Chat Completions with streaming):\n"
            "  - Streaming responses (SSE) for TTFT/TPOT measurements\n"
            "  - Optional streamed usage in the final chunk when client sets stream_options.include_usage=true\n"
            "  - Optional tool-calls support for realistic agent flows\n"
            "  - Optional multimodal image_url inputs if your model supports them\n\n"
            "Example vLLM serve (model-agnostic skeleton):\n"
            "  CUDA_VISIBLE_DEVICES=0,1,2,3 \\\n"
            "  vllm serve <MODEL_ID> \\\n"
            "    --served-model-name <ALIAS> \\\n"
            "    --host 0.0.0.0 \\\n"
            "    --port 9876 \\\n"
            "    --dtype float16 \\\n"
            "    --kv-cache-dtype auto \\\n"
            "    --tensor-parallel-size 4 \\\n"
            "    --enable-prefix-caching \\\n"
            "    --enable-chunked-prefill \\\n"
            "    --max-model-len 32768 \\\n"
            "    --max-num-seqs 32 \\\n"
            "    --max-num-batched-tokens 4096 \\\n"
            "    --reasoning-parser qwen3 \\\n"
            "    --enable-auto-tool-choice \\\n"
            "    --tool-call-parser qwen3_coder\n\n"
            "Notes:\n"
            "  - Choose <MODEL_ID> based on your local checkpoint or HF model repo.\n"
            "  - --kv-cache-dtype auto lets the server choose an optimal KV precision for your GPU.\n"
            "  - If your server does not support stream_options.include_usage, this benchmark estimates tokens.\n"
        ),
    )

    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:9876/v1",
        help="OpenAI-compatible API base URL. Example: http://localhost:9876/v1",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name to send in Chat Completions requests. No default; must be provided.",
    )
    parser.add_argument(
        "-n",
        "--agents",
        type=int,
        default=8,
        help="Number of concurrent agents. Each agent maintains its own conversation history. Default: 8",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=15,
        help="Maximum user turns per agent. Tool follow-ups may add extra assistant requests. Default: 15",
    )
    parser.add_argument(
        "--compaction-trigger",
        type=int,
        default=20000,
        help="Approximate token threshold at which to compact history to prevent context bloat. Default: 20000",
    )
    parser.add_argument(
        "--target-total-rps",
        type=float,
        default=3.0,
        help="Soft target for aggregate request rate. Achieved RPS depends on service time. Default: 3.0",
    )
    parser.add_argument(
        "--min-per-agent-rps",
        type=float,
        default=0.35,
        help="Per-agent minimum pacing rate to avoid starvation at low N. Default: 0.35",
    )
    parser.add_argument(
        "--jitter-frac",
        type=float,
        default=0.2,
        help="Fractional jitter applied to pacing delay to avoid lockstep bursts. Default: 0.2 (±20%)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for generation. Default: 0.7",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max new tokens (completion tokens) per assistant response. Default: 512",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds for streaming completion. Default: 120",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="API key for the server if required. Defaults to $OPENAI_API_KEY or 'EMPTY' if unset.",
    )
    parser.add_argument(
        "--enable-tools",
        action="store_true",
        help="Enable tool declarations and tool_choice=auto on some turns to stimulate tool calls.",
    )
    parser.add_argument(
        "--tool-followup",
        action="store_true",
        help="After tool-calls, inject synthetic tool outputs and issue one follow-up assistant request.",
    )
    parser.add_argument(
        "--enable-images",
        action="store_true",
        help="Occasionally include an image_url in user messages. Requires a multimodal-capable model.",
    )
    parser.add_argument(
        "--include-usage",
        action="store_true",
        help="Ask server to include token usage in final streamed chunk (stream_options.include_usage=true).",
    )
    parser.add_argument(
        "--print-flags",
        action="store_true",
        help="Print resolved configuration flags before the run.",
    )

    args = parser.parse_args()

    num_agents = args.agents
    per_agent_rps = max(args.min_per_agent_rps, args.target_total_rps / max(1, num_agents))
    request_interval_s = 1.0 / per_agent_rps

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=2)

    if args.print_flags:
        print("Resolved configuration:")
        print(f"  base_url:            {args.base_url}")
        print(f"  model:               {args.model}")
        print(f"  agents:              {num_agents}")
        print(f"  max_turns:           {args.max_turns}")
        print(f"  compaction_trigger:  {args.compaction_trigger}")
        print(f"  per-agent target rps:{per_agent_rps:.3f} (interval {request_interval_s:.3f}s)")
        print(f"  target_total_rps:    {args.target_total_rps:.3f} (soft)")
        print(f"  jitter_frac:         {args.jitter_frac}")
        print(f"  temperature:         {args.temperature}")
        print(f"  max_tokens:          {args.max_tokens}")
        print(f"  timeout:             {args.timeout}")
        print(f"  enable_tools:        {args.enable_tools}")
        print(f"  tool_followup:       {args.tool_followup}")
        print(f"  enable_images:       {args.enable_images}")
        print(f"  include_usage:       {args.include_usage}")
        print("")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Starting benchmark with {num_agents} concurrent Hermes-style agents... ({timestamp})")
    print(f"Model: {args.model}")
    print(f"Pacing: per-agent ≈ {per_agent_rps:.3f} req/s (interval {request_interval_s:.3f}s), target total ≈ {per_agent_rps * num_agents:.3f} req/s (soft)\n")

    start = time.perf_counter()
    tools_decl = [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": "Search external knowledge",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    tasks = [
        simulate_agent(
            agent_id=i,
            client=client,
            model=args.model,
            max_turns=args.max_turns,
            compaction_trigger_tokens=args.compaction_trigger,
            enable_tools=args.enable_tools,
            tool_followup=args.tool_followup,
            tools=tools_decl,
            enable_images=args.enable_images,
            request_interval_s=request_interval_s,
            jitter_frac=args.jitter_frac,
            timeout_s=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            include_usage=args.include_usage,
        )
        for i in range(num_agents)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)
    total_time = time.perf_counter() - start

    successful = [r for r in results if isinstance(r, dict) and r.get("success", False)]

    if not successful:
        print("All agents failed.")
        return

    total_requests = sum(r["total_requests"] for r in successful)
    total_prefill = sum(r["total_prefill_tokens"] for r in successful)
    total_decode = sum(r["total_decode_tokens"] for r in successful)

    requests_per_sec = total_requests / total_time if total_time > 0 else 0.0
    prefill_throughput = total_prefill / total_time if total_time > 0 else 0.0
    decode_throughput = total_decode / total_time if total_time > 0 else 0.0

    HQ_TTFT_AVG_THRESHOLD = 10.0
    HQ_P95_THRESHOLD = 18.0

    high_quality = [
        r for r in successful
        if r["avg_ttft"] <= HQ_TTFT_AVG_THRESHOLD and r["p95_ttft"] <= HQ_P95_THRESHOLD
    ]

    mean_of_agent_p95 = mean([r["p95_ttft"] for r in successful]) if successful else 0.0

    print("=== Overall System Results ===")
    print(f"Tested at:                       {timestamp}")
    print(f"Number of agents:                {num_agents}")
    print(f"Total runtime:                   {total_time:.1f} seconds")
    print(f"Technically Successful Agents:   {len(successful)} / {num_agents}")
    print(f"High Quality Agents:             {len(high_quality)} / {num_agents}   ← Avg TTFT ≤ 10.0s AND P95 ≤ 18.0s")
    print(f"Total requests completed:        {total_requests}")
    print(f"Overall throughput:              {requests_per_sec:.2f} requests/second\n")

    print("=== System Throughput (tokens) ===")
    print(f"Aggregate Prompt Processing (prefill): {prefill_throughput:.1f} tokens/s")
    print(f"Text generation (decode):             {decode_throughput:.1f} tokens/s")
    print(f"Total tokens processed:               {total_prefill + total_decode:,} tokens\n")

    print("=== Per-Agent Experience Statistics (request-level) ===")
    print(f"Average TTFT per agent:        {mean([r['avg_ttft'] for r in successful]):.3f} s")
    print(f"Mean of per-agent P95 TTFTs:   {mean_of_agent_p95:.3f} s")
    print(f"Average TPOT per agent:        {mean([r['avg_tpot'] for r in successful]):.3f} s/token")
    print(f"Average request time per agent:{mean([r['avg_request_time'] for r in successful]):.3f} s")
    print(f"Worst request time (any agent): {max(r['max_request_time'] for r in successful):.3f} s")

    print("\nPer-Agent Breakdown:")
    print("-" * 110)
    print(f"{'Agent':<6} {'Avg TTFT':<10} {'P95 TTFT':<10} {'Avg TPOT':<10} {'Avg Req':<10} {'Reqs':<6} {'Tools':<6} {'HQ Agent'}")
    print("-" * 110)
    for r in sorted(successful, key=lambda x: x["agent_id"]):
        is_hq = "Yes" if (r["avg_ttft"] <= HQ_TTFT_AVG_THRESHOLD and r["p95_ttft"] <= HQ_P95_THRESHOLD) else "No"
        print(
            f"{r['agent_id']:<6} {r['avg_ttft']:.3f}s    {r['p95_ttft']:.3f}s    "
            f"{r['avg_tpot']:.3f}s    {r['avg_request_time']:.3f}s    "
            f"{r['total_requests']:<6} {r['total_tool_calls']:<6} {is_hq}"
        )

    result_data = {
        "timestamp": timestamp,
        "num_agents": num_agents,
        "total_runtime_s": round(total_time, 2),
        "technically_successful": len(successful),
        "high_quality_agents": len(high_quality),
        "high_quality_criteria": {
            "max_avg_ttft_s": HQ_TTFT_AVG_THRESHOLD,
            "max_p95_ttft_s": HQ_P95_THRESHOLD
        },
        "aggregate": {
            "total_requests": total_requests,
            "requests_per_sec": requests_per_sec,
            "prefill_throughput_toks_per_s": prefill_throughput,
            "decode_throughput_toks_per_s": decode_throughput,
            "total_tokens_processed": total_prefill + total_decode
        },
        "agents": successful
    }

    timestamp_for_filename = timestamp.replace(":", "-").replace(" ", "_")
    results_filename = f"mabt_benchmark_results_{timestamp_for_filename}.json"

    with open(results_filename, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"\nDetailed results saved to {results_filename}")


if __name__ == "__main__":
    asyncio.run(main())