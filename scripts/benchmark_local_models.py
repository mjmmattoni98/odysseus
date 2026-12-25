#!/usr/bin/env python3
"""Measure local decoding and run synthetic workflows through Odysseus."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import ipaddress
import json
import logging
import os
from pathlib import Path
import platform
import secrets
from statistics import median
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._lib import local_model_benchmark_cases as fixtures
from scripts.eval_odysseus_tool_use import _sse_events, _tool_approval_from_event

SPEED_PROMPTS = (
    "Explain in 20 detailed numbered steps how to catalogue an imaginary museum collection.",
    "Write a detailed guide of 20 paragraphs for starting a fictional community garden.",
    "Describe 20 detailed stages of planning and running an imaginary village book festival.",
)
SPEED_TOKENS = 192
MIN_SAMPLE_TOKENS = 128
MIN_TPS = 30
ENDPOINT_ID = "benchmark-model"
METRICS = (
    "model", "response_time", "time_to_first_token", "input_tokens", "output_tokens",
    "tokens_per_second", "tps_source", "usage_source", "context_length", "load_ms",
    "prefill_ms", "gen_ms", "finish_reason", "round_models",
)


def local_url(url):
    parsed = urlsplit(url)
    try:
        loopback = parsed.hostname == "localhost" or ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if not loopback or parsed.scheme != "http" or parsed.username or parsed.password or parsed.path not in ("", "/"):
        raise argparse.ArgumentTypeError("Use a loopback HTTP server root, for example http://127.0.0.1:11434")
    if parsed.query or parsed.fragment:
        raise argparse.ArgumentTypeError("The server root cannot include a query or fragment")
    return url.rstrip("/")


def read_json(response):
    if not response.is_success:
        raise RuntimeError(f"{response.request.method} {response.request.url.path}: "
                           f"HTTP {response.status_code} {response.text[:600]}")
    return response.json()


def provider_info(client, args):
    if args.backend == "ollama":
        show = read_json(client.post("/api/show", json={"model": args.model}))
        if show.get("remote_host") or show.get("remote_model") or "cloud" in show.get("capabilities", []):
            raise RuntimeError("The model is configured to run remotely")
        entry = next((row for row in read_json(client.get("/api/tags"))["models"] if row["name"] == args.model), {})
        return {
            "version": read_json(client.get("/api/version"))["version"], "digest": entry.get("digest"),
            "details": show["details"], "capabilities": show.get("capabilities") or [],
            "thinking": show.get("thinking") or {},
        }
    entry = next((row for row in read_json(client.get("/v1/models"))["data"] if row["id"] == args.model), None)
    if entry is None:
        raise RuntimeError(f"{args.model} is missing from llama.cpp /v1/models")
    props = read_json(client.get("/props"))
    loaded_context = props["default_generation_settings"]["n_ctx"]
    if loaded_context != args.context:
        raise RuntimeError(f"llama.cpp serves {loaded_context} context tokens. Specify --context {loaded_context}.")
    return {
        "version": props.get("build_info"), "details": entry.get("meta", {}),
        "architecture": entry.get("architecture", {}), "model_path": props.get("model_path"),
        "capabilities": [name for name, enabled in props.get("modalities", {}).items() if enabled],
        "thinking": props.get("chat_template_caps", {}).get("reasoning_effort_levels", []),
    }


def speed_sample(client, args, info, prompt, limit=SPEED_TOKENS):
    messages = [{"role": "user", "content": prompt}]
    payload = {"model": args.model, "messages": messages, "stream": False}
    started = time.monotonic()
    if args.backend == "ollama":
        payload.update(keep_alive="2m", options={"temperature": 0, "seed": 42, "num_ctx": args.context,
                                                  "num_predict": limit})
        if "thinking" in info["capabilities"]:
            values = info["thinking"].get("values", [])
            if not values or False in values:
                payload["think"] = False
            else:
                payload["think"] = "low" if "low" in values else values[0]
        result = read_json(client.post("/api/chat", json=payload))
        count = result.get("eval_count", 0)
        decode_s = result.get("eval_duration", 0) / 1e9
        prompt_tokens = result.get("prompt_eval_count")
        load_s = result.get("load_duration", 0) / 1e9
        finish = result.get("done_reason")
        message = result.get("message", {})
    else:
        payload.update(temperature=0, seed=42, max_tokens=limit, cache_prompt=False,
                       chat_template_kwargs={"enable_thinking": False})
        result = read_json(client.post("/v1/chat/completions", json=payload))
        choice = result["choices"][0]
        timings = result.get("timings", {})
        count = timings.get("predicted_n", 0)
        decode_s = timings.get("predicted_ms", 0) / 1000
        prompt_tokens = timings.get("prompt_n")
        load_s = None
        finish = choice.get("finish_reason")
        message = choice["message"]
    if result.get("model") != args.model:
        raise RuntimeError(f"Expected {args.model}, provider returned {result.get('model')!r}")
    return {
        "generated_tokens": count, "prompt_tokens": prompt_tokens, "decode_seconds": decode_s,
        "tokens_per_second": count / decode_s if decode_s else None,
        "wall_seconds": time.monotonic() - started, "load_seconds": load_s, "finish_reason": finish,
        "thinking_requested": payload.get("think", payload.get("chat_template_kwargs")),
        "reasoning_effort": payload.get("reasoning_effort"),
        "reasoning_present": bool(message.get("reasoning_content") or message.get("thinking")),
    }


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def gpu_used():
    # Pick the discrete card with the largest reported VRAM on Linux.
    devices = list(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total"))
    if devices:
        device = max(devices, key=lambda path: int(path.read_text()))
        return int(device.with_name("mem_info_vram_used").read_text())
    return None


def search_fixture(provider, query, count, *args, **kwargs):
    if not any(term in query.casefold() for term in ("alder", "juniper", "west quay", "ferry", "shuttle")):
        return []
    return [{"url": url, "title": title, "snippet": f"Weekday timetable for {title}.",
             "engine": "fixture"} for url, (title, _) in list(fixtures.WEB_SOURCES.items())[:count]]


def fetch_fixture(url, *args, **kwargs):
    source = fixtures.WEB_SOURCES.get(url)
    if not source:
        return {"success": False, "error": "URL is outside the benchmark web corpus"}
    title, content = source
    return {"success": True, "url": url, "final_url": url, "title": title, "content": content,
            "content_type": "text/html", "links": []}


@contextmanager
def app_runtime(args, info, root):
    workspace = root / "agent_workspace"
    workspace.mkdir()
    # Establish all mutable paths before importing app or any of its modules.
    # This process is dedicated to a single model and exits after the run.
    os.environ.update({
        "PYTHON_DOTENV_DISABLED": "1", "ODYSSEUS_DATA_DIR": str(root),
        "DATABASE_URL": f"sqlite:///{root / 'app.db'}", "AUTH_ENABLED": "true",
        "LOCALHOST_BYPASS": "false", "ODYSSEUS_DISABLE_MCP": "1",
        "ODYSSEUS_EMAIL_FIXTURE": "1", "HF_HUB_OFFLINE": "1",
        "ODYSSEUS_TOOL_INDEX_PREWARM": "0", "ODYSSEUS_MAIL_ATTACHMENTS_DIR": str(root / "mail"),
        "FASTEMBED_CACHE_PATH": str(root / "fastembed"), "ODYSSEUS_OLLAMA_KEEP_ALIVE": "120",
        "ODYSSEUS_BROWSER_MCP_CACHE": str(root / "browser"), "CHROMADB_HOST": "127.0.0.1",
        "CHROMADB_PORT": "1", "OLLAMA_BASE_URL": args.url if args.backend == "ollama" else "",
    })

    from app import app, mcp_manager, memory_manager
    from core.database import ModelEndpoint, SessionLocal
    from fastapi.testclient import TestClient
    from services.search import content, core
    from src import search
    from src import builtin_mcp
    from src.research_navigator import ResearchNavigator
    from src.settings import save_settings

    logging.getLogger().setLevel(logging.WARNING)
    app_thinking = "off"
    if args.thinking == "on":
        levels = info["thinking"] if args.backend == "llamacpp" else info["thinking"].get("values", [])
        app_thinking = "low" if "low" in levels else "auto"
    save_settings({
        "local_context_limit_default": args.context, "local_thinking_effort": app_thinking,
        "agent_max_tool_calls": 8, "search_provider": "searxng", "search_fallback_chain": [],
        "image_gen_enabled": False,
    })
    endpoint_url = args.url if args.backend == "ollama" else args.url + "/v1"
    with SessionLocal.begin() as db:
        db.add(ModelEndpoint(id=ENDPOINT_ID, name="Benchmark model", base_url=endpoint_url,
                             endpoint_kind="ollama" if args.backend == "ollama" else "local",
                             supports_tools=None, model_refresh_mode="manual",
                             owner=fixtures.OWNER))
    def email_environment(base_dir, *, server_id=None):
        return {**python_environment(base_dir, server_id=server_id), **{
            key: os.environ[key] for key in ("ODYSSEUS_DATA_DIR", "ODYSSEUS_EMAIL_FIXTURE",
                                             "DATABASE_URL", "PYTHON_DOTENV_DISABLED")
        }}

    async def email_read_only(qualified_name, arguments):
        if qualified_name not in {"mcp__email__list_email_accounts", "mcp__email__list_emails",
                                  "mcp__email__search_emails", "mcp__email__read_email"}:
            return {"error": "Only email reads are enabled in the benchmark", "exit_code": 1}
        return await call_mcp(qualified_name, arguments)

    python_environment = builtin_mcp.builtin_python_env
    call_mcp = mcp_manager.call_tool
    with ExitStack() as stack:
        stack.enter_context(patch.object(core, "_call_provider", search_fixture))
        stack.enter_context(patch.object(core, "fetch_webpage_content", fetch_fixture))
        stack.enter_context(patch.object(content, "fetch_webpage_content", fetch_fixture))
        stack.enter_context(patch.object(search, "fetch_webpage_content", fetch_fixture))
        stack.enter_context(patch.object(ResearchNavigator, "browser_read", ResearchNavigator.fetch))
        stack.enter_context(patch.object(builtin_mcp, "MCP_DISABLED", False))
        stack.enter_context(patch.object(builtin_mcp, "_BUILTIN_SERVERS", {"email": builtin_mcp._BUILTIN_SERVERS["email"]}))
        stack.enter_context(patch.object(builtin_mcp, "_BUILTIN_NPX_SERVERS", {}))
        stack.enter_context(patch.object(builtin_mcp, "builtin_python_env", email_environment))
        stack.enter_context(patch.object(mcp_manager, "call_tool", email_read_only))
        client = stack.enter_context(TestClient(app, client=("127.0.0.1", 50000)))
        account = {"username": fixtures.OWNER, "password": secrets.token_urlsafe(24)}
        read_json(client.post("/api/auth/setup", json=account))
        read_json(client.post("/api/auth/login", json=account))
        # Account setup purges orphaned notes for the new username.
        fixtures.seed_data(root, memory_manager)
        seeded_note = read_json(client.get("/api/notes/fixture-note"))
        if "zinnia-6714" not in seeded_note.get("content", ""):
            raise RuntimeError("The seeded note is missing its reference value")
        if any(case.id == "email-read" for case in args.cases):
            deadline = time.monotonic() + 15
            while not mcp_manager.resource_identity("mcp__email__read_email"):
                if time.monotonic() >= deadline:
                    raise RuntimeError("The synthetic email MCP server did not register its read tool")
                time.sleep(0.1)
        yield client, workspace, app_thinking


def research_turn(client, args, case):
    started = time.monotonic()
    launch = read_json(client.post("/api/research/start", json={
        "query": case.prompts[0], "model": args.model, "endpoint_id": ENDPOINT_ID,
        "max_rounds": 1, "max_time": 90, "report_length": "brief",
        "category": "comparison", "extraction_concurrency": 1,
        "allowed_domains": ["alder-transit.example.org", "juniper-transit.example.org"],
    }))
    sid = launch["session_id"]
    while time.monotonic() - started < 115:
        status = read_json(client.get(f"/api/research/status/{sid}"))
        if status["status"] in {"completed", "done"}:
            result = read_json(client.post(f"/api/research/result/{sid}"))
            return {
                "answer": result["result"], "wall_seconds": time.monotonic() - started,
                "sources": result["sources"], "navigation": result["navigation_trace"],
                "source_coverage": result["source_coverage"],
            }
        if status["status"] != "running":
            return {"answer": "", "wall_seconds": time.monotonic() - started, "research_status": status}
        time.sleep(0.5)
    read_json(client.post(f"/api/research/cancel/{sid}"))
    return {"answer": "", "wall_seconds": time.monotonic() - started, "research_status": "timeout"}


def chat_turn(client, fields, case):
    started = time.monotonic()
    tools, sources, errors, receipts, approvals, metrics = [], [], [], [], [], []
    answer = ""
    for continuation in range(3):
        approval = None
        response = client.post("/api/chat_stream", data=fields, headers={"X-Tz-Name": "UTC", "X-Tz-Offset": "0"})
        if not response.is_success:
            read_json(response)
        for event in _sse_events(response):
            event_type = event.get("type")
            if event_type == "final_response":
                answer = event.get("content") or answer
            elif isinstance(event.get("delta"), str) and not event.get("thinking"):
                answer += event["delta"]
            if event_type in {"tool_start", "tool_output"}:
                tools.append({key: event[key] for key in ("type", "tool", "command", "output", "exit_code")
                              if key in event})
            if event_type == "tool_output":
                sources.extend(event.get("web_sources") or [])
            if event_type in {"search_sources", "web_sources", "research_sources", "sources"}:
                sources.extend(event.get("data") or event.get("sources") or [])
            if event_type in {"error", "parse_error"}:
                errors.append(event)
            if event_type == "metrics":
                data = event.get("data") or {}
                metrics.append({key: data[key] for key in METRICS if key in data})
                receipts.extend({key: receipt.get(key) for key in ("provider_tool", "tool", "arguments", "outcome")}
                                for receipt in data.get("action_receipts", []))
                for tool_event in data.get("tool_events", []):
                    sources.extend(tool_event.get("sources") or [])
                    sources.extend(tool_event.get("web_sources") or [])
                    tool_result = {"type": "tool_output", **{
                        key: tool_event[key] for key in ("tool", "command", "output", "exit_code")
                        if key in tool_event
                    }}
                    if tool_result not in tools:
                        tools.append(tool_result)
            approval = approval or _tool_approval_from_event(event)
        if not approval:
            break
        action = approval.get("action") or {}
        approved = continuation < 2 and canonical_tool(action.get("tool")) in case.tools
        approvals.append({"action": action, "approved": approved})
        if not approved:
            break
        answer = ""
        fields = {**fields, "tool_approval_id": approval["approval_id"], "tool_approval_decision": "approve"}
    return {
        "answer": answer, "wall_seconds": time.monotonic() - started, "tools": tools,
        "metrics": metrics, "errors": errors, "receipts": receipts, "sources": sources, "approvals": approvals,
    }


def canonical_tool(tool):
    return tool.removeprefix("mcp__email__") if isinstance(tool, str) else tool


def chat_case(client, args, root, app_thinking, case):
    from routes.chat_routes import _REQUESTED_DISABLED_TOOLS_MAX
    from src.tool_capabilities import KNOWN_CAPABILITY_TOOLS

    workspace = root / case.id
    workspace.mkdir()
    fields = {
        "name": f"Benchmark {case.id}", "endpoint_id": ENDPOINT_ID, "model": args.model,
        "skip_validation": "true", "rag": "false",
    }
    if case.state == "file":
        fields["cwd"] = str(workspace)
        (workspace / "manifest.txt").write_text("depot=Juniper\nretry_limit=2\nowner=Mara\n", encoding="utf-8")
    sid = read_json(client.post("/api/session", data=fields))["id"]
    web = case.state == "web"
    disabled_tools = sorted(KNOWN_CAPABILITY_TOOLS - fixtures.TOOLS)
    if len(disabled_tools) > _REQUESTED_DISABLED_TOOLS_MAX:
        raise RuntimeError("The benchmark's tool denylist exceeds the chat route limit")
    read_json(client.put(f"/api/session/{sid}/assistant", json={
        "search_mode": "always" if web else "off", "thinking": app_thinking,
        "context_limits": {args.model: args.context},
    }))
    fields = {
        "session": sid, "mode": case.mode, "selected_endpoint_id": ENDPOINT_ID,
        "selected_model": args.model, "thinking_mode": args.thinking, "temperature": "0",
        "use_web": str(web).lower(), "allow_web_search": str(web).lower(),
        "use_rag": "false", "allow_bash": "false",
        "disabled_tools": json.dumps(disabled_tools),
    }
    if args.backend == "llamacpp" and app_thinking == "low":
        fields["reasoning_effort"] = "low"
    if case.state == "file":
        fields["workspace"] = str(workspace)
    document_id = None
    if case.state == "document":
        document_id = read_json(client.post("/api/document", json={
            "session_id": sid, "title": fixtures.DOC_TITLE, "content": fixtures.DOC_BEFORE,
            "language": "markdown",
        }))["id"]
        fields["active_doc_id"] = document_id
    if case.attachment:
        upload = read_json(client.post("/api/upload", data={"session_id": sid},
                                       files={"files": fixtures.attachment(case.attachment)}))
        fields["attachments"] = json.dumps([upload["files"][0]["id"]])

    turns = [chat_turn(client, {**fields, "message": prompt}, case) for prompt in case.prompts]
    return turns, fixtures.state_evidence(case, workspace, document_id)


def run_case(client, args, root, app_thinking, case, info):
    if case.attachment == "image" and "vision" not in info["capabilities"]:
        return {"status": "unsupported", "reason": "provider does not advertise vision"}
    if case.mode == "research":
        turns, observed = [research_turn(client, args, case)], None
    else:
        turns, observed = chat_case(client, args, root, app_thinking, case)
    return grade_case(case, turns, observed, args.model)


def grade_case(case, turns, observed, model):
    answer = turns[-1]["answer"]
    checks = fixtures.score(case, answer, observed, turns[-1].get("sources", []))
    if case.tools:
        executed = [event for turn in turns for event in turn["tools"]
                    if event["type"] == "tool_output"
                    and event.get("exit_code") in (0, None)
                    and event.get("output")
                    and not str(event["output"]).lstrip().lower().startswith(("error", "waiting for"))]
        checks["expected tool executed"] = any(canonical_tool(event.get("tool")) in case.tools for event in executed)
    if case.mode == "chat":
        checks["no tools used"] = not any(turn["tools"] for turn in turns)
    if case.id == "chat-followup":
        checks["first reply is OK"] = turns[0]["answer"].strip().casefold().rstrip(".") == "ok"

    errors = [error for turn in turns for error in turn.get("errors", [])]
    errors.extend(turn["research_status"] for turn in turns if turn.get("research_status"))
    routed_models = {model for turn in turns for metric in turn.get("metrics", [])
                     for model in [metric.get("model"), *metric.get("round_models", [])] if model}
    bad_route = sorted(routed_models - {model})
    return {
        "status": "error" if errors or bad_route else ("pass" if all(checks.values()) else "fail"),
        "checks": checks, "state": observed, "routed_models": sorted(routed_models), "wrong_models": bad_route,
        "wall_seconds": sum(turn["wall_seconds"] for turn in turns), "turns": turns,
    }


def benchmark(args):
    with httpx.Client(base_url=args.url, timeout=180, trust_env=False) as client:
        info = provider_info(client, args)
        result = {
            "model": args.model, "backend": args.backend, "provider": info, "url": args.url,
            "context": args.context, "workflow_thinking": args.thinking,
            "started_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "selected_cases": [case.id for case in args.cases], "cases": {}, "speed": [],
            "gpu_used_before_bytes": gpu_used(),
        }
        args.output.parent.mkdir(exist_ok=True, parents=True)
        if args.output.exists():
            raise ValueError(f"{args.output} already exists. Choose a new output file.")
        atomic_json(args.output, result)
        previously_loaded = set()
        if args.backend == "ollama":
            previously_loaded = {model["name"] for model in read_json(client.get("/api/ps"))["models"]}
        try:
            if not args.skip_speed:
                result["warmup"] = speed_sample(client, args, info, SPEED_PROMPTS[0], limit=32)
                if args.backend == "ollama":
                    result["ollama_residency"] = read_json(client.get("/api/ps"))["models"]
                result["gpu_used_after_load_bytes"] = gpu_used()
                for prompt in SPEED_PROMPTS:
                    sample = speed_sample(client, args, info, prompt)
                    result["speed"].append(sample)
                    atomic_json(args.output, result)
                    print(f"{args.model} speed {sample['tokens_per_second'] or 0:.2f} tok/s "
                          f"({sample['generated_tokens']} tokens)", flush=True)
                rates = [sample["tokens_per_second"] for sample in result["speed"]
                         if sample["generated_tokens"] >= MIN_SAMPLE_TOKENS and sample["tokens_per_second"]]
                if len(rates) == len(SPEED_PROMPTS):
                    result["median_tokens_per_second"] = median(rates)
                    result["speed_pass"] = result["median_tokens_per_second"] > MIN_TPS
                atomic_json(args.output, result)

            if args.cases:
                with tempfile.TemporaryDirectory(prefix="ody-model-bench-") as directory:
                    with app_runtime(args, info, Path(directory)) as (app, workspace, thinking):
                        result["workflow_thinking_preference"] = thinking
                        for case in args.cases:
                            try:
                                row = run_case(app, args, workspace, thinking, case, info)
                            except (httpx.HTTPError, RuntimeError) as exc:
                                row = {"status": "error", "reason": str(exc)}
                            result["cases"][case.id] = {"area": case.area, "prompts": case.prompts, **row}
                            atomic_json(args.output, result)
                            print(f"{args.model} {case.id}: {row['status']}", flush=True)
        finally:
            if args.backend == "ollama" and args.model not in previously_loaded:
                read_json(client.post("/api/generate", json={"model": args.model, "keep_alive": 0}))
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(args.output, result)


def compare(paths, output):
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    comparable = set.intersection(*[
        {name for name, row in result["cases"].items() if row["status"] != "unsupported"}
        for result in results
    ])
    headers = [
        "Model", "Runtime", "Context", "Median tok/s", "Speed >30",
        "Shared cases passed", "Supported cases passed", "Median workflow seconds",
    ]
    rows = []
    for path, result in zip(paths, results, strict=True):
        cases = result["cases"]
        supported = [row for row in cases.values() if row["status"] != "unsupported"]
        timings = [row["wall_seconds"] for row in supported
                   if "wall_seconds" in row and row["status"] != "error"]
        rate = result.get("median_tokens_per_second")
        route = f"[{result['model']}](<{os.path.relpath(path.absolute(), output.parent.absolute())}>)"
        speed = "—" if rate is None else ("Yes" if result["speed_pass"] else "No")
        shared = sum(cases[name]["status"] == "pass" for name in comparable)
        rows.append([
            route, result["backend"], f"{result['context']:,}",
            f"{rate:.2f}" if rate is not None else "—", speed,
            f"{shared}/{len(comparable)}" if comparable else "—",
            f"{sum(row['status'] == 'pass' for row in supported)}/{len(supported)}" if supported else "—",
            f"{median(timings):.2f}" if timings else "—",
        ])

    def markdown_table(columns, entries):
        return [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *["| " + " | ".join(entry) + " |" for entry in entries],
        ]

    lines = ["# Odysseus local model benchmark", "", *markdown_table(headers, rows), ""]
    lines += [
        "Shared cases are present and supported in every input run. Errors count as unpassed and appear in the matrix.",
        "The speed gate uses three warm provider decode samples of at least 128 generated tokens each.",
        "Workflow times include the app, model and any tool or approval continuations.",
        "",
        "## Workflow results",
        "",
    ]
    case_order = dict.fromkeys(name for result in results for name in result["cases"])
    matrix = [[name, *[result["cases"].get(name, {}).get("status", "—") for result in results]]
              for name in case_order]
    lines.extend(markdown_table(["Case", *[row["model"] for row in results]], matrix))
    lines.append("")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Exact ID from the local provider")
    parser.add_argument("--compare", nargs="+", type=Path, help="Write a Markdown comparison of result JSON files")
    parser.add_argument("--backend", choices=["ollama", "llamacpp"], default="ollama")
    parser.add_argument("--url", type=local_url, help="Loopback provider root without /v1 or /api")
    parser.add_argument("--context", type=int, default=32768, help="Provider context in tokens")
    parser.add_argument("--thinking", choices=["on", "off"], default="on", help="Workflow thinking mode")
    parser.add_argument("--output", type=Path, required=True, help="New results JSON or comparison Markdown file")
    parser.add_argument("--case", action="append", choices=[case.id for case in fixtures.CASES],
                        help="Select specific cases (repeatable, defaults to all)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--speed-only", action="store_true")
    modes.add_argument("--skip-speed", action="store_true")
    args = parser.parse_args()
    if args.compare:
        if args.model:
            parser.error("--compare and --model cannot be combined")
        compare(args.compare, args.output)
        return
    if not args.model:
        parser.error("--model is required to run the benchmark")
    if not 1024 <= args.context <= 262144:
        parser.error("--context must be from 1024 to 262144")
    args.url = args.url or ("http://127.0.0.1:11434" if args.backend == "ollama" else "http://127.0.0.1:18084")
    args.cases = [] if args.speed_only else [case for case in fixtures.CASES if not args.case or case.id in args.case]
    benchmark(args)


if __name__ == "__main__":
    main()
