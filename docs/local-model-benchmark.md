# Local model benchmark

The benchmark runs the same synthetic tasks through Odysseus's authenticated chat, upload, document, and Deep Research endpoints. It evaluates model and app behavior together. A separate set of requests measures generation speed directly through Ollama or llama.cpp.

## Run it

From the repository root, use the Python environment that runs Odysseus. The local model servers must already be running. Run one model at a time on a shared GPU.

```bash
venv/bin/python scripts/benchmark_local_models.py \
  --model gemma4:26b \
  --output reports/local-model-benchmark/run/gemma4-26b.json

venv/bin/python scripts/benchmark_local_models.py \
  --backend llamacpp --url http://127.0.0.1:18084 \
  --model qwen4-35b-a3b \
  --output reports/local-model-benchmark/run/qwen4.json

venv/bin/python scripts/benchmark_local_models.py \
  --compare reports/local-model-benchmark/run/gemma4-26b.json \
            reports/local-model-benchmark/run/qwen4.json \
  --output reports/local-model-benchmark/run/comparison.md
```

Ollama defaults to port 11434 and the llama.cpp example defaults to port 18084. Use `--url` for another loopback port and `--context` to match a different server context size. The default is 32,768 tokens. Use `--speed-only` for a throughput check, `--skip-speed` for workflows alone, or `--case notes-read --case document-edit` for a focused run. Each run takes a new output file and checkpoints after every speed sample and workflow.

A llama.cpp server can keep its model loaded after the run. On a shared GPU, run it last or wait for its normal idle unload before switching runtimes. The runner unloads an Ollama model it loaded itself.

## What it measures

| Area                        | Checks                                                                                               |
| --------------------------- | ---------------------------------------------------------------------------------------------------- |
| Chat                        | Exact JSON and arithmetic, follow-up recall, and no agent tool calls                                 |
| Attachments and vision      | CSV aggregation with a cancelled row and visual reading of a synthetic chart                         |
| Notes, documents, workspace | Retrieve a private fixture, create a note, and verify exact edits in the stored document and file    |
| Calendar, tasks, memory     | Retrieve fixture details, distinguish a paused task, and verify a remembered fact was saved          |
| Email                       | Extract two values from a synthetic inbox and write a two-sentence draft                             |
| Web and Deep Research       | Verify answer facts, citations to returned sources, and a recommendation consistent with the sources |

The workflow score is one pass per case when every check passes. The comparison marks unsupported features and execution errors explicitly. It also reports scores on the cases supported by every compared model. The JSON contains prompts, final answers, checks, tool results, approval continuations, source evidence, and available Odysseus timing and model attribution.

Workflow runs use a fresh, in-process app instance with its own database, upload directory, and workspace. Search and page retrieval use a fixed two-source corpus. The built-in email MCP server runs in fixture mode with reads only. The runner approves a pending tool action only when that synthetic case explicitly tests the tool. Shell execution, public web retrieval, real inboxes, vector RAG, live calendar sync, browser UI, and image generation are outside this suite. Vision input is tested when the provider advertises it.

## Speed and interpretation

After one warm-up, each provider generates up to 192 tokens for each of three fixed prompts. The strict performance gate is a median **above 30 tokens/s** across three samples with at least 128 generated tokens each. It uses Ollama's `eval_count / eval_duration` or llama.cpp's generated-token count over decode time. This excludes prompt processing, model loading, tool calls, and application overhead. Workflow wall time is measured separately.

The default chat profile requests thinking and asks for low effort when the provider advertises it. Deep Research uses the app's research settings. The speed probe requests thinking off where available and low effort for GPT-OSS. The benchmark records whether the provider returned reasoning during each speed probe. Quantization, model build, context, requested thinking settings, speed samples, and GPU memory observations are included with the run. Repeat the workflow suite under the same settings to assess variation.
