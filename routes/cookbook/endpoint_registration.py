"""Auto-register Cookbook-served models as model endpoints."""

import json
import logging
import re
import uuid

from routes.cookbook_helpers import ServeRequest

logger = logging.getLogger(__name__)


def _auto_register_image_endpoint(
    req: ServeRequest,
    remote: str | None,
    serve_session_id: str | None = None,
) -> str | None:
    """Register a diffusion model as an image endpoint so it appears in the model selector."""
    from core.database import SessionLocal, ModelEndpoint
    from routes.model_routes import _normalize_model_ids
    from src.settings import load_settings, save_settings

    # Parse port from command (--port NNNN), default 8100 for diffusion_server
    port_match = re.search(r'--port\s+(\d+)', req.cmd)
    port = int(port_match.group(1)) if port_match else 8100

    # Determine host
    if remote:
        # SSH alias — use as hostname (Tailscale resolves it later)
        host = remote.split("@")[-1] if "@" in remote else remote
    else:
        host = "localhost"

    base_url = f"http://{host}:{port}/v1"

    # Friendly display name from repo_id
    short_name = req.repo_id.split("/")[-1] if "/" in req.repo_id else req.repo_id
    display_name = f"{short_name} (image)"
    pinned_models = [req.repo_id] if req.repo_id else []

    db = SessionLocal()
    try:
        # Check for existing endpoint with same base_url — update it
        existing = db.query(ModelEndpoint).filter(ModelEndpoint.base_url == base_url).first()
        if existing:
            existing.is_enabled = True
            existing.model_type = "image"
            # Follow the newly served model unless the user renamed the endpoint.
            pinned_names = {f"{m.split('/')[-1]} (image)" for m in _normalize_model_ids(existing.pinned_models)}
            if existing.name in pinned_names:
                existing.name = display_name
            existing.endpoint_kind = "local"
            existing.model_refresh_mode = "manual"
            existing.cookbook_serve_session_id = serve_session_id
            if pinned_models:
                existing.cached_models = json.dumps(pinned_models)
                existing.pinned_models = json.dumps(pinned_models)
            db.commit()
            settings = load_settings()
            if settings.get("image_gen_enabled") is not True:
                settings["image_gen_enabled"] = True
                save_settings(settings)
            logger.info(f"Updated existing image endpoint: {base_url}")
            return existing.id

        ep_id = f"img-{uuid.uuid4().hex[:8]}"
        ep = ModelEndpoint(
            id=ep_id,
            name=display_name,
            base_url=base_url,
            api_key=None,
            is_enabled=True,
            model_type="image",
            endpoint_kind="local",
            model_refresh_mode="manual",
            cached_models=json.dumps(pinned_models) if pinned_models else None,
            pinned_models=json.dumps(pinned_models) if pinned_models else None,
            cookbook_serve_session_id=serve_session_id,
        )
        db.add(ep)
        db.commit()
        settings = load_settings()
        settings["image_gen_enabled"] = True
        if not settings.get("image_model"):
            settings["image_model"] = req.repo_id
        save_settings(settings)
        logger.info(f"Auto-registered image endpoint: {display_name} @ {base_url}")
        return ep_id
    except Exception as e:
        logger.error(f"Failed to auto-register image endpoint: {e}")
        db.rollback()
        return None
    finally:
        db.close()


def _llm_endpoint_base_url(cmd: str | None, remote: str | None, *, ollama_url: str | None = None) -> tuple[str, bool]:
    """Return ``(base_url, is_ollama)`` for a Cookbook-served LLM endpoint.

    Ollama serves register against the native API root (``http://host:port``,
    no ``/v1``) so chat uses ``/api/chat``; other engines are
    OpenAI-compatible at ``/v1``. ``ollama_url`` is the already-running daemon
    a serve reused instead of starting a second one.
    """
    cmd = cmd or ""
    is_ollama = "ollama" in cmd.lower()
    if is_ollama and ollama_url:
        return ollama_url.rstrip("/"), True
    # Port: ordered fallbacks so we match whatever the user actually
    # asked for, not a hardcoded default:
    #   1. explicit `--port N`  (vllm / sglang / llama-server)
    #   2. `OLLAMA_HOST=host:port`  (the way Ollama specifies its bind)
    #   3. fallback by backend (11434 ollama / 8080 llama.cpp)
    port_match = re.search(r"--port(?:=|\s+)(\d+)", cmd)
    ollama_host_match = re.search(r"OLLAMA_HOST=[^\s]{0,253}?:(\d+)", cmd)
    if port_match:
        port = int(port_match.group(1))
    elif ollama_host_match:
        port = int(ollama_host_match.group(1))
    elif is_ollama:
        port = 11434
    else:
        port = 8080  # llama.cpp's llama-server default — the Apple Silicon path
    # The cookbook tmux for local serves runs INSIDE the odysseus container,
    # so the in-container backend reaches it at `localhost`. The Ollama
    # sidecar containers live on the Docker host. Remote serves use the SSH
    # host alias.
    if remote:
        host = remote.split("@")[-1] if "@" in remote else remote
    elif re.search(r"\bdocker\s+exec\s+(?:ollama-rocm|ollama-test)\b", cmd):
        host = "host.docker.internal"
    else:
        host = "localhost"
    if is_ollama:
        return f"http://{host}:{port}", True
    return f"http://{host}:{port}/v1", False


def _auto_register_llm_endpoint(
    req: ServeRequest,
    remote: str | None,
    serve_session_id: str | None = None,
    *,
    ollama_url: str | None = None,
) -> str | None:
    """Register a freshly-served LLM as a model endpoint so it appears in the
    model picker without a manual /setup step — the text-model sibling of
    _auto_register_image_endpoint.

    Cookbook serve commands launch llama.cpp's llama-server, vLLM, SGLang
    (OpenAI-compatible, registered at /v1) or Ollama (registered at its
    native API root with endpoint_kind="ollama"). The picker auto-discovers
    the model ids and dims the endpoint until the server is reachable, so
    registering immediately (before the server finishes loading) is safe.
    """
    logger.info(
        f"_auto_register_llm_endpoint: ENTRY repo_id={req.repo_id!r} "
        f"remote={remote!r} cmd_prefix={req.cmd[:80]!r}"
    )
    from core.database import SessionLocal, ModelEndpoint
    from routes.model_routes import _normalize_model_ids

    # OLLAMA_HOST=host:port is honoured, so a user who moved Ollama to
    # 11435 to avoid a systemd Ollama gets the port they asked for.
    base_url, is_ollama_endpoint = _llm_endpoint_base_url(req.cmd, remote, ollama_url=ollama_url)

    short_name = req.repo_id.split("/")[-1] if "/" in req.repo_id else req.repo_id
    launch_name = (getattr(req, "launch_name", None) or "").strip()
    display_name = launch_name or short_name or "Local model"
    is_mlx_deepseek_v4 = (
        "mlx_lm.server" in (req.cmd or "")
        and "deepseek-v4" in ((req.repo_id or "") + " " + (req.cmd or "")).lower()
    )
    mlx_shim_model_id = ""
    if is_mlx_deepseek_v4 and short_name:
        home_match = re.search(r"((?:/Users|/home)/[^/\s'\"]+)", req.cmd or "")
        remote_home = home_match.group(1) if home_match else ""
        if remote_home:
            mlx_shim_model_id = f"{remote_home}/.cache/odysseus/mlx-shims/{short_name}"

    # If the serve command opts models into OpenAI tool-calling, record it so
    # agent_loop trusts emitted tool_calls instead of the name heuristic.
    supports_tools = True if (
        "--enable-auto-tool-choice" in req.cmd
        or (req.cmd or "").lstrip().startswith("strata ")
    ) else None
    # Pin the model the user launched for every Cookbook-created LLM
    # endpoint, not just Ollama. Some OpenAI-compatible servers report a
    # deployment alias from /v1/models, and a stale server can answer on the
    # same port while the new launch failed. Keeping the requested model id
    # pinned makes the picker reflect the actual launch intent.
    # Ajax is a base model plus an adapter that vLLM serves under its own name;
    # the folder name would not be a valid model id there.
    ajax_adapter = re.search(r"\bvllm\s+serve\b.*\s--lora-modules\s+['\"]?(Ajax)=", req.cmd or "", re.S)
    # mlx-vlm only answers to the exact --model value it was started with.
    mlx_vlm_model = re.search(r"mlx_vlm_server\.py\b.*?\s--model\s+('[^']+'|\"[^\"]+\"|\S+)", req.cmd or "", re.S)
    # A server started with its own model name answers to that one, not to the repo.
    server_name = re.search(r"\s(?:--alias|--served-model-name)[\s=]+['\"]?([^\s'\"]+)", req.cmd or "")
    launched_model = (
        mlx_shim_model_id
        or (ajax_adapter.group(1) if ajax_adapter else "")
        or (mlx_vlm_model.group(1).strip("'\"") if mlx_vlm_model else "")
        or (server_name.group(1) if server_name else "")
        or req.repo_id
    )
    pinned_models = [launched_model] if launched_model else []
    # Ajax was built to work with the tool router. The mode only takes effect while a router answers,
    # and the router may start after this registration.
    from src.ajax_model import is_ajax_model
    tool_modes = {launched_model: "spec"} if is_ajax_model(launched_model or short_name) else {}

    # Launch registration must not delete other endpoints.
    # Matching names, model pins, and failed probes do not prove that
    # another serve has stopped. Lifecycle cleanup owns termination.
    db = SessionLocal()
    try:
        # Reuse an endpoint already pointed at this URL instead of duplicating.
        existing = db.query(ModelEndpoint).filter(ModelEndpoint.base_url == base_url).first()
        if existing is None and is_ollama_endpoint:
            # Same Ollama server registered through its /v1 surface (e.g. a
            # hand-added http://host.docker.internal:11434/v1). Reuse that
            # row as-is; existing endpoints are not migrated automatically.
            from src.ollama_admin import ollama_root as _ollama_root
            _root = _ollama_root(base_url)
            existing = next(
                (row for row in db.query(ModelEndpoint).all()
                 if (row.model_type or "llm") != "image" and _ollama_root(row.base_url) == _root),
                None,
            )
            if existing is not None:
                base_url = existing.base_url
        if existing:
            existing.is_enabled = True
            existing.model_type = "llm"
            # Cookbook rows follow the newly served model unless the user
            # renamed the endpoint. A hand-added row (for example the
            # user's own Ollama endpoint a serve reused) keeps its label.
            pinned_names = {m.split("/")[-1] for m in _normalize_model_ids(existing.pinned_models)}
            # Ajax is pinned as "Ajax" but listed under its download name.
            from_ajax = any(map(is_ajax_model, pinned_names)) and re.fullmatch(r"Ajax-9B(?:-[\w.]+)*", existing.name or "")
            if (str(existing.id or "").startswith("local-") and (launch_name or existing.name in pinned_names)) or from_ajax:
                existing.name = display_name
            existing.endpoint_kind = "local"
            existing.model_refresh_mode = "auto"
            # A reused endpoint belongs to the newest serve session.
            existing.cookbook_serve_session_id = serve_session_id
            if launched_model:
                # Pins represent model selection, not launch history.
                existing_pins = _normalize_model_ids(
                    existing.pinned_models
                )
                if launched_model != req.repo_id and req.repo_id in existing_pins:
                    # Saved by an older version: the same model under a second name.
                    existing_pins.remove(req.repo_id)
                if launched_model not in existing_pins:
                    existing_pins.append(launched_model)
                existing.pinned_models = json.dumps(existing_pins)
            if is_ollama_endpoint:
                existing.endpoint_kind = "ollama"
                if pinned_models:
                    existing.cached_models = json.dumps(pinned_models)
            elif (req.cmd or "").lstrip().startswith("strata "):
                existing.endpoint_kind = "strata"
            if supports_tools is not None:
                existing.supports_tools = supports_tools
            if tool_modes:
                # A mode the user already chose for this model wins.
                try:
                    chosen = json.loads(existing.model_tool_modes or "{}")
                except ValueError:
                    chosen = {}
                existing.model_tool_modes = json.dumps({**tool_modes, **chosen})
            db.commit()
            logger.info(f"Updated existing local model endpoint: {base_url}")
            # Re-probe so cached_models matches what the server actually
            # serves right now (the URL may have stayed the same but the
            # model behind it changed across launches).
            try:
                if mlx_shim_model_id:
                    existing.cached_models = json.dumps([mlx_shim_model_id])
                    existing.pinned_models = json.dumps([mlx_shim_model_id])
                    db.commit()
                else:
                    from routes.model_routes import _probe_endpoint
                    import json as _json2
                    probed = _probe_endpoint(base_url, existing.api_key, timeout=5)
                    if probed:
                        existing.cached_models = _json2.dumps(probed)
                        db.commit()
            except Exception as _pe:
                logger.warning(f"Re-probe failed for {base_url}: {_pe!r}")
            return existing.id

        ep_id = f"local-{uuid.uuid4().hex[:8]}"
        ep = ModelEndpoint(
            id=ep_id,
            name=display_name,
            base_url=base_url,
            api_key=None,
            is_enabled=True,
            model_type="llm",
            endpoint_kind=(
                "ollama" if is_ollama_endpoint
                else "strata" if (req.cmd or "").lstrip().startswith("strata ")
                else "local"
            ),
            model_refresh_mode="auto",
            cached_models=json.dumps(pinned_models) if pinned_models else None,
            pinned_models=json.dumps(pinned_models) if pinned_models else None,
            supports_tools=supports_tools,
            model_tool_modes=json.dumps(tool_modes) if tool_modes else None,
            cookbook_serve_session_id=serve_session_id,
        )
        db.add(ep)
        db.commit()
        logger.info(f"Auto-registered local model endpoint: {display_name} @ {base_url}")
        # Probe /v1/models NOW and write cached_models so the chat
        # picker actually shows the model on the next /api/models
        # call. Without this immediate probe, the endpoint has empty
        # cached_models until the next background refresh fires (up
        # to a minute later) and the picker shows nothing — even
        # though the endpoint is in the DB and the server is up.
        try:
            if mlx_shim_model_id:
                ep.cached_models = json.dumps([mlx_shim_model_id])
                ep.pinned_models = json.dumps([mlx_shim_model_id])
                db.commit()
                logger.info(f"Auto-register: pinned MLX DeepSeek-V4 shim model @ {base_url}")
            else:
                from routes.model_routes import _probe_endpoint
                import json as _json2
                probed = _probe_endpoint(base_url, None, timeout=5)
                if probed:
                    ep.cached_models = _json2.dumps(probed)
                    db.commit()
                    logger.info(f"Auto-register: probed {len(probed)} models @ {base_url}")
        except Exception as _pe:
            logger.warning(f"Auto-register: probe-after-create failed for {base_url}: {_pe!r}")
        return ep_id
    except Exception as e:
        logger.error(f"Failed to auto-register local model endpoint: {e}")
        db.rollback()
        return None
    finally:
        db.close()
