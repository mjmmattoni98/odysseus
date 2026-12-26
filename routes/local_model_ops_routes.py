"""Cookbook/local-model operations inspired by Strata's operator workflow."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from core.middleware import require_admin
from routes.cookbook_helpers import _validate_include, _validate_local_dir, _validate_repo_id, load_stored_hf_token
from src.auth_helpers import require_user


class DownloadPlanRequest(BaseModel):
    repo_id: str
    include: str | None = None
    local_dir: str | None = None
    required_ram_gb: float | None = None
    required_vram_gb: float | None = None


class DownloadVerifyRequest(BaseModel):
    repo_id: str
    include: str | None = None


class ServeInspectRequest(BaseModel):
    base_url: str
    engine: str | None = None
    model: str | None = None
    api_key: str | None = None


def setup_local_model_ops_routes() -> APIRouter:
    router = APIRouter()

    @router.post("/api/model/download/plan")
    async def download_plan(request: Request, req: DownloadPlanRequest, owner: str = Depends(require_user)):
        require_admin(request)
        repo_id = _validate_repo_id(req.repo_id)
        include = _validate_include(req.include)
        local_dir = _validate_local_dir(req.local_dir)
        from src.model_download_integrity import plan_download

        ram = vram = None
        try:
            from services.hwfit.hardware import detect_system
            hw = detect_system() or {}
            ram = hw.get("available_ram_gb")
            vram = hw.get("gpu_vram_gb")
        except Exception:
            pass
        try:
            return plan_download(
                repo_id,
                include=include,
                local_dir=local_dir,
                token=load_stored_hf_token() or "",
                required_ram_gb=req.required_ram_gb,
                required_vram_gb=req.required_vram_gb,
                available_ram_gb=ram,
                available_vram_gb=vram,
            )
        except Exception as exc:
            raise HTTPException(502, f"Could not build download plan: {exc}") from exc

    @router.post("/api/model/download/verify")
    async def download_verify(request: Request, req: DownloadVerifyRequest, owner: str = Depends(require_user)):
        require_admin(request)
        repo_id = _validate_repo_id(req.repo_id)
        include = _validate_include(req.include)
        from src.model_download_integrity import verify_download

        try:
            return verify_download(repo_id, include=include, token=load_stored_hf_token() or "")
        except Exception as exc:
            raise HTTPException(502, f"Could not verify download: {exc}") from exc

    @router.post("/api/cookbook/serve-status")
    async def cookbook_serve_status(request: Request, req: ServeInspectRequest):
        require_admin(request)
        from src.strata_runtime import serve_status

        return serve_status(req.base_url, api_key=req.api_key or "", engine=req.engine or "")

    @router.post("/api/cookbook/tool-check")
    async def cookbook_tool_check(request: Request, req: ServeInspectRequest):
        require_admin(request)
        from src.strata_runtime import check_tool_call

        return check_tool_call(req.base_url, req.model or "", api_key=req.api_key or "")

    @router.post("/api/cookbook/unload")
    async def cookbook_unload(request: Request, req: ServeInspectRequest):
        require_admin(request)
        from src.strata_runtime import unload_model

        return unload_model(req.base_url, api_key=req.api_key or "", engine=req.engine or "")

    return router
