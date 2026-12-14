"""FastAPI application for GNFS GPU Sieving & Optimization Laboratory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import jobs, wsl_bridge

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="GNFS GPU Lab", version="1.0.0")
job_manager = jobs.JobManager()


class MurphyERequest(BaseModel):
    poly_path: Optional[str] = None
    poly_text: Optional[str] = None
    bf: float = Field(default=2.1e9, gt=1.0)
    bg: float = Field(default=1.8e9, gt=1.0)
    area: float = Field(default=2.4e19, gt=1.0)
    samples: int = Field(default=1000, ge=100, le=10000)


class PolyselectJobRequest(BaseModel):
    n: Optional[str] = None
    digits: int = Field(default=190, ge=80, le=260)
    degree: int = Field(default=5, ge=4, le=6)
    P: int = Field(default=100000, ge=1000, le=2000000)
    admax: int = Field(default=8000, ge=500, le=200000)
    ropteffort: int = Field(default=2, ge=1, le=5)
    threads: int = Field(default=8, ge=1, le=16)
    wall_timeout: int = Field(default=300, ge=30, le=1200)
    save_name: str = "lab_custom"


class QSamplingJobRequest(BaseModel):
    poly_path: str
    csize: str = Field(default="c195", pattern=r"^c\d{3}$")
    siever: str = Field(default="glas", pattern=r"^(glas|las|both)$")
    n_per_block: int = Field(default=5, ge=1, le=45)
    threads: int = Field(default=8, ge=1, le=16)
    wall_timeout: int = Field(default=300, ge=30, le=900)
    lambda0: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    lambda1: Optional[float] = Field(default=None, ge=1.0, le=5.0)


class LadderJobRequest(BaseModel):
    frm: str = Field(default="c150", pattern=r"^c\d{3}$")
    to: str = Field(default="c240", pattern=r"^c\d{3}$")
    max_rungs: int = Field(default=1, ge=1, le=22)


@app.get("/")
def index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store"},
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "gnfs-gpu-lab",
        "active_gpu_job": job_manager.active_gpu_job(),
    }


@app.get("/api/gpu/live")
def gpu_live() -> Dict[str, Any]:
    return wsl_bridge.get_live_gpu()


@app.get("/api/gpu/history")
def gpu_history() -> Dict[str, Any]:
    return wsl_bridge.read_native_vram_history()


@app.get("/api/ladder")
def ladder_summary() -> Dict[str, Any]:
    try:
        return wsl_bridge.read_ladder_results()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/ladder/{basamak}/inspect")
def ladder_inspect(basamak: str) -> Dict[str, Any]:
    try:
        return wsl_bridge.inspect_ladder_rung(basamak)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/params")
def params_catalog() -> Dict[str, Any]:
    try:
        return wsl_bridge.read_params_catalog()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/journal")
def research_journal() -> Dict[str, Any]:
    try:
        return wsl_bridge.read_research_journal()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/paper/download")
def download_paper_draft():
    paper_path = wsl_bridge.REPORTS_DIR / "PAPER_DRAFT.md"
    if not paper_path.exists():
        raise HTTPException(status_code=404, detail="PAPER_DRAFT.md bulunamadı.")
    return FileResponse(
        paper_path,
        media_type="text/markdown; charset=utf-8",
        filename="GNFS_GPU_Lab_Makale_Taslagi.md",
    )


@app.get("/api/polys")
def polys_list() -> Dict[str, Any]:
    try:
        return wsl_bridge.list_poly_files()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/polys/content")
def poly_content(path: str = Query(..., min_length=5)) -> Dict[str, Any]:
    try:
        return wsl_bridge.read_poly_content(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/files/inspect")
def file_inspect(path: str = Query(..., min_length=5), max_lines: int = Query(default=250, ge=20, le=800)) -> Dict[str, Any]:
    try:
        return wsl_bridge.read_allowed_file(path, max_lines=max_lines)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/murphy-e")
def murphy_e(req: MurphyERequest) -> Dict[str, Any]:
    if not req.poly_path and not req.poly_text:
        raise HTTPException(status_code=400, detail="poly_path veya poly_text gereklidir.")
    try:
        return wsl_bridge.evaluate_murphy_e(
            req.poly_path, req.poly_text, bf=req.bf, bg=req.bg, area=req.area, samples=req.samples
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/polyselect")
def start_polyselect(req: PolyselectJobRequest) -> Dict[str, Any]:
    script = jobs.build_polyselect_script(
        req.n, req.digits, req.degree, req.P, req.admax, req.ropteffort, req.threads, req.wall_timeout, req.save_name
    )
    rec = job_manager.start_job(
        "polyselect",
        f"Polyselect deg={req.degree} ({req.digits}d)",
        req.model_dump(),
        script,
        uses_gpu=False,
    )
    return rec.to_dict(include_logs=True)


@app.post("/api/jobs/q-sampling")
def start_q_sampling(req: QSamplingJobRequest) -> Dict[str, Any]:
    uses_gpu = req.siever in ("glas", "both")
    script = jobs.build_q_sampling_script(
        req.poly_path, req.csize, req.siever, req.n_per_block, req.threads, req.wall_timeout, req.lambda0, req.lambda1
    )
    try:
        rec = job_manager.start_job(
            "q_sampling",
            f"Q-Sampling {req.csize} ({req.siever})",
            req.model_dump(),
            script,
            uses_gpu=uses_gpu,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return rec.to_dict(include_logs=True)


@app.post("/api/jobs/ladder")
def start_ladder(req: LadderJobRequest) -> Dict[str, Any]:
    script = jobs.build_ladder_script(req.frm, req.to, req.max_rungs)
    try:
        rec = job_manager.start_job(
            "ladder",
            f"Merdiven {req.frm} -> {req.to}",
            req.model_dump(),
            script,
            uses_gpu=True,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return rec.to_dict(include_logs=True)


@app.get("/api/jobs")
def list_jobs() -> Dict[str, Any]:
    return {"jobs": job_manager.list_jobs(), "active_gpu_job": job_manager.active_gpu_job()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Görev bulunamadı.")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    try:
        return job_manager.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Görev bulunamadı.") from exc
