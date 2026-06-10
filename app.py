"""
app.py
──────
GharScan — Building Defect Inspector
HuggingFace Space entry point.

Gradio version:  >= 6.14.0  (strict requirement for gr.Server)
Hardware:        ZeroGPU (free tier on HF Spaces)
Model:           MiniCPM-V 2.0 fine-tuned (2.8B, OpenBMB)

Architecture:
  gr.Server() → custom HTML/CSS/JS frontend (Off-Brand badge)
  @app.api("analyze_defect") → ZeroGPU inference endpoint
  @app.get("/") → serves static/index.html

Watch-Out 1 (ZeroGPU Cold Start):
  @spaces.GPU is scoped only around the inference function call.
  Model is globally cached; device management (cpu ↔ cuda) is handled
  inside inference.py's run_gharscan_pipeline().
"""

import os
import json
from pathlib import Path

import spaces                          # HF Spaces ZeroGPU decorator
from gradio import Server
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from inference import run_gharscan_pipeline
from agent_trace import AgentTraceLogger


# ── Static paths ───────────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"

# ── Trace logger (initialized once at startup) ────────────────────────────────
trace_logger = AgentTraceLogger()


# ── App initialization ─────────────────────────────────────────────────────────
app = Server()

# Serve static assets (CSS, JS, icons) at /static/*
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Page routes ───────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    """Serve the custom GharScan frontend."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/health")
async def health():
    return {"status": "ok", "model": "gharscan-minicpm-v2-lora"}


# ── Core inference API ────────────────────────────────────────────────────────
@app.api(name="analyze_defect")
@spaces.GPU                          # GPU allocated only for this function's duration
def analyze_defect(
    image_path: dict,               # FileData from @gradio/client handle_file()
    language: str = "en",
) -> dict:
    """
    Primary inference endpoint.

    Accepts: image file + language preference
    Returns: full JSON defect report

    ZeroGPU note: GPU is requested here and released at function return.
    Cold-start (~30s first call) is expected; subsequent calls are fast.
    """
    # ── Load image ────────────────────────────────────────────────────────────
    try:
        img_path = image_path.get("path") or image_path.get("url")
        if img_path is None:
            return _error_response("No image path received.")
        image = Image.open(img_path).convert("RGB")
    except Exception as e:
        return _error_response(f"Could not read image: {e}")

    # ── Run 3-step pipeline ───────────────────────────────────────────────────
    try:
        session = trace_logger.start_trace()
        report  = run_gharscan_pipeline(image, language=language, trace_session=session)
        trace_logger.save_trace(session)
        return report

    except Exception as e:
        return _error_response(f"Inference failed: {e}")


# ── Trace export endpoint (for Sharing is Caring badge) ──────────────────────
@app.get("/flush-traces")
async def flush_traces(request: Request):
    """
    Manually flush buffered traces to HF Hub.
    Called automatically on Space shutdown or can be triggered manually.
    """
    api_key = request.headers.get("X-Admin-Key", "")
    if api_key != os.getenv("ADMIN_KEY", "gharscan-admin"):
        return JSONResponse({"error": "unauthorized"}, status_code=403)

    trace_logger.force_flush()
    return {"status": "flushed"}


# ── Helper ─────────────────────────────────────────────────────────────────────
def _error_response(msg: str) -> dict:
    return {
        "analysis_ok":          False,
        "defect_type":          "no_defect",
        "defect_display":       "Analysis Failed",
        "description":          msg,
        "severity":             0,
        "severity_label":       "Unknown",
        "severity_color":       "#6b7280",
        "is_structural":        False,
        "structural_reasoning": "",
        "immediate_action":     "Please retake the photo with better lighting and a clearer view of the defect.",
        "cost_range_inr":       "N/A",
        "professional_display": "N/A",
        "urgency_display":      "N/A",
        "monsoon_risk":         False,
        "show_liability_banner":False,
        "liability_text":       None,
        "requires_engineer":    False,
        "disclaimer":           None,
    }


# ── Launch ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")
