"""
inference.py
────────────
GharScan VLM inference pipeline.

Model:  MiniCPM-V 2.0 (2.8B) — fine-tuned LoRA adapter
Engine: HuggingFace Transformers + ZeroGPU (HF Spaces)

Watch-Out 1 (ZeroGPU Cold Start):
  Model is loaded GLOBALLY at module level (CPU).
  Inside @spaces.GPU, model.to("cuda") is called — GPU allocation is
  only requested when actually needed. After inference, model.to("cpu")
  frees the ZeroGPU allocation back to the pool.
"""

import re
import json
import time
import torch
from PIL import Image
from pathlib import Path
from loguru import logger
from transformers import AutoModel, AutoTokenizer

from cost_matrix import build_cost_response


# ── Model Configuration ────────────────────────────────────────────────────────
BASE_MODEL_ID  = "openbmb/MiniCPM-V-2"
LORA_MODEL_ID  = "ritvik412/gharscan-minicpm-v2-lora"   # published after fine-tune
MAX_NEW_TOKENS = 384
TEMPERATURE    = 0.05     # Near-greedy for structured JSON output


# ── Global model references (loaded once, stays on CPU between calls) ─────────
_model     = None
_tokenizer = None


def _load_model_if_needed():
    """
    Lazy model loading. Called inside @spaces.GPU context.
    First call: loads from HF Hub (~30s on cold boot).
    Subsequent calls: instant (already in memory).
    """
    global _model, _tokenizer

    if _model is not None:
        return

    logger.info(f"Loading GharScan model from {LORA_MODEL_ID} …")
    t0 = time.monotonic()

    try:
        # Try fine-tuned LoRA model first
        from peft import PeftModel
        base = AutoModel.from_pretrained(
            BASE_MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        _model = PeftModel.from_pretrained(base, LORA_MODEL_ID)
        _model = _model.merge_and_unload()
        logger.info("Loaded fine-tuned LoRA adapter ✅")

    except Exception as e:
        logger.warning(f"LoRA load failed ({e}) — falling back to base model.")
        _model = AutoModel.from_pretrained(
            BASE_MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )

    _tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, trust_remote_code=True
    )
    _model.eval()
    logger.info(f"Model ready in {time.monotonic()-t0:.1f}s")


# ── Prompts ────────────────────────────────────────────────────────────────────
_CLASSIFY_PROMPT = """You are GharScan, an expert Indian building inspector.
Analyze this image of a building defect and return ONLY valid JSON — no other text.

Required JSON schema:
{
  "defect_type": "<hairline_crack|settlement_crack|structural_crack|water_seepage|efflorescence|spalling|rebar_rust|plaster_delamination|no_defect>",
  "description": "<25-word plain English description of exactly what you see>",
  "primary_cause": "<one sentence cause in simple language>",
  "monsoon_risk": <true|false>,
  "confidence": <0.0-1.0>
}"""

_SEVERITY_PROMPT = """You are GharScan. The defect in this image is: {defect_type}.
Assess the severity and return ONLY valid JSON — no other text.

Required JSON schema:
{{
  "severity": <1|2|3|4|5>,
  "is_structural": <true|false>,
  "structural_reasoning": "<one sentence explanation>",
  "immediate_action": "<specific actionable instruction in plain language>",
  "urgency_timeline": "<next_renovation|within_6_months|within_1_month|this_week|immediately>",
  "visible_width_estimate": "<hairline|<1mm|1-3mm|3-10mm|>10mm|not_applicable>"
}}

Severity scale:
1 = Cosmetic only, no action needed soon
2 = Minor, address at next renovation
3 = Moderate, fix within 6 months
4 = Serious, fix within 1 month, consider engineer
5 = Critical, structural risk, immediate attention"""


# ── Core inference helpers ────────────────────────────────────────────────────
def _call_vlm(image: Image.Image, prompt: str) -> dict:
    """Single VLM forward pass → parsed JSON dict."""
    msgs = [{"role": "user", "content": [image, prompt]}]

    raw_output = _model.chat(
        image=None,
        msgs=msgs,
        tokenizer=_tokenizer,
        sampling=True,
        temperature=TEMPERATURE,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    return _parse_json(raw_output)


def _parse_json(text: str) -> dict:
    """Robustly extract JSON from model output, even with surrounding text."""
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract JSON object from surrounding text
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Final fallback: return safe defaults
    logger.warning(f"JSON parse failed on: {text[:200]}")
    return {
        "defect_type":  "no_defect",
        "description":  "Could not analyze image clearly. Please retake with better lighting.",
        "primary_cause": "Analysis inconclusive.",
        "monsoon_risk": False,
        "confidence":   0.0,
    }


def _preprocess_image(image: Image.Image) -> Image.Image:
    """Resize to MiniCPM-V optimal resolution without distorting aspect ratio."""
    MAX_SIDE = 1344
    w, h = image.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return image.convert("RGB")


# ── Public pipeline function (called inside @spaces.GPU in app.py) ────────────
def run_gharscan_pipeline(
    image: Image.Image,
    language: str = "en",
    trace_session=None,
) -> dict:
    """
    3-step agentic reasoning chain:
      Step 1 → Defect classification
      Step 2 → Severity + structural assessment
      Step 3 → Cost lookup (deterministic, no model call)

    Returns a fully structured report dict ready for the frontend.
    """
    # ── Ensure model is loaded (cold-start safe) ──────────────────────────────
    _load_model_if_needed()

    # ── Move model to CUDA for this inference window ──────────────────────────
    _model.to("cuda")

    try:
        image = _preprocess_image(image)

        # ── Step 1: Classify defect ───────────────────────────────────────────
        logger.info("Step 1: Classifying defect …")
        classify_input  = {"prompt": _CLASSIFY_PROMPT}
        classify_output = _call_vlm(image, _CLASSIFY_PROMPT)

        defect_type = classify_output.get("defect_type", "no_defect")
        logger.info(f"  → defect_type={defect_type}")

        if trace_session:
            trace_session.log_step("classify", classify_input, classify_output)

        # ── Step 2: Severity assessment ───────────────────────────────────────
        logger.info("Step 2: Assessing severity …")
        severity_prompt = _SEVERITY_PROMPT.format(defect_type=defect_type)
        severity_input  = {"defect_type": defect_type, "prompt": severity_prompt}
        severity_output = _call_vlm(image, severity_prompt)

        severity = int(severity_output.get("severity", 2))
        logger.info(f"  → severity={severity}, structural={severity_output.get('is_structural')}")

        if trace_session:
            trace_session.log_step("severity", severity_input, severity_output)

        # ── Step 3: Cost lookup (deterministic) ───────────────────────────────
        logger.info("Step 3: Cost lookup …")
        cost_data   = build_cost_response(defect_type, severity)
        cost_input  = {"defect_type": defect_type, "severity": severity}

        if trace_session:
            trace_session.log_step("cost", cost_input, cost_data)

        # ── Assemble final report ─────────────────────────────────────────────
        report = {
            # Classification
            "defect_type":          defect_type,
            "defect_display":       _DEFECT_DISPLAY_NAMES.get(defect_type, defect_type.replace("_", " ").title()),
            "description":          classify_output.get("description", ""),
            "primary_cause":        classify_output.get("primary_cause", ""),
            "monsoon_risk":         classify_output.get("monsoon_risk", False),
            "confidence":           round(float(classify_output.get("confidence", 0.7)), 2),
            # Severity
            "severity":             severity,
            "severity_label":       cost_data["severity_label"],
            "severity_color":       cost_data["severity_color"],
            "is_structural":        severity_output.get("is_structural", False),
            "structural_reasoning": severity_output.get("structural_reasoning", ""),
            "immediate_action":     severity_output.get("immediate_action", ""),
            "urgency_timeline":     severity_output.get("urgency_timeline", "within_6_months"),
            "urgency_display":      cost_data["urgency_display"],
            "visible_width":        severity_output.get("visible_width_estimate", "not_applicable"),
            # Cost & professional
            "cost_range_inr":       cost_data["cost_range_inr"],
            "professional_type":    cost_data["professional_type"],
            "professional_display": cost_data["professional_display"],
            "requires_engineer":    cost_data["requires_engineer"],
            "disclaimer":           cost_data["disclaimer"],
            # Liability banner (Watch-Out 2: shown for severity >= 4)
            "show_liability_banner":cost_data["show_liability_banner"],
            "liability_text":       cost_data["liability_text"],
            # Meta
            "analysis_ok":          defect_type != "no_defect",
        }

        if trace_session:
            trace_session.finalize(report)

        return report

    finally:
        # ── CRITICAL: Free ZeroGPU allocation after every call ────────────────
        _model.to("cpu")
        torch.cuda.empty_cache()


# ── Display name mapping ───────────────────────────────────────────────────────
_DEFECT_DISPLAY_NAMES = {
    "hairline_crack":       "Hairline Plaster Crack",
    "settlement_crack":     "Settlement Crack (Diagonal)",
    "structural_crack":     "Structural Crack",
    "water_seepage":        "Water Seepage / Damp Patch",
    "efflorescence":        "Efflorescence (Salt Deposits)",
    "spalling":             "Concrete Spalling",
    "rebar_rust":           "Rebar Rust Staining",
    "plaster_delamination": "Plaster Delamination / Bubbling",
    "no_defect":            "No Defect Detected",
}
