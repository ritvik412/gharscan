---
title: GharScan
emoji: 🏗️
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: "6.14.0"
app_file: app.py
pinned: true
license: mit
tags:
  - computer-vision
  - building-inspection
  - defect-detection
  - india
  - minicpm-v
  - openbmb
  - gradio
  - backyard-ai
  - build-small-hackathon
models:
  - ritvik412/gharscan-minicpm-v2-lora
datasets:
  - ritvik412/gharscan-defect-dataset
---

# 🏗️ GharScan — AI Building Defect Inspector for India

**Track:** Backyard AI · Build Small Hackathon 2026

> *"My neighbor Aunty Puja, a retired teacher in a 1982 DDA flat in Delhi,
> had three masons give her three different quotes for a crack she didn't
> understand. GharScan told her in 12 seconds: settlement crack, Severity 2/5,
> not structural, seal before monsoon — ₹400–600, local mason."*

---

## What It Does

Point your phone camera at any defect in your home — a crack, a damp patch,
rust stains, salt deposits — and get an instant expert-grade triage report:

- **Defect type** from an 8-class Indian residential taxonomy
- **Severity score** (1–5, color-coded) with structural risk flag
- **Immediate action** in plain language (English or Hindi)
- **Cost estimate in INR** from a 2026 Delhi/NCR market rate matrix
- **Who to call**: painter / mason / waterproofing contractor / civil engineer
- **Monsoon risk** flag (critical for Indian users pre-June)

## The Problem

Over 62% of India's urban housing was built before 1990. When a homeowner
sees a wall crack, they have three options: pay ₹2,000–8,000 for a civil
engineer, ask a mason who has a conflict of interest, or Google it and get
scared. GharScan is the affordable first answer.

## Model

- **Base**: MiniCPM-V 2.0 by OpenBMB (2.8B parameters)
- **Fine-tuned on**: 14,000+ building defect images (CODEBRIM, CrackSeg9k,
  SDNET2018, MCrack1300, dacl1k) + India-specific web-scraped images
- **Runtime**: HuggingFace ZeroGPU (no cloud API — fully offline inference)
- **GGUF**: Available at `ritvik412/gharscan-minicpm-v2-gguf` for llama.cpp

## Technical Stack

| Layer | Technology |
|---|---|
| Frontend | Custom HTML/CSS/JS via `gr.Server` |
| Backend | Gradio 6.14+ agentic pipeline |
| Model | MiniCPM-V 2.0 LoRA fine-tune |
| Inference | HuggingFace ZeroGPU |
| Training | Modal Labs A100-80GB |
| Cost estimation | Deterministic INR lookup table |
| Trace logging | Auto-uploaded to `ritvik412/gharscan-agent-traces` |

## Bonus Quest Badges Claimed

| Badge | Status |
|---|---|
| 🔌 Off the Grid (no cloud APIs) | ✅ |
| 🎯 Well-Tuned (published fine-tuned model) | ✅ |
| 🎨 Off-Brand (custom gr.Server UI) | ✅ |
| 🦙 Llama Champion (GGUF + llama.cpp) | ✅ |
| 📡 Sharing is Caring (agent traces) | ✅ |
| 📓 Field Notes (blog post) | ✅ |

## How to Use on Mobile

1. Open this Space on your phone browser
2. Tap **Take Photo** — your rear camera opens directly
3. Photograph the defect (crack, stain, damage)
4. Wait ~12 seconds for analysis
5. Read your inspection report

## Citation

If you use the GharScan dataset or model:
```
@misc{gharscan2026,
  title  = {GharScan: AI Building Defect Inspector for Indian Residential Properties},
  author = {ritvik412},
  year   = {2026},
  url    = {https://huggingface.co/spaces/build-small-hackathon/gharscan}
}
```
