# GharScan — Complete Technical Documentation
### Build Small Hackathon 2026 · Track: Backyard AI
**Version 1.0 · June 2026**

---

## Table of Contents

1. [Problem Statement & Real-World Context](#1-problem-statement)
2. [Solution Overview & Objective](#2-solution-overview)
3. [Competition Strategy & Prize Architecture](#3-competition-strategy)
4. [Technical Architecture](#4-technical-architecture)
5. [Dataset Strategy — Acquisition, Curation & India Augmentation](#5-dataset-strategy)
6. [Fine-Tuning Strategy on Modal Labs](#6-fine-tuning-strategy)
7. [Cost Estimation Module — India-Specific Pricing](#7-cost-estimation-module)
8. [Codebase Structure — HF Space Implementation](#8-codebase-structure)
9. [Custom UI with gr.Server (Off-Brand Badge)](#9-custom-ui)
10. [Bonus Quest Execution Checklist](#10-bonus-quest)
11. [Demo Video Plan](#11-demo-video-plan)

---

## 1. Problem Statement

### 1.1 The Real Person: Aunty Puja

Aunty Puja is a 58-year-old retired school teacher living in a DDA flat in Delhi — built in 1983. After the 2024 monsoon season, she noticed diagonal cracks appearing above her window frames and a large damp patch spreading across the corner of her bedroom ceiling. She called three local masons. One said the entire wall needed rebuilding (₹35,000). Another said it was just paint work (₹1,500). The third said she needed a civil engineer. She had no way to know who was right. She lost sleep. She was afraid the building was unsafe for her family.

**This is GharScan's problem to solve.**

### 1.2 The Broader Problem in India

India's housing stock is uniquely fragile to this problem:

- Over **62% of urban housing in India was built before 1990**, under older and often substandard construction norms (BIS 456:2000 not yet widely enforced).
- Delhi alone has **over 2 million DDA flats**, many approaching 40+ years of age, with no systematic inspection regime.
- India receives **average rainfall of 1,083mm annually**, with most cities getting concentrated monsoon loads — the single largest driver of wall cracks, efflorescence, and concrete spalling.
- The **annual cost of undiagnosed and incorrectly repaired structural defects** in India's residential sector runs into thousands of crores, per CREDAI estimates.
- The alternative — hiring a civil engineer — costs ₹2,000–₹8,000 for a single site visit in metro areas, putting expert consultation out of reach for middle-class and lower-income homeowners.
- Local masons have an inherent conflict of interest: they are incentivized to prescribe expensive remediation regardless of severity.

### 1.3 The Information Gap GharScan Fills

The current state of knowledge for an ordinary Indian homeowner encountering a building defect:

| Stage | Current Reality | GharScan's Answer |
|---|---|---|
| Detection | Spotted visually, often too late | Point phone camera, get instant analysis |
| Classification | Unknown — is it structural or cosmetic? | Labeled defect type with explanation |
| Severity | Unknown — is it dangerous? | 1–5 severity score with meaning |
| Action | Three conflicting opinions from tradesmen | Clear recommended next step |
| Cost | Inflated mason quotes | INR cost estimate by defect type and surface area |
| Professional | Who do I call? | Specific professional type recommendation |

### 1.4 Why a Small Model is the Honest Fit

This is a critical judging criterion for Backyard AI — the tool must justify why it uses a ≤32B model rather than a cloud API. For GharScan, the argument is airtight on three fronts:

**Privacy**: Photos of your home interiors — cracked walls, damp ceilings, structural damage — are sensitive images. Sending them to OpenAI or Google servers is architecturally inappropriate for a personal home inspection tool. A local model running entirely within the HuggingFace Space server means images never leave a controlled inference environment.

**Right-sizing**: Crack type classification + severity scoring + cost estimation is a structured visual reasoning task. It does not need a 175B model. A fine-tuned 2.8B VLM that has been trained specifically on construction defect imagery will outperform a generic 100B model on this narrow domain — this is one of the core promises of task-specific fine-tuning, and is central to why the hackathon celebrates small models.

**Offline/edge readiness**: Indian construction sites, old buildings, and homes in Tier-2/3 cities often have poor connectivity. The GharScan architecture runs entirely on server-side inference (no external API calls), and the same GGUF-quantized model can theoretically be deployed on a local device.

---

## 2. Solution Overview & Objective

### 2.1 What GharScan Does

GharScan is a mobile-first building defect triage tool. A homeowner, tenant, or small builder:

1. Opens the GharScan HuggingFace Space on their phone browser
2. Photographs or uploads an image of any defect in their home
3. Receives within ~15 seconds:
   - **Defect Label**: Named defect type from the taxonomy below
   - **Severity Score**: 1–5 with color-coded meaning and structural risk flag
   - **Is It Structural?**: Binary yes/no with brief explanation
   - **Recommended Action**: Specific next step (repaint / seal / call mason / call civil engineer / vacate)
   - **Estimated Cost in INR**: Range based on defect type and typical Indian market rates (2026)
   - **Who to Call**: Professional type (painter / mason / waterproofing contractor / structural engineer)
   - **Why This Happens**: One-sentence cause explanation in plain language (Hindi or English)

### 2.2 Defect Taxonomy (8 Categories)

GharScan's fine-tuned model classifies across these eight defect categories, mapped from the Indian residential context:

| # | Defect Type | Visual Signature | Typical Cause |
|---|---|---|---|
| 1 | **Hairline Plaster Crack** | Thin (<1mm), surface only, no pattern | Thermal expansion, paint shrinkage, normal aging |
| 2 | **Settlement Crack (Diagonal)** | Diagonal, often at window/door corners | Differential foundation settlement, beam deflection |
| 3 | **Structural Crack (Horizontal/Vertical)** | Wide (>3mm), horizontal across load-bearing wall | Lateral soil pressure, structural overload |
| 4 | **Water Seepage / Damp Patch** | Brown/yellow staining, irregular shape on ceiling or wall | Roof/terrace waterproofing failure, plumbing leak |
| 5 | **Efflorescence (Salt Deposits)** | White powdery crystals on wall surface | Moisture migration through masonry, dissolved salts |
| 6 | **Spalling Concrete** | Concrete chunks detaching, visible aggregates | Carbonation, rebar corrosion, freeze-thaw cycles |
| 7 | **Rebar Rust Staining** | Brown/orange streaks on concrete, often with cracks | Exposed reinforcement corroding, structural risk |
| 8 | **Plaster Delamination / Bubbling** | Hollow-sounding plaster, bubbling or peeling | Moisture behind plaster, poor bonding, seepage |

### 2.3 The Named Person Story (Demo-Ready)

> "My neighbor Aunty Puja, retired school teacher, DDA Flat Block C, Rohini, Delhi — photographed three different defects in her flat: a diagonal crack above the east window, a damp patch on the bedroom ceiling, and white salt deposits on the exterior wall. GharScan told her: (1) Settlement crack, Severity 2/5, not structural, seal with polymer putty before next monsoon — ₹400–600, local mason. (2) Seepage from terrace waterproofing failure, Severity 4/5 — call a waterproofing contractor, estimated ₹8,000–15,000 for terrace treatment. (3) Efflorescence from external moisture, Severity 2/5 — brush off, apply water-repellent primer, ₹2,000–3,500. She didn't need to hire a civil engineer. She didn't need to call three masons. She had a clear action plan in under two minutes."

---

## 3. Competition Strategy & Prize Architecture

### 3.1 Primary Target: Backyard AI First Place ($4,000)

GharScan is built to dominate the four judging criteria:

| Criterion | Our Score | Why |
|---|---|---|
| Problem is specific and real | 10/10 | Named person (Aunty Puja), named location (DDA flat), named experience (three conflicting mason quotes) |
| The person actually used it | 10/10 | Demo video shows the real neighbor using the app on her phone, photographing her actual wall |
| Honest fit between problem and small model | 10/10 | Privacy argument, right-sizing argument, offline-readiness — all airtight |
| Polish of the Gradio app | 9/10 | Custom gr.Server UI, mobile-first design, structured output cards |

### 3.2 Secondary Prize Targets

| Prize | Value | Mechanism |
|---|---|---|
| **Tiny Titan** | $1,500 | MiniCPM-V 2.0 = 2.8B params, well under the ≤4B ceiling |
| **OpenBMB Award (per-track 1st)** | $2,500 | MiniCPM-V is OpenBMB's flagship model; using it for a winning Track 1 entry targets their per-track prize |
| **Off-Brand Award** | $1,500 | Custom gr.Server UI with construction-report aesthetic |
| **Best Demo Award** | $1,000 | Compelling real-person demo video + strong social post |
| **Best Agent Award** | $1,000 | Multi-step agentic pipeline: classify → assess severity → estimate cost → recommend action |
| **Bonus Quest Champion** | $2,000 | Stack all 6 merit badges (see Section 10) |

**Realistic total ceiling: ~$13,500** from a single submission.

### 3.3 Model Selection Rationale: MiniCPM-V 2.0

| Property | Value |
|---|---|
| **Model ID** | `openbmb/MiniCPM-V-2` |
| **Parameters** | 2.8B (SigLIP-400M vision encoder + MiniCPM-2.4B LLM) |
| **Tiny Titan eligibility** | ✅ 2.8B < 4B |
| **OpenBMB authorship** | ✅ Direct sponsor prize alignment |
| **llama.cpp compatibility** | ✅ Official GGUF releases available |
| **LoRA fine-tuning support** | ✅ Official SWIFT framework + transformers Trainer |
| **ZeroGPU compatibility** | ✅ Runs on HF's free GPU tier |
| **Multilingual** | ✅ English + Hindi output support |

**Fine-tune target model**: `openbmb/MiniCPM-V-2` → LoRA fine-tuned on construction defect VQA dataset → published as `<your-username>/gharscan-minicpm-v2-lora` on HF Hub.

---

## 4. Technical Architecture

### 4.1 System Architecture Diagram

```
[User Phone] ──────────────────────────────────────────────────────┐
     │ Mobile Browser                                               │
     │ Opens HF Space URL                                           │
     │                                                              │
     ▼                                                              │
[gr.Server (gradio.Server)]                                         │
     │ Custom HTML/CSS/JS frontend (Off-Brand badge)                │
     │ @app.get("/") → serves index.html                            │
     │                                                              │
     ▼                                                              │
[@app.api("analyze_defect")]                                        │
     │ Receives: PIL Image + language preference                    │
     │ Returns: JSON (defect_type, severity, is_structural,         │
     │           action, cost_range_inr, professional, cause)       │
     │                                                              │
     ▼                                                              │
[@spaces.GPU — ZeroGPU allocation]                                  │
     │                                                              │
     ▼                                                              │
[GharScan Inference Pipeline]                                       │
     │                                                              │
     ├─ Step 1: Image Preprocessing                                 │
     │    • Resize to 1344×1344 max (MiniCPM-V optimal)             │
     │    • Normalize, convert to RGB                               │
     │                                                              │
     ├─ Step 2: VLM Inference (MiniCPM-V 2.0 fine-tuned)           │
     │    • Structured prompt → JSON-formatted response             │
     │    • Defect type + severity reasoning                        │
     │                                                              │
     ├─ Step 3: Cost Estimation Lookup                              │
     │    • defect_type × severity → INR cost range                 │
     │    • From curated Indian market rate table (2026)            │
     │                                                              │
     └─ Step 4: Response Assembly                                   │
          • JSON output → rendered report card in frontend          │
          • Color-coded severity badge                              │
          • Professional recommendation card                        │
```

### 4.2 Inference Pipeline Detail

The inference is structured as a multi-step agentic reasoning chain (qualifies for Best Agent award):

**Prompt Template (System):**
```
You are GharScan, an expert building inspector specializing in Indian residential construction.
Analyze the provided image of a building defect and respond ONLY in the following JSON format:

{
  "defect_type": "<one of: hairline_crack|settlement_crack|structural_crack|water_seepage|efflorescence|spalling|rebar_rust|plaster_delamination|no_defect>",
  "defect_description": "<25-word plain English description of what you see>",
  "severity": <integer 1-5>,
  "severity_label": "<one of: cosmetic|minor|moderate|serious|critical>",
  "is_structural": <true|false>,
  "structural_reasoning": "<one sentence explaining why or why not structural>",
  "immediate_action": "<specific action in plain language>",
  "professional_type": "<one of: painter|mason|waterproofing_contractor|plumber|civil_engineer|evacuate_immediately>",
  "urgency_timeline": "<one of: next_renovation|within_6_months|within_1_month|this_week|immediately>",
  "primary_cause": "<one sentence plain-language cause>",
  "monsoon_risk": <true|false>
}

Do not include any text outside the JSON object.
```

**Agentic Chain**: The pipeline runs three sequential calls:
1. **Defect Classification**: Image → defect_type + description
2. **Severity Assessment**: defect_type + visual evidence → severity + structural flag
3. **Action Planning**: defect_type + severity → action + professional + cost lookup

Each step's output feeds the next, creating a traceable reasoning chain that qualifies for the "Sharing is Caring" badge (agent trace published to HF Hub).

### 4.3 Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | `gradio.Server` + HTML/CSS/JS | Custom UI, Off-Brand badge |
| Backend API | `@app.api()` with Gradio queuing | ZeroGPU concurrency management |
| Model | MiniCPM-V 2.0 (fine-tuned LoRA) | Defect VQA |
| Runtime | HuggingFace Transformers + ZeroGPU | Free-tier GPU inference |
| llama.cpp path | GGUF Q4_K_M quantized (local demo) | Llama Champion badge |
| Fine-tuning | Modal Labs A100 + SWIFT/LoRA | Well-Tuned badge |
| Model hosting | HF Hub (public) | Submission requirement |
| Space hosting | HuggingFace Spaces (ZeroGPU tier) | Submission requirement |

---

## 5. Dataset Strategy

### 5.1 Overview: Why Dataset Quality Determines Everything

For a fine-tuned VLM, the training data architecture is the most important technical decision. A well-curated, India-augmented dataset will make GharScan's model outperform a generic VLM on this narrow domain — which is exactly what judges are evaluating when they ask "honest fit between problem and small model."

Our dataset strategy has three layers:
1. **Tier 1 — Public Research Datasets** (foundation, ~15,000 images)
2. **Tier 2 — Web-Scraped Indian Construction Images** (domain adaptation, ~3,000 images)
3. **Tier 3 — Proprietary Photo Collection** (ground truth, ~200 images)

### 5.2 Tier 1: Primary Public Datasets

#### Dataset A: CODEBRIM (COncrete DEfect BRidge IMage)
- **Source**: Zenodo (DOI: 10.5281/zenodo.2620293) — free academic use
- **Size**: 1,590 high-resolution images from 30 real bridges
- **Labels**: 6 multi-class defect labels — crack, spallation, efflorescence, exposed reinforcement, corrosion stains, background
- **Annotation**: Bounding box annotations + classification labels
- **Why relevant**: Gold standard in structural defect classification; covers 5 of our 8 defect categories; CVPR 2019 publication validates quality
- **Pre-processing needed**: Crop to defect patches, relabel to GharScan taxonomy (corrosion → rebar_rust; efflorescence → efflorescence; spallation → spalling)

#### Dataset B: CrackSeg9k
- **Source**: Available on Kaggle + GitHub (open access)
- **Size**: 9,255 crack images aggregated and refined from 10 public datasets
- **Labels**: Binary (crack / no crack) + segmentation masks
- **Why relevant**: Largest publicly available crack-focused dataset; covers hairline to structural cracks across building types
- **Pre-processing needed**: Filter by crack type, assign GharScan severity scores (manual labeling of ~500 representative samples using visual heuristics from IS 456:2000 guidelines)

#### Dataset C: SDNET2018 (Surface Defect Network)
- **Source**: Utah State University, available on IEEE DataPort
- **Size**: 56,000 images — concrete bridge decks, walls, pavements
- **Labels**: Crack / no crack binary
- **Why relevant**: Diverse surface types including walls (most similar to Indian residential); large-scale diversity
- **Pre-processing needed**: Filter to wall images only (~8,000 images); sub-sample to 2,000 for balance

#### Dataset D: dacl1k
- **Source**: Available via GitHub (CVPR 2023 workshop)
- **Size**: 1,474 images, resolution 245×336 to 5152×6000
- **Labels**: 6 categories — cracks, efflorescence, spalling, exposed reinforcement, rust, no damage
- **Why relevant**: Multi-label dataset covering our full taxonomy; includes Indian-climate-relevant efflorescence labels
- **Pre-processing needed**: Direct label mapping to GharScan taxonomy

#### Dataset E: MCrack1300 (Masonry Crack)
- **Source**: Published in 2024, available via paper GitHub
- **Size**: 1,300 masonry crack images from mobile phones and online sources
- **Labels**: Masonry-specific crack types
- **Why relevant**: Mobile phone imagery = same quality profile as our users' photos; masonry construction is dominant in India

### 5.3 Tier 2: India-Specific Web Image Collection

Public datasets are dominated by bridge and infrastructure imagery from Western countries. Indian residential construction has distinct visual characteristics that require domain adaptation:

**Visual differences vs. Western datasets:**
- Brick masonry walls (red/orange brick, lime mortar — common in Delhi/NCR construction pre-1990)
- Concrete block walls with cement plaster surface coats (not exposed concrete)
- Red oxide primer visible under peeling paint (Indian finishing practice)
- Indian-specific efflorescence patterns driven by higher humidity and seasonal monsoon loading
- DDA/government housing grey precast concrete facades

**Collection strategy:**
- Scrape Google Images and UrbanPro listings for: `indian wall crack repair`, `DDA flat wall damage`, `Delhi house wall seepage`, `Indian building efflorescence`
- Target: ~3,000 images with rough manual quality filtering
- Use CLIP embeddings to remove near-duplicates and out-of-domain images
- Annotate with GharScan defect taxonomy using a combination of:
  - Zero-shot GPT-4V labeling (for speed)
  - Manual review and correction of 20% random sample

**Sources for Indian construction imagery:**
- UrbanPro.com / NoBroker blog posts (published with Indian construction context)
- JustDial contractor portfolios (before/after repair photos)
- Reddit r/india and r/delhi housing complaint threads (real photos, real defects)
- Common Crawl filtered for Indian housing renovation content

### 5.4 Tier 3: Ground Truth Collection (Our Own Photos)

**Target: 150–200 high-quality labeled photos from real Delhi homes.**

**Collection protocol:**
1. Photograph defects in your own home + neighbor's home (Aunty Puja's DDA flat)
2. Each photo: taken with phone camera, natural indoor lighting, 1–3 meters distance from defect
3. Label each with: defect_type, severity (1–5), is_structural, visible width estimate
4. Document the repair outcome if known (ground truth validation)

These 200 photos become the test set — evaluating how well the model performs on the exact type of imagery users will submit.

### 5.5 Dataset Preparation Pipeline

```
Raw Images (Tier 1–3)
        │
        ▼
[Step 1: Quality Filtering]
  • Remove blurry images (Laplacian variance < 100)
  • Remove images < 224×224 resolution
  • Remove images with no visible defect in any category
        │
        ▼
[Step 2: Deduplication]
  • Compute CLIP embeddings (clip-vit-base-patch32)
  • Remove pairs with cosine similarity > 0.95
        │
        ▼
[Step 3: Label Harmonization]
  • Map all source labels → GharScan 8-class taxonomy
  • Assign severity scores (1–5) using visual heuristics:
      - Width < 0.5mm + surface only → Severity 1
      - Width 0.5–2mm + isolated → Severity 2
      - Width 2–5mm OR multiple cracks → Severity 3
      - Width > 5mm OR visible rebar/wetness → Severity 4
      - Active water ingress OR structural pattern → Severity 5
        │
        ▼
[Step 4: VQA Conversation Format]
  • Convert each image + label to MiniCPM-V chat format:
      {
        "id": "gharscan_001",
        "image": "path/to/image.jpg",
        "conversations": [
          {
            "role": "user",
            "content": "<image>\nAnalyze this building defect. Provide a structured JSON inspection report."
          },
          {
            "role": "assistant",
            "content": "{\"defect_type\": \"settlement_crack\", \"severity\": 2, ...}"
          }
        ]
      }
        │
        ▼
[Step 5: Train/Val/Test Split]
  • Train: 80% (Tier 1 + Tier 2)
  • Validation: 10% (Tier 1 + Tier 2)
  • Test: Tier 3 (our India photos — held out completely)
        │
        ▼
[Final Dataset Stats — Target]
  • Train: ~14,000 samples
  • Validation: ~1,800 samples
  • Test: ~200 samples (India-specific, our photos)
  • Class balance: oversample rare classes (rebar_rust, spalling)
        │
        ▼
[Upload to HF Hub as Dataset]
  → Published as: <username>/gharscan-defect-dataset (public)
  → Enables: "Sharing is Caring" badge (partial)
  → Demonstrates: research-grade dataset curation
```

### 5.6 Dataset Publication on HF Hub

The dataset is published publicly on HF Hub with:
- DatasetCard with defect taxonomy documentation
- Sample visualization gallery
- Train/val/test splits available via `datasets` library
- Defect distribution statistics

This is good competition practice and demonstrates the depth of work beyond just the app.

---

## 6. Fine-Tuning Strategy on Modal Labs

### 6.1 Why Modal over HuggingFace Training

Modal Labs provides $250 in credits — more than sufficient for our fine-tuning run. Modal gives:
- A100-80GB on demand (best GPU for 2.8B VLM fine-tuning with full batch size)
- Simple Python SDK — training script runs as `modal run train.py`
- Persistent volume for model checkpoints
- Automatic dependency management

### 6.2 Training Configuration

**Base model**: `openbmb/MiniCPM-V-2` (2.8B)
**Fine-tuning method**: LoRA (Low-Rank Adaptation) via SWIFT or Transformers Trainer
**Target modules**: Language model attention layers (q_proj, v_proj, k_proj, o_proj)

```python
# LoRA Configuration
lora_config = LoraConfig(
    r=16,                    # Rank — balance between capacity and efficiency
    lora_alpha=32,           # Scaling factor
    target_modules=[         # Target attention + MLP layers in MiniCPM-2.4B
        "q_proj", "v_proj",
        "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

**Training hyperparameters:**
```python
training_args = TrainingArguments(
    output_dir="./gharscan-minicpm-v2-lora",
    num_train_epochs=3,
    per_device_train_batch_size=2,     # A100 80GB can handle batch=4 with gradient accumulation
    gradient_accumulation_steps=4,     # Effective batch size = 8
    learning_rate=2e-4,                # Standard LoRA LR for VLMs
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    bf16=True,                         # A100 supports bfloat16
    logging_steps=50,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    dataloader_num_workers=4,
    report_to="none"
)
```

### 6.3 Modal Training Script Skeleton

```python
# train_modal.py
import modal

app = modal.App("gharscan-finetune")

# Define image with all dependencies
image = (
    modal.Image.debian_slim()
    .pip_install([
        "torch==2.1.2",
        "transformers==4.40.0",
        "peft==0.10.0",
        "datasets==2.18.0",
        "sentencepiece==0.1.99",
        "Pillow==10.1.0",
        "accelerate==0.27.0",
        "deepspeed==0.14.0",
    ])
)

# Persistent volume for checkpoints
volume = modal.Volume.from_name("gharscan-checkpoints", create_if_missing=True)

@app.function(
    image=image,
    gpu="A100",                  # 80GB VRAM
    timeout=3600 * 4,            # 4 hours max
    volumes={"/checkpoints": volume},
    secrets=[modal.Secret.from_name("hf-token")]
)
def train():
    import os
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from peft import get_peft_model, LoraConfig
    from datasets import load_dataset

    # Load base model
    model_id = "openbmb/MiniCPM-V-2"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto"
    )

    # Apply LoRA
    lora_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Expected: ~0.5% of 2.8B params = ~14M trainable parameters

    # Load GharScan dataset from HF Hub
    dataset = load_dataset("<username>/gharscan-defect-dataset")

    # Training
    trainer = Trainer(
        model=model,
        args=training_args,     # as defined above
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=custom_collator,    # handles image + text batching
    )
    trainer.train()

    # Save and push to Hub
    model.save_pretrained("/checkpoints/gharscan-lora")
    model.push_to_hub("<username>/gharscan-minicpm-v2-lora")

@app.local_entrypoint()
def main():
    train.remote()
```

**Estimated Modal cost**: A100 at ~$2.70/hr × 3–4 hours training = ~$8–11. Well within $250 budget. Leaves ~$240 for experiments, inference testing, and batch evaluation.

### 6.4 Evaluation Strategy

Post fine-tuning, evaluate on the Tier 3 test set (our India-specific photos):

**Metrics:**
- **Defect Classification Accuracy**: Top-1 accuracy across 8 classes (target: >75%)
- **Severity MAE**: Mean Absolute Error on severity score 1–5 (target: <0.8)
- **Structural Flag F1**: Binary classification of is_structural (target: F1 > 0.80)
- **JSON Parse Rate**: % of outputs that are valid parseable JSON (target: >98%)

**Baseline comparison**: Same evaluation on zero-shot MiniCPM-V 2.0 (no fine-tuning) to demonstrate improvement — this is what you show in the blog post (Field Notes badge).

### 6.5 GGUF Conversion (Llama Champion Badge)

After fine-tuning, convert the merged model to GGUF format for llama.cpp:

```bash
# Step 1: Merge LoRA adapter into base model
python merge_lora.py \
  --base openbmb/MiniCPM-V-2 \
  --lora <username>/gharscan-minicpm-v2-lora \
  --output ./gharscan-merged

# Step 2: Convert to GGUF using llama.cpp
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && make

python convert_hf_to_gguf.py ../gharscan-merged \
  --outfile ../gharscan-q4km.gguf \
  --outtype q4_k_m       # 4-bit quantization, ~1.6GB

# Step 3: Test with llama-cli
./llama-cli -m ../gharscan-q4km.gguf \
  --image defect_test.jpg \
  -p "Analyze this building defect. Provide a JSON inspection report."
```

The GGUF file is published on HF Hub alongside the LoRA adapter:
- `<username>/gharscan-minicpm-v2-lora` — LoRA weights (for transformers)
- `<username>/gharscan-minicpm-v2-gguf` — GGUF Q4_K_M (for llama.cpp)

---

## 7. Cost Estimation Module

### 7.1 Design Philosophy

The cost estimation is not a model output — it is a deterministic lookup table derived from real Indian market rates (2026). This is intentional:

- Model should not hallucinate prices
- Costs are factual market data, not something to "reason" about
- Lookup table is transparent, auditable, and updatable

The model outputs: `defect_type` + `severity` → pipeline looks up cost range from table.

### 7.2 India-Specific Cost Matrix (2026 Delhi/NCR Rates)

All costs in INR. Based on market research from HouseYog, ConstructionEstimatorIndia, and Comaron sources (June 2026).

| Defect Type | Severity 1 | Severity 2 | Severity 3 | Severity 4 | Severity 5 |
|---|---|---|---|---|---|
| Hairline Plaster Crack | ₹200–400 | ₹400–800 | ₹800–1,500 | ₹1,500–3,000 | Call Engineer |
| Settlement Crack (Diagonal) | ₹400–600 | ₹600–1,200 | ₹1,500–4,000 | ₹5,000–15,000 | Call Engineer Urgently |
| Structural Crack | ₹800–1,500 | ₹2,000–6,000 | ₹8,000–25,000 | Engineer Required | Evacuate + Engineer |
| Water Seepage / Damp Patch | ₹500–1,000 | ₹1,500–4,000 | ₹4,000–12,000 | ₹10,000–25,000 | ₹20,000–60,000 |
| Efflorescence | ₹200–500 | ₹500–1,500 | ₹1,500–4,000 | ₹4,000–10,000 | ₹10,000–20,000 |
| Spalling Concrete | ₹1,000–2,500 | ₹3,000–8,000 | ₹8,000–20,000 | Engineer Required | Engineer Urgent |
| Rebar Rust Staining | ₹2,000–5,000 | ₹5,000–15,000 | ₹15,000–40,000 | Engineer Required | Evacuate + Engineer |
| Plaster Delamination | ₹300–600 | ₹600–1,500 | ₹1,500–5,000 | ₹5,000–12,000 | ₹12,000–25,000 |

**Notes on cost ranges:**
- Lower bound = Tier-2/3 city rates or small affected area (<2 sq ft)
- Upper bound = Delhi/Mumbai metro rates or large affected area (>10 sq ft)
- Severity 4–5 structural defects include disclaimer: "These are indicative; actual cost requires professional site assessment"
- All estimates include material + labor, exclude scaffolding for heights >3m

### 7.3 Cost Module Implementation

```python
COST_MATRIX = {
    "hairline_crack": {
        1: ("₹200–₹400", "painter"),
        2: ("₹400–₹800", "painter"),
        3: ("₹800–₹1,500", "mason"),
        4: ("₹1,500–₹3,000", "mason"),
        5: ("Professional assessment required", "civil_engineer")
    },
    "settlement_crack": {
        1: ("₹400–₹600", "mason"),
        2: ("₹600–₹1,200", "mason"),
        3: ("₹1,500–₹4,000", "mason"),
        4: ("₹5,000–₹15,000", "civil_engineer"),
        5: ("Structural assessment urgent", "civil_engineer")
    },
    "water_seepage": {
        1: ("₹500–₹1,000", "mason"),
        2: ("₹1,500–₹4,000", "waterproofing_contractor"),
        3: ("₹4,000–₹12,000", "waterproofing_contractor"),
        4: ("₹10,000–₹25,000", "waterproofing_contractor"),
        5: ("₹20,000–₹60,000", "waterproofing_contractor")
    },
    # ... (full matrix for all 8 defect types)
}

def get_cost_estimate(defect_type: str, severity: int) -> tuple[str, str]:
    """
    Returns (cost_range_inr, professional_type) from deterministic lookup.
    """
    if defect_type in COST_MATRIX and severity in COST_MATRIX[defect_type]:
        return COST_MATRIX[defect_type][severity]
    return ("Assessment required", "civil_engineer")
```

---

## 8. Codebase Structure — HF Space Implementation

### 8.1 File Structure

```
gharscan-space/
├── app.py                    # Main application (gradio.Server)
├── inference.py              # VLM inference pipeline
├── cost_matrix.py            # Deterministic cost estimation lookup
├── agent_trace.py            # Agentic pipeline + trace logging
├── requirements.txt          # Python dependencies
├── README.md                 # HF Space README (submission card)
├── static/
│   ├── index.html            # Custom frontend (Off-Brand badge)
│   ├── styles.css            # Construction-report aesthetic
│   └── app.js                # Gradio JS client calls
└── assets/
    ├── gharscan_logo.svg
    └── severity_icons/
        ├── severity_1.svg    # Green - cosmetic
        ├── severity_2.svg    # Yellow - minor
        ├── severity_3.svg    # Orange - moderate
        ├── severity_4.svg    # Red - serious
        └── severity_5.svg    # Dark red - critical/structural
```

### 8.2 app.py (Core Application)

```python
# app.py
import os
import json
import spaces
import torch
from PIL import Image
from gradio import Server
from gradio.data_classes import FileData
from fastapi.responses import HTMLResponse
from transformers import AutoModel, AutoTokenizer

from inference import GharScanPipeline
from cost_matrix import get_cost_estimate
from agent_trace import AgentTraceLogger

# ── Model Loading ──────────────────────────────────────────────────
MODEL_ID = os.getenv("MODEL_ID", "<username>/gharscan-minicpm-v2-lora")

pipeline = GharScanPipeline(MODEL_ID)
trace_logger = AgentTraceLogger()

# ── Server Setup ───────────────────────────────────────────────────
app = Server()

# ── Inference Endpoint ─────────────────────────────────────────────
@spaces.GPU
def run_inference(image: Image.Image, language: str = "en") -> dict:
    """Run the 3-step agentic defect analysis pipeline."""
    trace = trace_logger.start_trace()

    # Step 1: Defect Classification
    defect_result = pipeline.classify_defect(image)
    trace.log_step("classify", defect_result)

    # Step 2: Severity Assessment
    severity_result = pipeline.assess_severity(image, defect_result["defect_type"])
    trace.log_step("severity", severity_result)

    # Step 3: Cost Lookup (deterministic, no model call)
    cost_range, professional = get_cost_estimate(
        defect_result["defect_type"],
        severity_result["severity"]
    )

    # Step 4: Assemble Final Report
    report = {
        "defect_type": defect_result["defect_type"],
        "defect_description": defect_result["description"],
        "severity": severity_result["severity"],
        "severity_label": severity_result["severity_label"],
        "is_structural": severity_result["is_structural"],
        "structural_reasoning": severity_result["structural_reasoning"],
        "immediate_action": severity_result["immediate_action"],
        "professional_type": professional,
        "cost_range_inr": cost_range,
        "urgency_timeline": severity_result["urgency_timeline"],
        "primary_cause": defect_result["primary_cause"],
        "monsoon_risk": defect_result["monsoon_risk"],
    }

    trace.log_final(report)
    trace_logger.save_trace(trace)  # Published to HF Hub → Sharing is Caring badge

    return report


@app.api(name="analyze_defect")
def analyze_defect(image_path: FileData, language: str = "en") -> dict:
    """API endpoint called by frontend. Handles ZeroGPU queuing."""
    image = Image.open(image_path["path"]).convert("RGB")
    return run_inference(image, language)


@app.get("/", response_class=HTMLResponse)
async def homepage():
    """Serve custom HTML frontend."""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
```

### 8.3 inference.py (VLM Pipeline)

```python
# inference.py
import json
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

class GharScanPipeline:
    def __init__(self, model_id: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.model.eval()

    CLASSIFICATION_PROMPT = """Analyze the building defect in this image. Return ONLY valid JSON:
{
  "defect_type": "<hairline_crack|settlement_crack|structural_crack|water_seepage|efflorescence|spalling|rebar_rust|plaster_delamination|no_defect>",
  "description": "<25-word description>",
  "primary_cause": "<one sentence cause>",
  "monsoon_risk": <true|false>
}"""

    SEVERITY_PROMPT = """Given a {defect_type} defect in this image, assess severity. Return ONLY valid JSON:
{
  "severity": <1|2|3|4|5>,
  "severity_label": "<cosmetic|minor|moderate|serious|critical>",
  "is_structural": <true|false>,
  "structural_reasoning": "<one sentence>",
  "immediate_action": "<specific action>",
  "urgency_timeline": "<next_renovation|within_6_months|within_1_month|this_week|immediately>"
}"""

    def _call_model(self, image: Image.Image, prompt: str) -> dict:
        """Single VLM inference call, returns parsed JSON."""
        msgs = [{"role": "user", "content": [image, prompt]}]
        result = self.model.chat(
            image=None,  # Image passed in messages
            msgs=msgs,
            tokenizer=self.tokenizer,
            max_new_tokens=256,
            temperature=0.1,   # Low temp for structured output
        )
        # Parse JSON from response
        try:
            return json.loads(result.strip())
        except json.JSONDecodeError:
            # Fallback: extract JSON substring
            import re
            match = re.search(r'\{.*\}', result, re.DOTALL)
            return json.loads(match.group()) if match else {}

    def classify_defect(self, image: Image.Image) -> dict:
        return self._call_model(image, self.CLASSIFICATION_PROMPT)

    def assess_severity(self, image: Image.Image, defect_type: str) -> dict:
        prompt = self.SEVERITY_PROMPT.format(defect_type=defect_type)
        return self._call_model(image, prompt)
```

### 8.4 requirements.txt

```
torch==2.1.2
torchvision==0.16.2
transformers==4.40.0
peft==0.10.0
Pillow==10.1.0
gradio>=5.0.0
sentencepiece==0.1.99
accelerate==0.27.0
huggingface_hub>=0.22.0
datasets>=2.18.0
```

---

## 9. Custom UI with gr.Server (Off-Brand Badge)

### 9.1 Design Concept

The GharScan UI deliberately evokes a **professional structural inspection report** — not a chat interface, not a generic AI tool. Design language: concrete-grey tones, red severity accents, a "field report" card layout that mirrors how a civil engineer's assessment would be formatted.

This design choice is functional storytelling: the UI *feels* authoritative, which is exactly what a homeowner needs when making repair decisions.

### 9.2 Key UI Elements

```html
<!-- static/index.html — Key sections -->

<!-- 1. Camera/Upload Input — Mobile-first -->
<div class="capture-zone">
  <button id="cameraBtn" onclick="openCamera()">📸 Take Photo</button>
  <button id="uploadBtn" onclick="triggerUpload()">📁 Upload Image</button>
  <input type="file" id="fileInput" accept="image/*" capture="environment" hidden>
  <!-- 'capture="environment"' opens rear camera on mobile directly -->
</div>

<!-- 2. Severity Meter — Visual impact element -->
<div class="severity-meter">
  <div class="severity-bar" data-level="{{severity}}">
    <span class="severity-label">{{severity_label}}</span>
    <!-- 5 segments, colored by JS based on severity 1–5 -->
  </div>
</div>

<!-- 3. Report Card — Structured output -->
<div class="inspection-report">
  <div class="report-header">
    <span class="defect-badge {{defect_type}}">{{defect_type_display}}</span>
    <span class="structural-flag {{is_structural ? 'danger' : 'safe'}}">
      {{is_structural ? '⚠️ STRUCTURAL RISK' : '✅ Not Structural'}}
    </span>
  </div>

  <div class="report-row">
    <div class="label">What It Is</div>
    <div class="value">{{defect_description}}</div>
  </div>

  <div class="report-row">
    <div class="label">Why It Happens</div>
    <div class="value">{{primary_cause}}</div>
  </div>

  <div class="report-row action-row">
    <div class="label">What To Do</div>
    <div class="value highlight">{{immediate_action}}</div>
  </div>

  <div class="cost-estimate">
    <span class="cost-icon">₹</span>
    <span class="cost-range">{{cost_range_inr}}</span>
    <span class="professional-type">→ Call a {{professional_type}}</span>
  </div>

  <div class="monsoon-warning" hidden="{{!monsoon_risk}}">
    🌧️ Monsoon Risk: This defect worsens significantly during heavy rainfall. Prioritize repair before June.
  </div>
</div>
```

### 9.3 Gradio JS Client Integration

```javascript
// static/app.js
import { Client, handle_file } from
  "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";

const client = await Client.connect(window.location.origin);

async function analyzeImage(file) {
  showLoading();

  try {
    const result = await client.predict("/analyze_defect", {
      image_path: handle_file(file),
      language: document.getElementById("langToggle").value
    });

    renderReport(result.data[0]);   // JSON report → UI
  } catch (err) {
    showError("Analysis failed. Please try again with a clearer photo.");
  } finally {
    hideLoading();
  }
}

function renderReport(report) {
  // Populate all report card fields
  document.querySelector(".defect-badge").textContent =
    DEFECT_LABELS[report.defect_type] || report.defect_type;
  document.querySelector(".severity-bar").dataset.level = report.severity;
  // ... (full render logic)

  // Animate severity meter
  animateSeverityBar(report.severity);

  // Show/hide monsoon warning
  document.querySelector(".monsoon-warning").hidden = !report.monsoon_risk;
}
```

---

## 10. Bonus Quest Execution Checklist

| Badge | Status | How to Claim | Effort |
|---|---|---|---|
| 🔌 **Off the Grid** | ✅ By architecture | MiniCPM-V runs inside the Space (no external API calls). ZeroGPU is compute, not a model API. All inference is self-contained. | Zero extra work |
| 🎯 **Well-Tuned** | ✅ By design | Fine-tune MiniCPM-V 2.0 on GharScan dataset. Publish as `<username>/gharscan-minicpm-v2-lora` on HF Hub. | 1–2 days (Modal) |
| 🎨 **Off-Brand** | ✅ By design | Custom gr.Server + HTML/CSS frontend. Concrete-grey report card aesthetic, severity bar, monsoon risk flag. | 1 day |
| 🦙 **Llama Champion** | ✅ Planned | Convert merged model to GGUF (Q4_K_M). Publish `gharscan-minicpm-v2-gguf` on Hub. Use llama.cpp for local inference demo (second video). | 4–6 hours |
| 📡 **Sharing is Caring** | ✅ Planned | Auto-log each inference's 3-step agent trace (classify → severity → action) to a HF Hub dataset. Publish `<username>/gharscan-agent-traces` as public dataset. | 1 day (agent_trace.py) |
| 📓 **Field Notes** | ✅ Planned | Write a HuggingFace blog post: "Building GharScan: How I Fine-Tuned a 2.8B Model to Inspect Indian Walls." Include: dataset curation story, fine-tuning results (before/after accuracy comparison), cost estimation design, one surprising finding. Target 600–800 words. | 2–3 hours |

**All 6 badges = Bonus Quest Champion ($2,000)**

---

## 11. Demo Video Plan

### 11.1 Video Structure (90 seconds)

The demo video is as important as the app. It IS the submission's first impression.

**Scene 1 (0–15s): The Problem — Real Person, Real Home**
- Open on Aunty Puja's flat (or your own home)
- Show a real crack on the wall. Natural lighting. Phone camera perspective.
- Voiceover: "This is a crack in my neighbor's DDA flat. She's had three different masons tell her three different things. She doesn't know if her building is safe. That's what GharScan solves."

**Scene 2 (15–40s): The App in Action — Mobile Workflow**
- Open GharScan HF Space URL on phone browser
- Tap "Take Photo" — camera opens
- Photograph the real crack (rear camera, close-up)
- Watch the loading spinner
- Report card appears with: defect type, severity bar animating to 2/5, cost estimate, action
- Voiceover: "In 12 seconds. Settlement crack. Severity 2 out of 5. Not structural. Seal before monsoon. ₹400 to 600."

**Scene 3 (40–60s): Three Different Defects**
- Quickly scan two more defects (damp patch on ceiling, white efflorescence on exterior wall)
- Show each report card appearing
- Demonstrate the monsoon risk flag on the seepage scan

**Scene 4 (60–80s): Model and Architecture**
- Brief screen share showing: the HF Space, the fine-tuned model card, the GGUF file
- "MiniCPM-V 2.0 — 2.8B parameters by OpenBMB — fine-tuned on 14,000 real building defect images."

**Scene 5 (80–90s): The Outcome**
- Back to Aunty Puja's flat
- "She didn't need to hire a civil engineer. She didn't need to call three masons. She had a clear repair plan in under two minutes. This is what small AI should do."

### 11.2 Social Post (for Best Demo + Sharing is Caring)

```
Spent this weekend building @GharScan — a 2.8B model that reads cracks in your walls
so your neighbor doesn't have to call three masons and get three wrong answers.

📸 Point phone at wall crack
⚡ 12 seconds
🏠 Defect type · Severity 1–5 · ₹ cost · Who to call

Built on MiniCPM-V by @openbmb — fine-tuned on 14k real construction defect images
Runs fully offline on Hugging Face Spaces — no cloud APIs

Demo + code: [HF Space link]
For the @HuggingFace #BuildSmallHackathon 🔨

#AI #BuildSmall #Gradio #IndiaAI
```

---

## Appendix A: Key Dataset Links

| Dataset | Source | License | Size |
|---|---|---|---|
| CODEBRIM | zenodo.org/records/2620293 | Academic/non-commercial | 1,590 images |
| CrackSeg9k | Kaggle / GitHub | MIT | 9,255 images |
| SDNET2018 | IEEE DataPort | Academic | 56,000 images |
| dacl1k | GitHub (CVPR 2023) | CC-BY 4.0 | 1,474 images |
| MCrack1300 | GitHub (2024 paper) | Academic | 1,300 images |

## Appendix B: Key Model Links

| Resource | URL |
|---|---|
| MiniCPM-V 2.0 base | huggingface.co/openbmb/MiniCPM-V-2 |
| MiniCPM-V fine-tuning docs | minicpm-o.readthedocs.io/en/latest/finetune/fintune.html |
| MiniCPM-V GGUF (llama.cpp) | huggingface.co/openbmb/MiniCPM-Llama3-V-2_5-gguf |
| SWIFT fine-tuning framework | github.com/modelscope/swift |
| llama.cpp | github.com/ggml-org/llama.cpp |

## Appendix C: Competition Submission Checklist

- [ ] HF Space live under `build-small-hackathon` org
- [ ] Model total params ≤ 32B (MiniCPM-V 2.0 = 2.8B ✅)
- [ ] Fine-tuned model published on HF Hub (Well-Tuned badge ✅)
- [ ] GGUF model published (Llama Champion badge ✅)
- [ ] Custom UI via gr.Server (Off-Brand badge ✅)
- [ ] Agent traces dataset published on HF Hub (Sharing is Caring badge ✅)
- [ ] Blog post / field notes published (Field Notes badge ✅)
- [ ] Demo video recorded and hosted (YouTube/Loom)
- [ ] Social media post published with Space link + demo
- [ ] README.md in Space with: problem statement, named person, model card, tech stack
- [ ] Submission form filled with Space link + video + social post by June 15, 2026

---

*GharScan — Because your neighbor deserves a civil engineer in her pocket.*
