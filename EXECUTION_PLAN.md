# GharScan — Phase-wise Execution Plan
### From empty folder → winning HF Space submission by June 15, 2026

---

## Timeline Overview

```
TODAY (Jun 10)   Jun 11       Jun 12       Jun 13       Jun 14       Jun 15
│                │            │            │            │            │
├── Phase 0 ─────┤            │            │            │            │
│   Env Setup    │            │            │            │            │
│                ├── Phase 1 ─┤            │            │            │
│                │  Dataset   │            │            │            │
│                │  Pipeline  ├── Phase 2 ─┤            │            │
│                │            │  Training  │            │            │
│                │            │  on Modal  ├── Phase 3──┤            │
│                │            │            │  App Dev   │            │
│                │            │            │  + UI      ├── Phase 4──┤
│                │            │            │            │ Polish +   │
│                │            │            │            │ Badges     │
│                │            │            │            │      ├─────┤
│                │            │            │            │      │Demo+│
│                │            │            │            │      │Sub  │
└────────────────┴────────────┴────────────┴────────────┴──────┴─────┘
```

**Total working time estimate: ~35–40 focused hours across 6 days**

---

## Phase 0 — Environment Setup
**When:** Day 1 (Jun 10) morning · **Effort:** 2–3 hours

### 0.1 WSL Ubuntu Environment

```bash
# In Windows Terminal → Ubuntu (WSL)
# Update packages
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential cmake git curl wget unzip python3.11 python3.11-venv python3-pip

# Verify Python
python3.11 --version   # Should print 3.11.x
```

### 0.2 Python Virtual Environment

```bash
# Navigate to your working directory (Windows path accessible via /mnt/c/)
cd /mnt/c/Users/<YourWindowsUsername>/Projects
mkdir gharscan && cd gharscan

# Create venv
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify Gradio version (MUST be >= 6.14.0)
python -c "import gradio; print(gradio.__version__)"
```

### 0.3 Git Repository Setup (ritvik412)

```bash
# Initialize repo
git init
git remote add origin https://github.com/ritvik412/gharscan.git

# Create repo on GitHub first (via GitHub.com or gh CLI):
gh repo create ritvik412/gharscan --public --description "GharScan: AI Building Defect Inspector for India"

# Initial commit
git add .
git commit -m "chore: initial project structure"
git push -u origin main
```

### 0.4 HuggingFace CLI Setup

```bash
pip install huggingface_hub

# Login with your token (get from https://huggingface.co/settings/tokens)
huggingface-cli login
# Paste: hf_xxxxxxxxxxxxxxxxxxxx

# Verify
huggingface-cli whoami   # Should print: ritvik412
```

### 0.5 Modal Labs CLI Setup

```bash
pip install modal

# Authenticate (opens browser)
modal token new

# Verify
modal --version   # Should print a version number

# Create the HF token secret in Modal (critical for training)
modal secret create hf-token HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx

# Verify secret exists
modal secret list   # Should show: hf-token
```

### 0.6 Copy Codebase to Project Folder

```bash
# Copy all files from the downloaded codebase into your gharscan/ directory
# Verify structure:
find . -type f | grep -v ".venv" | grep -v "__pycache__" | sort
```

Expected output:
```
./app.py
./agent_trace.py
./cost_matrix.py
./inference.py
./requirements.txt
./README.md
./.env.example
./.gitignore
./static/index.html
./static/styles.css
./static/app.js
./scripts/dataset/download_tier1.py
./scripts/dataset/scrape_tier2.py
./scripts/dataset/build_vqa_dataset.py
./scripts/convert_gguf.sh
./training/train_modal.py
```

### 0.7 Environment File

```bash
cp .env.example .env
# Edit .env with your actual keys:
nano .env
```

---

## Phase 1 — Dataset Pipeline
**When:** Day 1 (Jun 10) afternoon → Day 2 (Jun 11) · **Effort:** 8–10 hours

### 1.1 Create Data Directory Structure

```bash
mkdir -p data/raw/processed
mkdir -p data/raw/tier2
mkdir -p data/vqa
```

### 1.2 Download Tier-1 Datasets

#### CODEBRIM (manual download required)
```bash
# 1. Go to: https://zenodo.org/records/2620293
# 2. Click "Download All" (no account required)
# 3. Save ZIP to: data/raw/codebrim_raw/
# 4. Unzip it there

unzip data/raw/codebrim_raw/*.zip -d data/raw/codebrim_raw/
python scripts/dataset/download_tier1.py --datasets codebrim --output data/raw
```

#### CrackSeg9k (Kaggle)
```bash
# Set up Kaggle credentials
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/   # Your kaggle.json downloaded from kaggle.com/settings
chmod 600 ~/.kaggle/kaggle.json

pip install kaggle
python scripts/dataset/download_tier1.py --datasets crackseg9k --output data/raw
```

#### SDNET2018 (IEEE DataPort)
```bash
# 1. Register free at: https://ieee-dataport.org
# 2. Go to: https://ieee-dataport.org/open-access/sdnet2018
# 3. Download the ZIP (~1.3GB)
# 4. Place in: data/raw/sdnet2018_raw/

python scripts/dataset/download_tier1.py --datasets sdnet2018 --output data/raw
```

#### MCrack1300 + dacl1k (auto-download)
```bash
python scripts/dataset/download_tier1.py --datasets mcrack1300,dacl1k --output data/raw
```

#### Run all at once (if all raw dirs are populated)
```bash
python scripts/dataset/download_tier1.py --datasets all --output data/raw
```

**Expected output after Tier-1:**
```
data/raw/processed/
  ├── hairline_crack/        ~4,000 images
  ├── settlement_crack/      ~1,500 images
  ├── structural_crack/      ~2,500 images
  ├── water_seepage/         ~800  images
  ├── efflorescence/         ~600  images
  ├── spalling/              ~900  images
  ├── rebar_rust/            ~700  images
  ├── plaster_delamination/  ~400  images
  └── no_defect/             ~2,000 images
  TOTAL: ~13,400 images
```

### 1.3 Tier-2 Web Scraping (India-specific)

```bash
# Option A: With Bing API key (recommended — higher quality)
export BING_API_KEY="your_key_here"
python scripts/dataset/scrape_tier2.py \
    --output data/raw/tier2 \
    --bing_key $BING_API_KEY \
    --limit 150

# Option B: Google Images only (no API key)
python scripts/dataset/scrape_tier2.py \
    --output data/raw/tier2 \
    --google \
    --limit 50

# Copy Tier-2 into processed/ (merge with Tier-1)
cp -r data/raw/tier2/* data/raw/processed/
```

**Expected output after Tier-2:** +2,000–3,000 India-specific images

### 1.4 CLIP Deduplication + VQA Conversion + HF Upload

```bash
# Full pipeline: dedup → VQA format → upload to HF Hub
python scripts/dataset/build_vqa_dataset.py \
    --input  data/raw/processed \
    --output data/vqa \
    --hub_id ritvik412/gharscan-defect-dataset \
    --hf_token $(grep HF_TOKEN .env | cut -d= -f2)
```

**Expected output:**
```
data/vqa/
  ├── train.jsonl        ~24,000 records (12,000 images × 2 tasks each)
  └── validation.jsonl   ~4,200  records
Published: https://huggingface.co/datasets/ritvik412/gharscan-defect-dataset ✅
```

### 1.5 Verify Dataset on HF Hub

```bash
python3 -c "
from datasets import load_dataset
ds = load_dataset('ritvik412/gharscan-defect-dataset')
print(ds)
print('Sample:', ds['train'][0]['label'])
"
```

---

## Phase 2 — Fine-Tuning on Modal
**When:** Day 2 (Jun 11) evening → Day 3 (Jun 12) · **Effort:** 2 hrs active + overnight run

### 2.1 Smoke Test First (A10G, ~$0.30)

```bash
# Always smoke test before committing A100 budget
modal run training/train_modal.py::test_run
```

Expected output:
```
✅ Smoke test passed — model loads and LoRA attaches correctly
Trainable params: 14,155,776 || all params: 2,807,255,040 || trainable%: 0.5041
```

### 2.2 Full Training Run (A100-80GB, ~$10–14)

```bash
# Launch training job (runs asynchronously on Modal cloud)
modal run training/train_modal.py

# Monitor progress at:
# https://modal.com/apps/gharscan-finetune-v1
# Or via CLI:
modal app logs gharscan-finetune-v1
```

**Expected training time:** 3–4 hours on A100-80GB  
**Expected Modal cost:** ~$10–14 out of your $250 budget

### 2.3 Monitor Training

While training runs, watch the Modal dashboard for:
- Loss curve (should decrease steadily across 3 epochs)
- No CUDA OOM errors (if OOM: reduce batch_size to 1, increase grad_accumulation to 8)
- Final eval_loss

### 2.4 Verify Model on HF Hub

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
info = api.model_info('ritvik412/gharscan-minicpm-v2-lora')
print('Model published:', info.id)
print('Files:', [f.rfilename for f in info.siblings])
"
```

### 2.5 Quick Local Inference Test (WSL)

```bash
python3 - <<'EOF'
from inference import run_gharscan_pipeline
from PIL import Image

# Use any test crack image from your dataset
img = Image.open("data/raw/processed/settlement_crack/codebrim_settlement_001.jpg")
report = run_gharscan_pipeline(img)
print(report)
EOF
```

---

## Phase 3 — HF Space Creation + App Deployment
**When:** Day 3 (Jun 12) → Day 4 (Jun 13) · **Effort:** 4–6 hours

### 3.1 Create HF Space

```bash
# Via CLI
huggingface-cli repo create gharscan \
    --type space \
    --space_sdk gradio \
    --organization build-small-hackathon

# This creates: https://huggingface.co/spaces/build-small-hackathon/gharscan
```

Or via web UI:
1. Go to: https://huggingface.co/organizations/build-small-hackathon/spaces
2. Click **New Space**
3. Name: `gharscan` · SDK: `Gradio` · Hardware: `ZeroGPU (Free)`

### 3.2 Push App Code to Space

```bash
# Clone the HF Space repo locally
git clone https://huggingface.co/spaces/build-small-hackathon/gharscan hf-space

# Copy app files into it
cp app.py        hf-space/
cp inference.py  hf-space/
cp cost_matrix.py hf-space/
cp agent_trace.py hf-space/
cp requirements.txt hf-space/
cp README.md     hf-space/
cp -r static/    hf-space/

cd hf-space
git add .
git commit -m "feat: initial GharScan deployment"
git push
```

### 3.3 Set Space Secrets

In HF Space settings (https://huggingface.co/spaces/build-small-hackathon/gharscan/settings):
- Add secret: `HF_TOKEN` = your HF token
- Add secret: `ADMIN_KEY` = your admin key

### 3.4 Verify Space is Running

```bash
# Watch Space logs
huggingface-cli repo info spaces/build-small-hackathon/gharscan

# Or open in browser and check model loads without errors
open https://huggingface.co/spaces/build-small-hackathon/gharscan
```

### 3.5 Mobile Test

1. Open Space URL on your phone
2. Tap "Take Photo" → rear camera should open
3. Photograph a test defect (wall crack, anything)
4. Verify report renders correctly

---

## Phase 4 — Polish & All Badges
**When:** Day 4–5 (Jun 13–14) · **Effort:** 5–6 hours

### 4.1 GGUF Conversion (Llama Champion Badge) — Local, NOT on Space

```bash
# Run on ASUS A15 via WSL (Watch-Out 3 — do NOT do this on the HF Space)
bash scripts/convert_gguf.sh
```

```bash
# Upload GGUF to HF Hub
huggingface-cli upload ritvik412/gharscan-minicpm-v2-gguf \
    gharscan-gguf/gharscan-q4km.gguf gharscan-q4km.gguf

# Add README to GGUF repo
cat > /tmp/gguf_readme.md << 'EOF'
---
tags: [gguf, llama.cpp, minicpm-v, building-inspection, gharscan]
---
# GharScan MiniCPM-V 2.0 GGUF

Q4_K_M quantized GGUF of the GharScan fine-tuned model.
Use with llama.cpp for local, fully-offline building defect inspection.

## Usage
```bash
./llama-cli -m gharscan-q4km.gguf \
  --image your_wall_photo.jpg \
  -p "Analyze this building defect. Return JSON with defect_type, severity 1-5, and immediate_action."
```
EOF
huggingface-cli upload ritvik412/gharscan-minicpm-v2-gguf /tmp/gguf_readme.md README.md
```

### 4.2 Agent Traces (Sharing is Caring Badge)

```bash
# Create the traces dataset repo on HF Hub
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('ritvik412/gharscan-agent-traces', repo_type='dataset', exist_ok=True)
print('Trace repo ready ✅')
"
```
Traces auto-upload from `agent_trace.py` after every 20 inference calls.

### 4.3 Blog Post (Field Notes Badge)

Write a 600–800 word HF blog post:
1. Go to: https://huggingface.co/new-blog
2. Title: *"GharScan: How I Fine-Tuned a 2.8B Model to Inspect My Neighbor's Walls"*
3. Cover: dataset curation, fine-tuning results (eval loss before/after), surprise finding
4. Include: screenshot of the UI, one before/after model output comparison
5. Publish and note the URL for submission

### 4.4 Final README Verification

```bash
# Verify all badges are listed in Space README
grep "✅" README.md | wc -l   # Should print 6
```

---

## Phase 5 — Demo Video + Submission
**When:** Day 5–6 (Jun 14–15) · **Effort:** 3–4 hours · **DEADLINE: Jun 15**

### 5.1 Demo Video Script (90 seconds)

**Scene 1 (0–15s):** Walk to Aunty Puja's flat / your own home. Show real crack.  
**Scene 2 (15–40s):** Open Space on phone → camera → snap → results appear.  
**Scene 3 (40–60s):** Scan 2 more defects (damp patch, efflorescence). Show monsoon risk flag.  
**Scene 4 (60–80s):** Screen share: model card on HF Hub, GGUF file, dataset.  
**Scene 5 (80–90s):** Back to person. "12 seconds. Clear answer. No engineer fee."

**Recording tools:**
- Scene 1–3: Film with second phone/laptop in landscape
- Scene 4: OBS screen recording or Loom
- Edit: DaVinci Resolve (free) or CapCut

### 5.2 Social Post

Post on X/Twitter:
```
Just built GharScan — a 2.8B model that reads cracks in Indian walls 🏗️

📸 Point phone at wall defect
⚡ 12 seconds
🏠 Type · Severity 1-5 · ₹ cost · Who to call

Built on MiniCPM-V by @OpenBMB
Fine-tuned on 14k defect images
Runs offline — no cloud APIs

Demo: [SPACE_URL]
#BuildSmall @HuggingFace #Gradio #IndiaAI
```

### 5.3 Final Submission Checklist

```bash
# Run through this checklist before submitting

echo "Checking submission readiness..."

# 1. Space is live and accessible
curl -s https://huggingface.co/spaces/build-small-hackathon/gharscan | grep -q "GharScan" \
    && echo "✅ Space live" || echo "❌ Space not accessible"

# 2. Fine-tuned model is public
python3 -c "
from huggingface_hub import HfApi
info = HfApi().model_info('ritvik412/gharscan-minicpm-v2-lora')
print('✅ Model published:', info.id)
"

# 3. Dataset is public
python3 -c "
from huggingface_hub import HfApi
info = HfApi().dataset_info('ritvik412/gharscan-defect-dataset')
print('✅ Dataset published:', info.id)
"

# 4. GGUF is public
python3 -c "
from huggingface_hub import HfApi
info = HfApi().model_info('ritvik412/gharscan-minicpm-v2-gguf')
print('✅ GGUF published:', info.id)
"

echo "All checks complete. Submit at:"
echo "  https://huggingface.co/build-small-hackathon"
```

---

## Quick Reference: Key URLs After Completion

| Resource | URL |
|---|---|
| HF Space (submission) | https://huggingface.co/spaces/build-small-hackathon/gharscan |
| Fine-tuned model | https://huggingface.co/ritvik412/gharscan-minicpm-v2-lora |
| GGUF model | https://huggingface.co/ritvik412/gharscan-minicpm-v2-gguf |
| Dataset | https://huggingface.co/datasets/ritvik412/gharscan-defect-dataset |
| Agent traces | https://huggingface.co/datasets/ritvik412/gharscan-agent-traces |
| GitHub source | https://github.com/ritvik412/gharscan |
| Blog post | https://huggingface.co/blog/ritvik412/gharscan |
| Modal app logs | https://modal.com/apps/gharscan-finetune-v1 |

---

## Troubleshooting

### ZeroGPU Cold Start Timeout
```python
# If first inference times out, the Space will show a loading indicator.
# This is expected. Second call will be fast.
# In app.js, the error handler already shows a friendly "warming up" message.
```

### Modal OOM Error
```python
# In training/train_modal.py, reduce:
"batch_size": 1,           # Was 2
"grad_accumulation": 8,    # Was 4 (keeps effective batch = 8)
```

### LoRA Model Not Found (inference.py fallback)
```python
# inference.py automatically falls back to base MiniCPM-V if
# ritvik412/gharscan-minicpm-v2-lora is not yet published.
# Push the model first, then redeploy the Space.
```

### Gradio Version Error
```bash
# Must be >= 6.14.0 for gr.Server
pip install "gradio>=6.14.0" --upgrade
python -c "import gradio; assert gradio.__version__ >= '6.14.0'"
```
