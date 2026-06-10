#!/bin/bash
# scripts/convert_gguf.sh
# ──────────────────────────────────────────────────────────────────
# Converts fine-tuned GharScan model to GGUF for llama.cpp.
# Run LOCALLY on ASUS A15 via WSL Ubuntu. NOT on HF Space (Watch-Out 3).
#
# Prerequisites:
#   - WSL Ubuntu with build-essential, cmake, git
#   - Python 3.11+ venv active
#   - Fine-tuned model already downloaded: gharscan-merged/
#
# Run: bash scripts/convert_gguf.sh
# ──────────────────────────────────────────────────────────────────

set -e    # Exit on any error

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}═══ GharScan GGUF Conversion Pipeline ═══${NC}"

# ── Config ────────────────────────────────────────────────────────
HF_USERNAME="ritvik412"
LORA_REPO="${HF_USERNAME}/gharscan-minicpm-v2-lora"
MERGED_DIR="./gharscan-merged"
GGUF_DIR="./gharscan-gguf"
LLAMA_CPP_DIR="./llama.cpp"
GGUF_REPO="${HF_USERNAME}/gharscan-minicpm-v2-gguf"

# ── Step 1: Clone llama.cpp ───────────────────────────────────────
echo -e "${YELLOW}[1/6] Cloning llama.cpp ...${NC}"
if [ ! -d "$LLAMA_CPP_DIR" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
else
    echo "  llama.cpp already cloned, pulling latest ..."
    cd "$LLAMA_CPP_DIR" && git pull && cd ..
fi

# ── Step 2: Build llama.cpp ───────────────────────────────────────
echo -e "${YELLOW}[2/6] Building llama.cpp ...${NC}"
cd "$LLAMA_CPP_DIR"
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
cd ..

# ── Step 3: Download and merge LoRA adapter ───────────────────────
echo -e "${YELLOW}[3/6] Merging LoRA adapter into base model ...${NC}"
python3 - <<'EOF'
import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel
from loguru import logger

BASE   = "openbmb/MiniCPM-V-2"
LORA   = "ritvik412/gharscan-minicpm-v2-lora"
OUTPUT = "./gharscan-merged"

logger.info(f"Loading base model: {BASE}")
base_model = AutoModel.from_pretrained(BASE, trust_remote_code=True, torch_dtype=torch.bfloat16)
tokenizer  = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)

logger.info(f"Merging LoRA adapter: {LORA}")
model = PeftModel.from_pretrained(base_model, LORA)
model = model.merge_and_unload()

logger.info(f"Saving merged model → {OUTPUT}")
model.save_pretrained(OUTPUT, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT)
logger.success(f"Merged model saved ✅")
EOF

# ── Step 4: Convert to GGUF ───────────────────────────────────────
echo -e "${YELLOW}[4/6] Converting to GGUF (F16 base) ...${NC}"
mkdir -p "$GGUF_DIR"

python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
    "$MERGED_DIR" \
    --outfile "$GGUF_DIR/gharscan-f16.gguf" \
    --outtype f16

# ── Step 5: Quantize Q4_K_M ───────────────────────────────────────
echo -e "${YELLOW}[5/6] Quantizing to Q4_K_M (~1.6GB) ...${NC}"
"$LLAMA_CPP_DIR/build/bin/llama-quantize" \
    "$GGUF_DIR/gharscan-f16.gguf" \
    "$GGUF_DIR/gharscan-q4km.gguf" \
    Q4_K_M

echo "GGUF sizes:"
ls -lh "$GGUF_DIR"/*.gguf

# ── Step 6: Local test ────────────────────────────────────────────
echo -e "${YELLOW}[6/6] Testing local inference with llama-cli ...${NC}"
# Pick any crack image from our test set
TEST_IMAGE="data/raw/processed/hairline_crack/$(ls data/raw/processed/hairline_crack/ | head -1)"

if [ -f "$TEST_IMAGE" ]; then
    "$LLAMA_CPP_DIR/build/bin/llama-cli" \
        -m "$GGUF_DIR/gharscan-q4km.gguf" \
        --image "$TEST_IMAGE" \
        -p "Analyze this building defect. Provide JSON inspection report with defect_type, severity, and immediate_action." \
        -n 256 \
        --temp 0.05
else
    echo "  No test image found — skipping local inference test."
fi

echo -e "${GREEN}═══ GGUF Conversion Complete ═══${NC}"
echo "Files:"
echo "  F16:    $GGUF_DIR/gharscan-f16.gguf"
echo "  Q4_K_M: $GGUF_DIR/gharscan-q4km.gguf"
echo ""
echo "Next steps:"
echo "  1. Record secondary demo video using llama-cli on this machine"
echo "  2. Upload to HF Hub:"
echo "     huggingface-cli upload $GGUF_REPO $GGUF_DIR/gharscan-q4km.gguf gharscan-q4km.gguf"
echo "  3. Tag the HF repo with: llama.cpp, gguf, minicpm-v"
