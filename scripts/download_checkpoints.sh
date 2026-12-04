#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${ROOT_DIR}/checkpoints"
mkdir -p "${CKPT_DIR}"

UNIREPLKNET_FILE="${CKPT_DIR}/unireplknet_t_in1k_224_acc83.21.pth"
REPLKNET_FILE="${CKPT_DIR}/RepLKNet-31B_ImageNet-1K_224.pth"

if [ ! -f "${UNIREPLKNET_FILE}" ]; then
    echo "Téléchargement de UniRepLKNet-T (IN-1K 224px)..."
    curl -fL -o "${UNIREPLKNET_FILE}" \
        "https://huggingface.co/DingXiaoH/UniRepLKNet/resolve/main/unireplknet_t_in1k_224_acc83.21.pth"
else
    echo "[skip] ${UNIREPLKNET_FILE} existe déjà."
fi

if [ ! -f "${REPLKNET_FILE}" ]; then
    echo "Téléchargement de RepLKNet-31B (IN-1K 224px)..."
    curl -fL -o "${REPLKNET_FILE}" \
        "https://drive.usercontent.google.com/download?id=1azQUiCxK9feYVkkrPqwVPBtNsTzDrX7S&export=download&confirm=t"
else
    echo "[skip] ${REPLKNET_FILE} existe déjà."
fi

echo "Mise en cache de convnext_tiny.fb_in1k (timm)..."
if command -v uv >/dev/null 2>&1; then
    uv run python -c "import timm; timm.create_model('convnext_tiny.fb_in1k', pretrained=True)"
else
    "${ROOT_DIR}/.venv/bin/python" -c "import timm; timm.create_model('convnext_tiny.fb_in1k', pretrained=True)"
fi

echo "Tous les checkpoints sont prêts dans ${CKPT_DIR}."
