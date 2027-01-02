#!/usr/bin/env bash
# Push an AMI notebook to Kaggle and start a run.
#   scripts/kaggle_push.sh        -> v1: notebooks/whisper_finetune_ami.ipynb    (kernel saswattulo/whisper-small-ami)
#   scripts/kaggle_push.sh edge   -> edge: notebooks/whisper_tiny_lora_ami_edge.ipynb (kernel saswattulo/whisper-tiny-lora-ami-edge)
#   scripts/kaggle_push.sh mixed  -> edge v2: notebooks/whisper_tiny_lora_mixed_edge.ipynb (FLEURS + AMI mix)
#   scripts/kaggle_push.sh distill -> distill whisper-small into tiny: notebooks/whisper_tiny_distill_from_small.ipynb
#   scripts/kaggle_push.sh v2     -> v2: notebooks/whisper_finetune_ami_v2.ipynb (kernel saswattulo/whisper-small-ami-v2)
# Needs the Kaggle CLI (pip install kaggle) and ~/.kaggle/kaggle.json (or KAGGLE_API_TOKEN).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-v1}" in
  v1) meta="kernel-metadata.json";    nb="whisper_finetune_ami.ipynb";    kernel="saswattulo/whisper-small-ami" ;;
  v2) meta="kernel-metadata-v2.json"; nb="whisper_finetune_ami_v2.ipynb"; kernel="saswattulo/whisper-small-ami-v2" ;;
  edge) meta="kernel-metadata-edge.json"; nb="whisper_tiny_lora_ami_edge.ipynb"; kernel="saswattulo/whisper-tiny-lora-ami-edge" ;;
  mixed) meta="kernel-metadata-mixed.json"; nb="whisper_tiny_lora_mixed_edge.ipynb"; kernel="saswattulo/whisper-tiny-lora-mixed-edge" ;;
  distill) meta="kernel-metadata-distill.json"; nb="whisper_tiny_distill_from_small.ipynb"; kernel="saswattulo/whisper-tiny-distill-small" ;;
  *) echo "usage: $0 [v1|v2|edge|mixed|distill]" >&2; exit 2 ;;
esac
command -v kaggle >/dev/null || { echo "kaggle CLI not found: pip install kaggle" >&2; exit 1; }
stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
cp "$root/kaggle/$meta" "$stage/kernel-metadata.json"   # Kaggle requires this exact file name
cp "$root/notebooks/$nb" "$stage/"
kaggle kernels push -p "$stage"
echo
echo "Status: kaggle kernels status $kernel"
echo "Output: kaggle kernels output $kernel -p ./kaggle_output"
