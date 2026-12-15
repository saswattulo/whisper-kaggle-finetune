#!/usr/bin/env bash
# Push notebooks/whisper_finetune_ami.ipynb to Kaggle and start a run.
# Needs the Kaggle CLI (pip install kaggle) and ~/.kaggle/kaggle.json (or KAGGLE_API_TOKEN).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
command -v kaggle >/dev/null || { echo "kaggle CLI not found: pip install kaggle" >&2; exit 1; }
stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
cp "$root/kaggle/kernel-metadata.json" "$root/notebooks/whisper_finetune_ami.ipynb" "$stage/"
kaggle kernels push -p "$stage"
echo
echo "Status: kaggle kernels status saswattulo/whisper-small-ami"
echo "Output: kaggle kernels output saswattulo/whisper-small-ami -p ./kaggle_output"
