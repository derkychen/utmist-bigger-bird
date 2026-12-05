#!/bin/bash
# Peak GPU memory ablation (modal_rd/mem_ablation.py) on one frozen config, one H100, one job.
#
#   cd $SCRATCH/bigger-bird-r1
#   sbatch --partition=debug scripts/mem_ablation_trillium.sbatch [BYTES] [N]
#
# Frozen config = modal_rd/MEMORY_DEFAULTS.md default (vs + eviction, --mlp-chunk 8192 --cpu-embed), ~127K tokens.
# Results: $SCRATCH/bb-results/memabl_<variant>_<jobid>.json (peak_gb per example).
#SBATCH --job-name=mem-ablation
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=mem_ablation_%j.out

set -euo pipefail
BYTES="${1:-512000}"
N="${2:-3}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"

ATTN='{"sink":64,"window":16384,"vertical":512,"exact_tail":256,"kv_evict":true,"evict_pool":8,"evict_keep":16384}'
COMMON=(--arm vs --attn "$ATTN" --mlp-chunk 8192 --cpu-embed --bytes "$BYTES" --n "$N" --depths 0.5 --warm none)

nvidia-smi --query-gpu=name,memory.total --format=csv
git log -1 --format='commit %h %s' 2>/dev/null || true; git status --short 2>/dev/null || true
for spec in pre24: main: delq: main:--inplace-residual delq:--inplace-residual; do
  variant="${spec%%:*}"; extra="${spec#*:}"
  tag="memabl_${variant}${extra:+_ir}_${SLURM_JOB_ID}"
  echo "=== $(date -Iseconds) ${tag} ==="
  python -m modal_rd.mem_ablation --variant "$variant" "${COMMON[@]}" ${extra} --tag "$tag"
done
python - "$BB_RESULTS" "$SLURM_JOB_ID" <<'EOF'
import json, sys, pathlib
root, job = pathlib.Path(sys.argv[1]), sys.argv[2]
ref = None
for f in sorted(root.glob(f"memabl_*_{job}.json"), key=lambda p: p.stat().st_mtime):
    r = json.loads(f.read_text())["runs"][0]
    ids = [e["generated_ids"] for e in r["examples"]]
    ref = ref or ids
    print(f"{f.stem:40s} peak_gb={r['peak_gb']:.3f} per_ex={[round(e['peak_gb'], 3) for e in r['examples']]} "
          f"exact={r['exact']}/{r['n']} tokens={r['mean_tokens']:.0f} same_ids_as_first={ids == ref}")
EOF
