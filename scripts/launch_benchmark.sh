#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
logs="$PWD/outputs/logs/benchmark-training"
mkdir -p "$logs"
exec 9> "$logs/controller.lock"
flock -n 9 || { echo 'A benchmark controller is already running'; exit 1; }
exec > >(tee -a "$logs/controller.log") 2>&1
trap 'printf "FAILED: benchmark controller at line %s; inspect controller.log\n" "$LINENO" > "$logs/status"' ERR
if [ ! -f "$logs/pilot.006.complete" ]; then
  printf 'RUNNING: 100-iteration pilot and held-out evaluation\n' > "$logs/status"
  sbatch --parsable --wait --job-name=streetgs-pilot scripts/train_benchmark.sbatch pilot 006 \
    2>&1 | tee "$logs/pilot.submission.log"
fi
test -f "$logs/pilot.006.complete"
printf 'RUNNING: two L40 GPU jobs processing eight scenes\n' > "$logs/status"
# Two jobs fit this account's GPU and submission limits.
sbatch --parsable --wait --job-name=streetgs-lane0 scripts/train_benchmark.sbatch full 006 090 108 150 \
  > "$logs/lane0.submission.log" 2>&1 &
lane0=$!
sbatch --parsable --wait --job-name=streetgs-lane1 scripts/train_benchmark.sbatch full 026 105 134 181 \
  > "$logs/lane1.submission.log" 2>&1 &
lane1=$!
failed=0
wait "$lane0" || failed=1
wait "$lane1" || failed=1
test "$failed" = 0
python_bin="$HOME/miniconda3/envs/ai206-streetgs/bin/python"
"$python_bin" - <<'PY'
import json,math
from pathlib import Path
metrics=Path('outputs/metrics')
results=[]
for scene in ['006','026','090','105','108','134','150','181']:
    assert Path(f'outputs/logs/benchmark-training/full.{scene}.complete').is_file(),scene
    result=json.loads((metrics/f'waymo_val_{scene}.json').read_text())
    assert result['iterations']==30000 and result['phase']=='full'
    assert all(math.isfinite(result[k]) for k in ['PSNR','SSIM','LPIPS','render_fps'])
    results.append(result)
summary=dict(scenes=results,scene_mean={key:sum(r[key] for r in results)/len(results)
             for key in ['PSNR','SSIM','LPIPS','render_fps']})
(metrics/'benchmark_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY
printf 'COMPLETE: all eight scenes trained to 30000, held-out renders and metrics saved\n' > "$logs/status"
