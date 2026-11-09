#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
logs="$PWD/outputs/logs/emernerf-benchmark"
mkdir -p "$logs"
exec 9> "$logs/controller.lock"
flock -n 9 || { echo 'An EmerNeRF benchmark controller is already running'; exit 1; }
exec > >(tee -a "$logs/controller.log") 2>&1
trap 'printf "FAILED: controller at line %s; inspect scene status files\n" "$LINENO" > "$logs/status"' ERR
printf 'RUNNING: two L40 jobs processing seven remaining scenes\n' > "$logs/status"
# Start one zero-offset and one nonzero-offset scene first.
sbatch --parsable --wait --job-name=emernerf-lane0 scripts/run_emernerf.sbatch 006 090 108 150 \
  > "$logs/lane0.submission.log" 2>&1 &
lane0=$!
sbatch --parsable --wait --job-name=emernerf-lane1 scripts/run_emernerf.sbatch 134 026 105 \
  > "$logs/lane1.submission.log" 2>&1 &
lane1=$!
failed=0
wait "$lane0" || failed=1
wait "$lane1" || failed=1
test "$failed" = 0
"$HOME/miniconda3/envs/ai206-streetgs/bin/python" - <<'PY'
import json, math, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from nerf_scene import SCENES, scene_split
results=[]
for scene in SCENES:
    result=json.loads(Path(f'outputs/metrics/nerf_comparison_{scene}.json').read_text())
    split=scene_split(scene)
    assert result['scene']==scene and result['split']==split
    for method in ['StreetGS','EmerNeRF']:
        row=result['methods'][method]
        assert len(row['per_view'])==len(split['test_frames'])
        assert row['timing']['step']==30000 and row['timing']['gpu']=='NVIDIA L40'
        assert row['timing']['test_frames']==split['test_frames']
        assert all(math.isfinite(value) for value in row['metrics'].values())
    results.append(result)
means={}
for method in ['StreetGS','EmerNeRF']:
    rows=[r['methods'][method] for r in results]
    means[method]={key:sum(row['metrics'][key] for row in rows)/len(rows) for key in ['PSNR','SSIM','LPIPS']}
    means[method]['render_fps']=sum(row['timing']['fps'] for row in rows)/len(rows)
    means[method]['train_elapsed_seconds']=sum(row['train_elapsed_seconds'] for row in rows)/len(rows)
Path('outputs/metrics/nerf_benchmark_summary.json').write_text(json.dumps(dict(scenes=results,scene_means=means,aggregation='Unweighted arithmetic mean across eight scenes'),indent=2)+'\n')
print(json.dumps(means,indent=2))
PY
printf 'COMPLETE: all eight scenes have matched held-out quality, training time and rendering FPS\n' > "$logs/status"
