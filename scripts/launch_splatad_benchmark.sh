#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
logs="$root/outputs/logs/splatad-benchmark"
mkdir -p "$logs"
exec 9> "$logs/controller.lock"
flock -n 9 || { echo 'A SplatAD benchmark controller is already running'; exit 1; }
exec > >(tee -a "$logs/controller.log") 2>&1
trap 'printf "FAILED: controller at line %s; inspect per-scene status files\n" "$LINENO" > "$logs/status"' ERR
patch_file="$root/patches/splatad-waymo-sensor.patch"
if ! git -C third_party/neurad-studio apply --reverse --check "$patch_file" 2>/dev/null; then
  git -C third_party/neurad-studio apply "$patch_file"
fi
printf 'RUNNING: two L40 jobs processing seven remaining SplatAD scenes\n' > "$logs/status"
sbatch --parsable --wait --job-name=splatad-lane0 scripts/run_splatad.sbatch 006 090 108 150 \
  > "$logs/lane0.submission.log" 2>&1 &
lane0=$!
sbatch --parsable --wait --job-name=splatad-lane1 scripts/run_splatad.sbatch 134 026 105 \
  > "$logs/lane1.submission.log" 2>&1 &
lane1=$!
failed=0
wait "$lane0" || failed=1
wait "$lane1" || failed=1
test "$failed" = 0
"$HOME/miniconda3/envs/ai206-splatad/bin/python" - <<'PY'
import json, math, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from nerf_scene import SCENES, scene_split
results=[]
for scene in SCENES:
    result=json.loads(Path(f'outputs/metrics/splatad_{scene}_full.json').read_text())
    split=scene_split(scene)
    assert result['scene']==scene and result['split']==split
    assert result['phase']=='full' and result['updates']==30000 and result['gpu']=='NVIDIA L40'
    for sensor in ['camera','lidar']:
        assert [row['frame'] for row in result[sensor]]==split['test_frames']
        assert all(math.isfinite(value) for row in result[sensor] for value in row.values())
    results.append(result)
means={sensor:{key:sum(r[f'{sensor}_mean'][key] for r in results)/len(results)
               for key in results[0][f'{sensor}_mean']} for sensor in ['camera','lidar']}
for key in ['camera_fps','lidar_fps','train_elapsed_seconds']:
    means[key]=sum(r[key] for r in results)/len(results)
Path('outputs/metrics/splatad_benchmark_summary.json').write_text(json.dumps(dict(
    scenes=results,scene_means=means,
    aggregation='Unweighted arithmetic mean across eight per-scene results. Each per-scene metric is a mean across its held-out scans or images. Depth RMSE is a mean of per-scan RMSE, not a pooled global RMSE.'),indent=2)+'\n')
print(json.dumps(means,indent=2))
PY
printf 'COMPLETE: all eight SplatAD scenes trained, RGB/LiDAR evaluated and averaged\n' > "$logs/status"
