"""Rebuild the paired RGB and native SplatAD summaries from per-scene evaluations."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from nerf_scene import ROOT, SCENES, scene_split

QUALITY = ('PSNR', 'SSIM', 'LPIPS')
METHODS = ('StreetGS', 'EmerNeRF', 'SplatAD')


def averages(rows, keys):
    return {key: mean(row[key] for row in rows) for key in keys}


def check_views(rows, frames):
    if [row['frame'] for row in rows] != frames:
        raise ValueError('Missing, duplicate or misordered held-out frames')
    if not all(math.isfinite(x) for row in rows for x in row.values()):
        raise ValueError('Nonfinite observation')


def diagnostics(folder):
    """Pool RGB errors by depth within each scene, but average vehicle PSNR by view."""
    depths = json.loads((folder / 'streetgs_depth_errors.json').read_text())
    results = []
    for scene in SCENES:
        data = json.loads((folder / f'region_psnr_{scene}_fixed.json').read_text())
        views = data['views']
        frames = scene_split(scene)['test_frames']
        if data['scene'] != scene or [v['frame'] for v in views] != frames or set(depths[scene]) != set(map(str, frames)):
            raise ValueError(f'{scene}: mismatched diagnostic inputs')
        scores = {}
        for method in (*METHODS, 'FixedTracks'):
            for region in ('full', 'vehicle', 'background'):
                values = [v['psnr'][method][region] for v in views if region == 'full' or v['pixels'][region]]
                scores[f'{method}_{region}'] = mean(values)
        for band in ('near', 'middle', 'far'):
            samples = [d[band] for d in depths[scene].values()]
            count = sum(v['samples'] for v in samples)
            error = sum(v['squared_error'] for v in samples)
            scores[band] = 10 * math.log10(3 * 255**2 * count / error)
        scores['vehicle_gain'] = scores['StreetGS_vehicle'] - scores['FixedTracks_vehicle']
        results.append(dict(scene=scene, means=scores, eligible=sum(v['pixels']['vehicle'] > 0 for v in views)))
    rows = [s['means'] for s in results]
    return dict(scenes=results, means=averages(rows, rows[0]), vehicle_views=sum(s['eligible'] for s in results))


def aggregate(folder, recovered):
    rgb, sensors = [], []
    for scene in SCENES:
        split = scene_split(scene)
        frames = split['test_frames']
        repeat = recovered and scene == '090'
        phase = 'diagnostic-first-failure' if repeat else 'full'
        name = f'splatad_{scene}_{phase}.json'
        native, common, pair = [json.loads((folder / f).read_text()) for f in
                                (name, f'splatad_common_{scene}.json', f'nerf_comparison_{scene}.json')]
        if any(d['scene'] != scene or d['split'] != split for d in (pair, native, common)):
            raise ValueError(f'{scene}: mismatched split')
        if native['updates'] != 30000 or native['phase'] != phase or common['phase'] != phase:
            raise ValueError(f'{scene}: wrong checkpoint or recovery phase')
        for sensor in ('camera', 'lidar'):
            rows = native[sensor]
            check_views(rows, frames)
            if any(r['render_ms'] <= 0 for r in rows):
                raise ValueError(f'{scene}: invalid latency')
            native[sensor + '_mean'] = averages(rows, [k for k in rows[0] if k != 'frame'])
            native[sensor + '_fps'] = 1000 / mean(r['render_ms'] for r in rows[1:])
        native.update(source_metrics_file=f'outputs/metrics/{name}',
                      successful_repeat_after_numerical_failure=repeat)
        sensors.append(native)
        methods = {}
        for method in METHODS:
            entry = common if method == 'SplatAD' else pair['methods'][method]
            check_views(entry['per_view'], frames)
            scores = averages(entry['per_view'], QUALITY)
            if method == 'SplatAD':
                scores['render_fps'] = native['camera_fps']
            else:
                timing = entry['timing']
                if timing['test_frames'] != frames or timing['scene'] != scene:
                    raise ValueError(f'{scene}: mismatched timing')
                scores.update(render_fps=timing['fps'], train_elapsed_seconds=entry['train_elapsed_seconds'])
            methods[method] = scores
        rgb.append(dict(scene=scene, methods=methods, splatad_per_view=common['per_view']))

    means = {m: averages([s['methods'][m] for s in rgb], (*QUALITY, 'render_fps')) for m in METHODS}
    training = {m: mean(s['methods'][m]['train_elapsed_seconds'] for s in rgb) / 60 for m in METHODS[:2]}
    times = [s['train_elapsed_seconds'] for s in sensors if not s['successful_repeat_after_numerical_failure']]
    training['SplatAD'] = mean(times) / 60
    sensor_means = {k: averages([s[k + '_mean'] for s in sensors], sensors[0][k + '_mean'])
                    for k in ('camera', 'lidar')}
    sensor_means.update(averages(sensors, ('camera_fps', 'lidar_fps')))
    note = ('Scene 090 uses the first successful diagnostic repeat after numerical failure. '
            'The original failure was not reproduced and its cause remains unknown.'
            if recovered else 'All scenes use full runs.')
    timing = (f'SplatAD training time averages {len(times)} standard runs. '
              'Sensor FPS excludes warm-up, the first measured view, metrics and I/O.')
    comparison = dict(scenes=rgb, scene_means=means, training_time_minutes=training,
                      training_scene_counts=dict(StreetGS=8, EmerNeRF=8, SplatAD=len(times)),
                      splatad_lidar=sensor_means['lidar'], splatad_lidar_fps=sensor_means['lidar_fps'],
                      aggregation='Equal weight per scene after averaging held-out views.',
                      rgb_protocol='Shared reference PNGs, StreetGS PSNR, SSIM and AlexNet LPIPS.',
                      input_caveat='SplatAD uses corrected sensor timing and ground-truth tracks. '
                                   'StreetGS uses predicted tracks and EmerNeRF uses no tracks.',
                      lidar_caveat='Only SplatAD synthesizes held-out LiDAR here.',
                      timing_caveat=timing, recovery_note=note, repeated_seeds=False)
    summary = dict(scenes=sensors, scene_means=sensor_means, timing_note=timing, recovery_note=note,
                   aggregation='Equal scene weights. Depth RMSE averages scan RMSE within scenes.',
                   repeated_seeds=False)
    if recovered:
        summary['failure_cause'] = 'Unknown. Input checks and sampled SDK comparisons found no preprocessing defect.'
    return comparison, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=ROOT / 'outputs/metrics')
    parser.add_argument('--dest', type=Path, default=ROOT / 'outputs/summaries')
    parser.add_argument('--recovered', action='store_true', help='Use the archived scene 090 diagnostic run')
    parser.add_argument('--diagnostics', action='store_true', help='Include the fixed-track and depth analyses')
    args = parser.parse_args()
    comparison, summary = aggregate(args.metrics, args.recovered)
    args.dest.mkdir(exist_ok=True, parents=True)
    name = 'splatad_benchmark_recovered_summary' if args.recovered else 'splatad_benchmark_summary'
    outputs = {'three_method_comparison': comparison, name: summary}
    if args.diagnostics:
        outputs['diagnostics'] = diagnostics(args.metrics)
    for key, data in outputs.items():
        target = args.dest / (key + '.json')
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(target)
