"""Download the pinned raw benchmark files locally, verify, then transfer to haoqi."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'data/benchmark_waymo_sources.json').read_text())
DEST = ROOT / 'data/raw/waymo/validation'
REMOTE = '/lab/haoq_lab/cse12312032/projects/AI206-3DGS-Project/data/raw/waymo/validation'
STATUS = ROOT / 'outputs/logs/benchmark-download.status.json'
LOCK = threading.Lock()
STATE = {'stage': 'running', 'verified_on_server': [], 'active': {}}


def status(scene, stage, downloaded=0):
    with LOCK:
        STATE['active'][scene] = {'stage': stage, 'downloaded_bytes': downloaded}
        if stage == 'verified' and scene not in STATE['verified_on_server']:
            STATE['verified_on_server'].append(scene)
        STATUS.write_text(json.dumps(STATE, indent=2) + '\n')
        print(f'{scene}: {stage}, {downloaded / 1e6:.0f} MB', flush=True)


def remote(script):
    # Bytes preserve LF line endings when SSH is launched from Windows.
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                             'haoqi', 'bash -s'], input=script.encode(), capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    return result.stdout.decode()


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(entry):
    scene, name = entry['scene'], entry['filename']
    assert re.fullmatch(r'segment-[0-9_]+_with_camera_labels\.tfrecord', name)
    target = DEST / name
    part = target.with_suffix('.tfrecord.partial')
    if not target.exists():
        for attempt in range(3):
            offset = part.stat().st_size if part.exists() else 0
            if offset == entry['bytes']:
                break
            assert offset < entry['bytes'], 'Partial file exceeds the expected size'
            url = (f'https://huggingface.co/datasets/{MANIFEST["repository"]}/resolve/'
                   f'{MANIFEST["revision"]}/{entry["source_path"]}'
                   f'?download=true&cachebust={time.time_ns()}')
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                    if offset and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
                        raise RuntimeError('Server did not honor the resume offset')
                    if 'text/' in response.headers.get('Content-Type', ''):
                        raise RuntimeError('Download returned text instead of a TFRecord')
                    with part.open('ab' if offset else 'xb') as stream:
                        last = 0
                        while True:
                            chunk = response.read(2 * 1024 * 1024)
                            if not chunk:
                                break
                            stream.write(chunk)
                            offset += len(chunk)
                            if time.monotonic() - last > 30:
                                status(scene, 'downloading', offset)
                                last = time.monotonic()
                if offset != entry['bytes']:
                    raise RuntimeError('Download ended before the expected size')
                break
            except Exception as error:
                status(scene, f'retry {attempt + 1}: {type(error).__name__}', offset)
                if attempt == 2:
                    raise
        assert part.stat().st_size == entry['bytes'], name
        assert sha256(part) == entry['sha256'], 'Downloaded checksum mismatch: ' + name
        part.rename(target)
    else:
        assert target.stat().st_size == entry['bytes'] and sha256(target) == entry['sha256'], name
    status(scene, 'transferring', entry['bytes'])
    destination = REMOTE + '/' + name
    exists = remote('set -e\nif [ -e ' + destination + ' ]; then sha256sum ' + destination + '; fi\n')
    if exists:
        assert exists.split()[0] == entry['sha256'], 'Existing remote file has a different checksum'
    else:
        subprocess.run(['scp', '-B', '-o', 'ConnectTimeout=15', str(target),
                        'haoqi:' + destination + '.partial'], check=True)
        remote('set -e\nactual=$(sha256sum ' + destination + '.partial)\n'
               'actual=${actual%% *}\ntest "$actual" = ' + entry['sha256'] + '\n'
               'test ! -e ' + destination + '\nmv -- ' + destination + '.partial ' + destination + '\n')
    check = '''set -e
~/miniconda3/envs/ai206-streetgs/bin/python - <<'PY'
from simple_waymo_open_dataset_reader import WaymoDataFileReader
reader=WaymoDataFileReader(%r)
frame=next(reader)
assert frame.context.name == %r
assert len(frame.images)==5 and len(frame.lasers)==5
count=len(reader.get_record_table())
assert count > %d
reader.file.close()
print('Validated %%s: %%d frames' %% (%r,count))
PY
''' % (destination, name[len('segment-'):-len('_with_camera_labels.tfrecord')],
       entry['selected_frames_inclusive'][1], scene)
    print(remote(check).strip(), flush=True)
    status(scene, 'verified', entry['bytes'])


if __name__ == '__main__':
    assert len(MANIFEST['files']) == 8
    assert len({entry['filename'] for entry in MANIFEST['files']}) == 8
    DEST.mkdir(parents=True, exist_ok=True)
    remote('set -e\nmkdir -p ' + REMOTE + '\n')
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(fetch, MANIFEST['files']))
        assert len(STATE['verified_on_server']) == 8
        STATE['stage'] = 'complete'
    except Exception as error:
        STATE['stage'] = 'failed'
        STATE['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        STATUS.write_text(json.dumps(STATE, indent=2) + '\n')
