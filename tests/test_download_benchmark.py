"""Exercise checksum and resume safeguards without network access or SSH."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('download_benchmark', Path(__file__).resolve().parents[1] / 'scripts/download_benchmark.py')
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {'Content-Type': 'application/octet-stream'}


entry = dict(scene='006', filename='segment-1_2_3_with_camera_labels.tfrecord',
             source_path='test.tfrecord', bytes=3,
             sha256=hashlib.sha256(b'abc').hexdigest(), selected_frames_inclusive=[0, 1])
with tempfile.TemporaryDirectory() as folder:
    download.DEST = Path(folder)
    download.STATUS = Path(folder) / 'status.json'
    target = download.DEST / entry['filename']
    partial = target.with_suffix('.tfrecord.partial')
    with patch.object(download, 'remote', return_value=''), patch.object(download.subprocess, 'run') as copy:
        with patch.object(download.urllib.request, 'urlopen', return_value=Response(b'abc')):
            download.fetch(entry)
        assert target.read_bytes() == b'abc' and copy.call_count == 1
        target.unlink()
        partial.write_bytes(b'a')
        response = Response(b'bc', 206, {'Content-Range': 'bytes 1-2/3'})
        with patch.object(download.urllib.request, 'urlopen', return_value=response) as request:
            download.fetch(entry)
        assert request.call_args.args[0].headers['Range'] == 'bytes=1-'
        assert target.read_bytes() == b'abc' and copy.call_count == 2
        target.unlink()
        with patch.object(download.urllib.request, 'urlopen', return_value=Response(b'bad')):
            try:
                download.fetch(entry)
                raise RuntimeError('Corrupt download was accepted')
            except AssertionError:
                pass
        assert not target.exists() and copy.call_count == 2
        partial.write_bytes(b'a')
        with patch.object(download.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(b'abc')):
            try:
                download.fetch(entry)
                raise AssertionError('Ignored resume range was accepted')
            except RuntimeError as error:
                assert 'resume offset' in str(error)
        assert partial.read_bytes() == b'a' and copy.call_count == 2
print('PASS: verified downloads, resumes, corrupt-file rejection and ignored-range rejection.')
