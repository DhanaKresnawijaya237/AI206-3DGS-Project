"""Check absolute frame IDs against EmerNeRF's relative indices for all eight scenes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nerf_scene import SCENES, scene_split

for scene in SCENES:
    split = scene_split(scene)
    first, last = split['selected_frames_inclusive']
    relative_test = list(range(4, last - first + 1, 4))
    relative_train = [i for i in range(last - first + 1) if i not in relative_test]
    assert [i + first for i in relative_test] == split['test_frames']
    assert [i + first for i in relative_train] == split['train_frames']
    assert split['train_frames'][0] == first
    print(f'PASS: {scene}, absolute range {first}..{last}, train/test {len(relative_train)}/{len(relative_test)}')
assert scene_split('134')['test_frames'][0] == 110
assert scene_split('181')['test_frames'][0] == 4
