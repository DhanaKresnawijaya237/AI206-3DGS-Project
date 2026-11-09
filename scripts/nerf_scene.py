"""The recorded StreetGS split is the source of truth for each NeRF run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('006', '026', '090', '105', '108', '134', '150', '181')


def scene_split(scene):
    assert scene in SCENES, scene
    split = json.loads((ROOT / f'data/splits/waymo_val_{scene}.json').read_text())
    first, last = split['selected_frames_inclusive']
    assert split['scene'] == scene and split['cameras'] == [0] and split['seed'] == 0
    assert split['test_frames'] == list(range(first + 4, last + 1, 4))
    assert split['train_frames'] == [i for i in range(first, last + 1) if i not in split['test_frames']]
    return split
