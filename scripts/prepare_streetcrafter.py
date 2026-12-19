"""Convert the AI206 FRONT split to the official StreetCrafter Waymo layout."""

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/street_crafter"))
from data_processor.waymo_processor.waymo_helpers import load_ego_poses, load_track


def convert_tracks(source, dest, frames):
    """Use CasTrack predictions, retaining the StreetGS motion threshold."""
    tracks = source / "track"
    visible = json.loads((tracks / "track_camera_vis_castrack.json").read_text())
    timestamps = json.loads((source / "timestamps.json").read_text())["FRAME"]
    ego, _ = load_ego_poses(source)
    samples = defaultdict(dict)
    labels = {}
    for line in (tracks / "track_info_castrack.txt").read_text().splitlines()[1:]:
        frame, key, label, _, *box = line.split()
        if int(frame) in frames:
            samples[key][int(frame)] = list(map(float, box[:7]))
            labels[key] = label

    info = {f"{f:06d}": {} for f in frames}
    cameras = {f: {cam: [] for cam in range(5)} for f in info}
    trajectories = {}
    for key, observations in samples.items():
        ids = sorted(observations)
        if not any(0 in visible.get(key, {}).get(str(i), []) for i in ids):
            continue
        # StreetCrafter indexes every frame between first and last detection.
        span = list(range(ids[0], ids[-1] + 1))
        raw = np.array([observations[i] for i in ids])
        raw[:, -1] = np.unwrap(raw[:, -1])
        boxes = np.stack([np.interp(span, ids, col) for col in raw.T], axis=1)
        poses = np.tile(np.eye(4), (len(span), 1, 1))
        poses[:, :3, 3] = boxes[:, 3:6]
        c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
        poses[:, 0, 0], poses[:, 0, 1] = c, -s
        poses[:, 1, 0], poses[:, 1, 1] = s, c
        world = (ego[span] @ poses)[:, :3, 3]
        moving = np.any(world.std(axis=0) > 0.5) or np.linalg.norm(world[-1] - world[0]) > 2
        if not moving:
            continue
        height, width, length = boxes[:, :3].max(axis=0)
        times = [timestamps[f"{i:06d}"] for i in span]
        trajectories[key] = dict(label=labels[key], height=height, width=width, length=length,
                                 frames=span, timestamps=times, poses_vehicle=poses.astype("f4"),
                                 stationary=False, deformable=labels[key] == "pedestrian",
                                 symmetric=labels[key] != "pedestrian")
        for i, box in zip(span, boxes):
            frame = f"{i:06d}"
            h, w, l, x, y, z, yaw = box
            info[frame][key] = dict(lidar_box=dict(center_x=x, center_y=y, center_z=z,
                                                   heading=yaw, height=h, width=w, length=l))
            for cam in visible[key].get(str(i), []):
                cameras[frame][cam].append(key)

    dest.mkdir()
    for name, data in [("track_info", info), ("track_camera_visible", cameras),
                       ("trajectory", trajectories)]:
        (dest / f"{name}.pkl").write_bytes(pickle.dumps(data))
    (dest / "track_ids.json").write_text(json.dumps({k: int(k) for k in trajectories}))
    return load_track(dest.parent)


def save_cloud(path, xyz, rgb):
    fields = [(k, "f4") for k in ("x", "y", "z")]
    fields += [(k, "u1") for k in ("red", "green", "blue", "mask")]
    vertices = np.empty(len(xyz), dtype=fields)
    for name, col in zip(("x", "y", "z"), xyz.T):
        vertices[name] = col
    for name, col in zip(("red", "green", "blue"), rgb.T):
        vertices[name] = col
    vertices["mask"] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def convert(source, dest, split):
    start, end = split["selected_frames_inclusive"]
    frames = range(start, end + 1)
    test = set(split["test_frames"])
    if (split["cameras"] != [0] or test != set(frames[4::4])
            or set(split["train_frames"]) != set(frames) - test):
        raise ValueError("Expected the AI206 FRONT split with every fourth frame held out")
    for name in ("images", "ego_pose", "extrinsics", "intrinsics", "dynamic_mask", "timestamps.json"):
        (dest / name).symlink_to((source / name).resolve(strict=True))
    info, _, trajectories = convert_tracks(source, dest / "track", frames)
    lidar = dest / "lidar"
    for folder in (lidar / "depth", lidar / "actor", dest / "sky_mask"):
        folder.mkdir(parents=True)
    with np.load(source / "pointcloud.npz", allow_pickle=True) as archive:
        points = archive["pointcloud"].item()
        projections = archive["camera_projection"].item()
    for i in frames:
        frame = f"{i:06d}"
        stem = f"{frame}_0"
        sky = dest / "sky_mask" / f"{stem}.png"
        background = lidar / "background" / f"{frame}.ply"
        depth_path = lidar / "depth" / f"{stem}.npz"
        if i in test:
            # Upstream reads every frame during initialization, including sky colors.
            # Supply empty guidance for held-out frames and keep RGB for evaluation.
            blank = np.zeros((1280, 1920), dtype=bool)
            if not cv2.imwrite(str(sky), blank.astype("u1")):
                raise OSError(sky)
            np.savez_compressed(depth_path, mask=blank, value=np.empty(0, dtype="f4"))
            save_cloud(background, np.empty((0, 3)), np.empty((0, 3)))
            continue
        sky.symlink_to((source / "sky_mask" / sky.name).resolve(strict=True))
        depth = np.load(source / "lidar_depth" / f"{stem}.npy", allow_pickle=True).item()
        np.savez_compressed(depth_path, mask=depth["mask"], value=depth["value"].astype("f4"))
        image = cv2.imread(str(source / "images" / f"{stem}.png"))
        cam, u, v = projections[i][:, :3].astype(int).T
        valid = (cam == 0) & (u >= 0) & (v >= 0) & (u < image.shape[1]) & (v < image.shape[0])
        xyz = points[i][valid]
        rgb = image[v[valid], u[valid], ::-1]
        free = np.ones(len(xyz), dtype=bool)
        for key in info[frame]:
            obj = trajectories[key]
            pose = obj["poses_vehicle"][obj["frames"].index(i)]
            local = (xyz - pose[:3, 3]) @ pose[:3, :3]
            size = np.array([obj["length"], obj["width"], obj["height"]])
            inside = free & (np.abs(local) <= size / 2).all(axis=1)
            if inside.any():
                save_cloud(lidar / "actor" / key / f"{frame}.ply", local[inside], rgb[inside])
                free[inside] = False
        save_cloud(background, xyz[free], rgb[free])
    print(f"{len(frames) - len(test)} training views, {len(test)} held out, {len(trajectories)} actors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=int)
    scene = f"{parser.parse_args().scene:03d}"
    split = json.loads((ROOT / f"data/splits/waymo_val_{scene}.json").read_text())
    target = ROOT / "data/processed/streetcrafter" / scene
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / scene
        staging.mkdir()
        convert(ROOT / "data/processed/waymo/validation" / scene, staging, split)
        staging.rename(target)
