"""Check the actual shared sensor lookup functions used by SplatAD rasterization."""
from nerfstudio.cameras.lidars import (
    LidarType, get_lidar_elevation_mapping, get_lidar_azimuth_resolution, get_lidar_relovution_time,
)
from nerfstudio.data.utils.lidar_elevation_mappings import WOD64_ELEVATION_MAPPING, PANDAR64_ELEVATION_MAPPING

assert get_lidar_elevation_mapping(LidarType.WOD64) == WOD64_ELEVATION_MAPPING
assert len(get_lidar_elevation_mapping(LidarType.WOD64)) == 64
assert get_lidar_azimuth_resolution(LidarType.WOD64) == 360 / 2560
assert get_lidar_relovution_time(LidarType.WOD64) == .1
assert get_lidar_elevation_mapping(LidarType.PANDAR64) == PANDAR64_ELEVATION_MAPPING
print('PASS: Waymo 64-beam rasterizer lookups, 0.140625-degree tiling and 10 Hz revolution')
