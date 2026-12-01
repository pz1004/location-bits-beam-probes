"""Register six public Unit 1 lidar clouds without reading any radio measurements.

Install numpy scipy opencv-python-headless requests remotezip, then run
    python pose_check.py --fetch --cache /tmp/beam-pose --output pose_audit.json
The same command without --fetch uses cached PLY files and needs no network.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


FRAMES = (1, 111, 1000)
API = 'https://api.kaggle.com/v1/datasets/download/haythemkrid/deepsense6g-scenario-{}'


def member(scene, frame):
    return f'scenario{scene}/unit1/lidar_data/lidar_data_{frame}.ply'


def filename(cache, scene, frame):
    return cache / f'{scene}_lidar_data_{frame}.ply'


def fetch(cache):
    import requests
    from remotezip import RemoteZip

    cache.mkdir(parents=True, exist_ok=True)
    for scene in (32, 33):
        response = requests.get(API.format(scene), headers={'User-Agent': 'kaggle-api-v1.7.4'},
                                allow_redirects=False, timeout=30)
        response.raise_for_status()
        with RemoteZip(response.headers['Location'], timeout=90) as archive:
            for frame in FRAMES:
                filename(cache, scene, frame).write_bytes(archive.read(member(scene, frame)))


def read_cloud(path, voxel):
    with path.open('rb') as source:
        if source.readline().strip() != b'ply' or source.readline().strip() != b'format ascii 1.0':
            raise ValueError(f'Expected an ASCII PLY file at {path}')
        for line in source:
            if line.strip() == b'end_header':
                break
        xyz = np.loadtxt(source, usecols=(0, 1, 2))
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    xyz = xyz[(radius > 3) & (radius < 75) & (xyz[:, 2] > -0.25) & (xyz[:, 2] < 15)]
    first = np.unique(np.floor(xyz / voxel).astype(int), axis=0, return_index=True)[1]
    return xyz[first]


def raster(xy):
    grid = np.zeros((641, 641), np.float32)
    pixels = np.rint(xy / 0.25 + 320).astype(int)
    grid[pixels[:, 1], pixels[:, 0]] = 1
    return cv2.GaussianBlur(grid, (7, 7), 1.)


def initial_transform(source, target):
    # Search every degree and every 0.25 m within +/-12 m in the horizontal plane.
    image = raster(target[:, :2])
    best_score = -np.inf
    for degrees in range(-180, 180):
        yaw = np.deg2rad(degrees)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        rotated = raster(source[:, :2] @ rotation.T)
        corr = cv2.matchTemplate(image, rotated[48:-48, 48:-48], cv2.TM_CCORR_NORMED)
        y, x = np.unravel_index(np.argmax(corr), corr.shape)
        if corr[y, x] > best_score:
            best_score = corr[y, x]
            transform = np.array([0., 0., yaw, (x - 48) * .25, (y - 48) * .25, 0.])
    return transform


def apply(transform, source):
    return Rotation.from_rotvec(transform[:3]).apply(source) + transform[3:]


def refine(source, target, initial):
    tree = cKDTree(target)
    transform = initial.copy()
    for cutoff in (1., .65, .45, .3, .25, .2):
        for _ in range(16):
            distance, index = tree.query(apply(transform, source))
            keep = distance < cutoff
            points, matches = source[keep], target[index[keep]]
            candidate = least_squares(lambda t: (apply(t, points) - matches).ravel(),
                                      transform, max_nfev=4, ftol=1e-8).x
            if np.linalg.norm(candidate - transform) < 4e-5:
                break
            transform = candidate
    return transform


def audit(cache):
    files = {(s, i): filename(cache, s, i) for s in (32, 33) for i in FRAMES}
    rough = initial_transform(*(read_cloud(files[s, 1], .25) for s in (32, 33)))
    records = []
    for i in FRAMES:
        source, target = (read_cloud(files[s, i], .2) for s in (32, 33))
        fitted = refine(source, target, rough)
        if i == 1:
            frozen = fitted
        tree = cKDTree(target)
        records.append({
            'frame32': i, 'frame33': i,
            'points32': len(source), 'points33': len(target),
            'independent_fit_yaw_degrees': Rotation.from_rotvec(fitted[:3]).as_euler('xyz', degrees=True)[2],
            'independent_fit_translation_m': fitted[3:].tolist(),
            'median_nearest_distance_identity_m': np.median(tree.query(source)[0]),
            'median_nearest_distance_frame1_transform_m': np.median(tree.query(apply(frozen, source))[0]),
        })
    return {
        'scope': 'Relative placement of Unit 1 LiDAR coordinate frames. These measurements do not establish per-run LiDAR-to-array extrinsics or a physical beam permutation.',
        'coordinates': 'p33 = R(rotvec_rad) @ p32 + translation_m. Yaw is the third angle of the xyz Euler decomposition. Point coordinates and residuals are in metres.',
        'sources': {str(s): API.format(s) for s in (32, 33)},
        'hardware': 'https://deepsense6g.net/data-collection',
        'members_sha256': {member(s, i): hashlib.sha256(path.read_bytes()).hexdigest() for (s, i), path in files.items()},
        'fit_pair': [1, 1], 'validation_pairs': [[111, 111], [1000, 1000]],
        'frame1_rotation_vector_rad': frozen[:3].tolist(), 'frame1_translation_m': frozen[3:].tolist(),
        'pairs': records,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.cache)
    result = json.dumps(audit(args.cache), indent=2) + '\n'
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')
