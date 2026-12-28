"""BAL loading, conversion and an independent float64 evaluation of the reprojection error.

Usage: bal_common.py convert <problem.txt.bz2> <out.npz>   (also writes <out>.bin for Ceres)
"""

import bz2
import sys
from pathlib import Path

import numpy as np


def convert(src: Path, dst: Path) -> None:
    text = bz2.decompress(src.read_bytes())
    head, body = text.split(b"\n", 1)
    del text
    n_cam, n_pt, n_obs = (int(v) for v in head.split())
    values = np.fromstring(body, dtype=np.float64, sep=" ")
    del body
    if values.size != 4 * n_obs + 9 * n_cam + 3 * n_pt:
        raise ValueError(f"unexpected number of values in {src}")
    obs = values[: 4 * n_obs].reshape(n_obs, 4)
    cam_ids, pt_ids = obs[:, 0].astype(np.int32), obs[:, 1].astype(np.int32)
    cams = values[4 * n_obs : 4 * n_obs + 9 * n_cam].reshape(n_cam, 9)
    pts = values[4 * n_obs + 9 * n_cam :].reshape(n_pt, 3)
    pixels = np.ascontiguousarray(obs[:, 2:])
    np.savez(dst, cam_ids=cam_ids, pt_ids=pt_ids, cams=cams, pts=pts, pixels=pixels)
    with open(dst.with_suffix(".bin"), "wb") as out:
        for arr in (np.array([n_cam, n_pt, n_obs], np.int64), cam_ids, pt_ids, pixels, cams, pts):
            arr.tofile(out)
    print(f"{src.name}: {n_cam} cameras, {n_pt} points, {n_obs} observations", flush=True)


def to_caspar(cams: np.ndarray) -> np.ndarray:
    """Angle-axis, t, (f, k1, k2) -> quaternion xyzw, t, (f, k1, k2)."""
    angle = np.linalg.norm(cams[:, :3], axis=1, keepdims=True)
    scale = 0.5 * np.sinc(angle / (2 * np.pi))
    return np.hstack([cams[:, :3] * scale, np.cos(angle / 2), cams[:, 3:]])


def squared_error(cams10, pts, cam_ids, pt_ids, pixels) -> float:
    """Sum of squared residuals in float64; quaternions are normalised first."""
    cams10, pts = cams10.astype(np.float64), pts.astype(np.float64)
    quat = cams10[:, :4] / np.linalg.norm(cams10[:, :4], axis=1, keepdims=True)
    total = 0.0
    step = 1_000_000
    for i in range(0, len(cam_ids), step):
        c, x = cam_ids[i : i + step], pts[pt_ids[i : i + step]]
        q = quat[c]
        t = 2 * np.cross(q[:, :3], x)
        x = x + q[:, 3:] * t + np.cross(q[:, :3], t) + cams10[c, 4:7]
        p = -x[:, :2] / x[:, 2:]
        r2 = (p * p).sum(1)
        f, k1, k2 = cams10[c, 7:].T
        res = (f * (1 + k1 * r2 + k2 * r2 * r2))[:, None] * p - pixels[i : i + step]
        total += float((res * res).sum())
    return total


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "convert":
        sys.exit(__doc__)
    convert(Path(sys.argv[2]), Path(sys.argv[3]))
