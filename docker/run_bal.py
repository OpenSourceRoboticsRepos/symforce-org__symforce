"""Run Caspar (authors' generated solver) or the Ceres baseline on converted BAL problems.

Usage: run_bal.py <solver> <out_dir> <repeats> <problem.npz>...
  solver: caspar | caspar_example | cuda_cgnr | cpu_cgnr | cpu_schur
  caspar uses the settings of the paper, caspar_example those of examples/bal.
Writes one JSON per run: cost curve, final error recomputed in float64, peak GPU memory.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import bal_common

GENERATED = os.environ.get("CASPAR_GENERATED", "/opt/bal")


class PeakMemory:
    """Peak GPU memory (MiB) above the level at the start, sampled with nvidia-smi."""

    QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]

    def __enter__(self):
        self.base = int(subprocess.check_output(self.QUERY).split()[0])
        self.peak = self.base
        self.proc = subprocess.Popen(self.QUERY + ["-lms", "50"], stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            if line.strip().isdigit():
                self.peak = max(self.peak, int(line))

    def __exit__(self, *_):
        time.sleep(0.2)
        self.proc.terminate()
        self.thread.join()
        self.mib = self.peak - self.base


def run_caspar(data, example: bool) -> dict:
    sys.path.insert(0, GENERATED)
    from generated import caspar_lib as lib

    params = lib.SolverParams()
    params.diag_init = 1.0 if example else 0.01
    params.solver_iter_max = 50 if example else 100
    params.pcg_iter_max = 20
    params.pcg_rel_error_exit = 1e-2 if example else 1e-3
    cams = bal_common.to_caspar(data["cams"]).astype(np.float32)
    pts = data["pts"].astype(np.float32)
    t0 = time.perf_counter()
    solver = lib.GraphSolver(
        params,
        Cam_num_max=len(cams),
        Point_num_max=len(pts),
        fac_reprojection_num_max=len(data["cam_ids"]),
    )
    solver.set_Cam_nodes_from_stacked_host(cams, 0)
    solver.set_Point_nodes_from_stacked_host(pts, 0)
    solver.set_fac_reprojection_pixel_data_from_stacked_host(data["pixels"].astype(np.float32), 0)
    solver.set_fac_reprojection_cam_indices_from_host(data["cam_ids"])
    solver.set_fac_reprojection_point_indices_from_host(data["pt_ids"])
    solver.finish_indices()
    setup = time.perf_counter() - t0
    result = solver.solve(print_progress=False, verbose_logging=True)
    solver.get_Cam_nodes_to_stacked_host(cams, 0)
    solver.get_Point_nodes_to_stacked_host(pts, 0)
    return {
        "setup_s": setup,
        "allocation_mib": solver.get_allocation_size() / 2**20,
        "reported_initial": result.initial_score,
        "reported_final": result.final_score,
        "runtime_s": result.runtime,
        "exit": str(result.exit_reason),
        "curve": [[it.dt_tot, it.score_best, it.pcg_iter] for it in result.iterations],
        "_cams": cams,
        "_pts": pts,
    }


def run_ceres(path: Path, data, mode: str, prefix: Path) -> dict:
    cmd = ["bal_ceres", str(path.with_suffix(".bin")), mode, str(prefix)]
    cmd += [os.environ.get("CERES_THREADS", "2"), os.environ.get("CERES_MAX_SECONDS", "300")]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    Path(f"{prefix}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        return {"error": f"exit code {proc.returncode}: {proc.stderr[-300:]}"}
    rows = np.loadtxt(f"{prefix}.csv", delimiter=",", skiprows=1, ndmin=2)
    values = np.fromfile(f"{prefix}.params")
    Path(f"{prefix}.params").unlink()
    n = data["cams"].size
    term = [ln for ln in proc.stdout.splitlines() if ln.startswith("Termination")]
    return {
        "setup_s": wall - rows[-1, 2],
        "reported_initial": rows[0, 1],
        "reported_final": rows[:, 1].min(),
        "runtime_s": rows[-1, 2],
        "exit": term[0] if term else "",
        "curve": np.column_stack([rows[:, 2], np.minimum.accumulate(rows[:, 1]), rows[:, 3]]).tolist(),
        "_cams": bal_common.to_caspar(values[:n].reshape(-1, 9)),
        "_pts": values[n:].reshape(-1, 3),
    }


def main() -> None:
    solver, out_dir, repeats = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[4:]:
        path = Path(name)
        data = dict(np.load(path))
        obs = (data["cam_ids"], data["pt_ids"], data["pixels"])
        n_obs = len(obs[0])
        start = bal_common.squared_error(bal_common.to_caspar(data["cams"]), data["pts"], *obs)
        for rep in range(repeats):
            prefix = out_dir / f"{path.stem}.{solver}.{rep}"
            load = os.getloadavg()[0]
            with PeakMemory() as mem:
                if solver.startswith("caspar"):
                    res = run_caspar(data, solver == "caspar_example")
                else:
                    res = run_ceres(path, data, solver, prefix)
            res.update(problem=path.stem, solver=solver, n_obs=n_obs, load=load, peak_mib=mem.mib)
            if "error" not in res:
                final = bal_common.squared_error(res.pop("_cams"), res.pop("_pts"), *obs)
                res.update(sq_initial=start, sq_final=final)
                print(
                    f"{path.stem} {solver} #{rep}: S/N {start / n_obs:.4f} -> {final / n_obs:.4f} "
                    f"(reported {res['reported_initial']:.6g} -> {res['reported_final']:.6g}), "
                    f"{len(res['curve'])} it, {res['runtime_s']:.3f} s, set-up {res['setup_s']:.2f} s, "
                    f"peak {mem.mib} MiB, load {load:.1f}, {res['exit']}",
                    flush=True,
                )
            else:
                print(f"{path.stem} {solver} #{rep}: {res['error']}", flush=True)
            Path(f"{prefix}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
