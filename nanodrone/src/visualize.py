r"""
MP4 videos of saved rollouts of the three nano-drones, rendered offscreen with MuJoCo at 640x480 and in real time
(one saved state per frame). A trajectories file (n_rollouts, T + 1, state) gives one video: rollouts
rollout_idx to rollout_idx + n_rollouts - 1, one after another, written to
<output_dir>/<label>_rollouts<first>-<last>.mp4, where label is the name of the folder holding the file.
--compare renders the same rollouts of a second file, with the same camera path, into its own video.

Example, on the held-out trajectories written by `python reproduce_nanodrone.py --rerun` (run from the
repository root):
    python -m src.visualize --trajectories artifacts/reproduce/heldout/risk_aware/trajectories.npy --show_traces
    python -m src.visualize --trajectories artifacts/reproduce/heldout/risk_aware/trajectories.npy \
        --compare artifacts/reproduce/heldout/baseline/trajectories.npy --n_rollouts 2 --camera top_down

On a machine without a display, set MUJOCO_GL=egl (or osmesa).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from src.system_configs import SystemSpec

XML_PATH = Path("assets/mjcf/nanodrones3_3d.xml")
CONFIG_PATH = Path("assets/config/nanodrones3_3d.json")
WIDTH, HEIGHT = 640, 480
ORBIT_DISTANCE = 2.4
ORBIT_AZIMUTH, ORBIT_SWEEP = 35.0, 180.0
ORBIT_ELEVATION, ORBIT_WOBBLE = -28.0, 8.0
TRACE_STRIDE = 2
TRACE_WIDTH = 0.004


def load_trajectories(paths: list[Path], first: int, last: int, system: SystemSpec) -> list[np.ndarray]:
    """The trajectory files, checked against the system, against each other and for rollouts first to last."""
    trajectories = [np.load(path, mmap_mode="r") for path in paths]
    for path, traj in zip(paths, trajectories):
        if traj.ndim != 3 or traj.shape[1] < 2 or traj.shape[2] != system.state_dim:
            raise ValueError(f"{path} has shape {traj.shape}; expected (n_rollouts, T + 1, {system.state_dim}) "
                             "with T >= 1")
        if not 0 <= first <= last < len(traj):
            raise ValueError(f"{path} has {len(traj)} rollouts; rollouts {first} to {last} were requested")
    lengths = {str(path): traj.shape[1] for path, traj in zip(paths, trajectories)}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Compared files need rollouts of the same length; states per rollout: {lengths}")
    return trajectories


def orbit_camera(model: mujoco.MjModel, s: float) -> mujoco.MjvCamera:
    """Free camera at the fraction s of a rollout: it circles the scene centre, easing in and out."""
    s = s * s * (3.0 - 2.0 * s)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = model.stat.center
    camera.distance = ORBIT_DISTANCE
    camera.azimuth = ORBIT_AZIMUTH + ORBIT_SWEEP * s
    camera.elevation = ORBIT_ELEVATION + ORBIT_WOBBLE * np.sin(np.pi * s)
    return camera


def draw_traces(scene: mujoco.MjvScene, points: np.ndarray, colors: list[np.ndarray]) -> None:
    """Add to the scene, for every drone i, capsules joining its consecutive points[:, i] (n_points, n_agents, 3)."""
    for path, color in zip(points.transpose(1, 0, 2), colors):
        for a, b in zip(path[:-1], path[1:]):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), color)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, TRACE_WIDTH, a, b)
            scene.ngeom += 1


def write_video(path: Path, model: mujoco.MjModel, system: SystemSpec, trajectories: np.ndarray,
                rollouts: range, camera: str, show_traces: bool) -> None:
    """Render the given rollouts one after another into the MP4 at path."""
    data = mujoco.MjData(model)
    colors = [model.material(f"goal{i + 1}_mat").rgba for i in range(system.n_agents)]
    n_frames, nq = trajectories.shape[1], system.qpos_dim_per_entity
    with (mujoco.Renderer(model, HEIGHT, WIDTH) as renderer,
          imageio.get_writer(path, fps=1.0 / model.opt.timestep, codec="libx264", quality=8) as writer):
        for idx in rollouts:
            states = np.asarray(trajectories[idx], dtype=np.float64).reshape(n_frames, system.n_agents, -1)
            qpos, qvel = states[..., :nq].reshape(n_frames, -1), states[..., nq:].reshape(n_frames, -1)
            positions = states[..., list(system.position_indices)]
            for t in range(n_frames):
                data.qpos[:], data.qvel[:] = qpos[t], qvel[t]
                mujoco.mj_forward(model, data)
                view = orbit_camera(model, t / (n_frames - 1)) if camera == "orbit" else camera
                renderer.update_scene(data, camera=view)
                if show_traces:
                    draw_traces(renderer.scene, positions[:t + 1:TRACE_STRIDE], colors)
                writer.append_data(renderer.render())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectories", type=Path, required=True, metavar="PATH",
                        help="trajectories.npy of shape (n_rollouts, T + 1, state).")
    parser.add_argument("--compare", type=Path, default=None, metavar="PATH",
                        help="Second trajectories.npy, rendered with the same rollouts and camera path.")
    parser.add_argument("--rollout_idx", type=int, default=0, help="First rollout rendered.")
    parser.add_argument("--n_rollouts", type=int, default=1, help="Number of consecutive rollouts rendered.")
    parser.add_argument("--camera", choices=("orbit", "angled", "side", "top_down"), default="orbit",
                        help="orbit: a free camera circling the scene; otherwise the MJCF camera of that name.")
    parser.add_argument("--show_traces", action="store_true",
                        help="Draw each drone's path so far in the colour of its target.")
    parser.add_argument("--output_dir", type=Path, default=Path("videos"), help="Directory of the videos.")
    args = parser.parse_args()

    system = SystemSpec.from_dict(json.loads(CONFIG_PATH.read_text()))
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    system.validate(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT

    paths = [path for path in (args.trajectories, args.compare) if path is not None]
    labels = [path.resolve().parent.name for path in paths]
    if len(set(labels)) < len(labels):
        raise ValueError(f"Both files are in folders named {labels[0]!r}, so their videos would have the same name")
    first, last = args.rollout_idx, args.rollout_idx + args.n_rollouts - 1
    trajectories = load_trajectories(paths, first, last, system)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, traj in zip(labels, trajectories):
        path = args.output_dir / f"{label}_rollouts{first}-{last}.mp4"
        write_video(path, model, system, traj, range(first, last + 1), args.camera, args.show_traces)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
