"""Reproduce the nanodrone results of the paper (Sec. V-B) for the six controllers in controllers/.

Run from this folder: python reproduce_nanodrone.py [--rerun]
"""
import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from src import conformal
from src.certify import safety_certificate
from src.safety_metrics import CATEGORIES, agent_components
from src.system_configs import SystemSpec

jax.config.update("jax_platforms", "cpu")

ROOT = Path(__file__).resolve().parent
XML = "assets/mjcf/nanodrones3_3d.xml"
CONTROLLERS = ["baseline", "baseline_seed4", "baseline_seed5", "risk_aware", "risk_aware_seed4", "risk_aware_seed5"]
FIGURE = {"baseline": "(a) Baseline", "risk_aware": "(b) Risk-aware"}
HELDOUT_SEED, HELDOUT_ROLLOUTS, EXTENDED_FACTOR = 1001, 1024, 4
FIGURE_ROLLOUTS, FIGURE_SEED = 50, 0
FAR = 0.057                       # distance from the target, in m
CERTIFICATE_FIELDS = ("alpha", "delta_l", "delta_u", "safety_threshold", "m", "n_safe", "p_lb", "p_ub", "verdict",
                      "dkwm")
COLORS = ["#1a9ef5", "#f58a33", "#2ec776"]
VIOLATION = "#d62728"
HAZARD = "#a585d6"
BARRIER = "#47332e"
MARGIN = ("#8c7b76", 0.11)
LIGHT = np.array([-0.4, -0.5, 0.77]) / np.linalg.norm([-0.4, -0.5, 0.77])
CLEAR = (0, 0, 0, 0)

FIRST = [("ellipsoid", "x", "Hazard violation"), ("box", "s", "Barrier violation"),
         ("workspace", "^", "Workspace violation"), ("pair", "o", "Inter-drone violation")]


def metadata(name):
    return json.loads((ROOT / "controllers" / name / "model.eqx.meta.json").read_text())


def system_of(name):
    return SystemSpec.from_dict(metadata(name)["system_config"])


def protocol_of(name):
    """The certification settings of the controller: tau_safe, alpha, delta_l, delta_u, eta, m and seed."""
    return json.loads((ROOT / "controllers" / name / "protocol.json").read_text())


def agent_violations(trajectories, system):
    """(n, T, NA * SD) -> (n, T, NA, len(CATEGORIES)) bool: the categories each drone violates at each state."""
    scores = jax.jit(jax.vmap(jax.vmap(lambda x: agent_components(x, system))))
    return np.concatenate([np.asarray(scores(jnp.asarray(trajectories[i:i + 64]))) > 0
                           for i in range(0, len(trajectories), 64)])


def positions(trajectories, system):
    """(..., NA * SD) -> (..., NA, 3): the drone positions."""
    states = trajectories.reshape(*trajectories.shape[:-1], system.n_agents, -1)
    return states[..., list(system.position_indices)]


def run_module(*args):
    env = {**os.environ, "XLA_FLAGS": (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()}
    subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT, check=True, env=env)


def rerun(name, system):
    """Held-out and calibration rollouts of the controller, and the arrays built from them."""
    heldout_dir, calibration_dir, extended_dir = (ROOT / "artifacts/reproduce" / part / name
                                                  for part in ("heldout", "calibration", "extended"))
    protocol = protocol_of(name)
    checkpoint = f"controllers/{name}/model.eqx"
    if not (heldout_dir / "eval_summary.json").exists():
        run_module("src.evaluate", "--xml_path", XML, "--checkpoint_path", checkpoint,
                   "--safety_alpha", protocol["alpha"], "--n_rollouts", HELDOUT_ROLLOUTS, "--eval_batch_size", 32,
                   "--seed", HELDOUT_SEED, "--output_dir", heldout_dir)
    if not (calibration_dir / "eval_summary.json").exists():
        run_module("src.certify", "--checkpoint_path", checkpoint, "--xml_path", XML,
                   "--tau_safe", protocol["tau_safe"], "--alpha", protocol["alpha"], "--delta_l", protocol["delta_l"],
                   "--delta_u", protocol["delta_u"], "--m_cert", protocol["m"], "--seed", protocol["seed"],
                   "--eval_batch_size", 32, "--output_dir", calibration_dir.parent, "--run_name", name)
    if not (extended_dir / "extended.npz").exists():
        run_module("src.extended_horizon", "--xml_path", XML, "--checkpoint_path", checkpoint,
                   "--n_rollouts", HELDOUT_ROLLOUTS, "--seed", HELDOUT_SEED, "--factor", EXTENDED_FACTOR,
                   "--eval_batch_size", 32, "--output_dir", extended_dir)
    trajectories = np.load(heldout_dir / "trajectories.npy")
    metrics = np.load(heldout_dir / "metrics.npy")
    violations = agent_violations(trajectories, system)

    assert np.array_equal(violations.any(axis=(1, 2, 3)), metrics[:, 1] > 0)
    assert np.array_equal(violations.any(axis=(1, 2)), metrics[:, 2:] > 0)
    heldout = dict(metrics=metrics, final_positions=positions(trajectories[:, -1], system))
    calibration = dict(metrics=np.load(calibration_dir / "metrics.npy"))
    out = ROOT / "artifacts/reproduce/results" / name
    out.mkdir(parents=True, exist_ok=True)
    for file, arrays in (("heldout.npz", heldout), ("calibration.npz", calibration)):
        np.savez_compressed(out / file, **arrays)
        print(compare_with_shipped(name, file, arrays))
    return dict(heldout=heldout, calibration=calibration, extended=dict(np.load(extended_dir / "extended.npz")),
                rollouts=dict(positions=positions(trajectories, system), violations=violations))


def shipped(name):
    folder = ROOT / "controllers" / name
    return {part: dict(np.load(folder / f"{part}.npz")) for part in ("heldout", "calibration")}


def compare_with_shipped(name, file, arrays):
    path = ROOT / "controllers" / name / file
    if not path.exists():
        return f"[rerun] {name}/{file}: nothing shipped to compare with"
    stored = np.load(path)
    differences = []
    for key, value in arrays.items():
        if np.array_equal(stored[key], value):
            continue
        if value.dtype == bool:
            differences.append(f"{key}: {int((stored[key] != value).sum())} entries differ")
        else:
            differences.append(f"{key}: max |difference| {np.abs(stored[key] - value).max():.3g}")
    return f"[rerun] {name}/{file}: " + ("equal to the shipped file" if not differences else "; ".join(differences))


def certificate(name, calibration):
    """The certificate from the calibration Psi_safe scores, checked against the shipped certificate.json."""
    protocol = protocol_of(name)
    cert = safety_certificate(calibration["metrics"][:, 1], threshold=protocol["tau_safe"], alpha=protocol["alpha"],
                              delta_l=protocol["delta_l"], delta_u=protocol["delta_u"])
    stored = json.loads((ROOT / "controllers" / name / "certificate.json").read_text())
    differing = [key for key in CERTIFICATE_FIELDS if cert[key] != stored[key]]
    print(f"[certificate] {name}: " + ("equal to the shipped certificate.json" if not differing
                                       else "differs from the shipped certificate.json in " + ", ".join(differing)))
    return cert


def tables(results, system):
    goal = positions(np.asarray(system.xbar), system)
    protocol, alpha_train = protocol_of("risk_aware"), metadata("risk_aware")["train_config"]["cvar_alpha"]
    k_star = conformal.k_star(protocol["m"], protocol["alpha"], protocol["delta_l"])
    alpha_des = conformal.alpha_des(protocol["m"], protocol["alpha"], protocol["delta_l"], protocol["eta"])
    lines, summary = [], {}
    lines.append(f"Theorem 2 (alpha {protocol['alpha']}, m {protocol['m']}, delta_L {protocol['delta_l']}, "
                 f"1 - eta {1 - protocol['eta']:.2f}): k* = {k_star}, alpha_des = {alpha_des:.5f} "
                 f">= alpha_train = {alpha_train}")
    lines.append("Table II: seed, cost, viol. %, DKWM p_LB, p_UB, verdict, exact p_LB, p_UB, verdict, N")
    for name, result in results.items():
        form, seed = name.split("_seed")[0], int(name.split("_seed")[1]) if "_seed" in name else 3
        heldout, cert = result["heldout"], result["certificate"]
        metrics = heldout["metrics"]
        far = int((np.linalg.norm(heldout["final_positions"] - goal, axis=-1).max(axis=1) > FAR).sum())
        cost, rate = float(metrics[:, 0].mean()), 100 * float((metrics[:, 1] > 0).mean())
        summary.setdefault(form, []).append((seed, cost, rate, float(metrics[:, 1].mean()), far, len(metrics)))
        d = cert["dkwm"]
        lines.append(f"  {form:10s} {seed}  {cost:6.1f}  {rate:6.2f}  {d['p_lb']:.3f}  {d['p_ub']:.3f}  "
                     f"{d['verdict']:12s}  {cert['p_lb']:.3f}  {cert['p_ub']:.3f}  {cert['verdict']:12s}  "
                     f"{cert['n_safe']}/{cert['m']}")
    lines.append("Sec. V-B numbers: mean viol. % (min-max), mean cost, E[Psi_safe] per seed, episodes ending > 5.7 cm")
    for form, rows in summary.items():
        rates = [r[2] for r in rows]
        lines.append(f"  {form:10s} viol {np.mean(rates):.1f}% ({min(rates):.1f}-{max(rates):.1f}%)  "
                     f"cost {np.mean([r[1] for r in rows]):.1f}  E[Psi] "
                     + " ".join(f"{r[3]:+.4f}" for r in rows)
                     + f"  far {sum(r[4] for r in rows)}/{sum(r[5] for r in rows)}")
    if all("extended" in result for result in results.values()):
        T, extended = system.t_end, [result["extended"] for result in results.values()]
        error = lambda t: max(float(e["position_error"][:, t].max()) for e in extended)
        zero_from = max(int(np.flatnonzero(e["v_norm"].max(axis=0) > 0)[-1]) + 1 for e in extended)
        lines.append(f"Appendix B, extended horizon ({EXTENDED_FACTOR}T steps, all controllers): worst-drone position "
                     f"error up to {100 * error(T):.2f} cm at t = T, {1000 * error(2 * T):.3f} mm at 2T, "
                     f"{1000 * error(EXTENDED_FACTOR * T):.3f} mm at {EXTENDED_FACTOR}T; v_t = 0 for t >= {zero_from}")
    return "\n".join(lines) + "\n"


def stratified_sample(unsafe, n, seed):
    """Paired sample whose unsafe fraction matches the held-out rate in every column: n is allocated over the
    cells of the joint (unsafe in column 1, unsafe in column 2) pattern by largest remainder, then drawn
    uniformly within each cell."""
    rng = np.random.default_rng(seed)
    cells, label = np.unique(unsafe, axis=0, return_inverse=True)
    label = label.ravel()
    quota = n * np.bincount(label, minlength=len(cells)) / len(label)
    take = np.floor(quota).astype(int)
    take[np.argsort(take - quota)[:n - take.sum()]] += 1
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(label == c), take[c], replace=False)
                                   for c in range(len(cells))]))


def figure_rollouts(results, rerun_mode):
    """Positions and violations of the drawn rollouts of each figure column, from the rerun or the shipped file."""
    unsafe = np.stack([results[name]["heldout"]["metrics"][:, 1] > 0 for name in FIGURE], 1)
    shown = stratified_sample(unsafe, FIGURE_ROLLOUTS, FIGURE_SEED)
    data = {}
    for name in FIGURE:
        if rerun_mode:
            rollouts = results[name]["rollouts"]
            data[name] = dict(index=shown, positions=rollouts["positions"][shown],
                              violations=rollouts["violations"][shown])
            np.savez_compressed(ROOT / "artifacts/reproduce/results" / name / "figure_rollouts.npz", **data[name])
            print(compare_with_shipped(name, "figure_rollouts.npz", data[name]))
        else:
            data[name] = dict(np.load(ROOT / "controllers" / name / "figure_rollouts.npz"))
            assert np.array_equal(data[name]["index"], shown), "the shipped figure rollouts are not the sample drawn"
    return data


def box_faces(c, h):
    c, h = np.asarray(c), np.asarray(h)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    v = c + s * h
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [v[i] for i in idx]


def ellipsoid_faces(c, r, n=36):
    u, v = np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, np.pi, n // 2 + 1)
    P = np.stack([c[0] + r[0] * np.outer(np.sin(v), np.cos(u)), c[1] + r[1] * np.outer(np.sin(v), np.sin(u)),
                  c[2] + r[2] * np.outer(np.cos(v), np.ones_like(u))], -1)
    return [P[[i, i, i + 1, i + 1], [j, j + 1, j + 1, j]] for i in range(n // 2) for j in range(n)]


def keep_out_faces(center, support, body, rings, nu=64, nv=33, max_edge=0.025):
    """Surface of the region the centre of a level drone must avoid around a convex obstacle: the obstacle grown
    by the body cylinder and the clearance. Each outward normal n of a sphere grid is mapped to the support point
    of that Minkowski sum; flat parts come out as stretched quads, which are subdivided so that the depth sorting
    stays local. Clipped at the floor. Also returns the outline segments of the grid rows `rings` (indices into
    the polar grid, e.g. 0 for the top rim)."""
    u = np.linspace(0, 2 * np.pi, nu + 1)
    v = np.linspace(1e-3, np.pi - 1e-3, nv)
    n = np.stack([np.outer(np.sin(v), np.cos(u)), np.outer(np.sin(v), np.sin(u)),
                  np.outer(np.cos(v), np.ones_like(u))], -1)
    horizontal = n[..., :2] / np.linalg.norm(n[..., :2], axis=-1, keepdims=True)
    cylinder = np.concatenate([body.radius * horizontal, body.half_height * np.sign(n[..., 2:])], -1)
    P = np.asarray(center) + support(n) + cylinder + body.clearance * n
    P[..., 2] = np.maximum(P[..., 2], 0.0)
    quads = [P[[i, i, i + 1, i + 1], [j, j + 1, j + 1, j]] for i in range(nv - 1) for j in range(nu)]
    top, bottom = P[0, :-1].mean(0), P[-1, :-1].mean(0)
    quads += [np.array([top, P[0, j], P[0, j + 1], top]) for j in range(nu)]
    quads += [np.array([bottom, P[-1, j + 1], P[-1, j], bottom]) for j in range(nu)]
    out = []
    for q in quads:
        k = int(np.ceil(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]),
                            np.linalg.norm(q[2] - q[1]), np.linalg.norm(q[2] - q[3])) / max_edge))
        if k <= 1:
            out.append(q)
            continue
        t = np.linspace(0, 1, k + 1)
        grid = ((1 - t)[:, None, None] * ((1 - t)[None, :, None] * q[0] + t[None, :, None] * q[1])
                + t[:, None, None] * ((1 - t)[None, :, None] * q[3] + t[None, :, None] * q[2]))
        out += [grid[[a, a, a + 1, a + 1], [b, b + 1, b + 1, b]] for a in range(k) for b in range(k)]
    outline = [np.array(seg) for i in rings for seg in zip(P[i, :-1], P[i, 1:])]
    return [q for q in out if np.ptp(q, axis=0).max() > 1e-6], outline


def shaded(faces, color, alpha, ambient):
    """Flat Lambert shading of each face, so the solids read as 3D."""
    out = []
    for f in faces:
        normal = np.cross(f[1] - f[0], f[2] - f[0])
        if not normal.any():
            normal = np.cross(f[2] - f[1], f[3] - f[1])
        k = ambient + (1 - ambient) * abs(normal @ LIGHT) / np.linalg.norm(normal)
        rgba = np.array(to_rgba(color))
        rgba[:3] *= k
        rgba[3] = alpha
        out.append(rgba)
    return out


class DepthSorted(Poly3DCollection):
    """Poly3DCollection that also keeps per-polygon line widths with their polygons: matplotlib reorders the
    face and edge colours by depth but not the line widths."""

    def __init__(self, verts, linewidths, **kwargs):
        super().__init__(verts, linewidths=linewidths, **kwargs)
        self._linewidths3d = np.asarray(linewidths, dtype=float)

    def do_3d_projection(self):
        z = super().do_3d_projection()
        tzs = np.asarray(proj3d._proj_transform_vec(self._vec, self.axes.M)[2])
        depth = np.array([self._zsortfunc(tzs[sl]) for sl in self._segslices])
        self.set_linewidth(self._linewidths3d[np.argsort(-depth, kind="stable")])
        return z


def panel(ax, system, d, start, goal):
    """Obstacles and trajectory segments go into one depth-sorted collection, so trajectories are hidden
    behind the barriers and hazards (matplotlib orders whole artists, not their parts, otherwise)."""
    polys, face, edge, width = [], [], [], []

    def add(items, fc, ec, lw):
        polys.extend(items); face.extend(fc); edge.extend(ec); width.extend([lw] * len(items))

    for b in system.box_obstacles:
        h = np.asarray(b.half_extents)
        faces, rims = keep_out_faces(b.center, lambda n, h=h: h * np.sign(n), system.body, rings=(0, -1))
        add(faces, [to_rgba(MARGIN[0], MARGIN[1])] * len(faces), [CLEAR] * len(faces), 0.0)
        add(rims, [CLEAR] * len(rims), [to_rgba(MARGIN[0], 0.55)] * len(rims), 0.6)
    for ob in system.obstacles:
        r = np.asarray(ob.radii)
        faces, rims = keep_out_faces(ob.center, lambda n, r=r: r ** 2 * n / np.linalg.norm(r * n, axis=-1,
                                                                                      keepdims=True),
                                     system.body, rings=(16,))
        add(faces, [to_rgba(HAZARD, MARGIN[1])] * len(faces), [CLEAR] * len(faces), 0.0)
        add(rims, [CLEAR] * len(rims), [to_rgba(HAZARD, 0.7)] * len(rims), 0.6)
    for b in system.box_obstacles:
        faces = box_faces(b.center, b.half_extents)
        add(faces, shaded(faces, BARRIER, 0.92, 0.55), [(0, 0, 0, 0.6)] * len(faces), 0.4)
    for ob in system.obstacles:
        faces = ellipsoid_faces(np.asarray(ob.center), np.asarray(ob.radii))
        colors = shaded(faces, HAZARD, 1.0, 0.6)
        add(faces, colors, colors, 0.4)
    p, unsafe = d["positions"], d["violations"].any(-1)
    n_rollouts, n_agents = p.shape[0], p.shape[2]
    for k in range(n_rollouts):
        for a in range(n_agents):
            pts = p[k, ::2, a]
            segments = list(np.stack([pts[:-1], pts[1:]], 1))
            bad = unsafe[k, :, a].any()
            color = to_rgba(VIOLATION, 0.8) if bad else to_rgba(COLORS[a], 0.45)
            add(segments, [CLEAR] * len(segments), [color] * len(segments), 1.0 if bad else 0.55)
    ax.add_collection3d(DepthSorted(polys, width, facecolors=face, edgecolors=edge, zsort="average"))

    bounds = np.asarray(system.bounds).reshape(3, 2)
    margin = np.asarray(system.workspace_margin)
    lo, hi = bounds[:, 0] + margin, bounds[:, 1] - margin
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corners[i] != corners[j]) == 1]
    ax.add_collection3d(Line3DCollection([corners[[i, j]] for i, j in edges], colors="0.45", lw=0.7,
                                         linestyles="--"))
    for k in range(n_rollouts):
        for a in range(n_agents):
            if unsafe[k, :, a].any():
                t = int(np.argmax(unsafe[k, :, a]))
                marker = next(m for c, m, _ in FIRST if d["violations"][k, t, a, CATEGORIES.index(c)])
                ax.plot(*p[k, t, a][:, None], marker, color=VIOLATION, mfc="none",
                        ms=6.5 if marker == "x" else 5.5, mew=1.3)
    for a in range(n_agents):
        ax.plot(*start[a][:, None], "o", color=COLORS[a], mec="k", mew=0.6, ms=6.5)
        ax.plot(*goal[a][:, None], "*", color=COLORS[a], mec="k", mew=0.6, ms=13)

    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(0, bounds[2, 1])
    ax.set_box_aspect(np.ptp([bounds[0], bounds[1], (0, bounds[2, 1])], axis=1), zoom=1.08)
    ax.view_init(elev=24, azim=-30)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.96, 0.96, 0.96, 1) if axis is ax.zaxis else (1, 1, 1, 0))
        axis._axinfo["grid"].update(color="0.86", linewidth=0.6)
    ax.set_xticks([-0.4, 0, 0.4]); ax.set_yticks([-0.4, 0, 0.4]); ax.set_zticks([0, 0.2, 0.4])
    ax.tick_params(labelsize=12, pad=-1)
    ax.set_xlabel("X", fontsize=16, labelpad=8)
    ax.set_ylabel("Y", fontsize=16, labelpad=6)
    ax.text2D(1.035, 0.6, "Z", transform=ax.transAxes, fontsize=16)   # set_zlabel falls outside the figure


def drawn_bbox(fig, dpi=150, pad=0.04):
    """Bounding box (inches) of what is actually drawn. bbox_inches="tight" always includes the full axes
    rectangles, and a 3D box fills its rectangle only partly, which leaves a blank band above the panels."""
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    big = Bbox.from_extents(tight.x0 - 0.5, tight.y0 - 0.5, tight.x1 + 0.5, tight.y1 + 0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches=big, facecolor="white")
    buf.seek(0)
    ink = (plt.imread(buf)[..., :3] < 0.98).any(-1)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return Bbox([[big.x0 + cols[0] / dpi - pad, big.y1 - (rows[-1] + 1) / dpi - pad],
                 [big.x0 + (cols[-1] + 1) / dpi + pad, big.y1 - rows[0] / dpi + pad]])


def trajectory_figure(data, system):
    start = positions(np.asarray(system.x0), system)
    goal = positions(np.asarray(system.xbar), system)
    fig = plt.figure(figsize=(10, 4.4))
    for col, (name, d) in enumerate(data.items()):
        ax = fig.add_axes([-0.03 + 0.5 * col, 0.06, 0.53, 0.98], projection="3d", computed_zorder=False)
        panel(ax, system, d, start, goal)
        n_unsafe = int(d["violations"].any(axis=(1, 2, 3)).sum())
        fig.text(0.25 + 0.5 * col, 0.075, f"{FIGURE[name]} ({n_unsafe}/{len(d['index'])} unsafe)",
                 ha="center", va="top", fontsize=19, fontfamily="STIXGeneral")
    handles = [Line2D([], [], color="0.75", mec="k", mew=0.6, ls="none", marker="*", ms=10, label="Target"),
               Patch(color=BARRIER, alpha=0.75, label="Barrier"),
               Patch(color=HAZARD, alpha=0.6, label="Hazard"),
               Patch(color="0.5", alpha=0.25, label="Safety margin"),
               Line2D([], [], color="0.45", ls="--", lw=0.8, label="Workspace limits")]
    handles += [Line2D([], [], color=VIOLATION, ls="none", marker=m, mfc="none", ms=6.8, mew=1.3, label=label)
                for _, m, label in FIRST]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=16, frameon=True, edgecolor="0.8",
               bbox_to_anchor=(0.5, -0.02), columnspacing=0.9, handletextpad=0.5)
    out = ROOT / "figures/nanodrone_trajectories_3d"
    out.parent.mkdir(exist_ok=True)
    bbox = drawn_bbox(fig)
    fig.savefig(f"{out}.pdf", bbox_inches=bbox)
    fig.savefig(f"{out}.png", dpi=200, bbox_inches=bbox)
    print(f"[written] {out}.pdf, {out}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun", action="store_true",
                        help="Run the held-out and calibration rollouts again (about 20 minutes on a GPU) instead "
                             "of reading the shipped results.")
    args = parser.parse_args()
    systems = {name: system_of(name) for name in CONTROLLERS}
    system = systems["risk_aware"]
    if any(s != system for s in systems.values()):
        raise ValueError("The six controllers must share the system config")
    results = {name: rerun(name, system) if args.rerun else shipped(name) for name in CONTROLLERS}
    for name, result in results.items():
        result["certificate"] = certificate(name, result["calibration"])
    text = tables(results, system)
    out = ROOT / "artifacts/reproduce/tables.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text, end="")
    trajectory_figure(figure_rollouts(results, args.rerun), system)


if __name__ == "__main__":
    main()
