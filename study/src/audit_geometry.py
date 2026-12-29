"""Audit actual Stewart leg histories, including startup, without importing controller code.

Run python study/src/audit_geometry.py after trace generation, or pass --self-test.
Adopt geometry.py dimensions and hull convention. Reconstruct each pose independently
with exponential-map increments. No angles or clearances are certified against hardware.
"""
from pathlib import Path
import argparse
import csv
import numpy as np

import geometry as geo

OUT = Path(__file__).resolve().parents[1] / "result"
DT = 0.05
I, K = np.triu_indices(6, 1)
RADIUS = float(np.linalg.norm(geo.P[0]))
U0 = (geo.P + geo.BASE - geo.B) / geo.ZERO[:, None]


def dot(u, v):
    return np.einsum("...i,...i->...", u, v)


def segment_distance(a, u, b, v):
    """Distance between a+[0,1]u and b+[0,1]v, both nonzero, in 3D."""
    w = a - b
    A, B, C = dot(u, u), dot(u, v), dot(v, v)
    D, E = dot(u, w), dot(v, w)
    if np.any(A <= 0) or np.any(C <= 0):
        raise ValueError("degenerate leg")

    def d2(s, t):
        x = w + np.asarray(s)[..., None] * u - np.asarray(t)[..., None] * v
        return dot(x, x)

    # Projection onto all four boundaries, exact also for parallel segments.
    best = np.minimum.reduce([
        d2(0., np.clip(E / C, 0., 1.)),
        d2(1., np.clip((E + B) / C, 0., 1.)),
        d2(np.clip(-D / A, 0., 1.), 0.),
        d2(np.clip((B - D) / A, 0., 1.), 1.),
    ])
    # Closest point inside the parameter square, via a triple-product formula.
    n = np.cross(u, v)
    det = dot(n, n)
    denom = np.where(det > 0., det, 1.)
    s = dot(np.cross(v, w), n) / denom
    t = dot(np.cross(u, w), n) / denom
    inside = (det > 0.) & (s >= 0.) & (s <= 1.) & (t >= 0.) & (t <= 1.)
    return np.sqrt(np.where(inside, np.minimum(best, d2(s, t)), best))


def exp_rotation(w):
    """Rodrigues' formula with removable singularities handled by sinc."""
    theta = np.linalg.norm(w, axis=-1)[:, None, None]
    cross = np.cross(w[:, None, :], np.eye(3)).swapaxes(-1, -2)
    return (np.eye(3) + np.sinc(theta / np.pi) * cross
            + .5 * np.sinc(theta / (2. * np.pi))**2 * (cross @ cross))


def reconstruct(leg):
    target = geo.ZERO + leg
    if np.any(target <= 0.):
        raise ValueError("non-positive requested length")
    q = np.tile(geo.BASE, (len(leg), 1))
    A = np.tile(np.eye(3), (len(leg), 1, 1))
    for _ in range(25):
        r = np.einsum("nij,kj->nki", A, geo.P)
        v = r + q[:, None, :] - geo.B
        length = np.linalg.norm(v, axis=-1)
        u = v / length[..., None]
        J = np.concatenate((u, np.cross(r, u)), axis=-1)
        residual = target - length
        if np.max(np.abs(residual)) < 1e-11:
            return q, A, v, length, u, J, residual
        delta = np.linalg.solve(J, residual[..., None])[..., 0]
        q += delta[:, :3]
        A = exp_rotation(delta[:, 3:]) @ A
    raise ArithmeticError("independent pose reconstruction did not converge")


def angle_to_neutral(u):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, U0), axis=-1), dot(u, U0)))


def peak_speed(x):
    return np.max(abs(np.diff(x, axis=0))) / DT if len(x) > 1 else np.nan


def geometry_metrics(leg, y, err, tilt, length):
    q, A, v, ell, u, J, residual = reconstruct(leg)
    d = segment_distance(geo.B[I], v[:, I], geo.B[K], v[:, K])
    lower, upper = angle_to_neutral(u), angle_to_neutral(u @ A)
    raw = np.linalg.svd(J, compute_uv=False)[:, -1]
    J[:, :, 3:] /= RADIUS
    scaled = np.linalg.svd(J, compute_uv=False)[:, -1]
    # The vessel rotation is Rx(roll) preceded by Ry(pitch) in matrix product.
    roll, pitch = y[:, 1], y[:, 2]
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    R = np.stack((cp, sp * sr, sp * cr, 0. * cp, cr, -sr, -sp, cp * sr, cp * cr),
                 axis=-1).reshape(-1, 3, 3)
    tip = (R @ (q + geo.OFFSET + length * A[:, :, 0])[..., None])[..., 0]
    tip[:, 2] += y[:, 0]
    target = geo.BASE + geo.OFFSET + np.array([length, 0., 0.])
    n = (R @ A)[:, :, 2]
    alpha = np.degrees(np.arctan2(np.linalg.norm(n[:, :2], axis=-1), n[:, 2]))
    # Unconstrained ideal leg requirements from the fixed upper and moving lower joints.
    b_world = (geo.B + geo.OFFSET) @ R.swapaxes(-1, -2)
    b_world[:, :, 2] += y[:, 0, None]
    p_world = geo.BASE + geo.OFFSET + geo.P
    ideal = np.linalg.norm(p_world - b_world, axis=-1) - geo.ZERO
    at_d, pair = np.unravel_index(np.argmin(d), d.shape)
    at_l, limb_l = np.unravel_index(np.argmax(lower), lower.shape)
    at_u, limb_u = np.unravel_index(np.argmax(upper), upper.shape)
    return dict(
        max_fk_residual_m=np.max(abs(residual)),
        max_tip_reconstruction_error_m=np.max(np.linalg.norm(tip - target - err, axis=-1)),
        max_tilt_reconstruction_error_deg=np.max(abs(alpha - tilt)),
        min_length_m=ell.min(), max_length_m=ell.max(),
        max_abs_stroke_m=np.max(abs(leg)), max_rod_speed_mps=peak_speed(leg),
        max_ideal_stroke_m=np.max(abs(ideal)), max_ideal_speed_mps=peak_speed(ideal),
        min_rod_distance_m=d.min(), distance_sample=at_d,
        distance_pair=f"leg{I[pair]+1}-leg{K[pair]+1}",
        max_lower_deg=lower.max(), lower_sample=at_l, lower_leg=limb_l + 1,
        max_upper_deg=upper.max(), upper_sample=at_u, upper_leg=limb_u + 1,
        min_sigma=raw.min(), min_sigma_normalized=scaled.min(),
        min_sigma_normalized_sample=np.argmin(scaled),
        min_upper_joint_height_m=np.min(v[:, :, 2]),
        max_rotation_orthogonality_error=np.max(abs(A.swapaxes(-1, -2) @ A - np.eye(3))),
    )


def audit(path):
    with np.load(path, allow_pickle=False) as z:
        leg, cmd, y, err, tilt = (z[k] for k in ("leg", "cmd", "y", "err", "tilt"))
        length = float(z["length"]) if "length" in z else 6.
    n = len(leg)
    for array, shape in [(leg, (n, 6)), (cmd, (n, 6)), (y, (n, 3)),
                         (err, (n, 3)), (tilt, (n,))]:
        if not n or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{path} invalid data with shape {array.shape}, expected {shape}")
    if not np.isfinite(length) or length <= 0.:
        raise ValueError(f"{path} invalid bridge length")
    fields = path.stem.split("_", 3)
    name, start, scenario, mode = fields if len(fields) == 4 else [path.stem, "", "", ""]
    return dict(trace=path.name, name=name, start=start, scenario=scenario, mode=mode,
                length=length, samples=n, z0_m=geo.BASE[2], l0_m=geo.ZERO[0], dt_s=DT,
                max_command_stroke_m=np.max(abs(cmd)), max_command_speed_mps=peak_speed(cmd),
                **geometry_metrics(leg, y, err, tilt, length))


def derivative_test(leg, y, direction, length):
    """Test the analytic tip and skew-part rotation derivatives using central differences."""
    R = geo.hull(y)[1]
    _, A0, _, _, _, J, _ = reconstruct(leg)
    V = R @ A0
    inverse = np.linalg.inv(J)
    ang_map = R @ inverse[:, 3:]
    arm = length * V[:, :, 0]
    tip_map = R @ inverse[:, :3] - geo.skew(arm) @ ang_map
    skew_map = .5 * (np.trace(V, axis1=1, axis2=2)[:, None, None] * np.eye(3) - V) @ ang_map

    def outputs(x):
        q, A = reconstruct(x)[:2]
        U = R @ A
        tip = (R @ q[..., None])[..., 0] + length * U[:, :, 0]
        skew = .5 * (U - U.swapaxes(-1, -2))[:, [2, 0, 1], [1, 2, 0]]
        return np.concatenate((tip, skew), axis=1)

    direction /= np.linalg.norm(direction, axis=1)[:, None]
    eps = 1e-5
    numerical = (outputs(leg + eps * direction) - outputs(leg - eps * direction)) / (2 * eps)
    formula = (np.concatenate((tip_map, skew_map), axis=1) @ direction[..., None])[..., 0]
    np.testing.assert_allclose(numerical, formula, atol=1e-7, rtol=0.)
    delta = np.abs(numerical - formula)
    print("Derivative checks, maximum absolute errors (tip, orientation):",
          delta[:, :3].max(), delta[:, 3:].max())


def self_test():
    a = np.array([0., 0., 0.])
    u = np.array([1., 0., 0.])
    b = np.array([[.5, -1., 0.], [.5, -1., 2.], [.7, .25, 0.],
                  [2., 0., 0.], [2., 1., 0.], [.4, -2., 0.]])
    v = np.array([[0., 2., 0.], [0., 2., 0.], [-1., 0., 0.],
                  [1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
    expected = [0., 2., .25, 1., np.sqrt(2.), 1.]
    for distance in [segment_distance(a, u, b, v), segment_distance(b + v, -v, a, u)]:
        np.testing.assert_allclose(distance, expected, atol=1e-12)
    # Integrate fully known poses, including rotations about all three body axes.
    rng = np.random.default_rng(482)
    q = geo.BASE + rng.uniform(-.12, .12, (300, 3))
    A = geo.rot(rng.uniform(-.12, .12, (300, 3)))
    leg = geo.legs(q, A)
    q2, A2 = reconstruct(leg)[:2]
    np.testing.assert_allclose(q2, q, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(A2, A, atol=1e-10, rtol=0.)
    y = rng.uniform(-.06, .06, (300, 3))
    err, tilt = geo.evaluate(y, leg, 7.8)[:2]
    metrics = geometry_metrics(leg, y, err, tilt, 7.8)
    assert metrics["max_tip_reconstruction_error_m"] < 1e-7
    assert metrics["max_tilt_reconstruction_error_deg"] < 1e-6
    ideal = geo.references(y, 7.8)[0]
    np.testing.assert_allclose(metrics["max_ideal_stroke_m"], np.max(abs(ideal)), atol=1e-12)
    np.testing.assert_allclose(metrics["max_ideal_speed_mps"], peak_speed(ideal), atol=1e-12)
    derivative_test(leg, y, rng.normal(size=leg.shape), 6.)
    zeros = np.zeros((2, 3))
    zero = geometry_metrics(np.zeros((2, 6)), zeros, zeros, zeros[:, 0], 6.)
    assert max(zero["max_lower_deg"], zero["max_upper_deg"]) < 1e-10
    print("Passed segment, independent FK, world-frame and neutral-pose checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    traces = sorted((OUT / "trace").glob("*.npz"))
    if not traces:
        raise SystemExit("No .npz traces available. Generate study/result/trace first.")
    rows = [audit(path) for path in traces]
    dest = OUT / "geometry.csv"
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(dest, "traces", len(rows), "samples", sum(r["samples"] for r in rows))
    for k in rows[0]:
        if k.startswith(("max_", "min_")) and not k.endswith("_sample"):
            print(k, (min if k.startswith("min_") else max)(r[k] for r in rows))


if __name__ == "__main__":
    main()
