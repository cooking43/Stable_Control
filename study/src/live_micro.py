"""One causal frame of the 20 Hz micro controller, emitting ten 200 Hz leg references.

Call LiveMicro("G").step(hull, extension) on the same controller instance each
50 ms. The returned array includes the modeled transport delay and interpolation.
Only verify() uses replay data or the batch implementation.
"""
import csv
import time
from pathlib import Path
import policy as pol
import numpy as np
import control as ctrl
import geometry as geo
from arrival import UNITS, jac, metric
from tangent import edges
from micro import setting
import lifted
from intersample import LAG1, LAG2, COUPLING, LIMIT, RATE


class LiveMicro:
    """One instance per vessel stream. Inputs and outputs are SI quantities."""

    def __init__(self, domain="G", model_path=None, weight_path=None):
        if domain not in ("G", "H"):
            raise ValueError("domain must be G or H")
        self.domain = domain
        self.d = pol.plant("base")[0]
        self.F, self.G = lifted.lift(self.d, True)
        self.reg, self.tail = setting(domain)
        with np.load(model_path or pol.ROOT / "models" / f"{domain}.npz",
                     allow_pickle=False) as model:
            self.B = model["B"]
        weights = np.load(weight_path or pol.OUT / f"micro_{domain}.npy", allow_pickle=False)
        if self.B.shape != (3, 48, 10) or weights.shape != (577,):
            raise ValueError("Unexpected model dimensions")
        if not np.isfinite(weights).all() or not np.isfinite(self.B).all():
            raise ValueError("Non-finite model coefficients")
        self.coef = weights[:-1].reshape(4, 3, 48)
        self.phase = (np.arange(10)[:, None] + .5) / 10.
        self.reset()

    def reset(self):
        """Reset at rest, with a zero extension and an empty delay line."""
        self.box = ctrl.Box()
        self.hull_history = None
        self.ref_history = None
        self.prior = np.zeros(6)
        self.z = np.zeros(6)
        self.queue = np.zeros((5, 6))

    @property
    def command(self):
        """Most recent 20 Hz command before the modeled delay and interpolation."""
        return self.queue[0].copy()

    def step(self, measured_hull, measured_extension):
        """Consume one synchronous measurement pair and return shape (10, 6), in m."""
        y = np.asarray(measured_hull, dtype=float)
        x = np.asarray(measured_extension, dtype=float)
        if y.shape != (3,) or x.shape != (6,) or not np.isfinite(np.r_[x, y]).all():
            raise ValueError("Expected finite [heave, roll, pitch] and six leg extensions")
        if ctrl.LIMIT != LIMIT or ctrl.RATE != RATE:
            raise RuntimeError("Use the base control bounds in this process")
        if self.hull_history is None:
            self.hull_history = np.tile(y, (48, 1))
        diff = (self.hull_history - y) * UNITS
        prev = y + np.einsum("ji,jih->hj", diff.T, self.B) / UNITS
        feature = (np.add.reduceat(diff.T, edges[:-1], axis=-1) / np.diff(edges)).ravel()
        ref, T, W = geo.references(np.vstack((y, prev)), 6.)
        r = np.clip(ref[0], -LIMIT, LIMIT)
        ell = ref[1:].copy()
        ell[1:5] += (jac(prev[1:5]) @ ((self.coef @ feature) / UNITS)[..., None])[..., 0]
        if self.ref_history is None:
            self.ref_history = np.tile(r, (48, 1))
        self.ref_history[1:] = self.ref_history[:-1]
        self.ref_history[0] = r
        self.hull_history[1:] = self.hull_history[:-1]
        self.hull_history[0] = y
        h = np.vstack((.25 * x + .75 * self.prior, self.z, self.queue))
        free = self.F @ h.ravel()
        Q = metric(T[1:], W[1:])
        Q[5:] *= self.tail
        B = (Q @ self.G).reshape(-1, 30)
        P = B.T @ self.G.reshape(-1, 30) + self.reg * ctrl.SMOOTH
        g = B.T @ (free - ell).ravel()
        g[:6] -= self.reg * (h[2] - h[3])
        delta = self.box.solve(P, g, h[2])
        radius = max(.975 * abs(h[2] - r).max(), 2 * abs(self.ref_history - r).max())
        raw = np.clip(h[2] + np.clip(delta, -RATE, RATE), -LIMIT, LIMIT)
        command = np.clip(raw, r - radius, r + radius)
        # Both endpoints already exist at frame entry. The new command is queued last.
        idx = np.arange(6)
        new = h[self.d + 1, idx]
        last = h[self.d + 2, idx]
        references = last + self.phase * (new - last)
        for a in references:
            self.z = a + LAG1 * (self.z - a)
        self.prior = np.clip(free[0], -LIMIT, LIMIT)
        self.queue[1:] = self.queue[:-1]
        self.queue[0] = command
        return references


def verify_case(name, seed, start):
    import micro
    from tangent import change
    domain = name[0]
    fine, y, m, r, noise, d, b, prev, _, ell, T, W = micro.load_segment(
        name, start, 65, seed, 125)
    weights = np.load(pol.OUT / f"micro_{domain}.npy", allow_pickle=False)
    ell[:, 1:5] += change(prev, m, weights)
    n = len(m) - 1
    hist = np.empty((n, 7, 6))

    def tape(k, P, B, h, *args):
        hist[k] = h

    batch, discrepancy, peak = lifted.run(
        y, m, r, noise, d, b, *micro.setting(domain), ell, T, W, True, tape)
    idx = np.arange(6)
    first, last = hist[:, d + 2, idx], hist[:, d + 1, idx]
    batch_ref = np.stack([first + ((i + .5) / 10) * (last - first) for i in range(10)], axis=1)
    obj = LiveMicro(domain)
    # Plant states are external. They are not copied from the batch trajectory.
    physical = np.zeros((n * 10 + 1, 6))
    z = np.zeros(6)
    online_ref = np.empty((n, 10, 6))
    commands = np.empty((n, 6))
    elapsed = np.empty(n)
    z_error = 0.
    for k in range(n):
        z_error = max(z_error, abs(hist[k, 1] - obj.z).max())
        feedback = physical[k * 10] + noise[k]
        begin = time.perf_counter_ns()
        out = obj.step(m[k], feedback)
        elapsed[k] = (time.perf_counter_ns() - begin) * 1e-6
        online_ref[k] = out
        commands[k] = obj.command
        for i, a in enumerate(out):
            j = 10 * k + i
            step = (1. - LAG2) * (a - physical[j]) + COUPLING * (z - a)
            z = a + LAG1 * (z - a)
            physical[j + 1] = np.clip(
                physical[j] + np.clip(step, -RATE / 10, RATE / 10), -LIMIT, LIMIT)
        np.testing.assert_allclose(obj.z, z, atol=1e-12, rtol=0.)
    dx = abs(physical[:-1] - batch).max()
    da = abs(online_ref - batch_ref).max()
    # The last 20 Hz command is still in transit when the window ends.
    dc = abs(commands[:-1] - hist[1:, 2]).max()
    sub_speed = abs(np.diff(np.vstack((np.zeros(6), online_ref.reshape(-1, 6))), axis=0)).max() * 200
    assert max(dx, da, dc, z_error) < 1e-7 and obj.box.fails == 0
    assert sub_speed <= .9 + 1e-9 and abs(sub_speed - peak) < 1e-6
    assert abs(online_ref).max() <= LIMIT + 1e-10
    for leg in range(6):
        assert np.all(online_ref[:d[leg], :, leg] == 0.)
    result = dict(name=name, domain=domain, mode="micro", start=start, seed=seed, frames=n,
                  substeps=10 * n, x_max_m=dx, ref_max_m=da, cmd_max_m=dc, z_max_m=z_error,
                  peak_ref_speed_mps=sub_speed, lift_error_m=discrepancy,
                  p50_ms=np.median(elapsed), p95_ms=np.percentile(elapsed, 95),
                  p99_ms=np.percentile(elapsed, 99), max_ms=elapsed.max(),
                  over_50ms=int((elapsed > 50.).sum()), failed=obj.box.fails)
    obj.reset()
    np.testing.assert_array_equal(obj.step(m[0], noise[0]), online_ref[0])
    np.testing.assert_allclose(obj.command, commands[0], atol=1e-12, rtol=0.)
    return result


def verify():
    rows = []
    for start, offset in ((500, 0), (675, 200)):
        for name, seed in (("G01", 12131), ("H01", 12138)):
            result = verify_case(name, seed + offset, start)
            rows.append(result)
            print(result, flush=True)
    with (pol.OUT / "live_micro_check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    verify()
