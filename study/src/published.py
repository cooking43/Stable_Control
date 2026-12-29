"""Traceable reference laws for the nominal 20 Hz six-position-servo replay.

See ../literature/published.md. No file access is needed by run(). Optional
CLI checks use the pinned upstream wheel and only the development windows.
"""
from itertools import product
from pathlib import Path
import sys

import numpy as np

DT = 0.05
ROOT = Path(__file__).resolve().parents[1]
DEV = ("G01", "G04", "G07", "H01", "H09", "H17")
GRID = {
    "pub_ladrc": (tuple(product((4., 8., 12., 16.), (1.5, 3.), (1, 3, 5)))
                  + tuple(product((7., 9., 11.), (4., 6.), (3, 4, 5, 6)))),
    "pub_vpid": (tuple(product((0.05, 0.2), (0.9, 1., 1.1), (1, 2, 3, 4)))
                 + tuple(product((.02, .075), (.92, .96, .98, 1.02), (1, 2, 3)))),
}
# Frozen settings. The online interface never searches or reads test outcomes.
LOCK = {
    "pub_ladrc": (7., 6., 5),
    "pub_vpid": (0.02, .96, 2),
}


def _ladrc(y, prev_applied, target, z, f, b0, omega, q):
    """Current-observer state-space LADRC, order one, full gain.

    Independent vector implementation of pyadrc 0.6.1 StateSpace, tested below.
    The signal prev_applied is the actual input of the PREVIOUS plant transition.
    """
    predicted = z + DT * (f + b0 * prev_applied)
    residual = y - predicted
    z = predicted + q * (2. - q) * residual
    f = f + (q*q / DT) * residual
    return (omega * (target - z) - f) / b0, z, f


def _simulate(tag, params, d, b, r, ell, noise, L, R):
    d = np.asarray(d, dtype=int)
    b = np.asarray(b, dtype=float)
    n = len(r)
    if n < 2 or r.shape != (n, 6) or noise.shape != r.shape or ell.shape != (n, 10, 6):
        raise ValueError("Expected current IK and noise (n,6), preview IK (n,10,6), n>=2")
    if d.shape != (6,) or b.shape != (6,) or np.any((d < 1) | (d > 4) | (b <= 0) | (b > 1)):
        raise ValueError("Requires six nominal position servos and delays of one to four samples")
    if tag not in LOCK:
        raise KeyError(tag)
    idx = np.arange(6)
    x = np.zeros((n, 6))
    s = np.zeros_like(x)
    diag = np.zeros((n, 5))
    history = np.zeros((5, 6))  # row j holds s[k-1-j] at the start of step k
    ref = np.clip(r, -L, L)
    win = np.lib.stride_tricks.sliding_window_view(
        np.pad(ref, ((47, 0), (0, 0)), mode="edge"), 48, axis=0)
    past_change = np.abs(win - ref[:, :, None]).max(axis=(1, 2))
    first, second, offset = params
    horizon = d + offset
    if tag == "pub_ladrc":
        omega = first
        q = 1. - np.exp(-omega * second * DT)
        b0 = b / DT
        z, f = np.zeros(6), np.zeros(6)
    else:
        # Mu et al. (2026), Eqs. 24, 25, 27, adapted to a position interface.
        kp, ki, kd = first, first / 2., first * 0.05
        kv = second * DT * (d + 1. / b)
        integrator = np.zeros(6)
        eold = np.zeros(6)
    for k in range(n - 1):
        obs = x[k] + noise[k]
        # No advance in k: these are forecasts issued at k, not later samples.
        target = ell[k, horizon - 1, idx]
        if tag == "pub_ladrc":
            ask, z, f = _ladrc(obs, history[d, idx], target, z, f, b0, omega, q)
        else:
            error = r[k] - obs
            integrator += DT * error
            de = (error - eold) / DT if k else eold
            eold = error
            vd = (target - r[k]) / (horizon * DT)
            ask = r[k] + kp * error + ki * integrator + kd * de + kv * vd
        # Common limiter, reference guard, nominal plant, and counters of reach.py.
        delta = ask - history[0]
        rad = max(0.975 * abs(history[0] - ref[k]).max(), 2. * past_change[k])
        raw = np.clip(history[0] + np.clip(delta, -R, R), -L, L)
        s[k] = np.clip(raw, ref[k] - rad, ref[k] + rad)
        step = b * (history[d - 1, idx] - x[k])
        x[k + 1] = np.clip(x[k] + np.clip(step, -R, R), -L, L)
        diag[k] = (np.mean(abs(step) > R + 1.e-9),
                   np.mean(abs(delta) >= R - 1.e-6),
                   float(abs(raw - s[k]).max() > 1.e-9),
                   abs(s[k] - ref[k]).max() - rad, 0.)
        history[1:] = history[:-1]
        history[0] = s[k]
    s[-1] = s[-2]
    return x, s, diag


def run(tag, d, b, r, ell, noise, L, R):
    """Run a locked baseline. Returns (leg positions, commands, diagnostics)."""
    return _simulate(tag, LOCK[tag], d, b, r, ell, noise, L, R)


def _development(name):
    """Bounded read for the 350--395 s tuning window, never the test segment.

    Compute the mean of the initial 60 seconds and limit reconstruction to the
    development record prefix. Last interpolation knot brackets the G window.
    """
    from scipy.interpolate import CubicSpline
    from scipy.signal import butter, sosfiltfilt
    import arrival
    import geometry
    import policy

    if name not in DEV:
        raise ValueError(name)
    if name[0] == "G":
        def prefix(handle):
            for line in handle:
                yield line
                if float(line.split(",", 1)[0]) >= 395.:
                    break
        with (ROOT / "data" / "records" / (name + ".csv")).open() as handle:
            next(handle)
            rec = np.loadtxt(prefix(handle), delimiter=",")
        y = CubicSpline(rec[:, 0], rec[:, 1:])(np.arange(395 * 20) * DT)
    else:
        rec = np.loadtxt(ROOT / "data" / "20Hz" / (name + ".csv"),
                         delimiter=",", skiprows=1, max_rows=395 * 20)
        y = sosfiltfilt(butter(4, 1., fs=20, output="sos"), rec[:, 1:], axis=0)
    y = y[350 * 20:395 * 20] - y[:1200].mean(axis=0)
    assert y.shape == (900, 3)
    rng = np.random.default_rng(357)
    m = y + rng.normal(size=y.shape) * policy.STD
    r = geometry.references(m, 6.)[0]
    with np.load(ROOT / "result" / f"arr_{name[0]}_base_6_2.25.npz") as archive:
        forecasts = arrival.pred(m, archive["B"])
    ell = geometry.references(forecasts, 6.)[0]
    noise = rng.normal(size=r.shape) * 0.00005
    return y, (*policy.plant("base"), r, ell, noise, *policy.limits("base"))


def _tune_one(name):
    from experiment import evaluate

    y, args = _development(name)
    scores = []
    for tag, grid in GRID.items():
        for par in grid:
            x, s, diag = _simulate(tag, par, *args)
            row, _, _ = evaluate(y, x, s, diag, 6.)
            scores.append([row[k] for k in ("pos", "acc", "tilt")])
    return scores


def tune():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        means = np.mean(list(pool.map(_tune_one, DEV)), axis=0)
    start = 0
    for tag, grid in GRID.items():
        vals = means[start:start+len(grid)]
        start += len(grid)
        scores = vals @ np.array([1., 2., 2.])
        print("tag params score pos_mm acc_m/s2 tilt_deg")
        for j in np.argsort(scores):
            print(tag, grid[j], *np.round([scores[j], *vals[j]], 8))


def check():
    """Open-source replay, independent scalar PID, plant timing and causality."""
    import hashlib
    wheel = ROOT.parent / "research" / "robot_checks" / "pyadrc-0.6.1-py3-none-any.whl"
    digest = "12a570412c0313d0f62ccaa277be005db9d9026dc2a0c94253bf74ac766eaaf7"
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Upstream pyadrc wheel mismatch")
    sys.path.insert(0, str(wheel))
    import pyadrc
    if not str(pyadrc.__file__).startswith(str(wheel)) or pyadrc.__version__ != "0.6.1":
        raise RuntimeError("Unexpected upstream implementation")
    rng = np.random.default_rng(7823)
    d = np.array([1, 3, 2, 4, 2, 3])
    b = 1. - np.exp(-DT / np.array([.075, .12, .09, .145, .13, .10]))
    L, R, n = .60, .045, 2001
    t = np.arange(n)[:, None] * DT
    r = np.sin(t * np.arange(1, 7)) * .20 + rng.normal(size=(n, 6)) * .001
    ell = r[:, None, :] + rng.normal(size=(n, 10, 6)) * .025
    noise = rng.normal(size=r.shape) * 5.e-5
    for tag, (p1, p2, offset) in LOCK.items():
        x, s, diag = run(tag, d, b, r, ell, noise, L, R)
        cutoff = 877
        changed = [v.copy() for v in (r, ell, noise)]
        for v in changed:
            v[cutoff:] += .15
        alt = run(tag, d, b, *changed, L, R)
        for a, c in zip((x, s, diag), alt):
            np.testing.assert_array_equal(a[:cutoff], c[:cutoff])
        for a in (x, s):
            assert abs(a).max() <= L + 1.e-12 and abs(np.diff(a, axis=0)).max() <= R + 1.e-12
        max_plant = max_ask = max_eso = max_cmd = 0.
        for i in range(6):
            ref = pyadrc.StateSpace(1, DT, b[i]/DT, p1, p2) if tag == "pub_ladrc" else None
            prev = 0.
            z = f = 0.
            error = r[:, i] - x[:, i] - noise[:, i]
            integral = np.cumsum(error) * DT
            deriv = np.diff(error, prepend=error[0]) / DT
            for k in range(n-1):
                u = s[k-d[i], i] if k >= d[i] else 0.
                state = np.clip(x[k, i] + np.clip(b[i]*(u-x[k, i]), -R, R), -L, L)
                max_plant = max(max_plant, abs(state - x[k+1, i]))
                h = d[i] + offset
                target = ell[k, h-1, i]
                if ref is not None:
                    prior = s[k-d[i]-1, i] if k > d[i] else 0.
                    obs = x[k, i] + noise[k, i]
                    val = ref(obs, prior, target)
                    ask, z, f = _ladrc(obs, prior, target, z, f, b[i]/DT, p1,
                                       1.-np.exp(-DT*p1*p2))
                    max_ask = max(max_ask, abs(val-ask))
                    max_eso = max(max_eso, abs(ref.eso_states.ravel() - [z, f]).max())
                else:
                    val = (r[k, i] + p1 * (error[k] + .5*integral[k] + .05*deriv[k])
                           + p2 * (d[i]+1/b[i]) * (target-r[k, i]) / h)
                old = s[k-1] if k else np.zeros(6)
                rad = max(.975*abs(old-r[k]).max(), 2.*abs(r[max(k-47, 0):k+1]-r[k]).max())
                cmd = min(max(val, prev-R, -L), prev+R, L)
                max_cmd = max(max_cmd, abs(np.clip(cmd, r[k,i]-rad, r[k,i]+rad) - s[k,i]))
                prev = s[k, i]
        assert max(max_plant, max_cmd, max_ask, max_eso) <= 1.e-10
        print(tag, "max|plant|, max|cmd|, max|LADRC ask|, max|ESO|",
              *[float(a) for a in (max_plant, max_cmd, max_ask, max_eso)])


if __name__ == "__main__":
    {"tune": tune, "check": check}[sys.argv[1]]()
