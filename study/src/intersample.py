"""Post-hoc closed-loop check with an unseen two-pole 200 Hz position servo.

Read the primary training caches, fixed weights and primary run archives.
Write intersample*.csv only. Run python -B study/src/intersample.py --workers 8.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import policy as pol
import arrival
import experiment
import extension
import formal
import geometry as geo
import reach
import tangent
import control as ctrl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm


OUT = Path(__file__).resolve().parents[1] / "result"
N = 65 * 20
SKIP = 5
FACTOR = 10
DT = pol.DT
H = DT / FACTOR
TAU1 = 0.020
TAU2 = pol.TAU - TAU1
LIMIT, RATE = pol.limits("base")
MODES = ("mimo", "main", "strict")
LENGTH = 6.
LAG1 = np.exp(-H / TAU1)
LAG2 = np.exp(-H / TAU2)
COUPLING = TAU1 * (LAG1 - LAG2) / (TAU1 - TAU2)


def verify_discretization():
    """Compare analytical ZOH transition including input against matrix exponentials."""
    assert DT == .05 and np.all(TAU2 > TAU1)
    err = 0.
    for i, t2 in enumerate(TAU2):
        system = np.array([[-1 / TAU1, 0., 1 / TAU1],
                           [1 / t2, -1 / t2, 0.],
                           [0., 0., 0.]])
        f = np.array([[LAG1, 0., 1. - LAG1],
                      [COUPLING[i], LAG2[i], 1. - COUPLING[i] - LAG2[i]],
                      [0., 0., 1.]])
        err = max(err, np.max(abs(f - expm(H * system))),
                  np.max(abs(np.linalg.matrix_power(f, FACTOR) - expm(DT * system))))
    assert err < 1e-13
    return err


def loop(d, b, ell, T, W, r, noise, reg, tail, two_pole):
    """Frozen base-case reach.optimize law. Only the external plant is switched."""
    from numpy.lib.stride_tricks import sliding_window_view

    ctrl.LIMIT, ctrl.RATE = LIMIT, RATE
    n = len(r)
    assert n == N + 1
    scale = FACTOR if two_pole else 1
    actual = np.zeros((N * scale + 1, 6))
    x = actual[::scale]
    s = np.zeros((N, 6))
    idx = np.arange(6)
    r = np.clip(r, -LIMIT, LIMIT)
    windows = sliding_window_view(np.pad(r, ((47, 0), (0, 0)), mode="edge"), 48, axis=0)
    v = np.abs(windows - r[:, :, None]).max((1, 2))
    h = np.zeros((5, 6))
    F, G = reach.maps(d, b)
    Q = arrival.metric(T, W, 2.25)
    Q[:, 5:] *= tail
    box = ctrl.Box()
    est = np.zeros(6)
    z = np.zeros(6)
    unbounded = np.empty((N * scale, 6))
    for k in range(N):
        h[0] = .25 * (x[k] + noise[k]) + .75 * est
        vf = F @ h.ravel() - ell[k]
        B = (Q[k] @ G).reshape(-1, 30)
        P = B.T @ G.reshape(-1, 30) + reg * ctrl.SMOOTH
        g = B.T @ vf.ravel()
        g[:6] -= reg * (h[1] - h[2])
        delta = box.solve(P, g, h[1])
        rad = max(.975 * abs(h[1] - r[k]).max(), 2 * v[k])
        raw = np.clip(h[1] + np.clip(delta, -RATE, RATE), -LIMIT, LIMIT)
        s[k] = np.clip(raw, r[k] - rad, r[k] + rad)
        u = h[d, idx]
        # The observer still uses exactly the first-order one-step prior.
        est = np.clip(h[0] + np.clip(b * (u - h[0]), -RATE, RATE), -LIMIT, LIMIT)
        if two_pole:
            # u_i=s_{k-d_i,i} is held over the entire current 50 ms interval.
            for j in range(k * FACTOR, (k + 1) * FACTOR):
                # Exact unconstrained evolution. The coupling uses the old z.
                step = (1. - LAG2) * (u - actual[j]) + COUPLING * (z - u)
                z = u + LAG1 * (z - u)
                unbounded[j] = step
                actual[j + 1] = np.clip(
                    actual[j] + np.clip(step, -RATE / FACTOR, RATE / FACTOR),
                    -LIMIT, LIMIT)
        else:
            step = b * (u - x[k])
            unbounded[k] = step
            x[k + 1] = np.clip(x[k] + np.clip(step, -RATE, RATE), -LIMIT, LIMIT)
        h[2:] = h[1:4]
        h[1] = s[k]
    assert np.max(abs(actual)) <= LIMIT + 1e-10
    assert np.max(abs(s)) <= LIMIT + 1e-10
    assert np.max(abs(np.diff(actual, axis=0))) <= RATE / scale + 1e-10
    assert np.max(abs(np.diff(s, axis=0))) <= RATE + 1e-10
    assert box.fails == 0
    return actual, s, unbounded


def actual_metrics(y, x):
    """Tip and tilt from the sampled physical leg trajectory, never from its commands."""
    t, R = geo.hull(y)
    q, A, _ = geo.fk(x)
    residual = abs(geo.legs(q, A) - x).max()
    assert residual < 1e-7
    arm = np.array([LENGTH, 0., 0.])
    e = t + (R @ (q + A @ arm)[..., None])[..., 0] - geo.BASE - arm
    tilt = np.degrees(np.arccos(np.clip((R @ A)[:, 2, 2], -1., 1.)))
    return e, tilt, residual


def scores(e, tilt, x, hz):
    use = slice(SKIP * hz, None)
    e, tilt, x = e[use], tilt[use], x[use]
    assert len(e) == (65 - SKIP) * hz
    a = np.linalg.norm(np.diff(e, n=2, axis=0) * hz**2, axis=1)
    speed = np.diff(x, axis=0) * hz
    pos = np.linalg.norm(e, axis=1) * 1000.
    rms = experiment.rms
    return dict(pos=rms(pos), acc=rms(a), tilt=rms(tilt), rod=rms(speed),
                p95=np.percentile(pos, 95), a95=np.percentile(a, 95),
                amax=a.max(), speed=abs(speed).max(), stroke=abs(x).max())


def diagnostic(err):
    """Use one trajectory for both rates. No filtering or Fourier data enter control."""
    e = err[SKIP * 200:]
    acc = np.diff(e, n=2, axis=0) * 200**2
    coarse = np.diff(e[::FACTOR], n=2, axis=0) * 20**2
    weights = (FACTOR - abs(np.arange(1 - FACTOR, FACTOR))) / FACTOR**2
    pooled = np.stack([np.convolve(a, weights, mode="valid")[::FACTOR] for a in acc.T], axis=1)
    reconstruction = abs(pooled - coarse).max()
    assert reconstruction < 1e-9
    # One-sided DFT, rectangular window. DC and Nyquist have no negative partners.
    assert len(acc) % 2 == 0
    freq = np.fft.rfftfreq(len(acc), d=H)
    power = (abs(np.fft.rfft(acc, axis=0))**2).sum(axis=1) / len(acc)**2
    power[1:-1] *= 2
    total = power.sum()
    parseval = abs(total - np.mean((acc**2).sum(axis=1)))
    assert parseval < 1e-9
    low = power[freq < 10.].sum()
    band = power[(freq >= 18.) & (freq <= 22.)].sum()
    high = total - low
    return dict(rms_below_10=np.sqrt(low), rms_at_least_10=np.sqrt(high),
                energy_at_least_10_pct=100. * high / total,
                energy_18_to_22_pct=100. * band / total,
                triangle_max_error=reconstruction, parseval_error=parseval)


def run_case(job):
    name, seed, weights = job
    domain = name[0]
    # Draw both noise streams exactly as in the 125 s primary run, then take its prefix.
    y, m, r, _, _, noise = pol.data(name, 500, 125, seed)
    d, b = pol.plant("base")
    reg, tail = tangent.setup(domain)
    with np.load(OUT / f"arr_{domain}_base_6_2.25.npz", allow_pickle=False) as ar:
        prev = arrival.pred(m, ar["B"])
    ell, T, W = geo.references(prev, LENGTH)
    # Include the knot at 565 s in the interpolation, exclude it in both scores.
    # Remaining primary knots supply boundary conditions only, never controller inputs.
    fine_y = CubicSpline(np.arange(len(y)), y, axis=0)(np.arange(N * FACTOR) / FACTOR)
    base_diff = np.max(abs(fine_y[::FACTOR] - y[:N]))
    assert base_diff < 1e-12
    rows, checks, spectra = [], [], []
    for mode in MODES:
        corrected = ell.copy()
        corrected[:, 1:5] += tangent.change(prev, m, weights[mode])
        prefix = slice(0, N + 1)
        args = (d, b, corrected[prefix], T[prefix], W[prefix], r[prefix], noise[prefix])
        # Retain the right boundary as the terminal state so command k=N-1 is meaningful.
        ref_x, ref_s, _, box = reach.optimize(*args, "base", reg, tail)
        assert box.fails == 0
        nominal, cmd0, _ = loop(*args, reg, tail, False)
        diff_x = abs(nominal - ref_x).max()
        diff_s = abs(cmd0 - ref_s[:-1]).max()
        assert max(diff_x, diff_s) < 1e-11
        archived_x = archived_s = None
        if mode != "strict":
            with np.load(OUT / "trace" / f"{name}_500_base_{mode}.npz", allow_pickle=False) as ref:
                np.testing.assert_allclose(m, ref["m"], atol=1e-13, rtol=0.)
                np.testing.assert_allclose(y, ref["y"], atol=1e-13, rtol=0.)
                archived_x = abs(nominal - ref["leg"][prefix]).max()
                archived_s = abs(cmd0 - ref["cmd"][:N]).max()
                assert max(archived_x, archived_s) < 1e-8
        fine, cmd, raw = loop(*args, reg, tail, True)
        attrs = dict(name=name, domain=domain, mode=mode, seed=seed, start=500, sec=65,
                     excluded_s=SKIP, frozen_tag=extension.strict[domain] if mode == "strict" else mode)
        e0, t0, residual0 = actual_metrics(y[:N], nominal[:-1])
        ef, tf, residual_f = actual_metrics(fine_y, fine[:-1])
        spectra.append(dict(**attrs, **diagnostic(ef)))
        for model, hz, err, tilt, x in (
            ("nominal", 20, e0, t0, nominal[:-1]),
            ("cascade", 20, ef[::FACTOR], tf[::FACTOR], fine[:-1:FACTOR]),
            ("cascade", 200, ef, tf, fine[:-1]),
        ):
            rows.append(dict(**attrs, plant=model, hz=hz, **scores(err, tilt, x, hz)))
        clipped = abs(raw[SKIP * 200:]) > RATE / FACTOR + 1e-12
        checks.append(dict(**attrs, nominal_x_error_m=diff_x, nominal_cmd_error_m=diff_s,
                           archive_x_error_m=archived_x, archive_cmd_error_m=archived_s,
                           spline_knot_error=base_diff, nominal_fk_residual_m=residual0,
                           cascade_fk_residual_m=residual_f,
                           zoh_transition_error=verify_discretization(),
                           cascade_unclipped_peak_mps=abs(raw).max()/H,
                           cascade_clipped_rod_steps_pct=100 * clipped.mean(),
                           cascade_max_stroke_m=abs(fine).max(),
                           cascade_max_speed_mps=abs(np.diff(fine, axis=0)).max()/H,
                           command_max_stroke_m=abs(cmd).max(),
                           command_max_speed_mps=abs(np.diff(cmd, axis=0)).max()/DT))
    return rows, checks, spectra


def summarize(rows):
    summary = []
    for dom in "GH":
        for plant, hz in (("nominal", 20), ("cascade", 20), ("cascade", 200)):
            group = [r for r in rows if r["domain"] == dom and r["plant"] == plant and r["hz"] == hz]
            index = {(r["mode"], r["name"]): r for r in group}
            names = sorted({r["name"] for r in group})
            assert len(names) == (7 if dom == "G" else 21)
            def values(mode, k):
                return np.array([index[mode, name][k] for name in names])
            for mode in MODES:
                b = dict(domain=dom, plant=plant, hz=hz, mode=mode, n=len(names))
                for metric in ("pos", "acc", "tilt", "rod", "p95", "a95", "amax", "speed", "stroke"):
                    val, ref = values(mode, metric), values("mimo", metric)
                    b[metric] = val.mean()
                    if metric in ("pos", "acc", "tilt", "rod"):
                        b[metric + "_gain_pct"] = 100. * (1. - val.mean() / ref.mean())
                        b[metric + "_wins"] = (val < ref).sum() if mode != "mimo" else None
                b["joint_wins"] = (np.count_nonzero(
                    (values(mode, "pos") <= values("mimo", "pos")) &
                    (values(mode, "acc") < values("mimo", "acc"))) if mode != "mimo" else None)
                summary.append(b)
    return summary


def write(suffix, rows):
    with (OUT / f"intersample{suffix}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    extension.check_lock()
    print("ZOH check", verify_discretization(), flush=True)
    frozen = {}
    for domain in "GH":
        # Do not invoke the automatic training-cache builder on a missing cache.
        assert (OUT / f"arr_{domain}_base_6_2.25.npz").is_file()
        frozen[domain] = {
            "mimo": experiment.chosen(domain, "mimo")[0],
            "main": experiment.chosen(domain, "main")[0],
            "strict": np.load(OUT / f"per_{domain}_{extension.strict[domain]}.npy", allow_pickle=False),
        }
    jobs = [(job[0], job[3], frozen[job[0][0]]) for job in formal.jobs("compare")]
    assert len(jobs) == 28
    rows, checks, spectra = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (r, c, spec) in enumerate(pool.map(run_case, jobs), start=1):
            rows.extend(r)
            checks.extend(c)
            spectra.extend(spec)
            print(i, r[0]["name"], flush=True)
    assert len(rows) == 252 and len(checks) == len(spectra) == 84
    summary = summarize(rows)
    write("", rows)
    write("_check", checks)
    write("_summary", summary)
    write("_spectrum", spectra)
    for r in summary:
        print(*(r[k] for k in ("domain", "plant", "hz", "mode", "pos", "acc", "tilt", "rod", "joint_wins")))


if __name__ == "__main__":
    main()
