"""Two-pole plant mismatch with all parameters of the controller kept nominal."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
import policy as p
import micro
import micro_noise
import lifted
import formal
import control as ctrl
import arrival
import numpy as np
from intersample import H, TAU1, TAU2, LAG1, LIMIT, RATE

CASES = (("nominal", 1., 0), ("fast", .8, 0), ("slow", 1.2, 0),
         ("delay_pm", 1., 2), ("delay_mp", 1., -2))
OUT = p.OUT


def loop(d, r, noise, reg, tail, target, T, W, factor, shift):
    # The observer and optimizer see only the nominal delay and nominal two poles.
    F, G = lifted.lift(d, True)
    Q = arrival.metric(T, W)
    Q[:, 5:] *= tail
    ctrl.LIMIT, ctrl.RATE = LIMIT, RATE
    box = ctrl.Box()
    h = np.zeros((7, 6))
    est = np.zeros(6)
    r = np.clip(r, -LIMIT, LIMIT)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(r, ((47, 0), (0, 0)), mode="edge"),
                                                      48, axis=0)
    v = abs(window - r[:, :, None]).max((1, 2))
    n = len(r) - 1
    idx = np.arange(6)
    # External plant has its own z. Only its measured rod coordinates enter h[0].
    X = np.zeros((n * 10 + 1, 6))
    z = np.zeros(6)
    tau = factor * TAU2
    b = np.exp(-H / tau)
    c = TAU1 * (LAG1 - b) / (TAU1 - tau)
    outputs = np.zeros_like(X)
    commands = np.zeros((n + 6, 6))  # explicit zero prefix s[-6],...,s[-1]
    phase = np.arange(10)[:, None] - shift * np.array([1, -1, 1, -1, 1, -1])
    offset = 6 - d + phase // 10
    weight = ((phase % 10) + .5) / 10
    assert offset.min() >= 1 and offset.max() <= 6
    mismatch = 0.
    for k in range(n):
        h[0] = .25 * (X[k*10] + noise[k]) + .75 * est
        free = F @ h.ravel()
        B = (Q[k] @ G).reshape(-1, 30)
        P = B.T @ G.reshape(-1, 30) + reg * ctrl.SMOOTH
        g = B.T @ (free - target[k]).ravel()
        g[:6] -= reg * (h[2] - h[3])
        delta = box.solve(P, g, h[2])
        rad = max(.975 * abs(h[2] - r[k]).max(), 2 * v[k])
        raw = np.clip(h[2] + np.clip(delta, -RATE, RATE), -LIMIT, LIMIT)
        cmd = np.clip(raw, r[k] - rad, r[k] + rad)
        commands[6 + k] = cmd
        # Shift the delayed interpolated signal by integer 5 ms samples across boundaries.
        new = commands[k + offset, idx]
        last = commands[k + offset - 1, idx]
        inputs = last + weight * (new - last)
        new0, last0 = h[d + 1, idx], h[d + 2, idx]
        zn = h[1]
        mismatch = max(mismatch, abs(zn - z).max())
        for i in range(10):
            u0 = last0 + ((i + .5) / 10) * (new0 - last0)
            zn = u0 + LAG1 * (zn - u0)
            j = k * 10 + i
            u = inputs[i]
            outputs[j+1] = u
            step = (1. - b) * (u - X[j]) + c * (z - u)
            z = u + LAG1 * (z - u)
            X[j+1] = np.clip(X[j] + np.clip(step, -RATE/10, RATE/10), -LIMIT, LIMIT)
        est = np.clip(free[0], -LIMIT, LIMIT)
        h[1] = zn
        h[3:] = h[2:6]
        h[2] = cmd
    # Independent check by delaying the complete 200 Hz undelayed command series.
    interp = (commands[5:-1, None] + ((np.arange(10) + .5) / 10)[None, :, None] *
              (commands[6:, None] - commands[5:-1, None])).reshape(-1, 6)
    for j, lag in enumerate(10*d + shift * np.array([1, -1, 1, -1, 1, -1])):
        assert (outputs[1:lag+1, j] == 0).all()
        np.testing.assert_array_equal(outputs[lag+1:, j], interp[:-lag, j])
    peak = abs(np.diff(outputs, axis=0)).max() * 200
    assert box.fails == 0 and peak <= .9 + 1e-9
    assert abs(np.diff(X, axis=0)).max() * 200 <= .9 + 1e-9 and abs(X).max() <= LIMIT + 1e-9
    return X[:-1], peak, mismatch


def job(spec):
    name, seed, (case, factor, shift) = spec
    dom = name[0]
    prefix = micro_noise.prefix(name, "std")
    original = p.load
    try:
        p.load = lambda key, interp="std": prefix
        fine, y, m, r, noise, d, b, prev, vec, ell, T, W = micro.load_segment(name, 500, 65, seed, 125)
    finally:
        p.load = original
    rows = []
    reg, tail = micro.setting(dom)
    for mode, weights in (("mimo", vec), ("micro", np.load(OUT / f"micro_{dom}.npy"))):
        target = ell.copy()
        target[:, 1:5] += micro.change(prev, m, weights)
        X, peak, dz = loop(d, r, noise, reg, tail, target, T, W, factor, shift)
        e, tilt, fk = micro.actual_metrics(fine, X)
        rows.append(dict(name=name, domain=dom, mode=mode, case=case, start=500, seed=seed,
                         tau2_scale=factor, delay_first_leg_ms=shift*5, reg=reg, tail=tail,
                         subpeak=peak, z_gap_m=dz, fk=fk, **micro.scores(e, tilt, X, 200)))
    return rows


def main():
    jobs = [(name, 12131+i, case) for case in CASES for i, name in enumerate(formal.G + formal.H)
            if name[0] == "G" or name in ("H01", "H05", "H09", "H13", "H17", "H21")]
    rows = []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        for i, pair in enumerate(pool.map(job, jobs), 1):
            rows.extend(pair)
            if i % 13 == 0:
                print("Pairs complete", i, flush=True)
    ref = {}
    for source, mode in (("foh_test.csv", "mimo"), ("micro.csv", "micro")):
        with (OUT / source).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["mode"] == mode and r["start"] == "500":
                    if mode == "mimo" and float(r["reg"]) != micro.setting(r["domain"])[0]:
                        continue
                    ref[r["name"], mode] = r
    nominal = [r for r in rows if r["case"] == "nominal"]
    assert len(rows) == 130 and len(nominal) == 26
    for k in ("pos", "acc", "tilt", "rod", "p95", "a95", "speed", "stroke"):
        error = max(abs(r[k] - float(ref[r["name"], r["mode"]][k])) for r in nominal)
        print(k, error)
        assert error < 1e-7
    with (OUT / "micro_mismatch.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for dom in "GH":
        for case, _, _ in CASES:
            g = [r for r in rows if r["domain"] == dom and r["case"] == case]
            x, y = [np.array([[r[k] for k in ("pos", "acc", "tilt")] for r in g if r["mode"] == mode])
                    for mode in ("mimo", "micro")]
            print(dom, case, x.mean(0).round(4), y.mean(0).round(4),
                  (100 * (1-y.mean(0)/x.mean(0))).round(3), sum((y[:, 0] <= x[:, 0]) & (y[:, 1] < x[:, 1])))


if __name__ == "__main__":
    main()
