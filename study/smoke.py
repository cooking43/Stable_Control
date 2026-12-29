"""Exercise the online interface on a small synthetic trajectory. No measurement files."""
from pathlib import Path
import sys
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import numpy as np
from live_micro import LiveMicro, LAG1, LAG2, COUPLING


def simulate(controller):
    x = np.zeros(6)
    z = np.zeros(6)
    trace = []
    for k in range(80):
        t = k * 0.05
        hull = [.04 * np.sin(t), .005 * np.sin(.9 * t), .004 * np.sin(1.25 * t)]
        block = controller.step(hull, x.copy())
        assert block.shape == (10, 6) and np.isfinite(block).all()
        for u in block:
            x = x + (1 - LAG2) * (u - x) + COUPLING * (z - u)
            z = u + LAG1 * (z - u)
            trace.append(x)
    states = np.stack(trace)
    assert controller.box.fails == 0
    assert 1e-3 < np.abs(states).max() <= .60
    assert np.abs(np.diff(states, axis=0)).max() * 200 <= .90000001
    return states


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that assertions are active.")
    for domain in "GH":
        regulator = LiveMicro(domain)
        first = simulate(regulator)
        regulator.reset()
        np.testing.assert_allclose(first, simulate(regulator), rtol=0., atol=1e-10)
        print(f"{domain}: passed 80 controller updates, 800 substeps and a deterministic reset.")
