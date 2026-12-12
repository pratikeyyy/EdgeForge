"""Optional whole-board GPU energy measurements. No synthetic power readings."""

import time


def energy_trial(call, counter, seconds=3.0, clock=time.perf_counter):
    initial = counter()
    start = clock()
    n = 0
    while clock() - start < seconds:
        call(n)
        n += 1
    elapsed = clock() - start
    diff = counter() - initial
    if diff <= 0 or not n:
        raise RuntimeError("Energy counter unavailable or not advancing")
    return dict(energy_mj=diff / n, board_watts=diff / 1000 / elapsed, interval_s=elapsed, calls=n)


def gpu_energy(call):
    """Require an unambiguous single physical GPU and cumulative energy support."""
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            if nv.nvmlDeviceGetCount() != 1:
                raise RuntimeError("Single physical GPU required for board measurements")
            handle = nv.nvmlDeviceGetHandleByIndex(0)
            samples = [
                energy_trial(call, lambda: nv.nvmlDeviceGetTotalEnergyConsumption(handle))
                for _ in range(3)
            ]
            return dict(energy_trials=samples, energy_mj=sorted(s["energy_mj"] for s in samples)[1])
        finally:
            nv.nvmlShutdown()
    except Exception as exc:
        return dict(energy_mj=None, energy_unavailable=str(exc))
