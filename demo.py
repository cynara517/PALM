"""Run one CPU epoch per task on generated signals in an isolated workspace."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def make_example() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    t = np.arange(46, 121)
    frames = []
    for batch in range(1, 13):
        offset = rng.normal(0, 0.25, size=14)
        phase = np.maximum(t - 68, 0)[:, None]
        frequencies = np.linspace(0.025, 0.075, 14)
        signals = offset + np.sin(phase * frequencies)
        signals += rng.normal(0, 0.06, size=signals.shape)
        frame = pd.DataFrame(signals, columns=[f"X{i}" for i in range(1, 15)])
        frame["X15"] = 0.6 * frame["X1"] - 0.25 * frame["X8"] + 0.2 * offset[3]
        frame.insert(0, "Time(h)", t)
        frame.insert(0, "Batch", batch)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    source = Path(__file__).resolve().parent
    result_root = source / "results"
    result_root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="demo-", dir=result_root))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="palm-demo-") as tmp:
        work = Path(tmp)
        for module in ("batch_data", "graphs", "layers", "model", "packing", "phase", "prepare_data",
                       "prior", "settings", "train", "windows"):
            shutil.copyfile(source / f"{module}.py", work / f"{module}.py")
        (work / "datasets").mkdir()
        make_example().to_csv(work / "datasets" / "EP.csv", index=False)
        subprocess.run([sys.executable, "prepare_data.py", "--datasets", "EP"], cwd=work, env=env, check=True)
        subprocess.run(
            [sys.executable, "train.py", "--dataset", "EP", "--mode", "all", "--horizons", "3",
             "--ss-epochs", "1", "--forecast-epochs", "1", "--device", "cpu", "--output-dir", str(output)],
            cwd=work, env=env, check=True,
        )
    print(f"Synthetic example results: {output}")


if __name__ == "__main__":
    main()
