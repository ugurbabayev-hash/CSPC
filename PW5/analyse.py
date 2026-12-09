import numpy as np
import pandas as pd
from pathlib import Path

VP = 6.2
VS = 3.6
LOW = 0.5
HIGH = 10


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, seconds=0.5):
    w = max(1, int(seconds * fs))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def first_arrival(t, env, threshold, after=-np.inf):
    indices = np.flatnonzero((env > threshold) & (t > after))

    if len(indices) == 0:
        raise ValueError("No arrival detected")

    return t[indices[0]]


def analyse(csv_file):
    d = pd.read_csv(csv_file)

    t = d["time_s"].to_numpy()
    Z = d["Z"].to_numpy()
    N = d["N"].to_numpy()
    E = d["E"].to_numpy()

    fs = 1 / (t[1] - t[0])

    Zf, Nf, Ef = [
        bandpass(x, fs, LOW, HIGH) for x in (Z, N, E)
    ]

    H = np.hypot(Nf, Ef)

    envZ = envelope(Zf, fs)
    envH = envelope(H, fs)

    tP = first_arrival(t, envZ, 0.05 * envZ.max())
    tS = first_arrival(t, envH, 0.10 * envH.max(), tP + 2)

    R = (tS - tP) / (1 / VS - 1 / VP)
    origin = tP - R / VP
    uncertainty = 1 / (1 / VS - 1 / VP)

    PGV = np.hypot(N, E).max() * 100
    M = (np.log10(PGV) + np.log10(R) + 1) / 0.55

    return {
        "file": Path(csv_file).name,
        "tP": round(tP, 2),
        "tS": round(tS, 2),
        "R_km": round(R, 2),
        "origin_s": round(origin, 2),
        "uncertainty_km": round(uncertainty, 2),
        "PGV_cm_s": round(PGV, 4),
        "M": round(M, 2)
    }


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)

    files = [
        "data/seismogram_A.csv",
        "data/seismogram_B.csv"
    ]

    results = pd.DataFrame([analyse(file) for file in files])

    results.to_csv("results/events.csv", index=False)
    print(results.to_string(index=False))
    print("Analysis completed.")