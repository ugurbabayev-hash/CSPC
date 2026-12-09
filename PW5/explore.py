import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import find_peaks, spectrogram
from analyse import bandpass, envelope, analyse, LOW, HIGH

Path("figures").mkdir(exist_ok=True)

file = "data/seismogram_A.csv"
d = pd.read_csv(file)

t = d["time_s"].to_numpy()
Z, N, E = [d[c].to_numpy() for c in ["Z", "N", "E"]]
fs = 1 / (t[1] - t[0])


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


# Step 1 - Raw record and quiet period
print("Sampling rate:", fs)
print("Samples:", len(t))

for limit, name in [(None, "S1_record"), (60, "S1_quiet")]:
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7))

    mask = t < limit if limit is not None else np.ones(len(t), dtype=bool)

    for ax, x, channel in zip(axes, [Z, N, E], ["Z", "N", "E"]):
        ax.plot(t[mask], x[mask] * 1000, linewidth=0.7)
        ax.set_ylabel(f"{channel} (mm/s)")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Seismogram A" if limit is None else "First 60 seconds")
    save(name)


# Step 2 - FFT
X = np.fft.fft(Z)
f = np.fft.fftfreq(len(Z), d=1/fs)
amp = 2 * np.abs(X) / len(Z)

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(amp)
axes[0].set_xlabel("FFT index")
axes[0].set_ylabel("Amplitude (m/s)")
axes[0].set_title("FFT versus index")

order = np.argsort(f)
axes[1].plot(f[order], amp[order])
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (m/s)")
axes[1].set_title("FFT versus frequency")

save("S2_fft")


def spectrum(x):
    freq = np.fft.fftfreq(len(x), d=1/fs)
    amplitude = 2 * np.abs(np.fft.fft(x)) / len(x)
    mask = freq > 0
    return freq[mask], amplitude[mask]


fq, aq = spectrum(Z[t < 60])
ff, af = spectrum(Z)

plt.figure(figsize=(10, 5))
plt.loglog(fq, aq, label="First 60 seconds")
plt.loglog(ff, af, label="Whole record")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (m/s)")
plt.title("Background noise and earthquake spectrum")
plt.legend()
plt.grid(alpha=0.3)
save("S2_spectrum")

print("Quiet spectrum peak:", fq[np.argmax(aq)], "Hz")


# Step 3 - Inverse FFT and filtering
print("FFT reconstruction:",
      np.allclose(Z, np.fft.ifft(X).real))

Zf, Nf, Ef = [
    bandpass(x, fs, LOW, HIGH) for x in (Z, N, E)
]

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7))

for ax, x, title in zip(
    axes,
    [Z, Zf, Z - Zf],
    ["Original Z", "Filtered Z", "Removed frequencies"]
):
    ax.plot(t, x * 1000, linewidth=0.7)
    ax.set_title(title)
    ax.set_ylabel("Velocity (mm/s)")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")
save("S3_filter")


# Step 4 - Envelopes
H = np.hypot(Nf, Ef)
envZ = envelope(Zf, fs, 0.5)
envH = envelope(H, fs, 0.5)

plt.figure(figsize=(11, 5))
plt.plot(t, envZ * 1000, label="Vertical")
plt.plot(t, envH * 1000, label="Horizontal")
plt.xlabel("Time (s)")
plt.ylabel("Envelope (mm/s)")
plt.title("Vertical and horizontal envelopes")
plt.legend()
plt.grid(alpha=0.3)
save("S4_envelopes")

plt.figure(figsize=(11, 5))

for window in [0.05, 0.5, 5]:
    plt.plot(t, envelope(Zf, fs, window) * 1000,
             label=f"{window} s")

plt.xlabel("Time (s)")
plt.ylabel("Envelope (mm/s)")
plt.title("Effect of envelope window size")
plt.legend()
plt.grid(alpha=0.3)
save("S4_windows")


# Step 5 - Arrival times
event = analyse(file)
tP = event["tP"]
tS = event["tS"]

peaks, _ = find_peaks(envH)
peak = peaks[np.argmax(envH[peaks])]
t_peak = t[peak]

print("P arrival:", tP)
print("S arrival:", tS)
print("Horizontal envelope maximum:", t_peak)
print("Peak delay:", t_peak - tS)

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7))

for ax, x, channel in zip(axes, [Z, N, E], ["Z", "N", "E"]):
    ax.plot(t, x * 1000, linewidth=0.7)
    ax.axvline(tP, color="green", linestyle="--", label="P arrival")
    ax.axvline(tS, color="red", linestyle="--", label="S arrival")
    ax.set_ylabel(f"{channel} (mm/s)")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")
fig.suptitle("P and S wave arrivals")
save("S5_arrivals")

plt.figure(figsize=(11, 5))
plt.plot(t, envH * 1000, label="Horizontal envelope")
plt.axvline(tS, color="red", linestyle="--", label="S arrival")
plt.axvline(t_peak, color="green", linestyle="--", label="Maximum")
plt.xlabel("Time (s)")
plt.ylabel("Envelope (mm/s)")
plt.title("Arrival time versus maximum shaking")
plt.legend()
plt.grid(alpha=0.3)
save("S5_peak")


# Step 6 - Distance and origin time
print("Distance (km):", event["R_km"])
print("Distance uncertainty (km):", event["uncertainty_km"])
print("Origin time (s):", event["origin_s"])


# Step 7 - Spectrogram
freq, ts, S = spectrogram(Z, fs=fs, nperseg=256)
mask = freq <= 10

plt.figure(figsize=(11, 5))
plt.pcolormesh(
    ts, freq[mask],
    10 * np.log10(np.maximum(S[mask], 1e-30)),
    shading="auto",
    cmap="viridis"
)

plt.colorbar(label="Power spectral density (dB)")
plt.axvline(tP, color="white", linestyle="--", label="P arrival")
plt.axvline(tS, color="red", linestyle="--", label="S arrival")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title("Spectrogram of raw Z channel")
plt.legend()
save("S7_spectrogram")


# Step 8 - Magnitude
print("PGV (cm/s):", event["PGV_cm_s"])
print("Magnitude:", event["M"])
print("PGV factor for M + 1:", 10**0.55)
print("Magnitude error without distance correction:",
      np.log10(2) / 0.55)

print("Exploration completed.")