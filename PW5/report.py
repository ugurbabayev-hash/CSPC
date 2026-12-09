import pandas as pd
from pathlib import Path

events = pd.read_csv("results/events.csv")

lines = ["SEISMIC EVENT ANALYSIS REPORT", "=" * 40, ""]

for _, event in events.iterrows():
    lines.extend([
        f"Event: {event['file']}",
        f"P arrival: {event['tP']:.2f} s",
        f"S arrival: {event['tS']:.2f} s",
        f"Distance: {event['R_km']:.2f} km",
        f"Origin time: {event['origin_s']:.2f} s",
        f"Distance uncertainty: +/- {event['uncertainty_km']:.2f} km",
        f"PGV: {event['PGV_cm_s']:.4f} cm/s",
        f"Magnitude: {event['M']:.2f}",
        ""
    ])

closest = events.loc[events["R_km"].idxmin()]
strongest = events.loc[events["M"].idxmax()]

lines.append(f"Closest earthquake: {closest['file']}")
lines.append(f"Strongest earthquake: {strongest['file']}")

report = "\n".join(lines)

Path("results/report.txt").write_text(report + "\n")

print(report)
print("\nReport saved successfully.")