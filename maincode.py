import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

R = int(sys.argv[1]) if len(sys.argv) > 1 else 102303229
DATA_PATH = "data.csv"

# roll based parameters
a_r = 0.05 * ((R % 7) + 1)
b_r = 0.3 * ((R % 5) + 1)

print(f"Roll {R} -> a_r={a_r:.4f}, b_r={b_r:.4f}")

if not os.path.exists(DATA_PATH):
    print("Data file not found")
    sys.exit()

# load data (handles encoding + warning)
df = pd.read_csv(DATA_PATH, encoding="latin1", low_memory=False)

# get NO2 column
if "no2" not in df.columns:
    print("no2 column not found")
    sys.exit()

x = pd.to_numeric(df["no2"], errors="coerce").dropna().to_numpy()
print("Valid samples:", x.size)

# transformation
z = x + a_r * np.sin(b_r * x)

# save histogram (no pause)
plt.figure(figsize=(8,4))
plt.hist(z, bins=60)
plt.title(f"Histogram (roll {R})")
plt.xlabel("z")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(f"hist_{R}.png")
plt.close()

# parameter estimation
mu = np.mean(z)
var = np.mean((z - mu)**2)

lam = 1 / (2 * var)
c = np.sqrt(lam / np.pi)

print("Results")
print(f"mu = {mu:.6f}")
print(f"lambda = {lam:.6f}")
print(f"c = {c:.6f}")

# save output
pd.DataFrame([{
    "roll": R,
    "a_r": a_r,
    "b_r": b_r,
    "mu": mu,
    "lambda": lam,
    "c": c
}]).to_csv(f"Result_{R}.csv", index=False)

