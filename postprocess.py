import numpy as np
import pandas as pd
from math import pi, gamma

radius = 1e-4
ndim = 1
nball_volume = pi**(0.5 * ndim) / gamma(0.5 * ndim + 1) * radius**ndim

# Load CSV
output = pd.read_csv("output.csv")

# Subset: distance > radius
subset = output[output["distance"] > radius]

# tapply(subset$depth, subset$ns_run_id, max)
# → groupby("run_id")["depth"].max()
result = subset.groupby("run_id")["depth"].max()

depth = result.mean()
h = -depth - np.log(nball_volume)
sem = result.std(ddof=1) / np.sqrt(len(result))

print(f"depth = {depth} nats.")
print(f"H(theta | d) = {h} +- {sem} nats.")

