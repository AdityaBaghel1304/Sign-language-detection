
import os, numpy as np
DATA_PATH = "MP_Data"
actions = sorted([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH,d))])
counts = {}
for a in actions:
    files = [f for f in os.listdir(os.path.join(DATA_PATH,a)) if f.endswith(".npy")]
    counts[a] = len(files)
print("Class counts:")
for k in sorted(counts):
    print(k, counts[k])
print("\nClasses with <2 samples:")
print([k for k,v in counts.items() if v<2])
PY
