import json
from random import random

dataset = []

for _ in range(200):
    a = random()
    b = random()

    x = 0.0 + (a < 0.5 and b < 0.5)
    y = 1.0 - x

    entry = {
        "input": [a, b],
        "output": [x, y]
    }
    dataset.append(entry)

with open("dataset_berry.json", "w") as f:
    json.dump(dataset, f, indent=4)