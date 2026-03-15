import numpy as np
import os
X = np.load("data/X.npy")
y = np.load("data/y.npy")

print(X.shape)
print(y.shape)

print(os.getcwd())