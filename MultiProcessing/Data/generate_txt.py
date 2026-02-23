#!/usr/bin/env python3

import numpy as np

if __name__ == "__main__":

    xs = np.linspace(0.0, 1.0, 1000)
    for i in range(100):
        coeff = 2.0 * np.random.random(4) - 1.0
        ys = coeff[0] * xs**3 + coeff[1] * xs**2 + coeff[2] * xs + coeff[3]

        np.savetxt(f"data_{i:03d}.txt", np.array([xs, ys]).T)
