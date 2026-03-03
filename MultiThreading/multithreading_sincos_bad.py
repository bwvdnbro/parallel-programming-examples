#!/usr/bin/env python3

import numpy as np
from concurrent.futures import ThreadPoolExecutor

size = 100000
delta_angle = np.pi / size
result = 0.

def add_term(i):
    global delta_angle, result
    angle = np.floor(i // 2) * delta_angle
    if i%2 == 0:
      result += np.cos(angle)**2
    else:
      result += np.sin(angle)**2

if __name__ == "__main__":

  with ThreadPoolExecutor(16) as pool:
    pool.map(add_term, range(size))

  print(f"Final result: {result}")
