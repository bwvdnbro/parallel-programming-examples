#!/usr/bin/env python3

"""
Find the curve from the Data that has the maximum area under the curve
"""

import numpy as np
import glob
import os

from concurrent.futures import ThreadPoolExecutor

def get_area(input_file):
  data = np.loadtxt(input_file)
  dx = data[1:,0] - data[:-1,0]
  dy = data[1:,1] - data[:-1,1]
  area = 0.5 * dx * dy
  return input_file, area.sum()

if __name__ == "__main__":

  files = sorted(glob.glob("Data/*.txt"))

  results = None
  with ThreadPoolExecutor(16) as p:
    results = list(p.map(get_area, files))

  max_area = 0.
  max_area_file = None
  for file, area in results:
    if max_area_file is None or area > max_area:
      max_area = area
      max_area_file = file

  print(f"Max area: {max_area} -> {max_area_file}")
