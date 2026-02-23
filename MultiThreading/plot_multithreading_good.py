#!/usr/bin/env python3

"""
Run plot_file from plot.py with multiple processes using the multiprocessing module
"""

import glob
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl

from threading import Lock
from concurrent.futures import ThreadPoolExecutor

# thread lock, can only be locked by 1 thread at a time
lock = Lock()

def plot_file(input_file, output_file):
    data = np.loadtxt(input_file)
    # only one thread can plot at a time, because the plot data is in shared memory!
    with lock:
      pl.plot(data[:, 0], data[:, 1])
      pl.tight_layout()
      pl.savefig(output_file, dpi=300, bbox_inches="tight")
      pl.close()


def call_plot_file(arguments):
  plot_file(*arguments)

if __name__ == "__main__":

  files = [(f, f"Output/{os.path.splitext(os.path.basename(f))[0]}.png") for f in sorted(glob.glob("Data/*.txt"))]

  with ThreadPoolExecutor(16) as p:
    p.map(call_plot_file, files)
