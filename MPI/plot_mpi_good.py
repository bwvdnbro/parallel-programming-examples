#!/usr/bin/env python3

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl
import os
import glob

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def plot_file(input_file, output_file):
    data = np.loadtxt(input_file)
    pl.plot(data[:, 0], data[:, 1])
    pl.tight_layout()
    pl.savefig(output_file, dpi=300, bbox_inches="tight")
    pl.close()

if __name__ == "__main__":

  files = [(f, f"Output/{os.path.splitext(os.path.basename(f))[0]}.png") for f in sorted(glob.glob("Data/*.txt"))]

  # make the different ranks do something different!
  nfile = len(files)
  files_per_rank = nfile // size + ((nfile % size) > 0)
  beg = rank * nfile
  end = min(nfile, (rank + 1) * nfile)

  for input_file, output_file in files[beg:end]:
    plot_file(input_file, output_file)
