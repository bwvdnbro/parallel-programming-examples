#!/usr/bin/env python3

"""
Run plot_file from plot.py with multiple processes using the multiprocessing module
"""

import multiprocessing as mp
import glob
import os

from plot import plot_file

def call_plot_file(arguments):
  #plot_file(arguments[0], arguments[1])
  # better:
  plot_file(*arguments)

if __name__ == "__main__":

  files = []
  for f in sorted(glob.glob("Data/*.txt")):
    #print(f) # to print the result of the regular expression
    name = os.path.splitext(os.path.basename(f))[0]
    #print(name) # to print the filename without directory and extension
    files.append((f, f"Output/{name}.png"))

  #exit()

  # alternative (very Python-esque):
  #files = [(f, f"Output/{os.path.splitext(os.path.basename(f))[0]}.png") for f in sorted(glob.glob("Data/*.txt"))]

  with mp.Pool(16) as p:
    p.map(call_plot_file, files)
