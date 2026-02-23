#!/usr/bin/env python3

"""
Find the curve from the Data that has the maximum area under the curve
"""

import numpy as np
import glob
import os

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def get_area(input_file):
  data = np.loadtxt(input_file)
  dx = data[1:,0] - data[:-1,0]
  dy = data[1:,1] - data[:-1,1]
  area = 0.5 * dx * dy
  return area.sum()

if __name__ == "__main__":

  # point to point communication: 1 rank sends to 1 other rank
  # in this case rank 0 is in charge of creating the chunks, other ranks just wait to receive their chunk
  # IMPORTANT: this code still works when there is only 1 rank (rank 0)!
  files_for_rank = None
  if rank == 0:
    files = sorted(glob.glob("Data/*.txt"))
    files = np.array(files)
    files_per_rank = np.array_split(files, size)
    for i in range(1, size):
      # rank 0 sends to rank i
      comm.send(files_per_rank[i], dest=i, tag=0)
    files_for_rank = files_per_rank[0]
  else:
    # this rank receives from rank 0
    # to show that it is possible, we use non-blocking communication
    req = comm.irecv(source=0, tag=0)
    # here we could do something else while we wait for the message to arrive, like count
    counter = 0
    done, files_for_rank = req.test()
    while not done:
      counter += 1
      done, files_for_rank = req.test()
    print(f"Rank {rank} counted to {counter} while waiting for data to arrive")

  #print(f"Rank {rank}: {files_for_rank}")

  max_area = 0.
  max_area_file = None
  for file in files_for_rank:
    area = get_area(file)
    #print(f"Rank {rank}: {file} -> {area}")
    if max_area_file is None or area > max_area:
      max_area = area
      max_area_file = file

  #print(f"Rank {rank}: max area: {max_area} -> {max_area_file}")

  # collective communication: every rank sends its result to every other rank
  # we could also gather all the results on rank 0 (use gather(root=0) instead of allgather())
  # we could also let MPI handle the max operation (use reduce() with a custom operation)
  max_data = comm.allgather((max_area, max_area_file))
  #print(f"Rank {rank}: {max_data}")
  max_area = 0.
  max_area_file = None
  for area, file in max_data:
    if max_area_file is None or area > max_area:
      max_area = area
      max_area_file = file

  # use a barrier to make sure each rank prints in order
  for irank in range(size):
    if irank == rank:
      print(f"Rank {rank}: max area: {max_area} -> {max_area_file}")
    comm.Barrier()
