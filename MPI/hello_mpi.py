#!/usr/bin/env python3

"""
Very basic MPI application
"""

from mpi4py import MPI

comm = MPI.COMM_WORLD  # communicator: set of processes that can communicate
rank = comm.Get_rank() # rank: "number" of this particular process
size = comm.Get_size() # size: total number of processes that are running in parallel

if __name__ == "__main__":
  print(f"This is process {rank} out of {size} reporting for duty!")
