#!/usr/bin/env python3

import argparse
import numpy as np

if __name__ == "__main__":
  argparser = argparse.ArgumentParser()
  argparser.add_argument("size", type=int)
  args = argparser.parse_args()

  x = np.zeros(args.size)
  x *= 2
