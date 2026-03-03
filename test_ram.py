#!/usr/bin/env python3

import argparse
import numpy as np
import time

if __name__ == "__main__":
  argparser = argparse.ArgumentParser()
  argparser.add_argument("size", type=int)
  args = argparser.parse_args()

  x = np.zeros(args.size)
  time.sleep(5.)
  x *= 2
