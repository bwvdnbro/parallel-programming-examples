#!/usr/bin/env python3

"""
Create a plot of the values in input (.txt file) and save as output (.png file).
"""

import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl
import os


def plot_file(input_file, output_file):
    data = np.loadtxt(input_file)
    pl.plot(data[:, 0], data[:, 1])
    pl.tight_layout()
    pl.savefig(output_file, dpi=300, bbox_inches="tight")
    pl.close()


class FileExtensionValidator(argparse.Action):
    def __init__(self, option_strings, dest, required, extension, should_exist=False):
        super().__init__(option_strings, dest, required=required)
        self._extension = extension
        self._should_exist = should_exist

    def __call__(self, parser, namespace, values, option_string=None):
        if not values.endswith(self._extension):
            raise argparse.ArgumentError(self, f"Not a {self._extension} file")
        if self._should_exist and not os.path.exists(values):
            raise argparse.ArgumentError(self, f"File {values} does not exist")
        setattr(namespace, self.dest, values)


if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "input", action=FileExtensionValidator, extension=".txt", should_exist=True
    )
    argparser.add_argument("output", action=FileExtensionValidator, extension=".png")
    args = argparser.parse_args()

    plot_file(args.input, args.output)
