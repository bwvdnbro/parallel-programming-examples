#!/usr/bin/env python3

"""
Comprehensive Artiverse Survey Toolkit (CAST)

Creates a projection image for all 1000 images in the CAS, and performs
a Sersic fit. Collects all images onto a single web page, and produces
a scatter plot of the Sersic parameters.

This version builds on the refactored version and adds MPI parallelization.
"""

import numpy as np
import glob
from astropy.io import fits
import astropy.units as u
import astropy.wcs as wcs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl
import scipy.optimize as opt

from mpi4py import MPI

MPI_comm = MPI.COMM_WORLD
MPI_rank = MPI_comm.Get_rank()
MPI_size = MPI_comm.Get_size()

data_path = "Data"
output_path = "Output2"


def sersic(r, I0, rs, n):
    return I0 * np.exp(-((r / rs) ** (1.0 / n)))


def read_fits(filename):
    hdul = fits.open(filename)
    w = wcs.WCS(hdul[0].header)
    distance = hdul[0].header["DISTANCE"] * u.Mpc
    dax = w.wcs.cdelt[0] * u.degree
    day = w.wcs.cdelt[1] * u.degree
    dx = (dax.to(u.radian) * distance).to(u.kpc, equivalencies=u.dimensionless_angles())
    dy = (day.to(u.radian) * distance).to(u.kpc, equivalencies=u.dimensionless_angles())

    ny, nx = hdul[0].data.shape
    imgcoordx = np.linspace(0.0, dx * nx, nx) - 0.5 * dx * nx
    imgcoordy = np.linspace(0.0, dy * ny, ny) - 0.5 * dy * ny
    imgx, imgy = np.meshgrid(imgcoordx, imgcoordy)
    return imgx, imgy, hdul[0].data


if __name__ == "__main__":
    minmax = None  # for plotting
    imagenames = sorted(glob.glob(f"{data_path}/*.fits"))
    # make sure every MPI rank only does a part of the list of files
    # no need to communicate: np.array_split will produce the same
    # result on all ranks
    local_imagenames = np.array_split(imagenames, MPI_size)[MPI_rank]
    for image in local_imagenames:
        _, _, img = read_fits(image)
        if minmax is None:
            minmax = [img.min(), img.max()]
        else:
            minmax[0] = min(minmax[0], img.min())
            minmax[1] = max(minmax[1], img.max())
    # minmax contains the extrema on this rank, but we want the global
    # extrema. This is an all-to-all reduction.
    global_min = MPI_comm.allreduce(minmax[0], op=min)
    global_max = MPI_comm.allreduce(minmax[1], op=max)

    ns = []
    rss = []
    # i still needs to go from 0 to 999, but we only want to process
    # the files actually assigned to this rank.
    # here, a dirty trick is used to skip all the iterations for files
    # not belonging to this rank
    for i, image in enumerate(imagenames):
        if not image in local_imagenames:
            continue
        x, y, img = read_fits(image)
        fig, ax = pl.subplots(1, 2, figsize=(10.0, 5.0))

        ax[0].contourf(
            x,
            y,
            img,
            levels=np.linspace(minmax[0], minmax[1], 1000),
            cmap="nipy_spectral",
        )
        ax[0].set_title(f"CAS {i:03d}")
        ax[0].set_xlabel("x [kpc]")
        ax[0].set_ylabel("y [kpc]")

        r = np.sqrt(x**2 + y**2)
        params, _ = opt.curve_fit(
            sersic, r.flatten(), img.flatten(), p0=(5.0, 1.0, 2.0), maxfev=10000
        )
        ns.append(params[2])
        rss.append(params[1])
        ax[1].plot(r.flatten(), img.flatten(), ".")
        rref = np.linspace(r.min(), r.max(), 100)
        ax[1].plot(
            rref,
            sersic(rref.value, *params),
            "-",
            label=f"n = {params[2]:.2f}, rs = {params[1]:.2f}",
        )
        ax[1].set_xlabel("r [kpc]")
        ax[1].set_ylabel("I [EM]")
        ax[1].legend(loc="upper right")

        pl.tight_layout()
        pl.savefig(f"{output_path}/img_{i:03d}.png", dpi=100)
        pl.close()

    # only rank 0 needs to produce the final plot, so here an all-to-1 communication
    # is used to collect all the results onto rank 0 (the "root")
    all_ns = MPI_comm.gather(ns, root=0)
    all_rss = MPI_comm.gather(rss, root=0)

    # all the remaining work is serial and should only be done by one rank
    # we use rank 0 so that the script still works if you run it with 1 process
    if MPI_rank == 0:
        htmlfile = open(f"{output_path}/CAS.html", "w")
        htmlfile.write(
            '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CAS</title></head><body>'
        )
        htmlfile.write("<h1>CAS galaxies</h1>")
        for i, image in enumerate(imagenames):
            htmlfile.write(f'<h2>CAS {i:03d}</h2><p><img src="img_{i:03d}.png"/></p>')
        htmlfile.write("<h1>Sersic parameters</h1>")
        htmlfile.write('<p><img src="sersic.png"/></p>')
        htmlfile.write("</body></html>")
        htmlfile.close()

        ns = [e for ans in all_ns for e in ans]
        rss = [e for arss in all_rss for e in arss]

        fig, ax = pl.subplots(1, 1, figsize=(5.0, 5.0))
        ax.plot(ns, rss, ".")
        ax.set_xlabel("Sersic n")
        ax.set_ylabel("Seric rs")
        pl.tight_layout()
        pl.savefig(f"{output_path}/sersic.png", dpi=100)
