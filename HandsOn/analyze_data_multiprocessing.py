#!/usr/bin/env python3

"""
Comprehensive Artiverse Survey Toolkit (CAST)

Creates a projection image for all 1000 images in the CAS, and performs
a Sersic fit. Collects all images onto a single web page, and produces
a scatter plot of the Sersic parameters.

This version builds on top of the refactored version and adds single
node parallelization using multiprocessing.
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

import multiprocessing as mp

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


# this is the body of the original first loop
# it is now a function, so that Pool.map() can be used
def get_minmax(image):
    _, _, img = read_fits(image)
    return img.min(), img.max()


# this is the body of the second loop
def plot_and_fit(params):
    i, image, minmax = params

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

    return params[2], params[1]


if __name__ == "__main__":
    all_minmax = None  # for plotting
    imagenames = sorted(glob.glob(f"{data_path}/*.fits"))[0:20]
    with mp.Pool(16) as pool:
        all_minmax = np.array(pool.map(get_minmax, imagenames))
    # Pool.map returns a list of pairs
    # by wrapping the return value of Pool.map() into a numpy.array,
    # we can rely on numpy to compute the global minimum and maximum
    # note that this calculation is still done in serial, we have only
    # parallelized the reading and minmax calculation for the FITS files
    minmax = [all_minmax[:, 0].min(), all_minmax[:, 1].max()]

    # Pool.map requires a simple list of input arguments for the function,
    # while we need to pass on three values to plot_and_fit
    # we compose a special list of arguments here
    input_params = [(i, image, minmax) for i, image in enumerate(imagenames)]

    all_params = None
    with mp.Pool(16) as pool:
        all_params = pool.map(plot_and_fit, input_params)
    ns = [e[0] for e in all_params]
    rss = [e[1] for e in all_params]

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

    fig, ax = pl.subplots(1, 1, figsize=(5.0, 5.0))
    ax.plot(ns, rss, ".")
    ax.set_xlabel("Sersic n")
    ax.set_ylabel("Seric rs")
    pl.tight_layout()
    pl.savefig(f"{output_path}/sersic.png", dpi=100)
