"""
Correct already-combined final zarr stores under v1.3 (no copy; no v1.2 writes).

(a) Zero edgetoedge_par where edgetoedge == 0 (all configs).
(b) Halve annual_energy_per_acre and dc_gross_per_acre for kestrel 08.zarr
    (published/S3 config 09; PVmodule_1mxgap land-footprint fix).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from dask.distributed import Client, LocalCluster

DEFAULT_DST = "/projects/inspire/PySAM-MAPS/v1.3"
CONFS = [f"{i:02d}" for i in range(1, 12)]
ACRE_FIX_CONF = "08"
ACRE_VARS = ("annual_energy_per_acre", "dc_gross_per_acre")


def overwrite_dataarray(store: Path, da: xr.DataArray) -> None:
    """Replace a single variable in an existing zarr store and reconsolidate."""
    name = da.name
    if name is None:
        raise ValueError("DataArray must have a name")

    var_dir = store / name
    if var_dir.exists():
        shutil.rmtree(var_dir)

    write = da.to_dataset(name=name).to_zarr(store=store, mode="a", compute=False)
    write.compute()
    zarr.consolidate_metadata(str(store))


def correct_par(store: Path) -> None:
    ds = xr.open_zarr(store, consolidated=True)
    if "edgetoedge" not in ds or "edgetoedge_par" not in ds:
        raise KeyError(f"{store}: missing edgetoedge and/or edgetoedge_par")

    corrected = xr.where(ds.edgetoedge == 0, 0.0, ds.edgetoedge_par)
    corrected = corrected.rename("edgetoedge_par")
    if ds.edgetoedge_par.chunks is not None:
        corrected = corrected.chunk(ds.edgetoedge_par.chunks)

    overwrite_dataarray(store, corrected)

    # cheap check on first gid
    check = xr.open_zarr(store, consolidated=True)
    e = check.edgetoedge.isel(gid=0).compute()
    p = check.edgetoedge_par.isel(gid=0).compute()
    night = e.values == 0
    if night.any() and not np.all(p.values[night] == 0.0):
        raise AssertionError(f"{store}: edgetoedge_par not zero wherever edgetoedge==0")
    print(f"{store.name}: PAR night check OK (n_night={int(night.sum())})")


def correct_acreage(store: Path) -> None:
    ds = xr.open_zarr(store, consolidated=True)
    missing = [v for v in ACRE_VARS if v not in ds]
    if missing:
        raise KeyError(f"{store}: missing {missing}")

    pre_means = {v: float(ds[v].mean().compute().item()) for v in ACRE_VARS}
    print(f"{store.name}: pre-acre means {pre_means}")

    for var in ACRE_VARS:
        halved = (ds[var] / 2.0).rename(var)
        if ds[var].chunks is not None:
            halved = halved.chunk(ds[var].chunks)
        overwrite_dataarray(store, halved)

    post = xr.open_zarr(store, consolidated=True)
    for var in ACRE_VARS:
        post_mean = float(post[var].mean().compute().item())
        expected = pre_means[var] / 2.0
        if not np.isclose(post_mean, expected, rtol=1e-6, atol=0.0):
            raise AssertionError(
                f"{store}: {var} mean {post_mean} != expected half {expected}"
            )
        print(f"{store.name}: {var} mean {pre_means[var]} -> {post_mean} OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correct PAR nights and kestrel-08 acreage under v1.3 final zarrs."
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path(DEFAULT_DST),
        help="Directory containing copied NN.zarr stores (default: %(default)s)",
    )
    parser.add_argument(
        "--confs",
        nargs="+",
        default=CONFS,
        help="Config IDs to process (default: 01..11)",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=16,
        help="Dask LocalCluster workers (default: %(default)s)",
    )
    args = parser.parse_args()

    dst: Path = args.dst
    if not dst.is_dir():
        raise NotADirectoryError(f"--dst does not exist or is not a directory: {dst}")

    stores = []
    for conf in args.confs:
        conf = conf.replace(".zarr", "")
        store = dst / f"{conf}.zarr"
        if not store.is_dir():
            raise FileNotFoundError(
                f"Expected zarr missing under --dst (copy first via slurm): {store}"
            )
        stores.append((conf, store))

    with LocalCluster(n_workers=args.n_workers) as cluster, Client(cluster) as client:
        print(client.dashboard_link)
        for conf, store in stores:
            print(f"Correcting PAR for {store}")
            correct_par(store)
            if conf == ACRE_FIX_CONF:
                print(f"Correcting acreage for {store}")
                correct_acreage(store)

    print("All corrections complete.")


if __name__ == "__main__":
    main()
