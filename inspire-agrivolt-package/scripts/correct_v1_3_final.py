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
    """Replace a single variable in an existing zarr store and reconsolidate.

    Writes the full array to a temporary zarr first (while the source variable
    still exists for any lazy reads), then atomically swaps directories so we
    never delete-before-read into zarr fill NaNs.
    """
    name = da.name
    if name is None:
        raise ValueError("DataArray must have a name")

    # Preserve encoding from the live variable when possible.
    write_da = da
    existing = store / name
    if existing.exists():
        src = xr.open_zarr(store, consolidated=True)
        if name in src:
            orig = src[name]
            enc: dict = {}
            if orig.encoding:
                for key in ("dtype", "_FillValue", "chunks"):
                    if key in orig.encoding:
                        enc[key] = orig.encoding[key]
            if enc:
                write_da = da.copy()
                write_da.encoding = {**write_da.encoding, **enc}
        src.close()

    tmp = store.parent / f".tmp_{store.stem}_{name}.zarr"
    if tmp.exists():
        shutil.rmtree(tmp)

    write_da.to_dataset(name=name).to_zarr(tmp, mode="w", consolidated=True)

    var_dir = store / name
    if var_dir.exists():
        shutil.rmtree(var_dir)
    shutil.move(str(tmp / name), str(var_dir))
    shutil.rmtree(tmp)
    zarr.consolidate_metadata(str(store))


def correct_par(store: Path) -> None:
    ds = xr.open_zarr(store, consolidated=True)
    if "edgetoedge" not in ds or "edgetoedge_par" not in ds:
        raise KeyError(f"{store}: missing edgetoedge and/or edgetoedge_par")

    # Snapshot daytime PAR for gid 0 before overwrite (must stay unchanged).
    e0 = ds.edgetoedge.isel(gid=0).compute()
    p0_pre = ds.edgetoedge_par.isel(gid=0).compute()
    day_mask = e0.values > 0
    if not day_mask.any():
        raise AssertionError(f"{store}: no daytime samples (edgetoedge > 0) for gid 0")
    daytime_par_pre = np.array(p0_pre.values[day_mask], copy=True)

    corrected = xr.where(ds.edgetoedge == 0, 0.0, ds.edgetoedge_par)
    corrected = corrected.rename("edgetoedge_par")
    if ds.edgetoedge_par.chunks is not None:
        corrected = corrected.chunk(ds.edgetoedge_par.chunks)

    overwrite_dataarray(store, corrected)

    check = xr.open_zarr(store, consolidated=True)
    e = check.edgetoedge.isel(gid=0).compute()
    p = check.edgetoedge_par.isel(gid=0).compute()
    night = e.values == 0
    day = e.values > 0

    if night.any() and not np.all(p.values[night] == 0.0):
        raise AssertionError(f"{store}: edgetoedge_par not zero wherever edgetoedge==0")
    if day.any() and not np.all(np.isfinite(p.values[day])):
        raise AssertionError(f"{store}: daytime edgetoedge_par contains non-finite values")
    if not np.array_equal(p.values[day], daytime_par_pre):
        raise AssertionError(
            f"{store}: daytime edgetoedge_par changed vs pre-correction snapshot"
        )
    print(
        f"{store.name}: PAR checks OK "
        f"(n_night={int(night.sum())}, n_day={int(day.sum())})"
    )


def correct_acreage(store: Path) -> None:
    ds = xr.open_zarr(store, consolidated=True)
    missing = [v for v in ACRE_VARS if v not in ds]
    if missing:
        raise KeyError(f"{store}: missing {missing}")

    pre_means = {v: float(ds[v].mean().compute().item()) for v in ACRE_VARS}
    print(f"{store.name}: pre-acre means {pre_means}")
    for var, mean in pre_means.items():
        if not np.isfinite(mean):
            raise AssertionError(f"{store}: pre-correction {var} mean is not finite: {mean}")

    for var in ACRE_VARS:
        halved = (ds[var] / 2.0).rename(var)
        if ds[var].chunks is not None:
            halved = halved.chunk(ds[var].chunks)
        overwrite_dataarray(store, halved)

    post = xr.open_zarr(store, consolidated=True)
    for var in ACRE_VARS:
        post_mean = float(post[var].mean().compute().item())
        expected = pre_means[var] / 2.0
        if not np.isfinite(post_mean):
            raise AssertionError(
                f"{store}: {var} post mean is not finite (all-NaN?): {post_mean}"
            )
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
    parser.add_argument(
        "--skip-par",
        action="store_true",
        help="Skip edgetoedge_par night-zero correction",
    )
    parser.add_argument(
        "--only-acreage",
        action="store_true",
        help="Only run acreage halving (implies --skip-par; only ACRE_FIX_CONF)",
    )
    args = parser.parse_args()

    if args.only_acreage:
        args.skip_par = True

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
            if not args.skip_par:
                print(f"Correcting PAR for {store}")
                correct_par(store)
            if conf == ACRE_FIX_CONF:
                print(f"Correcting acreage for {store}")
                correct_acreage(store)
            elif args.only_acreage:
                print(f"{store.name}: --only-acreage set; skipping (not {ACRE_FIX_CONF})")

    print("All corrections complete.")


if __name__ == "__main__":
    main()
