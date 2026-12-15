# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MindEarth
# Derived from eopf-geozarr (Development Seed for ESA), Copyright 2025 European Space Agency (ESA),
# Apache-2.0: https://github.com/EOPF-Explorer/data-model
"""
terrazarr: multiscale GeoZarr pyramids for rasters of any size.

`to_geozarr` writes an xarray object as a GeoZarr multiscale pyramid, compliant with the
zarr-conventions (multiscales, proj, spatial), in the native CRS with /2 downsampling.

Compliance features:
- _ARRAY_DIMENSIONS attributes on all arrays
- CF standard names for all variables
- grid_mapping attributes referencing CF grid_mapping variables
- GeoTransform attributes in grid_mapping variables
- Native CRS preservation (no TMS reprojection)
- Proper multiscales metadata structure

Scaling design (see CHANGELOG.md):
- one zarr store object is used for every read, write and attribute update
- level N+1 is built from level N re-opened from the store, one dask block per shard
- the dask block is derived from the shard (or shard_size), never from the tile width
- shards never exceed one slice on non-spatial dims, so task memory is bounded by shard_size²
- level pixel size is exactly 2**level times the native pixel size
"""

import dataclasses
import itertools
import numbers
import os
import time
import uuid
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

import dask
import dask.array as da
import numpy as np
import xarray as xr
import zarr
from affine import Affine
from zarr.codecs import BloscCodec
from zarr.core.sync import sync
from zarr.storage import StoreLike
from zarr.storage._common import make_store_path

from terrazarr import utils
from terrazarr.store import get_zarr_store, set_spatial_info
from terrazarr.types import (
    OverviewLevelJSON,
    StandardXCoordAttrsJSON,
    StandardYCoordAttrsJSON,
    TileMatrixJSON,
    TileMatrixLimitJSON,
    TileMatrixSetJSON,
    XarrayEncodingJSON,
)

# Official GeoZarr convention registrations (https://geozarr.org/conventions.html), at the
# released tag v0.1 of each convention.
GEOZARR_CONVENTIONS: list[dict[str, str]] = [
    {
        "schema_url": "https://raw.githubusercontent.com/zarr-conventions/multiscales/refs/tags/v0.1/schema.json",
        "spec_url": "https://github.com/zarr-conventions/multiscales/blob/v0.1/README.md",
        "uuid": "d35379db-88df-4056-af3a-620245f8e347",
        "name": "multiscales",
        "description": "Multiscale layout of zarr datasets",
    },
    {
        "schema_url": "https://raw.githubusercontent.com/zarr-conventions/proj/refs/tags/v0.1/schema.json",
        "spec_url": "https://github.com/zarr-conventions/proj/blob/v0.1/README.md",
        "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
        "name": "proj",
        "description": "Coordinate reference system information for geospatial data",
    },
    {
        "schema_url": "https://raw.githubusercontent.com/zarr-conventions/spatial/refs/tags/v0.1/schema.json",
        "spec_url": "https://github.com/zarr-conventions/spatial/blob/v0.1/README.md",
        "uuid": "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
        "name": "spatial",
        "description": "Spatial coordinate information",
    },
]
# proj and spatial apply to the arrays directly under the group that declares them, so every
# level group declares them again for its own arrays.
LEVEL_CONVENTIONS = [c for c in GEOZARR_CONVENTIONS if c["name"] in ("proj", "spatial")]

SPATIAL_DIMS = ("y", "x")

FUSE_LEVEL_1 = os.environ.get("TERRAZARR_FUSE_LEVEL_1", "1") != "0"
"""Reduce level 1 from the level-0 blocks in the same compute as the level-0 write."""

MIN_BLOCKS_FROM_STORE = int(os.environ.get("TERRAZARR_MIN_BLOCKS_FROM_STORE", "16"))
"""Below this many output shards, an overview is reduced from the in-memory parent blocks
(one task per parent shard) rather than one task per output shard, to keep parallelism."""
# Every level is written in windows of this many dask blocks (shards) per axis, one dask compute
# each, so the graph held by the client and scheduler is bounded by the window and not by the
# raster (about 40 KB per level-0 block task, 0.4 KB per overview task). Must be even so that a
# window of level-0 shards reduces onto whole level-1 shards.
WINDOW_SHARDS = int(os.environ.get("TERRAZARR_WINDOW_SHARDS", "32"))
# A non-spatial dim (bands, time) of at most this many slices that the source holds in a single
# block is kept whole in the dask block: one read, one transpose and one task write all slices,
# instead of a dask rechunk that splits the block slice by slice.
MAX_LEAD_PER_TASK = int(os.environ.get("TERRAZARR_MAX_LEAD_PER_TASK", "16"))
# An overview task checks that the parent shards it needs exist on the store before reading
# them; a region no stored object covers is reduced from the fill value without a read. Above
# this many objects per region (unsharded, small chunks) the region is read instead.
SKIP_ABSENT_SHARDS = os.environ.get("TERRAZARR_SKIP_ABSENT_SHARDS", "1") != "0"
MAX_ABSENT_CHECKS = int(os.environ.get("TERRAZARR_MAX_ABSENT_CHECKS", "16"))
# Level group attribute that records, per variable, the windows written and the completion of the
# level: {"variables": {var: {"window_shards": n, "windows": [[wy, wx], ...], "complete": bool}}}.
# Stores written before variables had their own record hold one record for the whole group, the
# completion in LEVEL_COMPLETE_ATTR (the name it had when only level 0 had windows); it is read
# as the record of every array of the group and rewritten per variable on the next write.
WINDOWS_DONE_ATTR = "terrazarr:windows_done"
LEVEL_COMPLETE_ATTR = "terrazarr:level0_complete"
# Group attribute that records the resampling method of a pyramid from the start of its first
# run, before ``multiscales`` exists, so an interrupted run is not resumed with another method.
RESAMPLING_ATTR = "terrazarr:resampling_method"


# ---------------------------------------------------------------------------
# Store-path helpers (one store object, group paths relative to its root)
# ---------------------------------------------------------------------------


def _group_path(group_name: str | None) -> str:
    """Normalize a group name ('/', '/a/b', 'a/b') to a store-relative path ('' for root)."""
    return (group_name or "").strip("/")


def _join_path(*parts: str | int) -> str:
    return "/".join(str(p).strip("/") for p in parts if str(p).strip("/"))


def _group_or_none(path: str) -> str | None:
    return path or None


def _node_exists(store: StoreLike, path: str) -> bool:
    """True if a zarr v3 node (group or array) exists at *path* in *store*."""
    key = _join_path(path, "zarr.json") if path else "zarr.json"
    try:
        return bool(sync(store.exists(key)))
    except Exception:
        return False


def _delete_prefix(store: StoreLike, path: str) -> None:
    """Remove every key under *path* (an array or group) from the store."""
    if not path:
        return
    try:
        sync(store.delete_dir(path))
    except FileNotFoundError:
        pass
    except Exception as cleanup_error:
        print(f"    ⚠️ Failed to remove {path}: {cleanup_error}")


DimSizes = Mapping[Hashable, tuple[int, int]]
"""``(chunk, shard)`` of each non-spatial dim; a dim that is absent is 1 and 1."""

Sizes = int | Mapping[Hashable, int]
"""A size on y/x (an int) or per dim (``{"y": 512, "x": 512, "band": 4}``)."""


def _as_sizes(size: Sizes | None, name: str) -> dict[Hashable, int]:
    """``chunk_size`` or ``shard_size`` as ``{dim: size}``: an int is y and x, None is nothing."""
    if size is None:
        return {}
    by_dim = size if isinstance(size, Mapping) else {"y": size, "x": size}
    out: dict[Hashable, int] = {}
    for d, v in by_dim.items():
        if isinstance(v, bool) or not isinstance(v, numbers.Integral) or v <= 0:
            raise ValueError(f"{name}[{d!r}] must be a positive int, got {v!r}")
        out[d] = int(v)
    if out.get("y") != out.get("x"):
        raise ValueError(
            f"{name} must set y and x together and equal, got y={out.get('y')}, x={out.get('x')}"
        )
    return out


DEFAULT_CHUNK_SIZE = 256
DEFAULT_SHARD_SIZE = 4096


def _source_layout(
    dt: xr.DataTree,
) -> tuple[int | None, int | None, dict[Hashable, int], dict[Hashable, int]]:
    """
    Chunk and shard of the source as ``(chunk, shard, dim_chunks, dim_shards)``.

    Read from the zarr encoding of the first data variable that has y/x dims and one (what
    ``xr.open_dataset(..., engine="zarr")`` leaves there). ``chunk`` and ``shard`` are on y/x
    (the larger when they differ) and None when the source does not say; ``dim_chunks`` and
    ``dim_shards`` are those of the other dims, and ``dim_shards`` is empty for an unsharded source.
    """
    for _, node in dt.subtree_with_keys:
        for var in node.data_vars.values():
            chunks = var.encoding.get("chunks")
            if not chunks or len(chunks) != var.ndim or not set(SPATIAL_DIMS) <= set(var.dims):
                continue
            # The encoding keeps the axis order of the stored array, which a transpose since
            # opening does not update; preferred_chunks names the dims in that order.
            stored_dims = list(var.encoding.get("preferred_chunks") or var.dims)
            if sorted(map(str, stored_dims)) != sorted(map(str, var.dims)):
                continue
            by_chunk = dict(zip(stored_dims, map(int, chunks)))
            shards = var.encoding.get("shards")
            by_shard = dict(zip(stored_dims, map(int, shards))) if shards else {}
            lead = [d for d in var.dims if d not in SPATIAL_DIMS]
            return (
                max(by_chunk["y"], by_chunk["x"]),
                max(by_shard["y"], by_shard["x"]) if by_shard else None,
                {d: by_chunk[d] for d in lead},
                {d: by_shard[d] for d in lead if d in by_shard},
            )
    return None, None, {}, {}


def resolve_layout(
    data: xr.Dataset | xr.DataTree,
    chunk_size: Sizes | None = None,
    shard_size: Sizes | None = None,
) -> tuple[dict[Hashable, int], dict[Hashable, int]]:
    """
    The chunk and shard :func:`to_geozarr` writes, the values given or else the source's.

    Returns ``(chunks, shards)``, each ``{dim: size}`` with y, x and every other dim whose size
    is not 1; ``shards`` is also the dask block on each dim. Reads only the encoding, so ``data``
    may be opened without dask (``chunks=None``) and then reopened with ``chunks=shards``.
    """
    dt = data if isinstance(data, xr.DataTree) else xr.DataTree(data)
    given_chunks, given_shards = _as_sizes(chunk_size, "chunk_size"), _as_sizes(shard_size, "shard_size")
    known_dims = {d for _, node in dt.subtree_with_keys for d in node.dims}
    if unknown := sorted(map(str, ({*given_chunks, *given_shards} - known_dims) - set(SPATIAL_DIMS))):
        raise ValueError(f"chunk_size / shard_size name dims that data does not have: {unknown}")

    src_chunk, src_shard, src_dim_chunks, src_dim_shards = _source_layout(dt)
    chunk = given_chunks.get("y") or src_chunk or DEFAULT_CHUNK_SIZE
    if "y" in given_shards:
        shard = given_shards["y"]
    elif src_shard and src_shard % chunk == 0:
        shard = src_shard
    else:
        shard = max(chunk, DEFAULT_SHARD_SIZE // chunk * chunk)
    chunks: dict[Hashable, int] = {"y": chunk, "x": chunk}
    shards: dict[Hashable, int] = {"y": shard, "x": shard}
    # On another dim the source's chunk and shard stand unless the caller sets that dim's chunk,
    # and a shard left out is the chunk.
    for d in [*src_dim_chunks, *(d for d in {**given_chunks, **given_shards} if d not in src_dim_chunks)]:
        if d in SPATIAL_DIMS:
            continue
        chunks[d] = given_chunks.get(d, src_dim_chunks.get(d, 1))
        if d in given_shards:
            shards[d] = given_shards[d]
        elif d not in given_chunks and d in src_dim_shards:
            shards[d] = src_dim_shards[d]
        else:
            shards[d] = chunks[d]
    for d in chunks:
        if shards[d] % chunks[d]:
            inherited = d not in given_chunks and (d in SPATIAL_DIMS and src_chunk or d in src_dim_chunks)
            raise ValueError(
                f"shard of {d!r} ({shards[d]}) must be a multiple of its chunk ({chunks[d]})"
                if not inherited else
                f"shard of {d!r} ({shards[d]}) must be a multiple of the source's chunk "
                f"({chunks[d]}), which applies when chunk_size does not set {d!r}: set it too"
            )
    return chunks, shards


def _dim_block(dim_sizes: DimSizes | None, dim: Hashable) -> int:
    """Dask block of a non-spatial dim: its shard, one slice unless configured."""
    return dim_sizes[dim][1] if dim_sizes and dim in dim_sizes else 1


def _dask_chunks_for(
    enc: Mapping[str, Any],
    dims: Sequence[Hashable],
    shard_size: int,
    source_chunks: Sequence[Sequence[int]] | None = None,
    dim_sizes: DimSizes | None = None,
) -> dict[Hashable, int]:
    """
    Dask block for a variable, derived from its zarr encoding.

    Sharded: one block per shard, which zarr needs to write a shard in a single put
    instead of a read-modify-write. Unsharded: shard_size on y/x (a multiple of the
    zarr chunk, so no rechunk is needed to align). A non-spatial dim is one shard per block
    (one slice unless ``dim_sizes`` says otherwise), unless ``source_chunks`` shows the source
    holds all its slices (at most ``MAX_LEAD_PER_TASK``, a whole number of shards) in one block,
    e.g. a band-last (y, x, band) image: then the block keeps them, so the source block is read
    and transposed once and one task writes every slice, instead of dask splitting it slice by
    slice.
    """
    shards = enc.get("shards")
    if shards:
        out = dict(zip(dims, shards))
    else:
        out = {d: (shard_size if d in SPATIAL_DIMS else _dim_block(dim_sizes, d)) for d in dims}
    if source_chunks is not None:
        for d, c in zip(dims, source_chunks):
            if (
                d not in SPATIAL_DIMS
                and len(c) == 1
                and c[0] <= MAX_LEAD_PER_TASK
                and c[0] % out[d] == 0
            ):
                out[d] = c[0]
    return out


def _pin_grid_mapping(ds: xr.Dataset) -> xr.Dataset:
    """
    Make the CF ``grid_mapping`` reference survive the write.

    rioxarray keeps ``grid_mapping`` in ``encoding``; an explicit ``encoding=`` passed to
    ``to_zarr`` replaces a variable's own encoding, so the attribute would be lost and the
    written level could not be decoded with a CRS. Move it to ``attrs`` for every data
    variable, and drop it from ``encoding`` so xarray does not see it twice.
    """
    for var in ds.data_vars:
        v = ds[var]
        name = v.encoding.get("grid_mapping") or v.attrs.get("grid_mapping")
        if name and name in ds:
            v.attrs["grid_mapping"] = name
        v.encoding.pop("grid_mapping", None)
    return ds


DEFAULT_COMPRESSOR = object()
"""Sentinel: Blosc zstd level 3 with byte shuffle. Pass ``None`` for no compression."""


def make_compressor(name: str = "zstd", clevel: int = 3) -> BloscCodec | None:
    """Blosc codec for the data variables, or None for uncompressed."""
    if name in {"none", "None", ""}:
        return None
    return BloscCodec(cname=name, clevel=clevel, shuffle="shuffle", blocksize=0)


@dataclasses.dataclass
class _PyramidGeometry:
    data_vars: list[Hashable]
    native_width: int
    native_height: int
    native_crs: Any
    native_bounds: tuple[float, float, float, float]
    native_px: tuple[float, float]
    overview_levels: list[OverviewLevelJSON]


def _chunks_along(size: int, chunk: int) -> tuple[int, ...]:
    full, rest = divmod(size, chunk)
    return (chunk,) * full + ((rest,) if rest else ())


_ARRAY_CACHE: dict[tuple[str, str, str], zarr.Array] = {}


def _open_array_cached(store: StoreLike, path: str, run_token: str) -> zarr.Array:
    """Open a written level array once per process and pipeline run (one metadata GET)."""
    key = (run_token, repr(store), path)
    arr = _ARRAY_CACHE.get(key)
    if arr is None:
        if len(_ARRAY_CACHE) > 256:
            _ARRAY_CACHE.clear()
        arr = zarr.open_array(store, path=path, mode="r", zarr_format=3)
        _ARRAY_CACHE[key] = arr
    return arr


def _parent_shards_absent(arr: zarr.Array, store: StoreLike, path: str, index: tuple[slice, ...]) -> bool:
    """
    True if no stored object (shard, or chunk when unsharded) covers ``index`` of ``arr``: the
    region then reads as the fill value. False when it cannot tell (more than
    ``MAX_ABSENT_CHECKS`` objects, or a store error), so the region is read.
    """
    try:
        grid = arr.metadata.chunk_grid.chunk_shape
        ranges = [range(sl.start // g, (sl.stop - 1) // g + 1) for sl, g in zip(index, grid)]
        if int(np.prod([len(r) for r in ranges])) > MAX_ABSENT_CHECKS:
            return False
        for coords in itertools.product(*ranges):
            if sync(store.exists(_join_path(path, arr.metadata.encode_chunk_key(coords)))):
                return False
        return True
    except Exception:
        return False


def _read_reduce_block(
    block_id: tuple[int, ...] | None = None,
    *,
    store: StoreLike,
    path: str,
    run_token: str,
    level_shape: tuple[int, ...],
    shard_size: int,
    fy: int,
    fx: int,
    method: str,
    nodata_value: float | None,
    out_dtype: Any,
    lead_blocks: tuple[int, ...] = (),
) -> np.ndarray:
    """
    One overview shard from its parent shards, read from the store one at a time.

    Task memory is one parent shard plus the output block, whatever the level size. A parent
    shard that is not on the store (a sparse raster: ocean, empty land) costs one existence
    check: its part of the output is the reduction of the fill value, without reading or
    scanning a block of fill. A parent shard that holds no valid pixel costs one GET and a scan.
    A non-spatial dim contributes ``lead_blocks`` slices to the block (one when not given).
    """
    assert block_id is not None
    arr = _open_array_cached(store, path, run_token)
    nlead = len(level_shape) - 2
    by, bx = block_id[-2:]
    y0, x0 = by * shard_size, bx * shard_size
    th = min(shard_size, level_shape[-2] - y0)
    tw = min(shard_size, level_shape[-1] - x0)
    lead_blocks = lead_blocks or (1,) * nlead
    lead_index = tuple(
        slice(int(i) * b, min((int(i) + 1) * b, n))
        for i, b, n in zip(block_id[:nlead], lead_blocks, level_shape[:nlead])
    )
    lead_shape = tuple(sl.stop - sl.start for sl in lead_index)
    out = np.empty(lead_shape + (th, tw), dtype=out_dtype)
    step_y, step_x = max(1, shard_size // fy), max(1, shard_size // fx)
    absent_value = None  # reduction of fy × fx fill values, one per lead slice
    for qy in range(0, th, step_y):
        oh = min(step_y, th - qy)
        for qx in range(0, tw, step_x):
            ow = min(step_x, tw - qx)
            py0, px0 = (y0 + qy) * fy, (x0 + qx) * fx
            index = lead_index + (slice(py0, py0 + oh * fy), slice(px0, px0 + ow * fx))
            target = (slice(None),) * nlead + (slice(qy, qy + oh), slice(qx, qx + ow))
            if SKIP_ABSENT_SHARDS and _parent_shards_absent(arr, store, path, index):
                if absent_value is None:
                    fill = np.full(lead_shape + (fy, fx), arr.fill_value, dtype=arr.dtype)
                    absent_value = utils.reduce_block(fill, fy, fx, method, nodata_value, out_dtype)
                out[target] = absent_value
                continue
            out[target] = utils.reduce_block(arr[index], fy, fx, method, nodata_value, out_dtype)
    return out


def _all_fill(block: np.ndarray, fill_value: Any) -> bool:
    """True if every element of ``block`` equals the array's fill value (NaN-aware)."""
    if fill_value is None:
        return False
    if isinstance(fill_value, float) and np.isnan(fill_value):
        return bool(np.isnan(block).all())
    return bool((block == fill_value).all())


def _block_slices(block_info: Any, offset: Sequence[int]) -> tuple[slice, ...]:
    """Slices of a map_blocks block in the target array, shifted by the window ``offset``."""
    loc = block_info[0]["array-location"]
    return tuple(slice(a + o, b + o) for (a, b), o in zip(loc, offset))


def _write_block(
    block: np.ndarray, arr: zarr.Array, offset: Sequence[int], block_info: Any = None
) -> np.ndarray:
    """Write one level-0 block; an all-fill block is skipped (zarr would store nothing)."""
    block = np.ascontiguousarray(block)
    if not _all_fill(block, arr.fill_value):
        arr[_block_slices(block_info, offset)] = block
    return np.ones((1,) * block.ndim, dtype=bool)


def _write_and_reduce(
    block: np.ndarray,
    arr: zarr.Array,
    fy: int,
    fx: int,
    method: str,
    nodata_value: float | None,
    out_dtype: Any,
    offset: Sequence[int] = (),
    block_info: Any = None,
) -> np.ndarray:
    """
    Write one level-0 block and return its reduction for level 1: one read per block.

    The block is made contiguous once (a band-last source arrives as a strided transpose),
    and an all-fill block skips the zarr write altogether: zarr stores nothing for it but
    would still walk every inner chunk of the shard to find that out.
    """
    block = np.ascontiguousarray(block)
    if not _all_fill(block, arr.fill_value):
        arr[_block_slices(block_info, offset)] = block
    return utils.reduce_block(block, fy, fx, method, nodata_value, out_dtype)


def _fused_write_reduce_array(
    data: da.Array,
    store: StoreLike,
    array_path: str,
    target_height: int,
    target_width: int,
    method: str,
    nodata_value: float | None,
    offset: Sequence[int] | None = None,
    arr: zarr.Array | None = None,
) -> da.Array:
    """
    Lazy level-1 array whose tasks also write the level-0 blocks of ``data`` to the array
    already created at ``array_path``. Dask fuses a block read into its first consumer, so
    two consumers of the input would read it twice; this keeps one read per block.
    ``data`` may be a window of the level-0 array starting at ``offset``.
    """
    if arr is None:
        arr = zarr.open_array(store, path=array_path, mode="r+", zarr_format=3)
    src_h, src_w = data.shape[-2:]
    fy, fx = src_h // target_height, src_w // target_width
    out_chunks = (
        *data.chunks[:-2],
        tuple(c // fy for c in data.chunks[-2]),
        tuple(c // fx for c in data.chunks[-1]),
    )
    out = da.map_blocks(
        _write_and_reduce,
        data,
        arr=arr,
        fy=fy,
        fx=fx,
        method=method,
        nodata_value=nodata_value,
        out_dtype=data.dtype,
        offset=tuple(offset) if offset is not None else (0,) * data.ndim,
        dtype=data.dtype,
        chunks=out_chunks,
        meta=np.empty((0,) * data.ndim, dtype=data.dtype),
    )
    if out.shape[-2] != target_height or out.shape[-1] != target_width:
        out = out[..., :target_height, :target_width]
    return out


def _metadata_only(ds: xr.Dataset) -> xr.Dataset:
    """
    ``ds`` with every dask data variable replaced by a lazy array of one block. Written with
    ``compute=False`` it creates the same arrays and coordinates without the store task per
    block that xarray builds for the real variables (0.35 ms and 2 KB each: minutes and
    gigabytes for a level of a million shards). The windows write the chunks.
    """
    return ds.assign(
        {
            v: ds[v].copy(data=da.zeros(ds[v].shape, dtype=ds[v].dtype, chunks=-1))
            for v in ds.data_vars
            if isinstance(ds[v].data, da.Array)
        }
    )


def _write_blocks(data: da.Array, arr: zarr.Array, offset: Sequence[int]) -> da.Array:
    """Lazy write of every block of ``data`` into ``arr``, ``data`` starting at ``offset``."""
    return da.map_blocks(
        _write_block, data, arr=arr, offset=tuple(offset), dtype=bool,
        chunks=tuple((1,) * len(c) for c in data.chunks), meta=np.empty((0,) * data.ndim, dtype=bool),
    )


def _block_windows(
    chunks_y: Sequence[int], chunks_x: Sequence[int], window_shards: int
) -> list[tuple[tuple[int, int], slice, slice]]:
    """
    Windows of at most ``window_shards`` dask blocks per axis over a block grid:
    ``((wy, wx), y_slice, x_slice)`` in pixel coordinates, row-major.
    """
    oy = np.concatenate([[0], np.cumsum(chunks_y)])
    ox = np.concatenate([[0], np.cumsum(chunks_x)])
    out = []
    for wy, i0 in enumerate(range(0, len(chunks_y), window_shards)):
        i1 = min(i0 + window_shards, len(chunks_y))
        for wx, j0 in enumerate(range(0, len(chunks_x), window_shards)):
            j1 = min(j0 + window_shards, len(chunks_x))
            out.append(((wy, wx), slice(int(oy[i0]), int(oy[i1])), slice(int(ox[j0]), int(ox[j1]))))
    return out


def _layout_matches(
    store: StoreLike, group_path: str, encoding: Mapping[Hashable, Any], data_vars: Iterable[Hashable]
) -> bool:
    """
    True if every array of ``data_vars`` on the store has the chunks and shards of ``encoding``.

    A level written with another layout is not reused or resumed: its arrays would be written
    with dask blocks that no longer cover whole shards, and two tasks would rewrite one shard.
    """
    for var in data_vars:
        enc = encoding.get(var) or {}
        try:
            arr = zarr.open_array(store, path=_join_path(group_path, str(var)), mode="r", zarr_format=3)
        except Exception:
            return False
        if tuple(arr.chunks) != tuple(enc.get("chunks") or arr.chunks):
            return False
        if (tuple(arr.shards) if arr.shards else None) != (tuple(enc["shards"]) if enc.get("shards") else None):
            return False
    return True


def _level_markers(attrs: Mapping[str, Any], group: zarr.Group | None = None) -> dict[str, dict[str, Any]]:
    """
    Per-variable window records of a level group, from its attributes. A record of the format
    without variables (one for the group) stands for every y/x array of ``group``.
    """
    rec = attrs.get(WINDOWS_DONE_ATTR) or {}
    if isinstance(rec.get("variables"), dict):
        return {str(v): dict(e) for v, e in rec["variables"].items()}
    if not rec and LEVEL_COMPLETE_ATTR not in attrs:
        return {}
    legacy = {
        "window_shards": rec.get("window_shards"),
        "windows": rec.get("windows", []),
        "complete": bool(attrs.get(LEVEL_COMPLETE_ATTR, False)),
    }
    names = []
    if group is not None:
        names = [
            name for name, arr in group.arrays()
            if {"y", "x"} <= set(arr.metadata.dimension_names or ())
        ]
    return {name: dict(legacy) for name in names}


def _read_window_marker(
    store: StoreLike,
    group_path: str,
    variables: Iterable[Hashable] | None = None,
    require_all: bool = False,
) -> tuple[set[tuple[int, int]], bool, int | None]:
    """
    Windows done, completion and window size recorded at a level group for ``variables``
    (default: every variable recorded). Windows: those done for every variable; complete: every
    variable complete; size: their window size, -1 when they differ. A variable without a record
    is left out (an overview level written before windows existed), unless ``require_all``
    (level 0, whose arrays always have one): then the level reads as never written.
    """
    try:
        g = zarr.open_group(store, path=_group_or_none(group_path), mode="r", use_consolidated=False)
        markers = _level_markers(g.attrs.asdict(), g)
    except Exception:
        return set(), False, None
    names = list(markers) if variables is None else [str(v) for v in variables]
    entries = [markers[n] for n in names if n in markers]
    if not entries or (require_all and len(entries) < len(names)):
        return set(), False, None
    done = set.intersection(*({tuple(w) for w in e.get("windows", [])} for e in entries))
    sizes = {e.get("window_shards") for e in entries}
    size = sizes.pop() if len(sizes) == 1 else -1
    return done, all(e.get("complete", False) for e in entries), size


def _update_window_markers(
    store: StoreLike,
    group_path: str,
    variables: Iterable[Hashable],
    entry: Mapping[str, Any] | None,
) -> None:
    """
    Set the window record of ``variables`` at a level group to ``entry``, or remove it with
    None, keeping the other variables' records (a record without variables is split first).
    """
    g = zarr.open_group(store, path=_group_or_none(group_path), mode="r+", use_consolidated=False)
    attrs = g.attrs.asdict()
    markers = _level_markers(attrs, g)
    for v in variables:
        if entry is None:
            markers.pop(str(v), None)
        else:
            markers[str(v)] = dict(entry)
    attrs.pop(LEVEL_COMPLETE_ATTR, None)
    attrs[WINDOWS_DONE_ATTR] = {"variables": markers}
    g.attrs.put(attrs)


def _write_window_marker(
    store: StoreLike,
    group_path: str,
    variables: Iterable[Hashable],
    done: set[tuple[int, int]],
    window_shards: int,
    complete: bool,
) -> None:
    _update_window_markers(
        store, group_path, variables,
        {"window_shards": window_shards, "windows": sorted(list(w) for w in done), "complete": complete},
    )


KEPT_ATTR_PREFIXES = ("terrazarr:", "proj:", "spatial:", "zarr_conventions")


class _keep_terrazarr_attrs:
    """
    Keep the ``terrazarr:`` attributes and the proj and spatial conventions of a group across an
    xarray write, which replaces the attributes of the group it writes to (and would drop the
    other variables' records and the georeferencing of the level).
    """

    def __init__(self, store: StoreLike, group_path: str):
        self.store, self.path, self.saved = store, group_path, {}

    def __enter__(self) -> None:
        if _node_exists(self.store, self.path):
            attrs = zarr.open_group(self.store, path=_group_or_none(self.path), mode="r", use_consolidated=False).attrs
            self.saved = {k: v for k, v in attrs.asdict().items() if k.startswith(KEPT_ATTR_PREFIXES)}

    def __exit__(self, *exc: Any) -> None:
        if self.saved and _node_exists(self.store, self.path):
            g = zarr.open_group(self.store, path=_group_or_none(self.path), mode="r+", use_consolidated=False)
            g.attrs.put({**g.attrs.asdict(), **self.saved})


def _stored_resampling_methods(store: StoreLike, group_path: str) -> set[str]:
    """Resampling methods a pyramid group on the store records: terrazarr's and multiscales'."""
    if not _node_exists(store, group_path):
        return set()
    attrs = zarr.open_group(
        store, path=_group_or_none(group_path), mode="r", zarr_format=3, use_consolidated=False
    ).attrs.asdict()
    found = {attrs.get(RESAMPLING_ATTR)}
    multiscales = attrs.get("multiscales")
    if isinstance(multiscales, dict):
        found.add(multiscales.get("resampling_method"))
        found.update(e.get("resampling_method") for e in multiscales.get("layout") or [] if isinstance(e, dict))
    return {m for m in found if m is not None}


def _check_resampling_method(store: StoreLike, group_path: str, method: str) -> None:
    """
    Raise if the pyramid already on the store at ``group_path`` was resampled with another
    method: the multiscales convention has one method per pyramid, so every level and every
    variable of a group share it.
    """
    other = _stored_resampling_methods(store, group_path) - {method}
    if other:
        raise ValueError(
            f"group {'/' + group_path} on the store was resampled with {sorted(other)}, not {method!r}: "
            "every level and variable of a pyramid shares one resampling method. Use the same "
            "method, or write to a new output or group."
        )


def _record_resampling_method(store: StoreLike, group_path: str, method: str) -> None:
    zarr.open_group(store, path=_group_or_none(group_path), mode="a", zarr_format=3).attrs[RESAMPLING_ATTR] = method


def _compute_windows(
    store: StoreLike,
    group_path: str,
    label: str,
    windows: Sequence[tuple[tuple[int, int], slice, slice]],
    done: set[tuple[int, int]],
    window_shards: int,
    max_retries: int,
    window_graph: Callable[[slice, slice], list[Any]],
    variables: Sequence[Hashable] = (),
) -> None:
    """
    Compute the windows not in ``done``, one dask compute of ``window_graph(ys, xs)`` each,
    retried up to ``max_retries`` times. Each finished window is added to ``done`` and to the
    window record of ``variables`` at the level group, the completion flag with the last one.
    """
    todo = [w for w in windows if w[0] not in done]
    print(f"  Writing {label} in {len(windows)} windows of {window_shards}² blocks ({len(todo)} to do, {len(done)} done)")
    for n, (key, ys, xs) in enumerate(todo, 1):
        delayed = window_graph(ys, xs)
        for attempt in range(max_retries):
            try:
                dask.compute(*delayed)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"    ⚠️  Window {key} attempt {attempt + 1} failed: {e}; retrying")
                    time.sleep(2)
                else:
                    raise RuntimeError(f"window {key} failed after {max_retries} attempts: {e}") from e
        done.add(key)
        _write_window_marker(store, group_path, variables, done, window_shards, complete=len(done) == len(windows))
        if n % 10 == 0 or n == len(todo):
            print(f"    window {n}/{len(todo)} done")


def _overview_arrays_from_store(
    store: StoreLike,
    parent_path: str,
    parent_ds: xr.Dataset,
    data_vars: Sequence[Hashable],
    height: int,
    width: int,
    shard_size: int,
    method: str,
    nodata_value: float | None,
    run_token: str,
    dim_sizes: DimSizes | None = None,
) -> dict[Hashable, da.Array]:
    """Lazy overview arrays, one task per output shard (see :func:`_read_reduce_block`)."""
    arrays: dict[Hashable, da.Array] = {}
    for var in data_vars:
        pv = parent_ds[var]
        lead_dims = [d for d in pv.dims if d not in SPATIAL_DIMS]
        pv = pv.transpose(*lead_dims, *SPATIAL_DIMS)
        ph, pw = pv.shape[-2:]
        lead_shape = tuple(int(n) for n in pv.shape[:-2])
        lead_blocks = tuple(_dim_block(dim_sizes, d) for d in lead_dims)
        chunks = (
            *[_chunks_along(n, b) for n, b in zip(lead_shape, lead_blocks)],
            _chunks_along(height, shard_size),
            _chunks_along(width, shard_size),
        )
        arrays[var] = da.map_blocks(
            _read_reduce_block,
            chunks=chunks,
            dtype=pv.dtype,
            store=store,
            path=_join_path(parent_path, str(var)),
            run_token=run_token,
            level_shape=(*lead_shape, height, width),
            shard_size=shard_size,
            fy=ph // height,
            fx=pw // width,
            method=method,
            nodata_value=nodata_value,
            out_dtype=pv.dtype,
            lead_blocks=lead_blocks,
        )
    return arrays


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def to_geozarr(
    data: xr.DataArray | xr.Dataset | xr.DataTree,
    output: str,
    *,
    groups: Iterable[str] | None = None,
    variables: str | Iterable[str] | None = None,
    chunk_size: Sizes | None = None,
    shard_size: Sizes | None = None,
    sharding: bool = True,
    method: str = "mean",
    nodata: float | None = None,
    min_dimension: int | None = None,
    compressor: Any = DEFAULT_COMPRESSOR,
    window_shards: int | None = None,
    resume: bool = False,
    max_retries: int = 3,
    crs_groups: Iterable[str] | None = None,
    store: StoreLike | None = None,
    s3_profile: str | None = None,
) -> xr.DataTree:
    """
    Write an xarray object as a GeoZarr multiscale pyramid.

    The counterpart of ``rioxarray``'s ``to_raster`` for GeoZarr: ``data`` becomes level 0 of
    a zarr v3 store and every further level is its ``2**L`` reduction, with CRS, transform
    and multiscales metadata on each level. ``data`` must have ``y``/``x`` dimensions and a
    CRS readable by rioxarray (``ds.rio.crs``); a dask-backed object is written lazily, in
    windows, with bounded memory whatever its size. Also available as the accessor
    ``ds.terrazarr.to_geozarr(output, ...)``.

    Parameters
    ----------
    data : xarray.DataArray, xarray.Dataset or xarray.DataTree
        A DataArray is written as the variable ``data`` (or its name); a Dataset as the root
        group; a DataTree group by group (see ``groups``).
    output : str
        Output store: a local path or an ``s3://`` URL (credentials from the environment).
    groups : iterable of str, optional
        For a DataTree, the groups to write as pyramids; default the root when it holds data
        variables, otherwise every group that does.
    variables : str or iterable of str, optional
        Data variables to write, at level 0 and at every overview level; default every one.
        The other variables of a group already on the store, and their records, are kept, so a
        pyramid can be built one variable at a time (all with the same resampling method). A
        group that holds none of them is left untouched; a name no group holds is an error.
    chunk_size : int or mapping of str to int, optional
        Zarr chunk, in elements: an int sets y and x, a mapping sets any dim, e.g.
        ``{"y": 512, "x": 512, "band": 4}`` for chunks of ``(4, 512, 512)``. y and x are equal
        (the tile a client fetches). A dim left out has the chunk of the source (its zarr
        encoding), else 256 on y/x and 1 on another dim. Clipped to the size of the dim.
    shard_size : int or mapping of str to int, optional
        Zarr shard with ``sharding``, in elements and keyed like ``chunk_size``, and the dask
        block in every case; a multiple of the chunk on each dim. A dim left out has the shard of
        the source when its chunk is the source's too and divides it, else 4096 on y/x (rounded
        down to a multiple of the chunk) and the chunk on another dim. Task memory is the product
        of the shard on every dim times the itemsize, so a large shard on a long dim costs memory.
    sharding : bool, default True
        Write sharded arrays (one object per shard) instead of one object per chunk.
    method : {"mean", "sum", "min", "max", "median", "nearest"}, default "mean"
        Reduction from one level to the next.
    nodata : float, optional
        Numeric nodata value, excluded from the reduction; NaN is always nodata. A block with
        less than 30 % valid pixels becomes nodata (``sum``: only a block with no valid pixel).
    min_dimension : int, optional
        Stop adding levels when both dimensions are below this; default the chunk size.
    compressor : zarr codec, optional
        Codec for every level's data variables, see :func:`make_compressor`; default Blosc
        zstd level 3 with byte shuffle, ``None`` for no compression.
    window_shards : int, optional
        Every level is written in windows of this many blocks (shards) per axis, one dask
        compute each (default 32, even). Bounds the memory of the process that holds the dask
        graph, whatever the size of the raster.
    resume : bool, default False
        What to do with a level 0 already on the store. ``False``: use it as it is when it
        is valid, without checking that it is complete, and write it from scratch when it is
        absent or invalid. ``True``: check the completion marker of the level, skip a
        complete level and write only the windows an interrupted run left out; a level
        without a marker cannot be resumed and is rewritten. An overview level is skipped
        when complete; one an interrupted run left incomplete is finished from its windows
        with ``True`` and rewritten with ``False``.
    max_retries : int, default 3
        Attempts per window, and per band in the fallback path.
    crs_groups : iterable of str, optional
        Groups that need CRS information on a best-effort basis.
    store : zarr store, optional
        Store to write to, built from ``output`` when omitted.
    s3_profile : str, optional
        Kept for compatibility; credentials come from the environment.

    Returns
    -------
    xarray.DataTree
        The written pyramid, one child per level.
    """
    if isinstance(data, xr.DataArray):
        data = data.to_dataset(name=data.name or "data")
    if isinstance(data, xr.Dataset):
        data = xr.DataTree(data)
        groups = ["/"]
    if groups is None:
        groups = ["/"] if data.data_vars else [p for p, node in data.subtree_with_keys if node.data_vars]
        groups = ["/" + g.lstrip("./") if g not in (".", "/") else "/" for g in groups]
    dt_input, output_path, enable_sharding, nodata_value = data, output, sharding, nodata
    chunks, shards = resolve_layout(dt_input, chunk_size, shard_size)
    print(f"Layout: chunks={chunks}, shards={shards}")
    chunk_size, shard_size = chunks["y"], shards["y"]
    dim_sizes = {d: (chunks[d], shards[d]) for d in chunks if d not in SPATIAL_DIMS}
    if min_dimension is None:
        min_dimension = chunk_size

    dt = dt_input.copy()
    if compressor is DEFAULT_COMPRESSOR:
        compressor = make_compressor()
    if store is None:
        store = get_zarr_store(output_path, s3_profile)

    if enable_sharding:
        print("🔧 Zarr sharding enabled for spatial dimensions")

    # Get the measurements datasets prepared for GeoZarr compliance
    geozarr_groups = setup_datatree_metadata_geozarr_spec_compliant(dt, groups)
    skip_groups: set[str] = set()
    if variables is not None:
        geozarr_groups, skip_groups = _select_variables(geozarr_groups, variables)

    # Before anything is written: a pyramid already on the store keeps its resampling method.
    for group_name in geozarr_groups:
        _check_resampling_method(store, _group_path(group_name), method)

    # Create the GeoZarr compliant store through iterative processing
    dt_geozarr = iterative_copy(
        dt,
        geozarr_groups,
        store,
        compressor,
        shard_size,
        min_dimension,
        chunk_size,
        max_retries,
        crs_groups,
        enable_sharding,
        method=method,
        nodata_value=nodata_value,
        window_shards=window_shards,
        resume=resume,
        dim_sizes=dim_sizes,
        skip_groups=skip_groups,
    )

    # Consolidate metadata at the root level AFTER all groups are written
    print("Consolidating metadata at root level for consistent zarr access...")
    consolidate_metadata(store)
    print("✅ Root level metadata consolidation completed")

    return dt_geozarr


def _select_variables(
    geozarr_groups: Mapping[str, xr.Dataset], variables: str | Iterable[str]
) -> tuple[dict[str, xr.Dataset], set[str]]:
    """
    The groups restricted to ``variables`` (with their grid mapping and the coordinates they
    use), and the groups that hold none of them.
    """
    wanted = [variables] if isinstance(variables, str) else list(variables)
    if not wanted:
        raise ValueError("variables is empty: name at least one data variable, or None for all")
    selected: dict[str, xr.Dataset] = {}
    skipped: set[str] = set()
    found: set[Hashable] = set()
    for key, ds in geozarr_groups.items():
        keep = [v for v in ds.data_vars if v in wanted]
        if not keep:
            skipped.add(key)
            continue
        found.update(keep)
        drop = [v for v in ds.data_vars if v not in keep and not utils.is_grid_mapping_variable(ds, str(v))]
        ds = ds.drop_vars(drop)
        used = {d for v in keep for d in ds[v].dims}
        ds = ds.drop_vars([c for c in ds.coords if not set(ds[c].dims) <= used])
        selected[key] = ds
    missing = [v for v in wanted if v not in found]
    if missing:
        available = sorted({str(v) for ds in geozarr_groups.values() for v in ds.data_vars})
        raise ValueError(f"variables {missing} are not in the input; it has {available}")
    print(f"Writing variables {wanted}")
    return selected, skipped


def setup_datatree_metadata_geozarr_spec_compliant(
    dt: xr.DataTree, groups: Iterable[str]
) -> dict[str, xr.Dataset]:
    """
    Set up GeoZarr-spec compliant CF standard names and CRS information.

    Parameters
    ----------
    dt : xr.DataTree
        The data tree containing the datasets to process
    groups : list[str]
        List of group names to process as Geozarr datasets

    Returns
    -------
    dict[str, xr.Dataset]
        Dictionary of datasets with GeoZarr compliance applied
    """
    geozarr_groups: dict[str, xr.Dataset] = {}
    grid_mapping_var_name = "spatial_ref"
    epsg_CPM_260 = dt.attrs.get("other_metadata", {}).get("horizontal_CRS_code", None)
    if epsg_CPM_260 is not None:
        epsg_CPM_260 = epsg_CPM_260.split(":")[-1]

    for key in groups:
        node = dt if key == "/" else dt[key]
        if not node.data_vars:
            continue

        print(f"Processing group for GeoZarr compliance: {key}")
        ds = node.to_dataset().copy()

        # Process all variables in the group
        for var_name in ds.data_vars:
            print(f"  Processing variable / band: {var_name}")

            # Set CF standard name and _ARRAY_DIMENSIONS
            if hasattr(ds[var_name], "dims"):
                ds[var_name].attrs["_ARRAY_DIMENSIONS"] = list(ds[var_name].dims)
            ds[var_name].attrs["grid_mapping"] = grid_mapping_var_name

            # Set CRS if available
            if "proj:epsg" in ds[var_name].attrs:
                epsg = ds[var_name].attrs["proj:epsg"]
                print(f"    Setting CRS for {var_name} to EPSG:{epsg}")
                ds = ds.rio.write_crs(f"epsg:{epsg}")
            elif epsg_CPM_260:
                print(
                    f"    Setting CRS for {var_name} to EPSG:{epsg_CPM_260} (CPM 2.6.0 default)"
                )
                ds = ds.rio.write_crs(f"epsg:{epsg_CPM_260}")

        # Add _ARRAY_DIMENSIONS to coordinate variables
        _add_coordinate_metadata(ds)

        # Set up spatial_ref variable with GeoZarr required attributes
        _setup_grid_mapping(ds, grid_mapping_var_name)

        geozarr_groups[key] = ds

    return geozarr_groups


def iterative_copy(
    dt_input: xr.DataTree,
    geozarr_groups: dict[str, xr.Dataset],
    store: StoreLike,
    compressor: Any,
    shard_size: int = 4096,
    min_dimension: int = 256,
    chunk_size: int = 256,
    max_retries: int = 3,
    crs_groups: Iterable[str] | None = None,
    enable_sharding: bool = False,
    method: str = "mean",
    nodata_value: float | None = None,
    window_shards: int | None = None,
    resume: bool = False,
    dim_sizes: DimSizes | None = None,
    skip_groups: Iterable[str] = (),
) -> xr.DataTree:
    """
    Iteratively copy groups from original DataTree to GeoZarr DataTree.

    Parameters
    ----------
    dt_input : xarray.DataTree
        Input DataTree to copy from
    geozarr_groups : dict[str, xr.Dataset]
        Dictionary of GeoZarr groups to process
    store : zarr store
        Output store
    compressor : Any
        Compressor to use for encoding
    shard_size, min_dimension, chunk_size, max_retries, crs_groups,
    enable_sharding, method, nodata_value, resume
        See :func:`to_geozarr`
    dim_sizes : mapping, optional
        ``(chunk, shard)`` of each non-spatial dim, from ``chunk_size`` and ``shard_size``
    skip_groups : iterable of str, optional
        Groups left untouched: pyramids without any of the variables selected

    Returns
    -------
    xarray.DataTree
        Updated GeoZarr DataTree with copied groups and variables including multiscale children
    """
    # Create result DataTree and initialize the root group of the store
    dt_result = xr.DataTree()
    zarr.open_group(store, mode="a", zarr_format=3)

    written_groups: set[str] = set()
    reference_crs = None

    common_kwargs = dict(
        shard_size=shard_size,
        compressor=compressor,
        max_retries=max_retries,
        min_dimension=min_dimension,
        chunk_size=chunk_size,
        enable_sharding=enable_sharding,
        method=method,
        nodata_value=nodata_value,
        window_shards=window_shards,
        resume=resume,
        dim_sizes=dim_sizes,
    )

    # Process all groups in the tree using iterative approach
    for relative_path, node in dt_input.subtree_with_keys:
        if relative_path == ".":
            if "/" in geozarr_groups:
                print("Processing '/' as GeoZarr root group")
                write_geozarr_group(
                    dt_input, dt_result, "/", geozarr_groups["/"], store, **common_kwargs
                )
                written_groups.add("/")
            continue

        current_group_path = "/" + relative_path
        if current_group_path in skip_groups:
            continue
        print(f"Processing group '{current_group_path}' in iterative copy")

        if current_group_path in geozarr_groups:
            print(f"Processing '{current_group_path}' as GeoZarr group")
            write_geozarr_group(
                dt_input,
                dt_result,
                current_group_path,
                geozarr_groups[current_group_path],
                store,
                **common_kwargs,
            )
            written_groups.add(current_group_path)
            continue

        # Get dataset from the node
        ds = node.to_dataset().drop_encoding()

        # Add CRS information if needed
        if crs_groups and current_group_path in crs_groups:
            print(f"Adding CRS information for group '{current_group_path}'")
            if reference_crs is None:
                reference_crs = _find_reference_crs(geozarr_groups)
            ds = prepare_dataset_with_crs_info(ds, reference_crs=reference_crs)

        # Process groups with data variables
        if node.data_vars:
            print(
                f"Writing group '{current_group_path}' with data variables to GeoZarr DataTree"
            )
            encoding = _create_encoding(ds, compressor, shard_size)
            _pin_grid_mapping(ds)
            ds.to_zarr(
                store,
                group=_group_or_none(_group_path(current_group_path)),
                mode="w",
                consolidated=False,
                zarr_format=3,
                encoding=encoding,
            )
            dt_result[relative_path] = xr.DataTree(ds)

        written_groups.add(current_group_path)

    return dt_result


def prepare_dataset_with_crs_info(
    ds: xr.Dataset, reference_crs: str | None = None
) -> xr.Dataset:
    """
    Prepare a dataset with CRS information without writing it to disk.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset to prepare with CRS information
    reference_crs : str, optional
        Reference CRS to use (e.g., "epsg:4326")

    Returns
    -------
    xr.Dataset
        Dataset with CRS information added
    """
    ds = ds.copy()

    # Set up coordinate variables with proper attributes
    _add_coordinate_metadata(ds)

    # Add CRS information if we have spatial coordinates and a reference CRS
    if "x" in ds.coords and "y" in ds.coords and reference_crs:
        print(f"  Adding CRS information: {reference_crs}")
        ds = ds.rio.write_crs(reference_crs)
        ds.attrs["grid_mapping"] = "spatial_ref"

        # Ensure spatial_ref variable has proper attributes
        if "spatial_ref" in ds:
            _add_geotransform(ds, "spatial_ref")

    # Set up data variables with proper attributes
    for var_name in ds.data_vars:
        if "_ARRAY_DIMENSIONS" not in ds[var_name].attrs and hasattr(
            ds[var_name], "dims"
        ):
            ds[var_name].attrs["_ARRAY_DIMENSIONS"] = list(ds[var_name].dims)

        # Add grid_mapping reference if spatial coordinates are present
        if "x" in ds[var_name].coords and "y" in ds[var_name].coords and reference_crs:
            ds[var_name].attrs["grid_mapping"] = "spatial_ref"
            ds[var_name].attrs["proj:epsg"] = reference_crs.split(":")[-1]
            if "spatial_ref" in ds and "GeoTransform" in ds["spatial_ref"].attrs:
                ds[var_name].attrs["proj:transform"] = ds["spatial_ref"].attrs[
                    "GeoTransform"
                ]

    return ds


def write_geozarr_group(
    dt_input: xr.DataTree,
    dt_result: xr.DataTree,
    group_name: str,
    ds: xr.Dataset,
    store: StoreLike,
    shard_size: int = 4096,
    compressor: Any = None,
    max_retries: int = 3,
    min_dimension: int = 256,
    chunk_size: int = 256,
    enable_sharding: bool = False,
    method: str = "mean",
    nodata_value: float | None = None,
    window_shards: int | None = None,
    resume: bool = False,
    dim_sizes: DimSizes | None = None,
) -> xr.DataTree:
    """
    Write a group to a GeoZarr dataset with multiscales support.

    Level 0 is written band by band (resumable), then every overview level is derived
    from the previous one re-opened from the store. A failure in the pyramid is raised,
    never swallowed, so a partial store is never reported as success.

    Returns
    -------
    xarray.DataTree
        The written GeoZarr DataTree with multiscale groups as children
    """
    print(f"\n=== Processing {group_name} with GeoZarr-spec compliance ===")

    # Normalize to north-up (descending y) convention.
    ds = _normalize_north_up(ds)

    for var in ds.data_vars:
        if set(SPATIAL_DIMS).issubset(ds[var].dims):
            leading_dims = [d for d in ds[var].dims if d not in SPATIAL_DIMS]
            ds[var] = ds[var].transpose(*leading_dims, "y", "x")
            ds[var].attrs["_ARRAY_DIMENSIONS"] = list(ds[var].dims)

    # Create a new container for the group
    dt = xr.DataTree()
    group_path = _group_path(group_name)
    if group_path:
        dt_result[group_path] = dt
    dt.attrs = ds.attrs.copy()

    # Create encoding for all variables
    encoding = _create_geozarr_encoding(
        ds, compressor, chunk_size, shard_size, enable_sharding, dim_sizes
    )

    _data_vars_to_check = [
        var for var in ds.data_vars if not utils.is_grid_mapping_variable(ds, var)
    ]

    # One dask block per shard for every data variable: the level-0 write and the fused
    # level-1 reduction below share these blocks.
    for var in _data_vars_to_check:
        if isinstance(ds[var].data, da.Array):
            ds[var] = ds[var].chunk(
                _dask_chunks_for(
                    encoding.get(var, {}), ds[var].dims, shard_size, ds[var].data.chunks, dim_sizes
                )
            )

    geometry = _pyramid_geometry(ds, group_name, min_dimension, chunk_size)

    # Recorded before the first write, so an interrupted run is resumed with the same method.
    _check_resampling_method(store, group_path, method)
    _record_resampling_method(store, group_path, method)

    # Write native data in the group 0 (overview level 0)
    level0_path = _join_path(group_path, 0)
    existing_native_dataset = _load_existing_dataset(store, level0_path, shard_size, dim_sizes)

    level0_valid = (
        _is_level_complete(existing_native_dataset, _data_vars_to_check)
        and _is_level_valid(existing_native_dataset)
        and _layout_matches(store, level0_path, encoding, _data_vars_to_check)
    )
    if resume:
        # A level is reused only when its marker says it is complete.
        use_existing = level0_valid and _read_window_marker(
            store, level0_path, _data_vars_to_check, require_all=True
        )[1]
    else:
        # A valid level 0 is used as it is: no marker, no completeness check.
        use_existing = level0_valid and all(
            utils.validate_existing_band_data(existing_native_dataset, var, ds)
            for var in _data_vars_to_check
        )

    if use_existing:
        print(
            f"Level 0 already exists at {level0_path}, "
            "loading from store and skipping write..."
        )
        ds = _normalize_north_up(existing_native_dataset)
    else:
        # Level 1 is reduced from the level-0 blocks while they are in memory, so the
        # largest level is read and decoded once instead of twice.
        fused_level = None
        if FUSE_LEVEL_1 and geometry is not None and len(geometry.overview_levels) > 1:
            # Level 0 is incomplete, so a level 1 left by an interrupted run is only as
            # complete as level 0's windows: the windowed writer keeps its regions of the
            # windows done and writes the rest, whatever the group looks like.
            level1_path = _join_path(group_path, 1)
            if True:
                l1 = geometry.overview_levels[1]
                l1_h, l1_w = int(l1["height"]), int(l1["width"])
                g = geometry

                def _build_level1(
                    arrays: Mapping[Hashable, da.Array], ds=ds, g=g
                ) -> tuple[str, xr.Dataset, dict[Hashable, XarrayEncodingJSON]]:
                    ov = create_overview_dataset_all_vars(
                        ds,
                        1,
                        l1_w,
                        l1_h,
                        g.native_crs,
                        g.native_bounds,
                        g.data_vars,
                        enable_sharding,
                        method=method,
                        nodata_value=nodata_value,
                        native_px=g.native_px,
                        data_arrays=arrays,
                        dim_sizes=dim_sizes,
                    )
                    ov, enc1 = _prepare_overview_for_write(
                        ov, 1, shard_size, compressor, chunk_size, enable_sharding, dim_sizes
                    )
                    return level1_path, ov, enc1

                fused_level = (
                    level1_path,
                    {"height": l1_h, "width": l1_w, "method": method, "nodata_value": nodata_value},
                    _build_level1,
                )
        success, ds = write_dataset_band_by_band_with_validation(
            ds,
            existing_native_dataset,
            store,
            encoding,
            max_retries,
            level0_path,
            shard_size,
            False,
            fused_level=fused_level,
            window_shards=window_shards,
            resume=resume,
            dim_sizes=dim_sizes,
        )
        if not success:
            raise RuntimeError(f"Failed to write all bands for {group_name}")

    # Validate level 0 orientation and rasterio consistency before building the pyramid.
    _validate_pyramid_level(ds, f"{group_name}/0")

    print(f"Creating GeoZarr-spec compliant multiscales for {group_name}")
    try:
        create_geozarr_compliant_multiscales(
            ds=ds,
            store=store,
            group_name=group_name,
            min_dimension=min_dimension,
            chunk_size=chunk_size,
            shard_size=shard_size,
            enable_sharding=enable_sharding,
            method=method,
            nodata_value=nodata_value,
            compressor=compressor,
            geometry=geometry,
            dim_sizes=dim_sizes,
            window_shards=window_shards,
            max_retries=max_retries,
            resume=resume,
        )
    except Exception as e:
        print(f"❌ Failed to create multiscales for {group_name}: {e}")
        raise

    # Consolidate metadata for the group
    print(f"  Consolidating metadata for group {group_name}...")
    consolidate_metadata(store, path=_group_or_none(group_path))
    print("  ✅ Metadata consolidated")

    return dt


def _pyramid_geometry(
    ds: xr.Dataset,
    group_name: str,
    min_dimension: int,
    chunk_size: int,
) -> _PyramidGeometry | None:
    """Native extent, pixel size and the overview levels of a group; None without data."""
    # Get spatial information from the first data variable
    data_vars = [
        var for var in ds.data_vars if not utils.is_grid_mapping_variable(ds, var)
    ]
    if not data_vars:
        return None

    first_var = data_vars[0]
    native_height, native_width = ds[first_var].shape[-2:]
    native_crs = ds.rio.crs

    native_bounds = ds.rio.bounds(recalc=True)

    print(f"Creating GeoZarr-compliant multiscales for {group_name}")
    print(f"Native resolution: {native_width} x {native_height}")
    print(f"Native CRS: {native_crs}")

    left, bottom, right, top = native_bounds
    native_px_w = (right - left) / native_width
    native_px_h = (top - bottom) / native_height
    native_px = (native_px_w, native_px_h)

    # Calculate overview levels
    overview_levels = calculate_overview_levels(
        native_width, native_height, min_dimension, chunk_size
    )

    return _PyramidGeometry(
        data_vars=data_vars,
        native_width=native_width,
        native_height=native_height,
        native_crs=native_crs,
        native_bounds=native_bounds,
        native_px=native_px,
        overview_levels=overview_levels,
    )


def _prepare_overview_for_write(
    overview_ds: xr.Dataset,
    level: int,
    shard_size: int,
    compressor: Any,
    chunk_size: int,
    enable_sharding: bool,
    dim_sizes: DimSizes | None = None,
) -> tuple[xr.Dataset, dict[Hashable, XarrayEncodingJSON]]:
    """One block per shard, encoding, north-up check, transform and grid_mapping pinned."""
    chunks: dict[Hashable, int] = {"x": shard_size, "y": shard_size}
    chunks.update(
        {dim: _dim_block(dim_sizes, dim) for dim in overview_ds.dims if dim not in SPATIAL_DIMS}
    )
    overview_ds = overview_ds.chunk(chunks)

    encoding = _create_geozarr_encoding(
        overview_ds, compressor, chunk_size, shard_size, enable_sharding, dim_sizes
    )

    # Ensure north-up / west-east convention before writing and update the
    # GeoTransform in spatial_ref so rasterio sees consistent bounds+transform.
    if "y" in overview_ds.coords and len(overview_ds.coords["y"]) > 1:
        if float(overview_ds.coords["y"].values[0]) < float(
            overview_ds.coords["y"].values[-1]
        ):
            overview_ds = overview_ds.isel(y=slice(None, None, -1))
    if "spatial_ref" in overview_ds:
        _ov_tf = overview_ds.rio.transform(recalc=True)
        overview_ds.rio.write_transform(_ov_tf, grid_mapping_name="spatial_ref", inplace=True)
    _validate_pyramid_level(overview_ds, level)
    _pin_grid_mapping(overview_ds)
    return overview_ds, encoding


def create_geozarr_compliant_multiscales(
    ds: xr.Dataset,
    store: StoreLike,
    group_name: str,
    min_dimension: int = 256,
    chunk_size: int = 256,
    shard_size: int = 4096,
    enable_sharding: bool = False,
    method: str = "mean",
    nodata_value: float | None = None,
    compressor: Any = DEFAULT_COMPRESSOR,
    geometry: _PyramidGeometry | None = None,
    dim_sizes: DimSizes | None = None,
    window_shards: int | None = None,
    max_retries: int = 3,
    resume: bool = False,
) -> dict[str, Any]:
    """
    Create GeoZarr-spec compliant multiscales following the specification exactly.

    Every level L has a pixel size of exactly 2**L native pixels anchored at the
    top-left corner (COG convention). Its extent is therefore shorter at the right
    and bottom by the rows/columns trimmed by the /2 reduction, which is what the
    reduced data actually covers.

    Every level is written in windows of ``window_shards``² shards (see
    :func:`_write_overview_windows`), each retried up to ``max_retries`` times; with
    ``resume`` a level an interrupted run left incomplete is finished from its marker,
    otherwise it is rewritten.

    Returns
    -------
    dict
        Dictionary with overview levels information
    """
    if compressor is DEFAULT_COMPRESSOR:
        compressor = make_compressor()
    if window_shards is None:
        window_shards = WINDOW_SHARDS
    group_path = _group_path(group_name)
    run_token = uuid.uuid4().hex

    g = geometry
    if g is None:
        g = _pyramid_geometry(ds, group_name, min_dimension, chunk_size)
    if g is None:
        return {}
    data_vars = g.data_vars
    native_crs, native_bounds, native_px = g.native_crs, g.native_bounds, g.native_px
    overview_levels = g.overview_levels
    left, bottom, right, top = native_bounds
    native_px_w, native_px_h = native_px

    print(f"Total overview levels: {len(overview_levels)}")
    for ol in overview_levels:
        print(
            f"Overview level {ol['level']}: {ol['width']} x {ol['height']} "
            f"(scale factor: {ol['scale_factor']})"
        )

    # Create native CRS tile matrix set and limits
    tile_matrix_set = create_native_crs_tile_matrix_set(
        native_crs, native_bounds, overview_levels, None, native_px=native_px, chunk_size=chunk_size
    )
    tile_matrix_limits = _create_tile_matrix_limits(overview_levels, chunk_size)

    # Build GeoZarr official multiscales layout (https://github.com/zarr-conventions/multiscales)
    # Always north-up (descending y, e < 0) so that rasterio.windows.from_bounds()
    # never raises "Bounds and transform are inconsistent".
    layout: list[dict[str, Any]] = []
    for ol in overview_levels:
        lv = int(ol["level"])
        w, h = ol["width"], ol["height"]
        px_w, px_h = _level_pixel_size(native_px, lv)
        entry: dict[str, Any] = {
            "asset": str(lv),
            "transform": {
                "scale": [1.0, 1.0] if lv == 0 else [2.0, 2.0],
                "translation": [0.0, 0.0],
            },
            "spatial:shape": [h, w],
            "spatial:transform": [px_w, 0.0, left, 0.0, -px_h, top],
            "spatial:bbox": [left, top - h * px_h, left + w * px_w, top],
        }
        if lv > 0:
            entry["derived_from"] = str(lv - 1)
        layout.append(entry)

    # CRS attributes for geo-proj convention (at least one of proj:code/proj:wkt2/proj:projjson required)
    epsg_code = native_crs.to_epsg() if native_crs else None
    proj_attrs: dict[str, Any] = {}
    if epsg_code:
        proj_attrs["proj:code"] = f"EPSG:{epsg_code}"
    if native_crs:
        proj_attrs["proj:wkt2"] = native_crs.to_wkt()

    # spatial: convention attributes at group level. spatial:transform and spatial:shape MUST NOT
    # be on a group with a multiscales layout: they are on every layout entry instead.
    spatial_attrs: dict[str, Any] = {
        "spatial:dimensions": ["y", "x"],
        "spatial:bbox": [left, bottom, right, top],
        "spatial:registration": "pixel",
    }

    # Add multiscales metadata to the group through the zarr attrs API
    group_attrs: dict[str, Any] = {
        "zarr_conventions": GEOZARR_CONVENTIONS,
        # multiscales convention: only "layout" and "resampling_method" are spec-defined keys
        "multiscales": {
            "layout": layout,
            "resampling_method": method,
            "tile_matrix_set": tile_matrix_set,
            "tile_matrix_limits": tile_matrix_limits,
        },
        **proj_attrs,
        **spatial_attrs,
        # OGC TileMatrixSet info kept as top-level group attributes for OGC API – Tiles clients
        "tile_matrix_set": tile_matrix_set,
        "tile_matrix_limits": tile_matrix_limits,
    }
    zarr_group = zarr.open_group(
        store, path=_group_or_none(group_path), mode="r+", zarr_format=3, use_consolidated=False
    )
    zarr_group.attrs.update(group_attrs)
    # A store written before spatial:transform left the pyramid group.
    for key in ("spatial:transform", "spatial:shape"):
        if key in zarr_group.attrs:
            del zarr_group.attrs[key]
    print(f"Added GeoZarr-spec compliant multiscales metadata to {group_name}")

    # Create overview levels as children groups
    timing_data = []
    overview_datasets = {}

    # Read level 0 from the store: one dask block per shard, no link to the input graph.
    level_0_path = _join_path(group_path, 0)
    previous_level_ds = _load_existing_dataset(store, level_0_path, shard_size, dim_sizes)
    previous_level_path: str | None = level_0_path
    if previous_level_ds is None:
        previous_level_ds = ds
        previous_level_path = None
    previous_level_ds = _normalize_north_up(previous_level_ds)
    _validate_pyramid_level(previous_level_ds, f"{group_name}/0")

    for overview in overview_levels:
        level = int(overview["level"])

        # Skip level 0 - native resolution is already in group 0
        if level == 0:
            print("Skipping level 0 - native resolution is already in group 0")
            continue

        # Check if this overview level already exists in the store: skipped when complete (a
        # level without a marker predates the windows and is complete once its arrays exist),
        # resumed with ``resume`` from the windows an interrupted run marked done.
        level_path = _join_path(group_path, level)
        _existing_level_ds = _load_existing_dataset(store, level_path, shard_size, dim_sizes)
        present = (
            _is_level_complete(_existing_level_ds, data_vars)
            and _is_level_valid(_existing_level_ds)
            and _layout_matches(
                store,
                level_path,
                _create_geozarr_encoding(
                    _existing_level_ds, compressor, chunk_size, shard_size, enable_sharding, dim_sizes
                ),
                data_vars,
            )
        )
        done, complete, done_size = _read_window_marker(store, level_path, data_vars)
        if present and (complete or done_size is None):
            print(
                f"Overview level {level} already exists and is complete, "
                "loading from store and skipping creation..."
            )
            overview_datasets[level] = _existing_level_ds
            previous_level_ds = _normalize_north_up(_existing_level_ds)
            previous_level_path = level_path
            continue

        width = overview["width"]
        height = overview["height"]
        scale_factor = overview["scale_factor"]

        print(f"\nCreating overview level {level} (1:{scale_factor} scale)...")
        print(f"Target dimensions: {width} x {height}")
        print(f"  Using pyramid approach: creating level {level} from level {level - 1}")

        # Overview data: one task per output shard that reads its parent shards from the
        # store one at a time (no 2x2 block merge), or from the in-memory parent when the
        # previous level is not on the store.
        data_arrays = None
        n_blocks = -(-height // shard_size) * -(-width // shard_size)
        if previous_level_path is not None and n_blocks >= MIN_BLOCKS_FROM_STORE:
            data_arrays = _overview_arrays_from_store(
                store,
                previous_level_path,
                previous_level_ds,
                data_vars,
                height,
                width,
                shard_size,
                method,
                nodata_value,
                run_token,
                dim_sizes,
            )
        overview_ds = create_overview_dataset_all_vars(
            previous_level_ds,
            level,
            width,
            height,
            native_crs,
            native_bounds,
            data_vars,
            enable_sharding,
            method=method,
            nodata_value=nodata_value,
            native_px=native_px,
            data_arrays=data_arrays,
            dim_sizes=dim_sizes,
        )
        overview_ds, encoding = _prepare_overview_for_write(
            overview_ds, level, shard_size, compressor, chunk_size, enable_sharding, dim_sizes
        )

        # Write overview level: one dask block per shard, one compute per window
        start_time = time.time()
        if resume and present and done_size == window_shards:
            print(f"Resuming overview level {level} at {level_path} from {len(done)} windows done")
        else:
            print(f"Writing overview level {level} at {level_path}")
            done = set()
        _write_overview_windows(
            overview_ds, store, level_path, data_vars, encoding, enable_sharding, window_shards, max_retries, done
        )

        overview_datasets[level] = overview_ds
        proc_time = time.time() - start_time

        timing_data.append(
            {
                "level": level,
                "time": proc_time,
                "pixels": width * height,
                "width": width,
                "height": height,
                "scale_factor": scale_factor,
            }
        )
        print(f"Level {level}: Successfully created in {proc_time:.2f}s")

        consolidate_metadata(store, path=level_path)
        print(f"  ✅ Metadata consolidated for overview level {level}")

        # Re-open the just-written level to break the lazy chain back to level 0.
        previous_level_ds = _load_existing_dataset(store, level_path, shard_size, dim_sizes)
        if previous_level_ds is None:
            print(
                f"  ⚠️ Could not reload level {level} from the store, using in-memory dataset"
            )
            previous_level_ds = overview_ds
            previous_level_path = None
        else:
            previous_level_ds = _normalize_north_up(previous_level_ds)
            previous_level_path = level_path

    _write_level_conventions(store, group_path, layout, proj_attrs)

    print(
        f"\n✅ Created {len(overview_levels)} GeoZarr-compliant overview levels using pyramid approach"
    )

    return {
        "overview_datasets": overview_datasets,
        "levels": overview_levels,
        "timing": timing_data,
        "tile_matrix_set": tile_matrix_set,
        "tile_matrix_limits": tile_matrix_limits,
    }


def _write_level_conventions(
    store: StoreLike, group_path: str, layout: list[dict[str, Any]], proj_attrs: dict[str, Any]
) -> None:
    """Declare proj and spatial on every level group, for the arrays directly under it.

    Written once every level exists, so that no later write of a level replaces them; the
    parent group is consolidated afterwards.
    """
    for entry in layout:
        level = zarr.open_group(
            store,
            path=_join_path(group_path, entry["asset"]),
            mode="r+",
            zarr_format=3,
            use_consolidated=False,
        )
        level.attrs.update(
            {
                "zarr_conventions": LEVEL_CONVENTIONS,
                **proj_attrs,
                "spatial:dimensions": list(SPATIAL_DIMS),
                "spatial:bbox": entry["spatial:bbox"],
                "spatial:transform": entry["spatial:transform"],
                "spatial:shape": entry["spatial:shape"],
                "spatial:registration": "pixel",
            }
        )


def _level_pixel_size(native_px: tuple[float, float], level: int) -> tuple[float, float]:
    """Pixel size (w, h magnitudes) of overview *level*: exactly 2**level native pixels."""
    return native_px[0] * 2**level, native_px[1] * 2**level


def calculate_overview_levels(
    native_width: int,
    native_height: int,
    min_dimension: int = 256,
    chunk_size: int = 256,
) -> list[OverviewLevelJSON]:
    """
    Calculate overview levels following COG /2 downsampling logic.

    Returns
    -------
    list
        List of overview level dictionaries
    """
    overview_levels: list[OverviewLevelJSON] = []
    level = 0
    current_width = native_width
    current_height = native_height

    while min(current_width, current_height) >= min_dimension:
        # Calculate zoom level for TMS compatibility
        zoom_for_width = max(0, int(np.ceil(np.log2(current_width / chunk_size))))
        zoom_for_height = max(0, int(np.ceil(np.log2(current_height / chunk_size))))
        zoom = max(zoom_for_width, zoom_for_height)

        overview_level: dict[str, Any] = {
            "level": level,
            "zoom": zoom,
            "width": current_width,
            "height": current_height,
            "scale_factor": 2**level,
        }
        overview_levels.append(overview_level)  # type: ignore[arg-type]

        level += 1
        current_width = native_width // (2**level)
        current_height = native_height // (2**level)

    return overview_levels


def create_native_crs_tile_matrix_set(
    native_crs: Any,
    native_bounds: tuple[float, float, float, float],
    overview_levels: Iterable[OverviewLevelJSON],
    group_prefix: str | None = "",
    native_px: tuple[float, float] | None = None,
    chunk_size: int = 256,
) -> TileMatrixSetJSON:
    """
    Create a custom Tile Matrix Set for the native CRS following GeoZarr spec.

    When ``native_px`` is given, the cell size of level L is exactly 2**L times the
    native cell size; otherwise it is derived from the bounds and the level shape.
    The tile of every level is the zarr chunk on y/x, ``chunk_size``.

    Returns
    -------
    dict
        Tile Matrix Set definition following OGC standard
    """
    left, bottom, right, top = native_bounds
    tile_matrices: list[TileMatrixJSON] = []

    for overview in overview_levels:
        level = int(overview["level"])
        width = overview["width"]
        height = overview["height"]

        if native_px is not None:
            px_w, px_h = _level_pixel_size(native_px, level)
        else:
            px_w = (right - left) / width
            px_h = (top - bottom) / height
        cell_size = max(px_w, px_h)

        # Calculate scale denominator
        scale_denominator = cell_size * 3779.5275

        # Calculate matrix dimensions, as _create_tile_matrix_limits does
        matrix_width = int(np.ceil(width / chunk_size))
        matrix_height = int(np.ceil(height / chunk_size))

        matrix_id = f"{group_prefix}/{level}" if group_prefix else str(level)

        tile_matrices.append(
            {
                "id": matrix_id,
                "scaleDenominator": scale_denominator,
                "cellSize": cell_size,
                "pointOfOrigin": [left, top],
                "tileWidth": chunk_size,
                "tileHeight": chunk_size,
                "matrixWidth": matrix_width,
                "matrixHeight": matrix_height,
            }
        )

    # Create the complete Tile Matrix Set
    epsg_code = native_crs.to_epsg() if native_crs else None
    crs_uri = (
        f"http://www.opengis.net/def/crs/EPSG/0/{epsg_code}"
        if epsg_code
        else (native_crs.to_wkt() if native_crs else "")
    )

    return {
        "id": f"Native_CRS_{epsg_code if epsg_code else 'Custom'}",
        "title": f"Native CRS Tile Matrix Set ({native_crs})",
        "crs": crs_uri,
        "supportedCRS": crs_uri,
        "orderedAxes": ["X", "Y"],
        "tileMatrices": tile_matrices,
    }


def create_overview_dataset_all_vars(
    ds: xr.Dataset,
    level: int,
    width: int,
    height: int,
    native_crs: Any,
    native_bounds: tuple[float, float, float, float],
    data_vars: Sequence[Hashable],
    enable_sharding: bool = False,
    method: str = "mean",
    nodata_value: float | None = None,
    native_px: tuple[float, float] | None = None,
    data_arrays: Mapping[Hashable, da.Array] | None = None,
    dim_sizes: DimSizes | None = None,
) -> xr.Dataset:
    """
    Create an overview dataset containing all variables for a specific level (lazy).

    ``data_arrays`` supplies ready-made lazy arrays per variable (see
    :func:`_overview_arrays_from_store`); otherwise the reduction runs on the dask blocks
    of ``ds``.

    The pixel size of the level is exactly 2**level native pixels (when ``native_px``
    is given), anchored at the top-left corner of the native bounds.

    Returns
    -------
    xarray.Dataset
        Overview dataset with all variables
    """
    left, bottom, right, top = native_bounds

    # Always north-up (descending y, pixel_size_y < 0). The source dataset is
    # guaranteed to have been flipped to descending y before reaching here.
    if native_px is not None:
        pixel_size_x, pixel_size_y_mag = _level_pixel_size(native_px, level)
    else:
        pixel_size_x = (right - left) / width
        pixel_size_y_mag = (top - bottom) / height
    y_origin, pixel_size_y = top, -pixel_size_y_mag

    overview_transform = Affine(pixel_size_x, 0.0, left, 0.0, pixel_size_y, y_origin)

    # Pixel-centre coordinates using the closed-form formula, always float64.
    x_coords = np.asarray(left + (np.arange(width) + 0.5) * pixel_size_x, dtype=np.float64)
    y_coords = np.asarray(
        top - (np.arange(height) + 0.5) * pixel_size_y_mag, dtype=np.float64
    )

    # Guard: overviews must always be north-up (descending y, dy < 0).
    if len(y_coords) > 1:
        assert (
            y_coords[0] > y_coords[-1]
        ), f"Overview level {level} y-order is not descending (north-up)"
        assert (
            float(y_coords[1] - y_coords[0]) < 0
        ), f"Overview level {level} transform y sign is not negative (north-up)"

    # Check if we're dealing with geographic coordinates (EPSG:4326)
    if native_crs and native_crs.to_epsg() == 4326:
        overview_coords = {
            "x": (["x"], x_coords, _get_lon_coord_attrs()),
            "y": (["y"], y_coords, _get_lat_coord_attrs()),
        }
    else:
        overview_coords = {
            "x": (["x"], x_coords, _get_x_coord_attrs()),
            "y": (["y"], y_coords, _get_y_coord_attrs()),
        }

    for dim in ds.dims:
        if dim not in SPATIAL_DIMS and dim in ds.coords:
            overview_coords[dim] = ds.coords[dim]

    spatial_dims = list(SPATIAL_DIMS)

    # Find the grid_mapping variable name
    grid_mapping_var_name = _find_grid_mapping_var_name(ds, data_vars)

    # Downsample all data variables
    overview_data_vars = {}
    for var in data_vars:
        print(f"  Downsampling {var}...")

        source_data = ds[var]
        data_dtype = source_data.dtype
        if source_data.ndim > 2:
            lead = [d for d in source_data.dims if d not in spatial_dims]
            source_data = source_data.transpose(*lead, *spatial_dims)
            dims = [*lead, *spatial_dims]
        else:
            dims = spatial_dims

        if data_arrays is not None and var in data_arrays:
            downsampled_data = data_arrays[var]
        else:
            data = source_data.data
            if not isinstance(data, da.Array):
                data = da.from_array(data, chunks="auto")
            if data.ndim > 2:
                # one shard per block on non-spatial dims (one slice by default): task
                # memory stays shard_size² times the lead shards
                data = data.rechunk(
                    {i: _dim_block(dim_sizes, d) for i, d in enumerate(dims[:-2])}
                )
            downsampled_data = utils.downsample_2d_array(
                data,
                height,
                width,
                method=method,
                nodata_value=nodata_value,
                out_dtype=data_dtype,
            )

        attrs = {
            "_ARRAY_DIMENSIONS": dims,
            "grid_mapping": grid_mapping_var_name,
        }
        if "standard_name" in ds[var].attrs:
            attrs["standard_name"] = ds[var].attrs["standard_name"]

        overview_data_vars[var] = (dims, downsampled_data, attrs)

    # Create overview dataset
    overview_ds = xr.Dataset(overview_data_vars, coords=overview_coords)

    # Set CRS using rioxarray first
    overview_ds.rio.write_crs(native_crs, inplace=True)
    overview_ds.attrs["grid_mapping"] = grid_mapping_var_name

    # Add grid_mapping variable after setting CRS
    _add_grid_mapping_variable(
        overview_ds, ds, grid_mapping_var_name, overview_transform, native_crs
    )

    return overview_ds


def _level_grid_matches(store: StoreLike, level_path: str, ds: xr.Dataset) -> bool:
    """True if the level group on the store has the dimension coordinates of ``ds``, same sizes."""
    try:
        for d in ds.dims:
            if d not in ds.coords:
                continue
            if not _node_exists(store, _join_path(level_path, str(d))):
                return d not in SPATIAL_DIMS
            arr = zarr.open_array(store, path=_join_path(level_path, str(d)), mode="r", zarr_format=3)
            if tuple(arr.shape) != (ds.sizes[d],):
                return False
        return True
    except Exception:
        return False


def _create_level_arrays(
    store: StoreLike,
    level_path: str,
    ds: xr.Dataset,
    variables: Sequence[Hashable],
    encoding: Mapping[Hashable, Any],
    align_chunks: bool,
) -> None:
    """
    Create the arrays of ``variables`` at a level group (metadata and coordinates, no chunks)
    and keep the other variables of the group and their window records: the arrays of
    ``variables`` are deleted and added again. A group on another grid (or none) is created
    from scratch.
    """
    meta = _metadata_only(ds)
    kw = dict(group=level_path, consolidated=False, zarr_format=3, align_chunks=align_chunks, compute=False)
    if not _level_grid_matches(store, level_path, ds):
        meta.to_zarr(store, mode="w", encoding=dict(encoding), **kw)
        return
    for v in variables:
        _delete_prefix(store, _join_path(level_path, str(v)))
    with _keep_terrazarr_attrs(store, level_path):
        meta.to_zarr(store, mode="a", encoding={v: encoding[v] for v in variables if v in encoding}, **kw)


def _write_level0_windows(
    ds: xr.Dataset,
    store: StoreLike,
    group_path: str,
    variables: Sequence[Hashable],
    fused_level: tuple[str, dict[str, Any], Any] | None,
    window_shards: int,
    max_retries: int,
    done: set[tuple[int, int]],
) -> None:
    """
    Write the dask-backed level-0 variables (arrays already created at ``group_path``) in
    windows of ``window_shards``² blocks, one dask compute per window and all variables
    together; with ``fused_level`` every task also reduces its block and the window
    stores the reduction into the level-1 array (created here from the builder), in
    shard-aligned regions. Windows in ``done`` are skipped; each finished window is
    added to the marker attributes, the completion flag last.
    """
    arrays = {v: zarr.open_array(store, path=_join_path(group_path, str(v)), mode="r+", zarr_format=3) for v in variables}
    l1_arrays: dict[Hashable, zarr.Array] = {}
    fy = fx = 1
    l1_h = l1_w = 0
    method = nodata_value = None
    if fused_level is not None:
        fused_path, spec, builder = fused_level
        l1_h, l1_w, method, nodata_value = spec["height"], spec["width"], spec["method"], spec["nodata_value"]
        # Level-1 metadata and coordinates: the builder needs lazy arrays of the right
        # shape; the delayed chunk writes it returns are dropped, the windows do them.
        lazy = {
            v: _fused_write_reduce_array(ds[v].data, store, _join_path(group_path, str(v)), l1_h, l1_w, method, nodata_value, arr=arrays[v])
            for v in variables
        }
        fused_path, fused_ds, fused_enc = builder(lazy)
        # On resume the level-1 arrays of the interrupted run hold the regions of the
        # windows done and are kept as they are (xarray's append mode would recreate
        # them). If any is missing the level is rebuilt from scratch: every window again.
        l1_present = done and all(_node_exists(store, _join_path(fused_path, str(v))) for v in variables)
        if not l1_present:
            if done:
                print("  Level-1 arrays of the interrupted run are incomplete: rewriting every window")
                done.clear()
            # Level 1 of these variables is complete with level 0, so it has no record of its own.
            if _node_exists(store, fused_path):
                _update_window_markers(store, fused_path, variables, None)
            _create_level_arrays(
                store, fused_path, fused_ds, variables, fused_enc,
                align_chunks=not any((e or {}).get("shards") for e in fused_enc.values()),
            )
            if _node_exists(store, fused_path):
                _update_window_markers(store, fused_path, variables, None)
        l1_arrays = {v: zarr.open_array(store, path=_join_path(fused_path, str(v)), mode="r+", zarr_format=3) for v in variables}
        first = ds[variables[0]].data
        fy, fx = first.shape[-2] // l1_h, first.shape[-1] // l1_w
        print(f"  Fusing overview level {fused_path} into the level-0 windows")

    def _window_graph(ys: slice, xs: slice) -> list[Any]:
        delayed = []
        for v in variables:
            data = ds[v].data
            win = data[..., ys, xs]
            offset = (0,) * (data.ndim - 2) + (ys.start, xs.start)
            if fused_level is None:
                delayed.append(_write_blocks(win, arrays[v], offset))
                continue
            h1 = min((ys.stop - ys.start) // fy, l1_h - ys.start // fy)
            w1 = min((xs.stop - xs.start) // fx, l1_w - xs.start // fx)
            red = _fused_write_reduce_array(win, store, "", h1, w1, method, nodata_value, offset=offset, arr=arrays[v])
            l1 = l1_arrays[v]
            unit = (l1.shards or l1.chunks)[-2:]
            if any(c % u for c, u in zip(red.chunksize[-2:], unit)):
                red = red.rechunk({red.ndim - 2: unit[0], red.ndim - 1: unit[1]})
            region = (slice(None),) * (data.ndim - 2) + (slice(ys.start // fy, ys.start // fy + h1), slice(xs.start // fx, xs.start // fx + w1))
            delayed.append(da.store(red, l1, regions=region, lock=False, compute=False))
        return delayed

    first = ds[variables[0]].data
    windows = _block_windows(first.chunks[-2], first.chunks[-1], window_shards)
    _compute_windows(store, group_path, "level 0", windows, done, window_shards, max_retries, _window_graph, variables)


def _write_overview_windows(
    overview_ds: xr.Dataset,
    store: StoreLike,
    level_path: str,
    data_vars: Sequence[Hashable],
    encoding: Mapping[Hashable, Any],
    enable_sharding: bool,
    window_shards: int,
    max_retries: int,
    done: set[tuple[int, int]],
) -> None:
    """
    Write an overview level in windows of ``window_shards``² shards, like level 0: one dask
    compute per window, so the graph is bounded by the window whatever the size of the level,
    and an interrupted level resumes from the windows done. The level's metadata, coordinates
    and an empty marker are created first, in one write, unless ``done`` lists windows of an
    interrupted run, whose arrays are kept.
    """
    if not done:
        # The record first, so an interruption never leaves new arrays under an old "complete".
        if _node_exists(store, level_path):
            _write_window_marker(store, level_path, data_vars, set(), window_shards, complete=False)
        _create_level_arrays(store, level_path, overview_ds, data_vars, encoding, align_chunks=not enable_sharding)
        _write_window_marker(store, level_path, data_vars, set(), window_shards, complete=False)
    arrays = {v: zarr.open_array(store, path=_join_path(level_path, str(v)), mode="r+", zarr_format=3) for v in data_vars}

    def _window_graph(ys: slice, xs: slice) -> list[Any]:
        delayed = []
        for v in data_vars:
            data = overview_ds[v].data
            delayed.append(_write_blocks(data[..., ys, xs], arrays[v], (0,) * (data.ndim - 2) + (ys.start, xs.start)))
        return delayed

    first = overview_ds[data_vars[0]].data
    windows = _block_windows(first.chunks[-2], first.chunks[-1], window_shards)
    _compute_windows(
        store, level_path, f"level {level_path}", windows, done, window_shards, max_retries, _window_graph, data_vars
    )


def write_dataset_band_by_band_with_validation(
    ds: xr.Dataset,
    existing_dataset: xr.Dataset | None,
    store: StoreLike,
    encoding: dict[Hashable, XarrayEncodingJSON],
    max_retries: int,
    group_name: str,
    shard_size: int = 4096,
    force_overwrite: bool = False,
    fused_level: tuple[str, dict[str, Any], Any] | None = None,
    window_shards: int | None = None,
    resume: bool = False,
    dim_sizes: DimSizes | None = None,
) -> tuple[bool, xr.Dataset]:
    """
    Write dataset band by band with individual band validation.

    Bands that already exist and validate are skipped when the level carries the
    completion marker. Otherwise the remaining bands are written in windows of
    ``window_shards``² dask blocks, one dask compute per window and all bands together,
    so the graph is bounded by the window whatever the size of the raster. Every window
    is retried up to ``max_retries`` times; the windows done are recorded in the group's
    attributes, and a level whose marker lists some windows resumes from the missing ones.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to write
    existing_dataset : xarray.Dataset, optional
        Existing dataset at the target group, if any
    store : zarr store
        Output store
    encoding : dict
        Encoding configuration for variables
    max_retries : int
        Maximum number of attempts per band in the fallback path
    group_name : str
        Store-relative path of the level group (e.g. "0" or "measurements/0")
    shard_size : int
        Dask block size on y/x for unsharded variables
    force_overwrite : bool, default False
        Force overwrite existing bands even if they're valid
    fused_level : (path, spec, builder), optional
        Level 1, written in the same computes as the bands: every band task writes its
        level-0 block and returns the reduced block, which the window then stores into
        the level-1 array; ``builder(arrays)`` turns lazy reduced arrays into
        ``(path, dataset, encoding)``, used once to create the level-1 metadata.
    window_shards : int, optional
        Dask blocks per axis and per window (default ``WINDOW_SHARDS``, even).
    resume : bool, default False
        Continue from the windows the marker lists; when False the windows done are ignored
        and the level is written from scratch.

    Returns
    -------
    tuple[bool, xarray.Dataset]
        (True if all bands were written successfully, updated dataset)
    """
    group_path = _group_path(group_name)
    print(
        f"Writing GeoZarr-spec compliant base resolution for {group_path or '/'} band by band with validation"
    )

    data_vars = [
        var for var in ds.data_vars if not utils.is_grid_mapping_variable(ds, var)
    ]

    skipped_vars: list[Hashable] = []
    failed_vars: list[Hashable] = []
    to_write: list[Hashable] = []

    store_exists = existing_dataset is not None and len(existing_dataset.data_vars) > 0
    if window_shards is None:
        window_shards = WINDOW_SHARDS
    if window_shards < 2 or window_shards % 2:
        raise ValueError(f"window_shards must be even and >= 2, got {window_shards}")

    # Every variable has its own window record: a variable is skipped when complete, resumed
    # from its windows when an interrupted run left it incomplete, written otherwise.
    var_done: dict[Hashable, set[tuple[int, int]]] = {}
    resumed_vars: list[Hashable] = []   # arrays kept from the interrupted run: metadata exists

    for var in data_vars:
        done_v, complete_v, size_v = _read_window_marker(store, group_path, [var], require_all=True)
        if not force_overwrite and store_exists:
            if utils.validate_existing_band_data(existing_dataset, var, ds) and _layout_matches(
                store, group_path, encoding, [var]
            ):
                if complete_v:
                    ds[var] = existing_dataset[var]  # type: ignore[index]
                    print(f"  ✅ Band {var} already exists and is valid, skipping")
                    skipped_vars.append(var)
                    continue
                if resume and done_v and size_v == window_shards:
                    to_write.append(var)
                    resumed_vars.append(var)
                    var_done[var] = done_v
                    continue
            if var in existing_dataset:  # type: ignore[operator]
                print(f"    🧹 Removing invalid existing variable {var}...")
                _delete_prefix(store, _join_path(group_path, str(var)))
        to_write.append(var)

    # The variables are written together, window by window: the windows done are those done for
    # all of them, none when one of them starts from scratch (the others are then rewritten).
    done: set[tuple[int, int]] = set()
    if to_write and len(resumed_vars) == len(to_write):
        done = set.intersection(*(var_done[v] for v in to_write))
    for var in resumed_vars:
        print(f"  ⏩ Band {var} exists, level 0 incomplete: resuming from {len(done)} windows done")
    if to_write and not done and _node_exists(store, group_path):
        # The record first, so an interruption never leaves new arrays under an old "complete".
        _write_window_marker(store, group_path, to_write, set(), window_shards, complete=False)

    coords_on_store = existing_dataset is not None and "x" in existing_dataset.coords

    def _write_var(var: Hashable, compute: bool, with_coords: bool) -> Any:
        single_var_ds = ds[[var]]
        enc = single_var_ds[var].encoding
        var_encoding: dict[Hashable, Any] = {}
        if var in encoding:
            var_encoding[var] = encoding[var]
        if with_coords:
            for coord in single_var_ds.coords:
                if coord in encoding:
                    var_encoding[coord] = encoding[coord]
        var_enc = encoding.get(var, {})
        source_chunks = ds[var].data.chunks if isinstance(ds[var].data, da.Array) else None
        single_var_ds[var] = single_var_ds[var].chunk(
            _dask_chunks_for(
                var_enc, single_var_ds[var].dims, shard_size, source_chunks, dim_sizes
            )
        )
        # Drop on-disk chunk hints inherited from the source; keep the CRS reference.
        single_var_ds[var].encoding = {k: v for k, v in enc.items() if k == "grid_mapping"}
        _pin_grid_mapping(single_var_ds)
        if not compute:
            single_var_ds = _metadata_only(single_var_ds)
        with _keep_terrazarr_attrs(store, group_path):
            return single_var_ds.to_zarr(
                store,
                group=_group_or_none(group_path),
                mode="a",
                consolidated=False,
                zarr_format=3,
                encoding=var_encoding,
                align_chunks=var_enc.get("shards") is None,
                compute=compute,
            )

    written: list[Hashable] = []
    if to_write:
        lazy_vars = [v for v in to_write if isinstance(ds[v].data, da.Array)]
        eager_vars = [v for v in to_write if v not in lazy_vars]
        try:
            # Metadata (and numpy coordinates) are written eagerly by each call; the
            # chunk writes are done window by window below.
            for i, var in enumerate(to_write):
                if var in resumed_vars and var in lazy_vars:
                    continue
                _write_var(var, compute=(var in eager_vars), with_coords=(i == 0 and not coords_on_store))
                coords_on_store = True
            written.extend(eager_vars)
            if eager_vars:
                _write_window_marker(store, group_path, eager_vars, set(), window_shards, complete=True)
            if lazy_vars:
                _write_level0_windows(
                    ds, store, group_path, lazy_vars, fused_level, window_shards, max_retries, done
                )
                written.extend(lazy_vars)
            for var in written:
                print(f"    ✅ Successfully wrote {var}")
            if fused_level is not None and lazy_vars:
                consolidate_metadata(store, path=fused_level[0])
                print(f"    ✅ Successfully wrote fused level {fused_level[0]}")
        except Exception as e:
            print(f"    ❌ Level-0 write failed: {e}")
            failed_vars = [v for v in to_write if v not in written]

    successful_vars = skipped_vars + written

    # Consolidate metadata
    consolidate_metadata(store, path=_group_or_none(group_path))
    print(f"  ✅ Metadata consolidated for {len(successful_vars)} variables")

    if failed_vars:
        print(
            f"❌ Failed to write {len(failed_vars)} variables for {group_path or '/'}: {failed_vars}"
        )
        print(f"✅ Successfully wrote {len(written)} new variables")
        print(f"⏭️  Skipped {len(skipped_vars)} existing valid variables: {skipped_vars}")
        return False, ds

    print(
        f"✅ Successfully processed all {len(successful_vars)} variables for {group_path or '/'}"
    )
    if skipped_vars:
        print(f"   - Wrote {len(written)} new variables")
        print(f"   - Skipped {len(skipped_vars)} existing valid variables")
    return True, ds


def consolidate_metadata(
    store: StoreLike,
    path: str | None = None,
    zarr_format: zarr.core.common.ZarrFormat | None = None,
) -> zarr.Group:
    """
    Consolidate metadata of all nodes in a hierarchy.

    Parameters
    ----------
    store : StoreLike
        The store-like object whose metadata to consolidate
    path : str, optional
        Path to a group in the store to consolidate at
    zarr_format : {2, 3, None}, optional
        The zarr format of the hierarchy

    Returns
    -------
    zarr.Group
        The group with consolidated metadata
    """
    return zarr.Group(
        sync(async_consolidate_metadata(store, path=path, zarr_format=zarr_format))
    )


async def async_consolidate_metadata(
    store: StoreLike,
    path: str | None = None,
    zarr_format: zarr.core.common.ZarrFormat | None = None,
) -> zarr.core.group.AsyncGroup:
    """Consolidate metadata of all nodes in a hierarchy asynchronously."""
    store_path = await make_store_path(store, path=path)

    if not store_path.store.supports_consolidated_metadata:
        store_name = type(store_path.store).__name__
        raise TypeError(
            f"The Zarr Store in use ({store_name}) doesn't support consolidated metadata",
        )

    group = await zarr.core.group.AsyncGroup.open(
        store_path, zarr_format=zarr_format, use_consolidated=False
    )
    group.store_path.store._check_writable()

    members_metadata = {
        k: v.metadata
        async for k, v in group.members(
            max_depth=None, use_consolidated_for_children=False
        )
    }

    zarr.core.group.ConsolidatedMetadata._flat_to_nested(members_metadata)

    consolidated_metadata = zarr.core.group.ConsolidatedMetadata(
        metadata=members_metadata
    )
    metadata = dataclasses.replace(
        group.metadata, consolidated_metadata=consolidated_metadata
    )
    group = dataclasses.replace(
        group,
        metadata=metadata,
    )

    await group._save_metadata()
    return group


def _normalize_north_up(ds: xr.Dataset) -> xr.Dataset:
    """Normalize coordinates and synchronize the stored GeoTransform."""

    if ds.sizes.get("x", 0) > 1 and float(ds.x[0]) > float(ds.x[-1]):
        ds = ds.isel(x=slice(None, None, -1))

    if ds.sizes.get("y", 0) > 1 and float(ds.y[0]) < float(ds.y[-1]):
        ds = ds.isel(y=slice(None, None, -1))

    transform = ds.rio.transform(recalc=True)

    return ds.rio.write_transform(
        transform,
        grid_mapping_name=ds.rio.grid_mapping,
        inplace=False,
    )


# Helper functions
def _add_coordinate_metadata(ds: xr.Dataset) -> None:
    """Add proper metadata to coordinate variables."""
    is_geographic = bool(ds.rio.crs and ds.rio.crs.to_epsg() == 4326)
    for coord_name in ds.coords:
        if coord_name == "x":
            ds[coord_name].attrs.update(
                _get_lon_coord_attrs() if is_geographic else _get_x_coord_attrs()
            )
        elif coord_name == "y":
            ds[coord_name].attrs.update(
                _get_lat_coord_attrs() if is_geographic else _get_y_coord_attrs()
            )
        elif coord_name == "time":
            ds[coord_name].attrs.update(
                {"_ARRAY_DIMENSIONS": ["time"], "standard_name": "time"}
            )
        elif coord_name == "angle":
            ds[coord_name].attrs.update(
                {
                    "_ARRAY_DIMENSIONS": ["angle"],
                    "standard_name": "angle",
                    "long_name": "angle coordinate",
                }
            )
        elif coord_name == "band":
            ds[coord_name].attrs.update(
                {
                    "_ARRAY_DIMENSIONS": ["band"],
                    "standard_name": "band",
                    "long_name": "spectral band identifier",
                }
            )
        elif coord_name == "detector":
            ds[coord_name].attrs.update(
                {
                    "_ARRAY_DIMENSIONS": ["detector"],
                    "standard_name": "detector",
                    "long_name": "detector identifier",
                }
            )
        else:
            if "_ARRAY_DIMENSIONS" not in ds[coord_name].attrs:
                ds[coord_name].attrs["_ARRAY_DIMENSIONS"] = [coord_name]


def _setup_grid_mapping(ds: xr.Dataset, grid_mapping_var_name: str) -> None:
    """Set up spatial_ref variable with GeoZarr required attributes."""

    if ds.rio.crs and "spatial_ref" in ds:
        ds["spatial_ref"].attrs["_ARRAY_DIMENSIONS"] = []
        if ds.rio.transform():
            transform_gdal = ds.rio.transform().to_gdal()
            transform_str = " ".join([str(i) for i in transform_gdal])
            ds["spatial_ref"].attrs["GeoTransform"] = transform_str

    ds.attrs["grid_mapping"] = grid_mapping_var_name
    for band in ds.data_vars:
        if band != "spatial_ref":
            ds[band].attrs["grid_mapping"] = grid_mapping_var_name


def _add_geotransform(ds: xr.Dataset, grid_mapping_var: str) -> None:
    """Add GeoTransform to grid_mapping variable."""
    ds[grid_mapping_var].attrs["_ARRAY_DIMENSIONS"] = []

    if len(ds.coords["x"]) > 1 and len(ds.coords["y"]) > 1:
        x_coords = ds.coords["x"].values
        y_coords = ds.coords["y"].values

        pixel_size_x = float(x_coords[1] - x_coords[0])
        pixel_size_y = float(y_coords[1] - y_coords[0])

        x_origin = float(x_coords[0]) - pixel_size_x / 2
        y_origin = float(y_coords[0]) - pixel_size_y / 2

        transform_str = f"{x_origin} {pixel_size_x} 0.0 {y_origin} 0.0 {pixel_size_y}"
        ds[grid_mapping_var].attrs["GeoTransform"] = transform_str


def _find_reference_crs(geozarr_groups: Mapping[str, xr.Dataset]) -> str | None:
    """Find the reference CRS in the geozarr groups."""
    for group in geozarr_groups.values():
        if group.rio.crs:
            crs_string: str = group.rio.crs.to_string()
            return crs_string
    return None


def _create_encoding(
    ds: xr.Dataset, compressor: Any, shard_size: int
) -> dict[Hashable, XarrayEncodingJSON]:
    """Create encoding for (non-GeoZarr) dataset variables."""
    encoding: dict[Hashable, XarrayEncodingJSON] = {}
    chunking: tuple[int, ...]
    for var in ds.data_vars:
        if hasattr(ds[var].data, "chunks"):
            current_chunks = ds[var].chunks
            chunking = tuple(
                (current_chunks[i][0] if len(current_chunks[i]) > 0 else ds[var].shape[i])
                for i in range(len(current_chunks))
            )
        else:
            data_shape = ds[var].shape
            if len(data_shape) >= 2:
                chunk_y = min(shard_size, data_shape[-2])
                chunk_x = min(shard_size, data_shape[-1])
                if len(data_shape) == 3:
                    chunking = (1, chunk_y, chunk_x)
                else:
                    chunking = (chunk_y, chunk_x)
            elif len(data_shape) == 1:
                chunking = (min(shard_size, data_shape[-1]),)
            else:
                chunking = ()

        enc: XarrayEncodingJSON = {
            "compressors": [compressor] if compressor is not None else None
        }
        if chunking:
            enc["chunks"] = chunking
        encoding[var] = enc

    for coord in ds.coords:
        encoding[coord] = {"compressors": None}

    return encoding


def _create_geozarr_encoding(
    ds: xr.Dataset,
    compressor: Any,
    chunk_size: int,
    shard_size: int,
    enable_sharding: bool = False,
    dim_sizes: DimSizes | None = None,
) -> dict[Hashable, XarrayEncodingJSON]:
    """
    Zarr encoding for a GeoZarr level.

    Chunks are ``chunk_size`` on y/x and, on any other dim, the chunk given in ``dim_sizes``
    (1 by default), clipped to the array shape. Shards (optional) are ``shard_size`` on y/x
    and the configured shard on any other dim, always a multiple of the chunk and never
    larger than the array, so task memory stays bounded by shard_size² times the lead shards.
    """
    encoding: dict[Hashable, XarrayEncodingJSON] = {}

    for var in ds.data_vars:
        if utils.is_grid_mapping_variable(ds, var):
            encoding[var] = {"compressors": None}
            continue

        shape = ds[var].shape
        dims = ds[var].dims
        ndim = len(shape)
        if ndim == 0:
            encoding[var] = {"compressors": None}
            continue

        base_chunks = [
            chunk_size if d in SPATIAL_DIMS else (dim_sizes or {}).get(d, (1, 1))[0] for d in dims
        ]
        targets = [shard_size if d in SPATIAL_DIMS else _dim_block(dim_sizes, d) for d in dims]

        chunks = []
        for axis in range(ndim):
            c = base_chunks[axis]
            if c > shape[axis]:
                print(
                    f"ℹ️  Adjusting chunk dim for var={var}, axis={axis}: "
                    f"{c} → {shape[axis]} (dataset smaller)"
                )
                c = shape[axis]
            chunks.append(max(1, c))

        shards = None
        if enable_sharding:
            shards = tuple(
                c * max(1, min(t, s) // c) for c, t, s in zip(chunks, targets, shape)
            )

        encoding[var] = {
            "chunks": tuple(chunks),
            "compressors": compressor,
            "shards": shards,
        }

    # coordinates: no compression, no sharding
    for coord in ds.coords:
        encoding[coord] = {"compressors": None}

    return encoding


def _load_existing_dataset(
    store: StoreLike,
    path: str,
    shard_size: int | None = None,
    dim_sizes: DimSizes | None = None,
) -> xr.Dataset | None:
    """
    Open a level group from the store, if it exists.

    With ``shard_size`` the dask block is that size on y/x (one block per shard)
    and the configured shard on any other dim (one slice by default); otherwise dask's
    "auto" chunking is used.
    """
    try:
        if not _node_exists(store, path):
            return None
        chunks: Any = "auto"
        if shard_size is not None:
            chunks = {"y": shard_size, "x": shard_size}
        ds = xr.open_dataset(
            store,
            group=_group_or_none(path),
            zarr_format=3,
            engine="zarr",
            chunks=chunks,
            decode_coords="all",
            consolidated=False,
        )
        if shard_size is not None and dim_sizes:
            ds = ds.chunk({d: b for d, (_, b) in dim_sizes.items() if d in ds.dims})
        return set_spatial_info(ds)
    except Exception as e:
        print(f"Warning: Could not open existing dataset at {path}: {e}")
    return None


def _create_tile_matrix_limits(
    overview_levels: Iterable[OverviewLevelJSON], chunk_size: int
) -> dict[str, TileMatrixLimitJSON]:
    """Create tile matrix limits for overview levels."""
    tile_matrix_limits: dict[str, TileMatrixLimitJSON] = {}
    for ol in overview_levels:
        level_str = str(ol["level"])
        max_tile_col = int(np.ceil(ol["width"] / chunk_size)) - 1
        max_tile_row = int(np.ceil(ol["height"] / chunk_size)) - 1

        tile_matrix_limits[level_str] = {
            "tileMatrix": level_str,
            "minTileCol": 0,
            "maxTileCol": max_tile_col,
            "minTileRow": 0,
            "maxTileRow": max_tile_row,
        }

    return tile_matrix_limits


def _get_x_coord_attrs() -> StandardXCoordAttrsJSON:
    """Get standard attributes for x coordinate."""
    return {
        "units": "m",
        "long_name": "x coordinate of projection",
        "standard_name": "projection_x_coordinate",
        "_ARRAY_DIMENSIONS": ["x"],
    }


def _get_y_coord_attrs() -> StandardYCoordAttrsJSON:
    """Get standard attributes for y coordinate."""
    return {
        "units": "m",
        "long_name": "y coordinate of projection",
        "standard_name": "projection_y_coordinate",
        "_ARRAY_DIMENSIONS": ["y"],
    }


def _get_lon_coord_attrs():
    """Get standard attributes for longitude coordinate."""
    return {
        "units": "degrees_east",
        "long_name": "longitude",
        "standard_name": "longitude",
        "_ARRAY_DIMENSIONS": ["x"],
    }


def _get_lat_coord_attrs():
    """Get standard attributes for latitude coordinate."""
    return {
        "units": "degrees_north",
        "long_name": "latitude",
        "standard_name": "latitude",
        "_ARRAY_DIMENSIONS": ["y"],
    }


def _find_grid_mapping_var_name(ds: xr.Dataset, data_vars: Sequence[Hashable]) -> str:
    """Find the grid_mapping variable name from the dataset."""
    grid_mapping_var_name = ds.attrs.get("grid_mapping", None)
    if not grid_mapping_var_name and data_vars:
        first_var = data_vars[0]
        if first_var in ds and "grid_mapping" in ds[first_var].attrs:
            grid_mapping_var_name = ds[first_var].attrs["grid_mapping"]

    if not grid_mapping_var_name:
        grid_mapping_var_name = "spatial_ref"

    return str(grid_mapping_var_name)


def _add_grid_mapping_variable(
    overview_ds: xr.Dataset,
    ds: xr.Dataset,
    grid_mapping_var_name: str,
    overview_transform: Any,
    native_crs: Any,
) -> None:
    """Add grid_mapping variable to overview dataset."""

    base_attrs: dict[str, Any] = {
        "_ARRAY_DIMENSIONS": [],
    }

    if overview_transform is not None:
        transform_gdal = overview_transform.to_gdal()
        transform_str = " ".join([str(i) for i in transform_gdal])
        base_attrs["GeoTransform"] = transform_str

    if grid_mapping_var_name in ds:
        grid_mapping_attrs = ds[grid_mapping_var_name].attrs.copy()
        grid_mapping_attrs.update(base_attrs)

        overview_ds.coords[grid_mapping_var_name] = xr.DataArray(
            data=ds[grid_mapping_var_name].values,
            attrs=grid_mapping_attrs,
        )
    else:
        print(f"  Creating new grid_mapping variable '{grid_mapping_var_name}'")

        grid_mapping_attrs = base_attrs.copy()

        if native_crs:
            grid_mapping_attrs["spatial_ref"] = native_crs.to_wkt()
            grid_mapping_attrs["crs_wkt"] = native_crs.to_wkt()

        overview_ds.coords[grid_mapping_var_name] = xr.DataArray(
            data=np.array(b"", dtype="S1"),
            attrs=grid_mapping_attrs,
        )

    # Ensure all data variables have the grid_mapping attribute
    for var_name in overview_ds.data_vars:
        if not utils.is_grid_mapping_variable(overview_ds, var_name):
            if "grid_mapping" not in overview_ds[var_name].attrs:
                overview_ds[var_name].attrs["grid_mapping"] = grid_mapping_var_name
                print(f"  Added grid_mapping attribute to {var_name}")


def _is_level_valid(ds: xr.Dataset | None) -> bool:
    if ds is None:
        return False

    try:
        if "x" not in ds.coords or "y" not in ds.coords:
            return True

        if not ds.x.to_index().is_monotonic_increasing:
            return False

        if not ds.y.to_index().is_monotonic_decreasing:
            return False

        stored = ds.rio.transform(recalc=False)
        calculated = ds.rio.transform(recalc=True)
        bounds = ds.rio.bounds(recalc=True)

        if not np.allclose(
            stored.to_gdal(),
            calculated.to_gdal(),
            rtol=1e-9,
            atol=1e-9,
        ):
            return False

        from rasterio.windows import from_bounds

        from_bounds(*bounds, transform=stored)
        return stored.a > 0 and stored.e < 0

    except Exception:
        return False


def _validate_pyramid_level(ds: xr.Dataset, label: Any) -> None:
    """Assert north-up / west-east convention and rasterio consistency for a pyramid level."""
    from rasterio.windows import from_bounds as _rasterio_from_bounds

    bounds = ds.rio.bounds(recalc=True)
    stored_transform = ds.rio.transform(recalc=False)
    calculated_transform = ds.rio.transform(recalc=True)

    assert np.allclose(
        stored_transform.to_gdal(),
        calculated_transform.to_gdal(),
        rtol=1e-9,
        atol=1e-9,
    ), f"{label}: stored GeoTransform differs from coordinates"

    assert stored_transform.a > 0
    assert stored_transform.e < 0

    _rasterio_from_bounds(*bounds, transform=stored_transform)


def _is_level_complete(
    level_ds: xr.Dataset | None, data_vars: Sequence[Hashable]
) -> bool:
    """True if *level_ds* is not None and every variable in *data_vars* is present."""
    if level_ds is None:
        return False
    return all(var in level_ds.data_vars for var in data_vars)
