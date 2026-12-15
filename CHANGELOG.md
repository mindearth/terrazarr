# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.3.0] - 2026-12-15

### Added

- `--variables` / `variables=`: write only some data variables, at level 0 and every overview
  level, keeping the other variables of the output, so a pyramid can be built one variable at a
  time. The window records of every level are per variable (records of earlier stores are read
  as covering every array of the level and split on the next write), and a level is created by
  adding the arrays of the variables written instead of replacing the group.
- An overview task checks that the parent shards it needs exist on the store before reading
  them: a region no stored shard covers (ocean, empty land in a sparse raster) is reduced from
  the fill value without a read or a scan of a block of fill. `TERRAZARR_SKIP_ABSENT_SHARDS=0`
  turns it off.
- One resampling method per pyramid: a run with another `--method` than the one recorded on the
  output group (`multiscales.resampling_method`, or `terrazarr:resampling_method`, recorded
  before the first write) is rejected before anything is written.

### Changed

- The window records of a store written by 0.3.0 are per variable, which 0.2.x does not read:
  a 0.2.x run on such a store takes every level as incomplete and rewrites the overview levels,
  and level 0 too with `--resume`. Upgrade every writer of a store together.
- A run whose `--method` differs from the method recorded on the output group now fails, where
  0.2.x wrote the new method over the old one.

### Fixed

- The convention registrations in `zarr_conventions` point to the released tag `v0.1` of
  multiscales, proj and spatial (`zarr-conventions/proj`, not `geo-proj`) instead of a `v1` tag
  that does not exist, so the metadata validates against the published schemas.
- `spatial:transform` is no longer written on the pyramid group, where the spatial convention
  forbids it next to a multiscales layout; it stays on every layout entry, and a rerun removes it
  from a store written before.
- Every level group declares the proj and spatial conventions for its own arrays, with the CRS
  and the transform, shape and bbox of the level.

## [0.2.1] - 2026-11-06

### Changed

- Every overview level is written in windows of `window_shards`² shards, like level 0: one dask
  compute per window, so the graph in the main process is bounded by the window on every level
  (0.5 MB per window of 32² shards, whatever the size of the level) instead of growing with it.
  Each level records its windows in the same marker attributes as level 0; with `--resume` an
  interrupted overview level is finished from its windows, without it is rewritten. An overview
  level left incomplete is no longer taken as complete because its arrays exist.
- The arrays of every level are created from a one-block placeholder instead of the lazy level,
  so creating them no longer costs a store task per shard (92 s and 530 MB of main-process
  memory for 262 144 shards, now 0.15 s).

### Fixed

- `method="median"` with a nodata value no longer goes through `np.nanmedian`, whose masked-array
  path took about 32 times the shard in memory (2.2 GB and 91 s on an 8192² int8 shard), so
  workers paused or were killed. The valid values of each block are sorted instead, with the
  same result: 0.75 GB and 3 s on the same shard
  ([#11](https://github.com/mindearth/terrazarr/issues/11)).

### Security

- Require `aiohttp>=3.14.4` (pulled in by `s3fs`), which fixes the aiohttp advisories up to 3.14.3
  (request smuggling, unbounded memory and file-descriptor use, missing header timeout, cookie scope).

## [0.2.0] - 2026-11-02

### Added

- `chunk_size` and `shard_size` (`--chunk-size`, `--shard-size`) also take a size per dim, e.g.
  `chunk_size={"y": 512, "x": 512, "band": 4}` (`--chunk-size y=512,x=512,band=4`) writes
  `(4, 512, 512)` chunks; the non-spatial dims were fixed at 1. An int still sets y and x, and y
  must equal x. A shard is a multiple of its chunk and is the dask block on that dim, so task
  memory is the product of the shard on every dim.
- A dim left out of `chunk_size` / `shard_size` has the chunk and shard of the source (the zarr
  encoding of its first data variable), and 256 and 4096 on y/x and 1 on another dim when the
  source has none. A source with a long chunk on a non-spatial dim now gives a long shard there,
  which raises task memory.

### Changed

- A level already on the store whose chunks or shards differ from the layout being written is
  rewritten instead of reused or resumed (resuming it could have two tasks rewrite one shard).

### Fixed

- The tile matrix set declared 256-pixel tiles whatever `chunk_size` was, which disagreed with the
  chunks and with `tile_matrix_limits`; its tile is now the y/x chunk.

## [0.1.4] - 2026-10-14

### Added

- `method="sum"` / `--method sum`: each output pixel is the sum of the valid source pixels (NaN and the numeric
  `nodata` are excluded) and is nodata only where none is valid, so totals such as population
  are conserved from level to level. The result keeps the source dtype; integers saturate.

## [0.1.3] - 2026-10-08

### Changed

- Level-0 resume is now opt-in: `resume=True` / `--resume` checks the completion marker, skips a
  complete level 0 and writes only the windows an interrupted run left out. By default a valid level
  0 already on the store is used as it is, and an absent or invalid one is written from scratch.

## [0.1.2] - 2026-09-23

Initial release.

### Added

- `to_geozarr`, a lazy, windowed and resumable writer of GeoZarr multiscale pyramids to zarr v3
  stores with sharding, for any xarray `DataArray`, `Dataset` or `DataTree` with a CRS.
- `ds.terrazarr.to_geozarr(...)` xarray accessor and a `terrazarr` command-line interface, both
  wrapping the same writer.
- Flat, sub-gigabyte peak memory regardless of raster size: level 0 is one task per output shard,
  each level above is reduced from its parent shards read one at a time, and nothing is ever
  materialised as a whole array in memory.
- Resumable level-0 writes: each finished window is recorded, so an interrupted run continues
  from the missing windows instead of starting over.
- Store-aware I/O: one read per input block, shard-aligned reads and writes, all-nodata blocks
  skipped, band-last images transposed once per block.
- Exact overview semantics: `2**L` native pixels per pixel at level `L`, anchored top-left,
  configurable nodata rule (mean of valid pixels, block blanked below 30% valid), integer
  rounding, and a decodable CRS at every level.
- Local paths and `s3://` URLs supported for both input and output.
- Configurable chunk size, shard size, aggregation method, nodata value, Dask worker topology,
  and compressor/compression level.
- Documentation site with API reference, benchmarks against eopf-geozarr, topozarr and GDAL, and
  a live demo serving a GeoZarr pyramid through TiTiler.

[Unreleased]: https://github.com/mindearth/terrazarr/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/mindearth/terrazarr/releases/tag/v0.3.0
[0.2.1]: https://github.com/mindearth/terrazarr/releases/tag/v0.2.1
[0.2.0]: https://github.com/mindearth/terrazarr/releases/tag/v0.2.0
[0.1.4]: https://github.com/mindearth/terrazarr/releases/tag/v0.1.4
[0.1.3]: https://github.com/mindearth/terrazarr/releases/tag/v0.1.3
[0.1.2]: https://github.com/mindearth/terrazarr/releases/tag/v0.1.2
