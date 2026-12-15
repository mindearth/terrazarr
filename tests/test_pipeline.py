import os
import time

import numpy as np
import pytest
import xarray as xr
import zarr
from rasterio.windows import from_bounds
from synth import make_input

from terrazarr import geozarr, utils
from terrazarr.store import get_zarr_store, set_spatial_info


def _yx(size):
    return size["y"] if isinstance(size, dict) else size


def _run(inp, out, **kw):
    ds = xr.open_dataset(get_zarr_store(inp), engine="zarr", chunks={"y": _yx(kw["shard_size"]), "x": _yx(kw["shard_size"])}, consolidated=False)
    ds = set_spatial_info(ds)
    params = dict(min_dimension=_yx(kw.get("chunk_size", 64)), chunk_size=64, max_retries=1)
    params.update(kw)
    params["sharding"] = params.pop("enable_sharding", True)
    if "nodata_value" in params:
        params["nodata"] = params.pop("nodata_value")
    return geozarr.to_geozarr(ds, out, **params)


def _open_level(out, level):
    return xr.open_dataset(get_zarr_store(out), group=str(level), engine="zarr", consolidated=False, decode_coords="all")


def test_precondition_shard_size_multiple_of_chunk_size(tmp_path):
    with pytest.raises(ValueError, match="multiple of its chunk"):
        geozarr.to_geozarr(xr.Dataset(), str(tmp_path / "o.zarr"), shard_size=300, chunk_size=256)


def test_encoding_shards_bounded_and_clipped():
    ds = xr.Dataset({"v": (("t", "y", "x"), np.zeros((12, 100, 3000), dtype="uint8"), {"grid_mapping": "spatial_ref"})})
    ds = ds.assign_coords(spatial_ref=xr.DataArray(0))
    enc = geozarr._create_geozarr_encoding(ds, None, chunk_size=256, shard_size=1024, enable_sharding=True)
    assert enc["v"]["chunks"] == (1, 100, 256)
    assert enc["v"]["shards"] == (1, 100, 1024), "one slice per shard, shard clipped to a chunk multiple"
    assert enc["spatial_ref"] == {"compressors": None}


def test_pipeline_2d_levels_and_georeferencing(tmp_path, dask_client):
    # 1000 is not a power of two: exercises trimming + constant pixel size
    inp = make_input(tmp_path / "in.zarr", shape=(1000, 1000), input_chunk=250)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=256, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0)

    root = zarr.open_group(get_zarr_store(out), mode="r")
    layout = root.attrs["multiscales"]["layout"]
    assert [e["asset"] for e in layout] == ["0", "1", "2", "3"]
    for e in layout:
        lv = int(e["asset"])
        px = e["spatial:transform"][0]
        assert px == pytest.approx(10.0 * 2**lv), "level pixel size is exactly 2**L native pixels"
        ds = _open_level(out, lv)
        assert ds.rio.transform().a == pytest.approx(px)
        assert ds.rio.transform().e == pytest.approx(-px)
        assert ds.sizes["y"] == 1000 // 2**lv and ds.sizes["x"] == 1000 // 2**lv
        from_bounds(*ds.rio.bounds(recalc=True), transform=ds.rio.transform())  # rasterio-consistent
        assert ds.rio.crs is not None and ds.rio.crs.to_epsg() == 3857, "grid_mapping must survive the write"
        assert ds["data"].attrs.get("grid_mapping") == "spatial_ref" or ds["data"].encoding.get("grid_mapping") == "spatial_ref"
        # level origin is the native origin (top-left anchored)
        assert ds.rio.transform().c == pytest.approx(1_000_000.0)
        assert ds.rio.transform().f == pytest.approx(5_000_000.0)

    # level 1 values: rounded mean of 2x2 blocks with nodata handling
    l0 = _open_level(out, 0)["data"].values
    l1 = _open_level(out, 1)["data"].values
    b = l0.reshape(500, 2, 500, 2).astype("float64")
    valid = b != 0
    cnt = valid.sum(axis=(1, 3))
    ref = np.where(cnt >= 1.2, np.rint(np.where(valid, b, 0).sum(axis=(1, 3)) / np.maximum(cnt, 1)), 0).astype("uint8")
    np.testing.assert_array_equal(l1, ref)


def test_metadata_follows_the_v0_1_conventions(tmp_path, dask_client):
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=256)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=128, chunk_size=64, method="mean")

    root = zarr.open_group(get_zarr_store(out), mode="r", use_consolidated=False)
    for c in root.attrs["zarr_conventions"]:
        assert f"zarr-conventions/{c['name']}/refs/tags/v0.1/schema.json" in c["schema_url"]
        assert f"zarr-conventions/{c['name']}/blob/v0.1/README.md" in c["spec_url"]
    assert "spatial:transform" not in root.attrs and "spatial:shape" not in root.attrs, (
        "spatial: MUST NOT put a transform or shape on a group with a multiscales layout"
    )
    for e in root.attrs["multiscales"]["layout"]:
        level = root[e["asset"]].attrs
        assert [c["name"] for c in level["zarr_conventions"]] == ["proj", "spatial"]
        assert level["proj:code"] == root.attrs["proj:code"]
        for key in ("spatial:transform", "spatial:shape", "spatial:bbox"):
            assert level[key] == e[key], "every level declares proj and spatial for its own arrays"
        assert level["spatial:dimensions"] == ["y", "x"]

    consolidated = zarr.open_group(get_zarr_store(out), mode="r").metadata.consolidated_metadata
    assert consolidated.metadata["1"].attributes["spatial:shape"] == [256, 256]

    # A store written with the transform on the pyramid group loses it on the next run.
    zarr.open_group(get_zarr_store(out), mode="r+").attrs["spatial:transform"] = [1, 0, 0, 0, -1, 0]
    _run(inp, out, shard_size=128, chunk_size=64, method="mean")
    assert "spatial:transform" not in zarr.open_group(get_zarr_store(out), mode="r", use_consolidated=False).attrs


def test_pipeline_3d_sharded(tmp_path, dask_client):
    inp = make_input(tmp_path / "in3.zarr", shape=(3, 512, 512), input_chunk=256)
    out = str(tmp_path / "out3.zarr")
    _run(inp, out, shard_size=256, chunk_size=64, enable_sharding=True, method="max", nodata_value=0)
    arr = zarr.open_array(get_zarr_store(out), path="0/data", mode="r")
    assert arr.shards == (1, 256, 256) and arr.chunks == (1, 64, 64)
    l1 = _open_level(out, 1)["data"]
    assert l1.dims == ("t", "y", "x") and l1.shape == (3, 256, 256)
    l0 = _open_level(out, 0)["data"].values
    np.testing.assert_array_equal(l1.values, l0.reshape(3, 256, 2, 256, 2).max(axis=(2, 4)))


def test_resume_skips_written_bands_and_levels(tmp_path, dask_client):
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=256, nan_corner=True)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=256, chunk_size=64, enable_sharding=True, method="mean")
    chunk_files = sorted(
        os.path.join(r, f) for r, _, fs in os.walk(os.path.join(out, "0", "data")) for f in fs if r.endswith("/c") or "/c/" in r
    )
    assert chunk_files
    before = {f: os.stat(f).st_mtime_ns for f in chunk_files}
    time.sleep(0.05)
    _run(inp, out, shard_size=256, chunk_size=64, enable_sharding=True, method="mean")
    after = {f: os.stat(f).st_mtime_ns for f in chunk_files}
    assert before == after, "a complete level 0 (NaN in the top-left pixel) must not be rewritten"


def test_validate_existing_band_accepts_nan_and_rejects_dtype_mismatch(tmp_path, dask_client):
    inp = make_input(tmp_path / "in.zarr", shape=(256, 256), input_chunk=128, nan_corner=True)
    ds = set_spatial_info(xr.open_dataset(get_zarr_store(inp), engine="zarr", chunks={}, consolidated=False))
    ds["data"].attrs["_ARRAY_DIMENSIONS"] = ["y", "x"]
    assert utils.validate_existing_band_data(ds, "data", ds)
    other = ds.copy()
    other["data"] = other["data"].astype("uint8")
    assert not utils.validate_existing_band_data(ds, "data", other)


def _reference_levels(l0, nlevels, nodata, dtype):
    levels = [l0]
    for _ in range(1, nlevels):
        prev = levels[-1]
        levels.append(utils.reduce_block(prev, 2, 2, "mean", nodata_value=nodata, out_dtype=dtype))
    return levels


@pytest.mark.parametrize("fuse", [True, False])
def test_fused_level1_store_levels_and_resume(tmp_path, dask_client, monkeypatch, fuse):
    """Level 1 fused with the level-0 write (or not), level 2 from the store one shard per
    task (16 shards), level 3 from memory (4 shards); all equal to the iterated kernel."""
    monkeypatch.setattr(geozarr, "FUSE_LEVEL_1", fuse)
    inp = make_input(tmp_path / "in.zarr", shape=(1000, 1000), input_chunk=250)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0)
    root = zarr.open_group(get_zarr_store(out), mode="r")
    nlevels = len(root.attrs["multiscales"]["layout"])
    assert nlevels == 4
    l0 = _open_level(out, 0)["data"].values
    for lv, ref in enumerate(_reference_levels(l0, nlevels, 0, "uint8")):
        got = _open_level(out, lv)
        np.testing.assert_array_equal(got["data"].values, ref)
        assert got.rio.crs is not None
        assert zarr.open_array(get_zarr_store(out), path=f"{lv}/data", mode="r").shards == (min(64, ref.shape[0]), min(64, ref.shape[1]))

    # resume: nothing is rewritten
    files = sorted(os.path.join(r, f) for lv in range(nlevels) for r, _, fs in os.walk(os.path.join(out, str(lv), "data", "c")) for f in fs)
    assert len(files) > 20
    before = {f: os.stat(f).st_mtime_ns for f in files}
    time.sleep(0.05)
    _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0)
    assert {f: os.stat(f).st_mtime_ns for f in files} == before


def test_pipeline_float_nan_nodata_and_compressor_none(tmp_path, dask_client):
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=256, dtype="float32", nodata=None)
    out = str(tmp_path / "out.zarr")
    from terrazarr.geozarr import make_compressor
    _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", compressor=make_compressor("none"))
    arr = zarr.open_array(get_zarr_store(out), path="1/data", mode="r")
    assert arr.compressors == ()
    l0 = _open_level(out, 0)["data"].values
    l1 = _open_level(out, 1)["data"].values
    np.testing.assert_allclose(l1, utils.reduce_block(l0, 2, 2, "mean", out_dtype="float32"), rtol=1e-6)
    assert np.isnan(l1[-1, -1]), "NaN block stays NaN"


def test_window_failure_is_retried_then_resumed(tmp_path, dask_client, monkeypatch, capsys):
    """A write-and-reduce task that fails once is retried within its window; one that fails for
    good fails the level cleanly, and the next run resumes from the windows already done
    without rewriting them. Judged by values: a missing shard reads as the fill value."""
    monkeypatch.setattr(geozarr, "FUSE_LEVEL_1", True)
    orig = geozarr._write_and_reduce
    flag = tmp_path / "failed_once"   # dask pickles the task function, so the state lives in a file

    def flaky(block, arr, *args, block_info=None, **kwargs):
        # dask passes block_info only to functions that name it; block_info is relative to
        # the window, the pipeline's offset kwarg makes it global
        off = kwargs.get("offset", (0, 0))
        origin = tuple(a + o for (a, _), o in zip(block_info[0]["array-location"], off)) if block_info else None
        if origin == (64, 64) and not flag.exists():
            flag.touch()
            raise RuntimeError("injected shard failure")
        if origin == (192, 192):
            raise RuntimeError("permanent shard failure")
        return orig(block, arr, *args, block_info=block_info, **kwargs)

    monkeypatch.setattr(geozarr, "_write_and_reduce", flaky)
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    src = xr.open_dataset(get_zarr_store(inp), engine="zarr", consolidated=False)["data"].values
    out = str(tmp_path / "out.zarr")
    with pytest.raises(RuntimeError, match="Failed to write all bands"):
        _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0,
             max_retries=2, window_shards=2)
    log = capsys.readouterr().out
    assert "injected shard failure" in log and "retrying" in log, "the once-failing window was not retried"
    assert "permanent shard failure" in log
    store = get_zarr_store(out)
    done, complete, size = geozarr._read_window_marker(store, "0")
    assert not complete and size == 2 and 0 < len(done) < 16, (done, complete)
    # shards of the windows marked done (every window but (1, 1), i.e. blocks 2-3 × 2-3)
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(os.path.join(out, "0", "data", "c")) for f in fs
                   if f.isdigit() and not (int(os.path.basename(r)) >= 2 and int(f) >= 2))
    assert files
    before = {f: os.stat(f).st_mtime_ns for f in files}
    time.sleep(0.05)

    monkeypatch.setattr(geozarr, "_write_and_reduce", orig)
    _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0,
         max_retries=1, window_shards=2, resume=True)
    assert "resuming from" in capsys.readouterr().out
    assert geozarr._read_window_marker(store, "0")[1], "completion marker missing after the resume"
    assert {f: os.stat(f).st_mtime_ns for f in files} == before, "windows already done were rewritten"
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    l0 = _open_level(out, 0)["data"].values
    np.testing.assert_array_equal(l0, src)
    for lv, ref in enumerate(_reference_levels(l0, nlevels, 0, "uint8")):
        np.testing.assert_array_equal(_open_level(out, lv)["data"].values, ref)


def _strip_marker(out):
    g = zarr.open_group(get_zarr_store(out), path="0", mode="r+", use_consolidated=False)
    for k in (geozarr.WINDOWS_DONE_ATTR, geozarr.LEVEL_COMPLETE_ATTR):
        g.attrs.pop(k, None)


def _level0_shards(out):
    root = os.path.join(out, "0", "data", "c")
    return {os.path.join(r, f): os.stat(os.path.join(r, f)).st_mtime_ns
            for r, _, fs in os.walk(root) for f in fs if f.isdigit()}


KW = dict(shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0, window_shards=2)


def test_existing_level_0_is_used_without_resume(tmp_path, dask_client, capsys):
    """Without resume a valid level 0 is used as it is, marker or not; nothing is rewritten."""
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **KW)
    _strip_marker(out)
    before = _level0_shards(out)
    assert before
    time.sleep(0.05)
    capsys.readouterr()
    _run(inp, out, **KW)
    assert "Level 0 already exists" in capsys.readouterr().out
    assert _level0_shards(out) == before, "level 0 was rewritten"
    src = xr.open_dataset(get_zarr_store(inp), engine="zarr", consolidated=False)["data"].values
    np.testing.assert_array_equal(_open_level(out, 0)["data"].values, src)


def test_level_0_without_array_dimensions_attribute_is_valid(tmp_path, dask_client, capsys):
    """A level 0 written by another tool has dimension_names but no legacy _ARRAY_DIMENSIONS
    attribute; it validates and is used as it is, nothing is deleted."""
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **KW)
    arr = zarr.open_array(get_zarr_store(out), path="0/data", mode="r+")
    attrs = dict(arr.attrs)
    attrs.pop("_ARRAY_DIMENSIONS", None)
    arr.attrs.clear()
    arr.attrs.update(attrs)
    assert "_ARRAY_DIMENSIONS" not in zarr.open_array(get_zarr_store(out), path="0/data", mode="r").attrs
    _strip_marker(out)
    before = _level0_shards(out)
    time.sleep(0.05)
    capsys.readouterr()
    _run(inp, out, **KW)
    log = capsys.readouterr().out
    assert "Level 0 already exists" in log and "Removing invalid" not in log
    assert _level0_shards(out) == before


def test_resume_without_marker_rewrites_level_0(tmp_path, dask_client, capsys):
    """With resume a level 0 that has no marker cannot be checked and is written again."""
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **KW)
    _strip_marker(out)
    before = _level0_shards(out)
    time.sleep(0.05)
    capsys.readouterr()
    _run(inp, out, resume=True, **KW)
    assert "Level 0 already exists" not in capsys.readouterr().out
    assert _level0_shards(out) != before, "level 0 was not rewritten"
    assert geozarr._read_window_marker(get_zarr_store(out), "0")[1]


def test_resume_skips_a_complete_level_0(tmp_path, dask_client, capsys):
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **KW)
    before = _level0_shards(out)
    time.sleep(0.05)
    capsys.readouterr()
    _run(inp, out, resume=True, **KW)
    assert "Level 0 already exists" in capsys.readouterr().out
    assert _level0_shards(out) == before


@pytest.mark.parametrize("window_shards", [2, 4, 64])
def test_windowed_write_equals_reference(tmp_path, dask_client, window_shards):
    """Level 0 and the fused level 1 written in windows of 2, 4 and (one window) 64 blocks give
    the same pyramid; a 1000² raster at chunk 64 is 16 × 16 blocks, so windows are partial at
    the edge and level-1 regions end on the trimmed level-1 shape."""
    inp = make_input(tmp_path / "in.zarr", shape=(1000, 1000), input_chunk=250)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=64, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0,
         window_shards=window_shards)
    store = get_zarr_store(out)
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    l0 = _open_level(out, 0)["data"].values
    np.testing.assert_array_equal(l0, xr.open_dataset(get_zarr_store(inp), engine="zarr", consolidated=False)["data"].values)
    for lv, ref in enumerate(_reference_levels(l0, nlevels, 0, "uint8")):
        np.testing.assert_array_equal(_open_level(out, lv)["data"].values, ref)
    done, complete, size = geozarr._read_window_marker(store, "0")
    assert complete and size == window_shards and len(done) == (16 // window_shards + (16 % window_shards > 0)) ** 2


def _windows(size, shard=64, window_shards=2):
    blocks = -(-size // shard)
    return (-(-blocks // window_shards)) ** 2


@pytest.mark.parametrize("fuse", [True, False])
@pytest.mark.parametrize("shape", [(1024, 1024), (2, 512, 512)])
def test_every_level_is_written_in_windows(tmp_path, dask_client, monkeypatch, fuse, shape):
    """Overview levels are written in windows of 2² shards like level 0, each recorded in the
    level's marker; a fused level 1 is written in the level-0 windows and has none."""
    monkeypatch.setattr(geozarr, "FUSE_LEVEL_1", fuse)
    inp = make_input(tmp_path / "in.zarr", shape=shape, input_chunk=128)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **KW)
    store = get_zarr_store(out)
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    assert nlevels == {1024: 5, 512: 4}[shape[-1]]
    l0 = _open_level(out, 0)["data"].values
    np.testing.assert_array_equal(l0, xr.open_dataset(get_zarr_store(inp), engine="zarr", consolidated=False)["data"].values)
    for lv, ref in enumerate(_reference_levels(l0, nlevels, 0, "uint8")):
        np.testing.assert_array_equal(_open_level(out, lv)["data"].values, ref, err_msg=f"level {lv}")
        done, complete, size = geozarr._read_window_marker(store, str(lv))
        if lv == 1 and fuse:
            assert size is None, "the fused level 1 is written in the level-0 windows"
            continue
        assert complete and size == 2 and len(done) == _windows(ref.shape[-1]), f"level {lv}"


def test_unsharded_levels_are_written_in_windows(tmp_path, dask_client):
    """Without sharding a window block (the shard size) spans several zarr chunks."""
    inp = make_input(tmp_path / "in.zarr", shape=(1000, 1000), input_chunk=250)
    out = str(tmp_path / "out.zarr")
    _run(inp, out, **{**KW, "chunk_size": 32, "enable_sharding": False})
    store = get_zarr_store(out)
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    l0 = _open_level(out, 0)["data"].values
    for lv, ref in enumerate(_reference_levels(l0, nlevels, 0, "uint8")):
        np.testing.assert_array_equal(_open_level(out, lv)["data"].values, ref, err_msg=f"level {lv}")
        arr = zarr.open_array(store, path=f"{lv}/data", mode="r")
        assert arr.shards is None and arr.chunks == (min(32, ref.shape[0]), min(32, ref.shape[1]))
    assert len(geozarr._read_window_marker(store, "2")[0]) == _windows(250)


@pytest.mark.parametrize("resume", [True, False])
def test_overview_window_failure_resumes_or_rewrites_the_level(tmp_path, dask_client, monkeypatch, capsys, resume):
    """A window of level 2 (4 windows of 2² shards) that fails for good leaves the level
    incomplete with the windows before it marked done, and no level above it. The next run
    finishes the level from its marker with resume, without rewriting the windows done, and
    rewrites it without; the incomplete level is never taken as complete."""
    orig = geozarr._read_reduce_block

    def failing(block_id=None, **kwargs):
        if kwargs["path"] == "1/data" and block_id[-2:] == (2, 2):
            raise RuntimeError("permanent overview failure")
        return orig(block_id=block_id, **kwargs)

    inp = make_input(tmp_path / "in.zarr", shape=(1024, 1024), input_chunk=128)
    out = str(tmp_path / "out.zarr")
    store = get_zarr_store(out)
    monkeypatch.setattr(geozarr, "_read_reduce_block", failing)
    with pytest.raises(RuntimeError, match=r"window \(1, 1\) failed"):
        _run(inp, out, **KW)
    done, complete, size = geozarr._read_window_marker(store, "2")
    assert not complete and size == 2 and done == {(0, 0), (0, 1), (1, 0)}
    assert not os.path.exists(os.path.join(out, "3")), "no level above the incomplete one"
    shards = {os.path.join(r, f): os.stat(os.path.join(r, f)).st_mtime_ns
              for r, _, fs in os.walk(os.path.join(out, "2", "data", "c")) for f in fs
              if f.isdigit() and not (int(os.path.basename(r)) >= 2 and int(f) >= 2)}
    assert len(shards) == 12, "the shards of the 3 windows done"
    time.sleep(0.05)

    monkeypatch.setattr(geozarr, "_read_reduce_block", orig)
    capsys.readouterr()
    _run(inp, out, resume=resume, **KW)
    log = capsys.readouterr().out
    after = {f: os.stat(f).st_mtime_ns for f in shards}
    if resume:
        assert "Resuming overview level 2" in log and "(1 to do, 3 done)" in log
        assert after == shards, "windows already done were rewritten"
    else:
        assert "Writing overview level 2" in log and "(4 to do, 0 done)" in log
        assert after != shards, "the incomplete level was not rewritten"
    assert geozarr._read_window_marker(store, "2")[1]
    l0 = _open_level(out, 0)["data"].values
    for lv, ref in enumerate(_reference_levels(l0, 5, 0, "uint8")):
        np.testing.assert_array_equal(_open_level(out, lv)["data"].values, ref, err_msg=f"level {lv}")


def test_all_fill_blocks_skip_the_write(tmp_path, dask_client):
    """A level-0 block equal to the array fill value is not written (zarr would store nothing
    for it, but only after walking every inner chunk); a block of nodata that is not the fill
    value is stored as before."""
    # uint8, fill 0 == nodata 0: an all-zero 128² block leaves no shard
    inp = make_input(tmp_path / "in.zarr", shape=(512, 512), input_chunk=128)
    zarr.open_array(get_zarr_store(inp), path="data", mode="r+")[:128, :128] = 0
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=128, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0)
    arr = zarr.open_array(get_zarr_store(out), path="0/data", mode="r")
    src = xr.open_dataset(get_zarr_store(inp), engine="zarr", consolidated=False)["data"].values
    assert not src[:128, :128].any() and arr.fill_value == 0
    assert not os.path.exists(os.path.join(out, "0", "data", "c", "0", "0")), "the all-fill shard was written"
    assert os.path.exists(os.path.join(out, "0", "data", "c", "0", "1"))
    np.testing.assert_array_equal(arr[:], src)
    # float32 with NaN fill: zeros are data and every block is stored
    inp2 = make_input(tmp_path / "in2.zarr", shape=(512, 512), input_chunk=128, dtype="float32", nodata=None)
    zarr.open_array(get_zarr_store(inp2), path="data", mode="r+")[:128, :128] = 0.0
    src2 = xr.open_dataset(get_zarr_store(inp2), engine="zarr", consolidated=False)["data"].values
    out2 = str(tmp_path / "out2.zarr")
    _run(inp2, out2, shard_size=128, chunk_size=64, enable_sharding=True, method="mean", nodata_value=0)
    arr2 = zarr.open_array(get_zarr_store(out2), path="0/data", mode="r")
    assert np.isnan(arr2.fill_value)
    assert os.path.exists(os.path.join(out2, "0", "data", "c", "0", "0")), "zeros are data when the fill value is NaN"
    np.testing.assert_array_equal(arr2[:], src2)


def test_band_last_source_is_one_task_per_block(tmp_path, dask_client):
    """A (y, x, band) source whose block holds every band keeps the bands together in the dask
    block (one read, one transpose, one task writing all band shards) and gives the same
    pyramid as the per-band reference."""
    H = W = 512
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, (H, W, 3), dtype="uint8")
    data[:, :200, :] = 0
    ds = xr.Dataset({"data": (("y", "x", "band"), data)},
                    coords={"y": 5e6 - np.arange(H) * 10.0, "x": 1e6 + np.arange(W) * 10.0, "band": np.arange(3)})
    ds = ds.rio.write_crs("EPSG:3857")
    inp = str(tmp_path / "bl.zarr")
    ds.to_zarr(inp, mode="w", zarr_format=3, consolidated=False, encoding={"data": {"chunks": (128, 128, 3)}})
    enc = {"chunks": (1, 64, 64), "shards": (1, 128, 128)}
    src = xr.open_dataset(get_zarr_store(inp), engine="zarr", chunks={"y": 128, "x": 128}, consolidated=False)["data"].transpose("band", "y", "x")
    assert geozarr._dask_chunks_for(enc, src.dims, 128, src.data.chunks) == {"band": 3, "y": 128, "x": 128}
    out = str(tmp_path / "out.zarr")
    _run(inp, out, shard_size=128, chunk_size={"y": 64, "x": 64, "band": 1}, enable_sharding=True, method="mean", nodata_value=0)
    arr = zarr.open_array(get_zarr_store(out), path="0/data", mode="r")
    assert arr.shape == (3, H, W) and arr.shards == (1, 128, 128)
    ref0 = np.moveaxis(data, -1, 0)
    np.testing.assert_array_equal(arr[:], ref0)
    l1 = _open_level(out, 1)["data"].values
    np.testing.assert_array_equal(l1, utils.reduce_block(ref0, 2, 2, "mean", nodata_value=0, out_dtype="uint8"))


def test_sizes_by_dim_are_validated_and_resolved():
    ds = xr.Dataset({"v": (("band", "y", "x"), np.zeros((4, 8, 8), dtype="uint8"))})
    with pytest.raises(ValueError, match="y and x together and equal"):
        geozarr.resolve_layout(ds, {"y": 512, "x": 256})
    with pytest.raises(ValueError, match="y and x together and equal"):
        geozarr.resolve_layout(ds, {"y": 512})
    with pytest.raises(ValueError, match="positive int"):
        geozarr.resolve_layout(ds, {"band": "4"})
    with pytest.raises(ValueError, match="positive int"):
        geozarr.resolve_layout(ds, 0)
    with pytest.raises(ValueError, match="multiple of its chunk"):
        geozarr.resolve_layout(ds, {"band": 4}, {"band": 6})
    with pytest.raises(ValueError, match="multiple of its chunk"):
        geozarr.resolve_layout(ds, 512, 1000)
    with pytest.raises(ValueError, match="does not have"):
        geozarr.resolve_layout(ds, {"time": 2})
    assert geozarr.resolve_layout(ds, 512, 8192) == ({"y": 512, "x": 512}, {"y": 8192, "x": 8192})
    assert geozarr.resolve_layout(ds, {"y": 512, "x": 512, "band": 4}, {"y": 8192, "x": 8192}) == (
        {"y": 512, "x": 512, "band": 4}, {"y": 8192, "x": 8192, "band": 4}), "a lead shard left out is the chunk"
    assert geozarr.resolve_layout(ds, {"band": 2}, {"band": 8}) == (
        {"y": 256, "x": 256, "band": 2}, {"y": 4096, "x": 4096, "band": 8}), "y/x left out: the defaults"
    assert geozarr.resolve_layout(ds, None, {"band": 3})[0]["band"] == 1, "a lead chunk left out is 1"


def test_unknown_dim_is_rejected(tmp_path, dask_client):
    inp = make_input(tmp_path / "in3.zarr", shape=(3, 128, 128), input_chunk=64)
    with pytest.raises(ValueError, match="does not have"):
        _run(inp, str(tmp_path / "o.zarr"), shard_size=128, chunk_size={"y": 64, "x": 64, "band": 3})


def test_encoding_chunks_and_shards_on_a_lead_dim():
    ds = xr.Dataset({"v": (("band", "y", "x"), np.zeros((6, 100, 3000), dtype="uint8"), {"grid_mapping": "spatial_ref"})})
    ds = ds.assign_coords(spatial_ref=xr.DataArray(0))
    sizes = {"band": (2, 4)}
    enc = geozarr._create_geozarr_encoding(ds, None, 256, 1024, True, sizes)
    assert enc["v"]["chunks"] == (2, 100, 256)
    assert enc["v"]["shards"] == (4, 100, 1024)
    big = geozarr._create_geozarr_encoding(ds, None, 256, 1024, True, {"band": (4, 4096)})
    assert big["v"]["chunks"] == (4, 100, 256)
    assert big["v"]["shards"] == (4, 100, 1024), "shard clipped to a chunk multiple within the dim"
    assert geozarr._dask_chunks_for(enc["v"], ds["v"].dims, 1024, None, sizes) == {"band": 4, "y": 100, "x": 1024}
    flat = geozarr._create_geozarr_encoding(ds, None, 256, 1024, False, sizes)
    assert geozarr._dask_chunks_for(flat["v"], ds["v"].dims, 1024, None, sizes) == {"band": 4, "y": 1024, "x": 1024}
    # a source block of 6 slices is not a whole number of 4-slice shards: not kept whole
    assert geozarr._dask_chunks_for(enc["v"], ds["v"].dims, 1024, [(6,), (100,), (3000,)], sizes)["band"] == 4


@pytest.mark.parametrize("sharding", [True, False])
def test_chunks_on_a_lead_dim_levels_equal_reference(tmp_path, dask_client, monkeypatch, sharding):
    # 6 slices in blocks of 4: the last block is partial; MIN_BLOCKS 1 sends level 2 through the store
    monkeypatch.setattr(geozarr, "MIN_BLOCKS_FROM_STORE", 1)
    inp = make_input(tmp_path / "in6.zarr", shape=(6, 512, 512), input_chunk=256)
    out = str(tmp_path / "out6.zarr")
    _run(inp, out, shard_size={"y": 128, "x": 128, "t": 4}, chunk_size={"y": 64, "x": 64, "t": 2},
         enable_sharding=sharding, method="max")
    for level in (0, 1, 2):
        arr = zarr.open_array(get_zarr_store(out), path=f"{level}/data", mode="r")
        assert arr.chunks[0] == 2
        assert (arr.shards[0] if sharding else 4) == 4
        assert arr.shape[0] == 6
    l0 = _open_level(out, 0)["data"].values
    l1 = _open_level(out, 1)["data"].values
    l2 = _open_level(out, 2)["data"].values
    np.testing.assert_array_equal(l1, l0.reshape(6, 256, 2, 256, 2).max(axis=(2, 4)))
    np.testing.assert_array_equal(l2, l1.reshape(6, 128, 2, 128, 2).max(axis=(2, 4)))


def _source(tmp_path, chunks, shards=None, shape=(6, 512, 512), dims=("band", "y", "x"), name="src"):
    ds = xr.Dataset({"v": (dims, np.zeros(shape, dtype="uint8"))})
    enc = {"chunks": chunks, **({"shards": shards} if shards else {})}
    path = str(tmp_path / f"{name}.zarr")
    ds.to_zarr(path, zarr_format=3, consolidated=False, encoding={"v": enc})
    return xr.open_dataset(path, engine="zarr", chunks={}, consolidated=False)


def test_source_layout_is_read_from_the_encoding(tmp_path):
    src = _source(tmp_path, (2, 64, 128), (4, 256, 512))
    assert geozarr._source_layout(xr.DataTree(src)) == (128, 512, {"band": 2}, {"band": 4})
    src = _source(tmp_path, (2, 64, 64), name="unsharded")
    assert geozarr._source_layout(xr.DataTree(src)) == (64, None, {"band": 2}, {})
    src = _source(tmp_path, (64, 128, 2), (256, 512, 4), shape=(512, 512, 6), dims=("y", "x", "band"), name="bandlast")
    assert geozarr._source_layout(xr.DataTree(src.transpose("band", "y", "x"))) == (128, 512, {"band": 2}, {"band": 4}), \
        "a transpose after opening keeps the stored order in the encoding"
    with pytest.raises(ValueError, match="source's chunk"):
        geozarr.resolve_layout(_source(tmp_path, (3, 64, 64), name="odd"), shard_size={"band": 4})
    bare = xr.Dataset({"v": (("band", "y", "x"), np.zeros((2, 8, 8)))})
    assert geozarr._source_layout(xr.DataTree(bare)) == (None, None, {}, {}), "no encoding: nothing"


def test_layout_defaults_to_the_source(tmp_path, dask_client):
    src = set_spatial_info(_source(tmp_path, (2, 64, 64), (4, 128, 128), shape=(6, 512, 512)).assign_coords(
        y=-np.arange(512) * 10.0 + 5_000_000, x=np.arange(512) * 10.0 + 1_000_000))
    out = str(tmp_path / "o.zarr")
    geozarr.to_geozarr(src, out, max_retries=1, method="max")
    arr = zarr.open_array(get_zarr_store(out), path="0/v", mode="r")
    assert arr.chunks == (2, 64, 64) and arr.shards == (4, 128, 128)
    # a chunk given by the caller replaces the source's, shard and all, for that dim only
    out = str(tmp_path / "o2.zarr")
    geozarr.to_geozarr(src, out, max_retries=1, method="max", chunk_size={"y": 32, "x": 32, "band": 3})
    arr = zarr.open_array(get_zarr_store(out), path="0/v", mode="r")
    assert arr.chunks == (3, 32, 32) and arr.shards == (3, 128, 128)


def test_cli_without_sizes_keeps_the_source_layout_and_reads_by_shard(tmp_path, monkeypatch):
    from terrazarr import cli

    _source(tmp_path, (2, 64, 64), (4, 128, 128), name="clisrc")
    path = str(tmp_path / "clisrc.zarr")
    seen = {}
    real = geozarr.to_geozarr

    def spy(ds, out, **kw):
        seen["chunks"] = {d: c[0] for d, c in ds.chunksizes.items()}
        seen.update(kw)
        return real(ds.rio.write_crs("EPSG:3857").assign_coords(
            y=-np.arange(512) * 10.0 + 5_000_000, x=np.arange(512) * 10.0 + 1_000_000), out, **kw)

    monkeypatch.setattr(cli, "to_geozarr", spy)
    monkeypatch.setattr(cli, "get_dask_client", lambda **_: type("C", (), {"dashboard_link": "", "close": lambda self: None})())
    out = str(tmp_path / "cli.zarr")
    cli.main(["--input", path, "--output", out, "--sharding", "--method", "max"])
    assert seen["chunks"] == {"band": 4, "y": 128, "x": 128}, "input read in blocks of the output shard"
    assert (seen["chunk_size"], seen["shard_size"]) == ({"y": 64, "x": 64, "band": 2}, {"y": 128, "x": 128, "band": 4})
    arr = zarr.open_array(get_zarr_store(out), path="0/v", mode="r")
    assert arr.chunks == (2, 64, 64) and arr.shards == (4, 128, 128)


@pytest.mark.parametrize("resume", [False, True])
def test_a_level_with_another_layout_is_rewritten_not_reused(tmp_path, dask_client, resume):
    inp = make_input(tmp_path / "in4.zarr", shape=(4, 256, 256), input_chunk=128)
    out = str(tmp_path / "out4.zarr")
    _run(inp, out, shard_size=128, chunk_size={"y": 64, "x": 64, "t": 1}, method="max")
    _run(inp, out, shard_size={"y": 128, "x": 128, "t": 4}, chunk_size={"y": 64, "x": 64, "t": 2}, method="max", resume=resume)
    for level in (0, 1, 2):
        arr = zarr.open_array(get_zarr_store(out), path=f"{level}/data", mode="r")
        assert arr.chunks[0] == 2 and arr.shards[0] == 4, f"level {level} has the new layout"
    l0 = _open_level(out, 0)["data"].values
    np.testing.assert_array_equal(_open_level(out, 1)["data"].values, l0.reshape(4, 128, 2, 128, 2).max(axis=(2, 4)))


def test_tile_matrix_set_tile_is_the_chunk(tmp_path, dask_client):
    inp = make_input(tmp_path / "tms.zarr", shape=(1, 512, 384), input_chunk=128)
    out = str(tmp_path / "tms_out.zarr")
    _run(inp, out, shard_size=128, chunk_size=64, method="mean")
    attrs = zarr.open_group(get_zarr_store(out), mode="r").attrs
    assert attrs["multiscales"]["tile_matrix_set"] == attrs["tile_matrix_set"]
    limits = attrs["tile_matrix_limits"]
    for tm in attrs["tile_matrix_set"]["tileMatrices"]:
        assert (tm["tileWidth"], tm["tileHeight"]) == (64, 64), f"level {tm['id']}: the tile is the chunk"
        lim = limits[tm["id"]]
        assert (tm["matrixWidth"], tm["matrixHeight"]) == (lim["maxTileCol"] + 1, lim["maxTileRow"] + 1), \
            f"level {tm['id']}: the matrix agrees with its limits"
    assert attrs["tile_matrix_set"]["tileMatrices"][0]["matrixWidth"] == 6, "384 px in 64 px tiles"


def test_another_resampling_method_is_rejected(tmp_path, dask_client):
    inp = make_input(tmp_path / "rs.zarr", shape=(512, 512), input_chunk=256)
    out = str(tmp_path / "rs_out.zarr")
    _run(inp, out, shard_size=256, chunk_size=64, method="mean")
    attrs = zarr.open_group(get_zarr_store(out), mode="r").attrs
    assert attrs[geozarr.RESAMPLING_ATTR] == attrs["multiscales"]["resampling_method"] == "mean"
    before = sorted(os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs)
    with pytest.raises(ValueError, match="resampled with \\['mean'\\], not 'max'"):
        _run(inp, out, shard_size=256, chunk_size=64, method="max")
    assert sorted(os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs) == before, "nothing is written"
    _run(inp, out, shard_size=256, chunk_size=64, method="mean")  # the same method is accepted


def test_an_interrupted_run_keeps_its_resampling_method(tmp_path, dask_client):
    # An interrupted run has the terrazarr attribute but no multiscales yet.
    inp = make_input(tmp_path / "rs.zarr", shape=(512, 512), input_chunk=256)
    out = str(tmp_path / "rs_out.zarr")
    zarr.open_group(get_zarr_store(out), mode="a", zarr_format=3).attrs[geozarr.RESAMPLING_ATTR] = "median"
    with pytest.raises(ValueError, match="not 'sum'"):
        _run(inp, out, shard_size=256, chunk_size=64, method="sum", resume=True)


def _two_vars(n=512, shard=128):
    """Dataset of two variables on one grid: ``a`` (y, x) uint8 and ``b`` (time, y, x) float32."""
    rng = np.random.default_rng(1)
    y, x = np.linspace(60, -60, n), np.linspace(-90, 90, n)
    ds = xr.Dataset(
        {
            "a": (("y", "x"), rng.integers(1, 9, (n, n)).astype("uint8")),
            "b": (("time", "y", "x"), rng.random((2, n, n)).astype("float32")),
        },
        coords={"time": np.array(["2020-01-01", "2021-01-01"], dtype="datetime64[ns]"), "y": y, "x": x},
    ).rio.write_crs("EPSG:4326")
    return ds.chunk({"time": 1, "y": shard, "x": shard})


VKW = dict(chunk_size=64, shard_size=128, method="max", window_shards=2, max_retries=1)


def _files(out, var):
    return {os.path.join(r, f): os.stat(os.path.join(r, f)).st_mtime_ns
            for r, _, fs in os.walk(out) for f in fs if f"{os.sep}{var}{os.sep}" in os.path.join(r, "")}


def test_variables_are_written_one_at_a_time_into_one_pyramid(tmp_path, dask_client):
    ds = _two_vars()
    ref = str(tmp_path / "ref.zarr")
    geozarr.to_geozarr(ds, ref, **VKW)
    out = str(tmp_path / "out.zarr")
    geozarr.to_geozarr(ds, out, variables="a", **VKW)
    nlevels = len(zarr.open_group(get_zarr_store(out), mode="r").attrs["multiscales"]["layout"])
    assert nlevels > 2
    for lv in range(nlevels):
        assert list(_open_level(out, lv).data_vars) == ["a"], f"level {lv}"
    a_files = _files(out, "a")
    assert a_files
    time.sleep(0.05)
    geozarr.to_geozarr(ds, out, variables=["b"], **VKW)
    assert _files(out, "a") == a_files, "writing b rewrote a"
    store = get_zarr_store(out)
    for lv in range(nlevels):
        got, want = _open_level(out, lv), _open_level(ref, lv)
        assert sorted(got.data_vars) == ["a", "b"], f"level {lv}"
        for v in ("a", "b"):
            np.testing.assert_array_equal(got[v].values, want[v].values, err_msg=f"level {lv} {v}")
        done, complete, _ = geozarr._read_window_marker(store, str(lv), ["a", "b"])
        assert complete or lv == 1, f"level {lv} incomplete"   # level 1 is complete with level 0
    _, complete, _ = geozarr._read_window_marker(store, "0", ["a", "b"], require_all=True)
    assert complete
    # a third run of a is a no-op: its level 0 and overviews are complete
    time.sleep(0.05)
    geozarr.to_geozarr(ds, out, variables="a", resume=True, **VKW)
    assert _files(out, "a") == a_files


def test_an_interrupted_variable_resumes_without_touching_the_others(tmp_path, dask_client, monkeypatch):
    ds = _two_vars()
    out = str(tmp_path / "out.zarr")
    geozarr.to_geozarr(ds, out, variables="a", **VKW)
    a_files = _files(out, "a")
    orig = geozarr._compute_windows
    calls = {"n": 0}

    def fail_on_level_3(store, group_path, label, *args, **kw):
        if group_path == "3":
            raise RuntimeError("interrupted at level 3")
        calls["n"] += 1
        return orig(store, group_path, label, *args, **kw)

    monkeypatch.setattr(geozarr, "_compute_windows", fail_on_level_3)
    with pytest.raises(RuntimeError, match="interrupted at level 3"):
        geozarr.to_geozarr(ds, out, variables="b", **VKW)
    store = get_zarr_store(out)
    assert geozarr._read_window_marker(store, "3", ["a"])[1], "a's record at level 3 was lost"
    assert not geozarr._read_window_marker(store, "3", ["b"])[1]
    root = zarr.open_group(store, mode="r", use_consolidated=False)
    for lv in ("0", "1", "2"):
        assert "b" in root[lv] and root[lv].attrs.get("spatial:shape"), (
            f"adding b to level {lv} dropped its proj and spatial attributes"
        )
    monkeypatch.setattr(geozarr, "_compute_windows", orig)
    time.sleep(0.05)
    geozarr.to_geozarr(ds, out, variables="b", resume=True, **VKW)
    assert _files(out, "a") == a_files
    ref = str(tmp_path / "ref.zarr")
    geozarr.to_geozarr(ds, ref, **VKW)
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    for lv in range(nlevels):
        np.testing.assert_array_equal(_open_level(out, lv)["b"].values, _open_level(ref, lv)["b"].values)


def test_a_record_without_variables_stands_for_every_array_of_the_level(tmp_path, dask_client):
    """A store written before the per-variable records: its record covers every array."""
    ds = _two_vars()
    out = str(tmp_path / "out.zarr")
    geozarr.to_geozarr(ds, out, variables="a", **VKW)
    store = get_zarr_store(out)
    nlevels = len(zarr.open_group(store, mode="r").attrs["multiscales"]["layout"])
    for lv in range(nlevels):   # back to the format without variables
        g = zarr.open_group(store, path=str(lv), mode="r+", use_consolidated=False)
        attrs = g.attrs.asdict()
        rec = attrs.pop(geozarr.WINDOWS_DONE_ATTR, None)
        if rec and "a" in rec["variables"]:   # level 1 has none: it is complete with level 0
            e = rec["variables"]["a"]
            attrs[geozarr.WINDOWS_DONE_ATTR] = {"window_shards": e["window_shards"], "windows": e["windows"]}
            attrs[geozarr.LEVEL_COMPLETE_ATTR] = e["complete"]
        g.attrs.put(attrs)
    assert geozarr._read_window_marker(store, "0", ["a"], require_all=True)[1]
    a_files = _files(out, "a")
    time.sleep(0.05)
    geozarr.to_geozarr(ds, out, variables="b", resume=True, **VKW)
    assert _files(out, "a") == a_files
    attrs = zarr.open_group(store, path="0", mode="r", use_consolidated=False).attrs.asdict()
    assert geozarr.LEVEL_COMPLETE_ATTR not in attrs
    assert set(attrs[geozarr.WINDOWS_DONE_ATTR]["variables"]) == {"a", "b"}
    assert geozarr._read_window_marker(store, "0", ["a", "b"], require_all=True)[1]


def test_unknown_variables_are_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"\['c'\] are not in the input; it has \['a', 'b'\]"):
        geozarr.to_geozarr(_two_vars(), str(tmp_path / "out.zarr"), variables=["a", "c"], **VKW)
    assert not os.path.exists(tmp_path / "out.zarr")


def test_cli_variables_option():
    from terrazarr.cli import build_parser
    args = build_parser().parse_args(["--input", "i", "--output", "o", "--variables", "a, b"])
    assert args.variables == ["a", "b"]
    assert build_parser().parse_args(["--input", "i", "--output", "o"]).variables is None


@pytest.mark.parametrize("dtype,method,nodata", [("float32", "mean", None), ("uint8", "sum", None), ("int8", "min", 0)])
def test_absent_parent_shards_are_not_read(tmp_path, dask_client, monkeypatch, dtype, method, nodata):
    """A sparse raster: the shards never written read as the fill value, without a read."""
    monkeypatch.setattr(geozarr, "MIN_BLOCKS_FROM_STORE", 1)
    n, shard = 1024, 128
    rng = np.random.default_rng(2)
    fill = np.nan if dtype == "float32" else 0
    data = np.full((2, n, n), fill, dtype=dtype)
    data[:, 100:300, 600:700] = rng.integers(1, 9, (2, 200, 100)).astype(dtype)   # a few shards hold data
    ds = xr.Dataset({"v": (("time", "y", "x"), data)},
                    coords={"time": [0, 1], "y": np.linspace(60, -60, n), "x": np.linspace(-90, 90, n)})
    ds = ds.rio.write_crs("EPSG:4326").chunk({"time": 1, "y": shard, "x": shard})
    kw = dict(chunk_size=64, shard_size=shard, method=method, nodata=nodata, window_shards=2, max_retries=1)
    skipped = []
    orig = geozarr._parent_shards_absent

    def counting(*a, **k):
        absent = orig(*a, **k)
        skipped.append(absent)
        return absent

    monkeypatch.setattr(geozarr, "_parent_shards_absent", counting)
    out = str(tmp_path / "skip.zarr")
    geozarr.to_geozarr(ds, out, **kw)
    monkeypatch.setattr(geozarr, "SKIP_ABSENT_SHARDS", False)
    ref = str(tmp_path / "read.zarr")
    geozarr.to_geozarr(ds, ref, **kw)
    assert any(skipped) and not all(skipped), "both absent and present parent shards are expected"
    nlevels = len(zarr.open_group(get_zarr_store(out), mode="r").attrs["multiscales"]["layout"])
    assert nlevels >= 4
    for lv in range(nlevels):
        np.testing.assert_array_equal(_open_level(out, lv)["v"].values, _open_level(ref, lv)["v"].values,
                                      err_msg=f"level {lv}")
