import astropy.units as u
import numpy as np
import pytest
from cxotime import CxoTime

from chandra_aca.dark_model import dark_temp_scale
from chandra_aca.manvr_mon_images import (
    DN_TO_ELEC,
    EPOCH_2_START,
    _get_epoch,
    get_manvr_indices,
    read_manvr_mon_images,
)


def test_read_manvr_mon_images_no_temperature_correction():
    """Test reading without temperature correction"""
    # This also tests specifying a start time before the start of data, which is on
    # 2023:295.
    dat = read_manvr_mon_images(start="2023:100", stop="2023:310", t_ccd_ref=None)
    assert np.allclose(dat["img_raw"] * DN_TO_ELEC, dat["img_corr"])
    assert len(dat) == 46065


def test_read_manvr_mon_images_with_temperature_correction():
    """Test reading without temperature correction"""
    # This also tests specifying a start time before the start of data, which is on
    # 2023:295.
    dat = read_manvr_mon_images(
        start="2025:300",
        stop="2025:302",
        t_ccd_ref=-5.0,
        scale_4c=1.5,
    )
    dark_scale = dark_temp_scale(dat["t_ccd"], t_ccd_ref=-5.0, scale_4c=1.5)
    img_corr = (
        dat["img_raw"] * DN_TO_ELEC * dark_scale.astype(np.float32)[:, None, None, None]
    )
    assert np.allclose(dat["img_corr"], img_corr)

    assert dat.colnames == [
        "time",
        "img_raw",
        "mask",
        "sum_outlier",
        "corr_sum_outlier",
        "bad_pixels",
        "t_ccd",
        "zero_offsets",
        "earth_limb_angle",
        "moon_limb_angle",
        "rate",
        "idx_manvr",
        "row0",
        "col0",
        "epoch",
        "img_corr",
    ]

    assert dat.info(out=None).pformat() == [
        "      name        dtype    shape   unit format description class  n_bad length",
        "---------------- ------- --------- ---- ------ ----------- ------ ----- ------",
        "            time float64                   .3f             Column     0   6434",
        "         img_raw   int16 (8, 8, 8)                         Column     0   6434",
        "            mask   uint8      (8,)                         Column     0   6434",
        "     sum_outlier    bool      (8,)                         Column     0   6434",
        "corr_sum_outlier    bool      (8,)                         Column     0   6434",
        "      bad_pixels    bool      (8,)                         Column     0   6434",
        "           t_ccd float64                   .2f             Column     0   6434",
        "    zero_offsets   int16      (4,)                         Column     0   6434",
        "earth_limb_angle float32                                   Column     0   6434",
        " moon_limb_angle float32                                   Column     0   6434",
        "            rate float32                                   Column     0   6434",
        "       idx_manvr   int32                                   Column     0   6434",
        "            row0   int16      (8,)                         Column     0   6434",
        "            col0   int16      (8,)                         Column     0   6434",
        "           epoch    int8                                   Column     0   6434",
        "        img_corr float32 (8, 8, 8)         .0f             Column     0   6434",
    ]


def test_read_manvr_mon_images_require_same_row_col():
    """Test reading with require_same_row_col option"""
    dat = read_manvr_mon_images(
        start="2025:001",
        stop="2025:002",
        require_same_row_col=True,
    )

    # Check that all row0 and col0 values are the same as the median
    median_row0 = np.median(dat["row0"], axis=0)
    median_col0 = np.median(dat["col0"], axis=0)
    assert np.all(dat["row0"] == median_row0[None, :])
    assert np.all(dat["col0"] == median_col0[None, :])


def test_read_manvr_mon_images_require_same_row_col_false():
    """Test reading with require_same_row_col option"""
    dat = read_manvr_mon_images(
        start="2025:001",
        stop="2025:002",
        require_same_row_col=False,
    )

    # Check for known case where the col0 values differ (in slot 7)
    median_col0 = np.median(dat["col0"], axis=0)
    assert not np.all(dat["col0"] == median_col0[None, :])


def test_read_manvr_mon_images_exact_interval():
    """Test exact_interval parameter behavior"""
    # Test with a narrow time range that falls within a maneuver
    start = "2025:301:02:00:00"
    stop = "2025:301:02:10:00"

    # Get data with exact_interval=False (default - include full maneuvers)
    dat_full_manvr = read_manvr_mon_images(
        start=start,
        stop=stop,
        exact_interval=False,
    )

    # Has data outside of start/stop but contained within maneuver starting at
    # 2025:301:01:51:26.182.
    exp_full = ["2025:301:01:51:31.741", "2025:301:02:21:35.741"]
    assert np.all(CxoTime(dat_full_manvr["time"][[0, -1]]).date == exp_full)

    # Get data with exact_interval=True (only exact time range)
    dat_exact = read_manvr_mon_images(
        start=start,
        stop=stop,
        exact_interval=True,
    )

    # Contained within start / stop
    exp_exact = ["2025:301:02:00:00.141", "2025:301:02:09:58.741"]
    assert np.all(CxoTime(dat_exact["time"][[0, -1]]).date == exp_exact)


@pytest.mark.parametrize("exact_interval", [True, False])
def test_read_manvr_mon_images_zero_length(exact_interval):
    """Test a short interval not containing manvr mon data (during NPNT)"""
    dat = read_manvr_mon_images(
        "2024:001:01:00:00", "2024:001:01:01:00", exact_interval=exact_interval
    )
    assert len(dat) == 0
    exp = [
        "      name        dtype    shape   unit format description class  n_bad length",
        "---------------- ------- --------- ---- ------ ----------- ------ ----- ------",
        "            time float64                   .3f             Column     0      0",
        "         img_raw   int16 (8, 8, 8)                         Column     0      0",
        "            mask   uint8      (8,)                         Column     0      0",
        "     sum_outlier    bool      (8,)                         Column     0      0",
        "corr_sum_outlier    bool      (8,)                         Column     0      0",
        "      bad_pixels    bool      (8,)                         Column     0      0",
        "           t_ccd float64                   .2f             Column     0      0",
        "    zero_offsets   int16      (4,)                         Column     0      0",
        "earth_limb_angle float32                                   Column     0      0",
        " moon_limb_angle float32                                   Column     0      0",
        "            rate float32                                   Column     0      0",
        "       idx_manvr   int32                                   Column     0      0",
        "            row0   int16      (8,)                         Column     0      0",
        "            col0   int16      (8,)                         Column     0      0",
        "           epoch    int8                                   Column     0      0",
        "        img_corr float32 (8, 8, 8)         .0f             Column     0      0",
    ]

    assert dat.info(out=None).pformat() == exp


def test_get_epoch():
    times = CxoTime(["2024:001", "2026:078:10:00:00", "2026:078:12:00:00"]).secs
    assert _get_epoch(times).tolist() == [1, 1, 2]
    assert _get_epoch(times[:2]).tolist() == [1, 1]
    assert _get_epoch(times[2:]).tolist() == [2]
    assert _get_epoch(np.array([])).tolist() == []


def test_read_manvr_mon_images_require_same_row_col_spans_epochs():
    """Interval spanning the epoch boundary keeps samples from both epochs"""
    start = EPOCH_2_START - 2 * u.d
    stop = EPOCH_2_START + 2 * u.d
    dat = read_manvr_mon_images(start, stop, require_same_row_col=True)
    dat_all = read_manvr_mon_images(start, stop, require_same_row_col=False)
    assert set(dat["epoch"]) == {1, 2}
    assert len(dat) == len(dat_all)
    for epoch in (1, 2):
        rows = dat[dat["epoch"] == epoch]
        assert np.all(rows["row0"] == rows["row0"][0])
        assert np.all(rows["col0"] == rows["col0"][0])


def _write_synthetic_manvr(data_dir, time0, n_samp=20):
    """Write one synthetic maneuver file in the archive layout data_dir/YYYY/DOY."""
    date = CxoTime(time0).date
    path = data_dir / date[:4] / date[5:8]
    path.mkdir(parents=True, exist_ok=True)
    np.savez(
        path / f"{CxoTime(time0).secs:.0f}.npz",
        slot_imgs=np.zeros((8, 8, 8, n_samp), dtype=np.int16),
        slot_masks=np.zeros((8, n_samp), dtype=np.uint8),
        slot_row0s=np.arange(8, dtype=np.int16),
        slot_col0s=np.arange(8, dtype=np.int16),
        time0=np.float64(CxoTime(time0).secs),
        t_ccd=np.full(n_samp, -10.0),
        zero_offsets=np.zeros((n_samp, 4), dtype=np.int16),
        earth_limb_angle=np.full(n_samp, 90.0, dtype=np.float32),
        moon_limb_angle=np.full(n_samp, 90.0, dtype=np.float32),
        rate=np.full(n_samp, 100.0, dtype=np.float32),
    )


@pytest.fixture
def synthetic_data_dir(tmp_path):
    """Archive with two maneuvers on 2025:100, at 01:00 and 05:00 (20 samples each)"""
    _write_synthetic_manvr(tmp_path, "2025:100:01:00:00")
    _write_synthetic_manvr(tmp_path, "2025:100:05:00:00")
    return tmp_path


@pytest.mark.parametrize(
    "start, stop",
    [
        ("2025:100:02:00:00", "2025:100:04:00:00"),  # between maneuvers
        ("2025:100:10:00:00", "2025:100:11:00:00"),  # after last loaded record
        ("2025:100:00:00:00", "2025:100:00:30:00"),  # before first loaded record
        ("2025:200:00:00:00", "2025:200:01:00:00"),  # no files loaded
    ],
)
@pytest.mark.parametrize("exact_interval", [True, False])
@pytest.mark.parametrize("filter_constraints", [False, True])
def test_read_manvr_mon_images_no_records(
    synthetic_data_dir, start, stop, exact_interval, filter_constraints
):
    """Intervals with no records give an empty table with all the usual columns"""
    kwargs = {
        "t_ccd_ref": None,
        "data_dir": synthetic_data_dir,
        "exact_interval": exact_interval,
        "filter_constraints": filter_constraints,
    }
    dat_ref = read_manvr_mon_images("2025:100:00:00:00", "2025:100:06:00:00", **kwargs)
    assert len(dat_ref) == 40

    dat = read_manvr_mon_images(start, stop, **kwargs)
    assert len(dat) == 0
    assert dat.colnames == dat_ref.colnames
    for name in dat.colnames:
        assert dat[name].dtype == dat_ref[name].dtype
        assert dat[name].shape[1:] == dat_ref[name].shape[1:]


def test_read_manvr_mon_images_expands_to_whole_manvr(synthetic_data_dir):
    """Default exact_interval=False still expands a partial overlap to the maneuver"""
    # Second maneuver spans 05:00:00 to 05:01:17.9 (20 samples at 4.1 s)
    dat = read_manvr_mon_images(
        "2025:100:05:00:30",
        "2025:100:05:00:40",
        t_ccd_ref=None,
        data_dir=synthetic_data_dir,
    )
    assert len(dat) == 20
    assert np.all(dat["idx_manvr"] == 0)


def test_get_manvr_indices_empty():
    dat = read_manvr_mon_images(
        "2024:001:01:00:00", "2024:001:01:01:00", exact_interval=True
    )
    assert len(dat) == 0
    assert get_manvr_indices(dat).tolist() == [0]
