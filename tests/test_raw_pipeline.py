from pathlib import Path
from datetime import datetime,timedelta
import h5py
import numpy as np
import pandas as pd
import pytest
from baffin.raw_pipeline import read_region, build_dataset


def test_real_net_cdf_region_available():
    f=Path('/mnt/data/RCMS1SIM_20260101_20260103_EASE2_v1.0.nc')
    if not f.exists(): pytest.skip('Reference raw file not available')
    r=read_region((str(f),None))
    assert r['region_cells']==1519
    assert r['valid_cells']==281


def test_raw_pairing_two_files_no_three_day_match(tmp_path):
    f=Path('/mnt/data/RCMS1SIM_20260101_20260103_EASE2_v1.0.nc')
    if not f.exists(): pytest.skip('Reference raw file not available')
    with pytest.raises(ValueError,match='No source dates'):
        build_dataset([str(f)],tmp_path)
