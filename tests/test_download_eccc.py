from baffin.download_eccc import list_nc_links, BASE_URL


def test_only_correct_nc_dates_and_directory():
    html = '''<a href="RCMS1SIM_20260101_20260103_EASE2_v1.0.nc">a</a>
    <a href="RCMS1SIM_20260102_20260104_EASE2_v1.0.zip">zip</a>
    <a href="RCMS1SIM_20260103_20260105_EASE1_v1.0.nc">wrong resolution</a>
    <a href="RCMS1SIM_20260230_20260302_EASE2_v1.0.nc">bad date</a>
    <a href="https://other.example/RCMS1SIM_20260104_20260106_EASE2_v1.0.nc">external</a>
    <a href="RCMS1SIM_20260108_20260110_EASE2_v1.0.nc">b</a>'''
    out = list_nc_links(html, BASE_URL, '20260101', '20260105')
    assert [name for name, _ in out] == ['RCMS1SIM_20260101_20260103_EASE2_v1.0.nc']


def test_nc_only_deduplicates():
    html = '<a href="RCMS1SIM_20260101_20260103_EASE2_v1.0.nc">a</a>'*2
    assert len(list_nc_links(html)) == 1
