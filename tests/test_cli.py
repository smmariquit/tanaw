from tanaw import cli


def test_year_ranges_reuse_the_before_months():
    r = cli.year_ranges([2019, 2020, 2021], ("2019-01-01", "2019-04-30"), ("2021-02-01", "2021-03-31"))
    assert r == [("2019-01-01", "2019-04-30"), ("2020-01-01", "2020-04-30"), ("2021-02-01", "2021-03-31")]


def test_window_grid_is_on_the_10_meter_grid_and_holds_the_point():
    x, y = 280123.4, 1612987.9
    g = cli.window_grid(x, y, "EPSG:32651")
    t = g["transform"]
    assert g["width"] == g["height"] == cli.SHOT_PX + 2 * cli.SHOT_PAD
    assert t.c % 10 == 0 and t.f % 10 == 0
    col, row = ~t @ (x, y)
    assert g["width"] / 2 - 1 <= col <= g["width"] / 2 + 1 and g["height"] / 2 - 1 <= row <= g["height"] / 2 + 1
