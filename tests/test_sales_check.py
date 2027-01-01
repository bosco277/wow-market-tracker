"""The sales check on made-up trades with a known answer (analysis/2027-01-01-sales-check)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "2027-01-01-sales-check"))
import sales_check as S  # noqa: E402

T = pd.Timestamp("2026-12-10 00:15")
H = pd.Timedelta(hours=1)


def listing(item, price, first, last, fate, low=0.0, high=0.0):
    return dict(item_id=item, price=price, first=T + first * H, last=T + last * H, fate=fate, low=low, high=high, quantity=1)


def trades(rows):
    return pd.DataFrame(rows, columns=S.EVENT_COLUMNS).astype({"ts": "datetime64[ns]"})


def test_events_take_the_sale_time_and_skip_what_cannot_be_used():
    at = 1796000000
    buys = [{"at": at, "id": 5, "n": 2, "paid": 300}]
    mail = [{"kind": "sold", "heardAt": at + 60, "t": at + 9000, "itemID": 5, "gross": 500}, {"kind": "sold", "t": at, "itemID": 5, "quantity": 1, "gross": 500},
            {"kind": "sold", "heardAt": at, "itemID": 7, "gross": 500}, {"kind": "expired", "sent": at, "itemID": 7, "quantity": 3}]
    e = S.events(buys, mail, {5: "false", 7: "true"})
    assert sorted(e["kind"]) == ["buy", "expired", "sale"]             # no exact time: left out; a commodity without a quantity: left out
    assert e.set_index("kind").at["buy", "price"] == 150 and e.set_index("kind").at["sale", "units"] == 1
    assert e.set_index("kind").at["sale", "ts"] == pd.Timestamp(at + 60, unit="s")


def test_each_listing_explains_one_purchase():
    lst = pd.DataFrame([listing(1, 1.0, 0, 5, "left", 1.0, 1.0), listing(1, 2.0, 0, 30, "up"), listing(2, 3.0, 0, 5, "ran out")])
    ev = trades([("buy", T + 5.5 * H, 1, 1, 10_000, True), ("buy", T + 5.6 * H, 1, 1, 10_000, True), ("buy", T + 5.5 * H, 1, 1, 20_000, True), ("buy", T + 5.5 * H, 2, 1, 30_000, True)])
    m = S.match_gear(ev, lst)
    assert sorted(m["fate"]) == ["left", "never seen", "ran out", "still up"]
    assert m["low"].sum() == 1


def test_purchases_made_to_disenchant_are_told_apart():
    at = lambda s: int((T + pd.Timedelta(seconds=s) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1))
    ev = trades([("buy", T, 1, 1, 5.0, True), ("buy", T + pd.Timedelta(seconds=5), 1, 1, 5.0, True), ("buy", T + 2 * H, 1, 1, 5.0, True), ("buy", T, 2, 1, 5.0, True)])
    assert S.mark(ev, [{"id": 1, "at": at(1), "n": 1}, {"id": 2, "at": at(30), "n": 1}])["marked"].tolist() == [True, False, False, True]


def test_the_uncertainty_comes_from_whole_days():
    day = np.repeat([1, 2, 3, 4], 25)
    lo, hi = S.spread(day, lambda i: np.repeat([0.0, 0.0, 1.0, 1.0], 25)[i].mean())
    assert lo <= 0.25 and hi >= 0.75                                   # four days that agree within themselves say little
    assert np.allclose(S.spread(day, lambda i: 0.5), 0.5)


def test_the_house_is_found_by_its_prices():
    daily = pd.DataFrame([dict(house=h, item_id=i, day="2026-12-30", price_day=p) for h, k in ((110, 1.0), (111, 1.4)) for i, p in ((1, 2.0 * k), (2, 5.0 * k))])
    trend = S.unpack_trend({1: {"trend": "20817,20500"}, 2: {"trend": "20816,1;1,50100"}})
    assert trend[(1, "2026-12-30")] == 20500 and trend[(2, "2026-12-30")] == 50100
    assert S.best_house(trend, daily).index[0] == 110


class Mem:
    """A dataset in memory; the last day of each source is packed, the others are hourly files."""
    files = {}

    def __init__(self, *_):
        self.name = "mem"

    def list(self, prefix):
        from engine.loader import ObjectInfo
        return [ObjectInfo(k, len(v)) for k, v in sorted(self.files.items()) if k.startswith(prefix.rstrip("/") + "/")]      # the path of a file lists nothing, as on Hugging Face

    def read_range(self, key, start, end):
        return self.files[key][start:end]


def test_the_whole_run_on_a_made_up_house(tmp_path, monkeypatch, capsys):
    import io
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import fetch_forever as FF
    from engine import forever as FV
    from engine import foreverpack as FP
    from engine import loader
    start = pd.Timestamp("2026-12-08 00:15")
    Mem.files = {}
    for commodity in (False, True):
        src, days = FV.source_name(110, commodity), {}
        for k in range(96):
            ts = start + k * H
            if commodity:                                          # 100 units of item 7 at 1g, 40 of them bought after hour 60
                a = [dict(id=1, item={"id": 7}, quantity=100 if k <= 60 else 60, unit_price=10_000, time_left="VERY_LONG"), dict(id=2, item={"id": 8}, quantity=5, unit_price=100, time_left="LONG")]
            else:                                                  # item 5: the 2g copy is bought after hour 60, the 3g copy stays
                a = [dict(id=11, item={"id": 5}, quantity=1, buyout=30_000, time_left="VERY_LONG")] + ([dict(id=10, item={"id": 5}, quantity=1, buyout=20_000, time_left="VERY_LONG")] if k <= 60 else [])
            f = FF.build_frame(a, src, ts.to_pydatetime(), (ts + pd.Timedelta(minutes=5)).to_pydatetime())
            key = f"{src}/year={ts.year:04d}/month={ts.month:02d}/day={ts.day:02d}/hour_{ts.hour:02d}_{ts.minute:02d}.parquet"
            b = io.BytesIO()
            f.to_parquet(b)
            Mem.files[key] = b.getvalue()
            days.setdefault(ts.normalize(), []).append((key, f))
        d, x = list(days.items())[-2]
        Mem.files[FP.pack_key(src, d)] = FP.parquet_writer(*FP.pack([f for _, f in x], [k for k, _ in x]))
    at = int((start + 60.4 * H - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1))
    lua = tmp_path / "addon.lua"
    lua.write_text('X = {\n["buyLog"] = {\n["r"] = {\n["buys"] = {\n{\n["at"] = %d,\n["id"] = 5,\n["n"] = 1,\n["paid"] = 20000,\n},\n{\n["at"] = %d,\n["id"] = 7,\n["n"] = 40,\n["paid"] = 400000,\n},\n},\n},\n},\n'
                   '["mailLedger"] = {\n["r"] = {\n["entries"] = {\n},\n},\n},\n["commodity"] = {\n[5] = false,\n[7] = true,\n},\n}\n' % (at, at), encoding="utf-8")
    monkeypatch.setattr(loader, "HFStore", Mem)
    monkeypatch.setenv("HF_TOKEN", "x")
    code = S.main([str(lua), "--house", "110", "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "what we called them: left 100%" in out and "in the low count: 100%" in out
    assert "sold_low  rises by 100% of the units" in out and "at other times 0%" in out, out