import unittest
from io import StringIO
from datetime import datetime
from unittest.mock import patch

import pandas as pd

import after_hours_portfolio_pnl as ah


class ExtendedSessionTests(unittest.TestCase):
    def test_half_day_separates_regular_and_post_bars(self):
        stamps = pd.DatetimeIndex([
            "2026-12-23 13:00", "2026-12-23 15:59", "2026-12-24 12:59",
            "2026-12-24 13:00", "2026-12-24 13:45",
        ], tz=ah.EASTERN_OFFSET)
        bars = pd.DataFrame({("Close", "XLK"): [160, 161, 162, 163, 164]}, index=stamps)
        for stamp, expected in zip(stamps, [None, None, None, "post_market", "post_market"]):
            self.assertEqual(ah.current_extended_session_bucket(stamp), expected)
            self.assertEqual(ah.classify_extended_session(stamp.isoformat()), expected)
        with patch.object(ah.yf, "download", return_value=bars), patch.object(
            ah, "now_eastern", return_value=stamps[-1]
        ):
            quote = ah.build_batch_quote_cache(["XLK"])["XLK"]
        self.assertEqual(quote["previous_close"], 161)
        self.assertEqual(quote["regular"], 162)
        self.assertEqual(quote["post"], 164)

    def test_stale_premarket_bar_is_rejected(self):
        now = datetime.fromisoformat("2026-12-11T06:30:00-05:00")
        quote = {"regular": 154.2, "premarket": 154.95, "premarket_source": "yahoo_pre",
                 "yahoo_pre_asof": "2026-12-11T05:51:00-05:00", "post": 153.7,
                 "post_source": "yahoo_post"}
        with patch.object(ah, "_BATCH_QUOTES", {"XLK": quote}), patch.object(ah, "_USE_ROBINHOOD", False), patch.object(ah, "now_eastern", return_value=now), patch.object(ah, "current_extended_session_bucket", return_value="pre_market"), patch.object(ah.yf, "Ticker") as ticker:
            ticker.return_value.info = {}
            result = ah.fetch_quote_snapshot("XLK")
            self.assertIsNone(result["premarket"])
            self.assertEqual(ah.choose_after_hours_price("XLK", result, {}), (None, None))

    def test_premarket_does_not_use_previous_ah(self):
        with patch.object(ah, "current_extended_session_bucket", return_value="pre_market"):
            self.assertEqual(ah.choose_after_hours_price("XLK", {"post": 153.7, "post_source": "yahoo_post"}, {}), (None, None))

    def test_inconsistent_call_marks_flagged_not_put_credit_value(self):
        rows = pd.DataFrame([
            {"Symbol": "C100", "Underlying": "TEST", "Expiration": "01/15/2027", "Opt Type": "C", "Strike Price": 100, "Price Numeric": 1, "Is Option": True},
            {"Symbol": "C110", "Underlying": "TEST", "Expiration": "01/15/2027", "Opt Type": "C", "Strike Price": 110, "Price Numeric": 2, "Is Option": True},
            {"Symbol": "P30", "Underlying": "TEST", "Expiration": "01/15/2027", "Opt Type": "P", "Strike Price": 30, "Price Numeric": 7.7, "Is Option": True},
            {"Symbol": "P40", "Underlying": "TEST", "Expiration": "01/15/2027", "Opt Type": "P", "Strike Price": 40, "Price Numeric": 12.55, "Is Option": True},
        ])
        self.assertEqual(ah.inconsistent_option_symbols(rows), {"C100", "C110"})

    def test_both_income_etfs_use_fresh_qqq_premarket(self):
        quotes = {
            "QQQ": {"regular": 650.0, "premarket": 656.5, "premarket_source": "yahoo_pre", "regular_date": "2026-11-27", "yahoo_pre_asof": "2026-11-30T05:00:00-05:00"},
            "QQQI": {"regular": 48.59, "regular_date": "2026-11-27"},
            "XQQI": {"regular": 41.09, "regular_date": "2026-11-27"},
        }
        with patch.object(ah, "current_extended_session_bucket", return_value="pre_market"), patch.object(ah, "now_eastern", return_value=datetime.fromisoformat("2026-11-30T05:01:00-05:00")):
            for ticker, expected in [("QQQI", 0.01), ("XQQI", 0.015)]:
                result = ah.build_leveraged_proxy_snapshot(ticker, {}, False, quotes)
                self.assertAlmostEqual(result["leveraged_return"], expected)
                self.assertEqual(result["underlying"], "QQQ")
                self.assertTrue(ah.LEVERAGED_PROXY_MAP[ticker]["prefer_proxy"])

    def test_official_close_replaces_half_day_afternoon_bar(self):
        with patch.object(ah, "_BATCH_QUOTES", {"XLK": {"regular": 159.90, "regular_date": "2026-11-27", "post": 159.85, "post_source": "yahoo_post"}}), patch.object(ah, "_USE_ROBINHOOD", False), patch.object(ah, "current_extended_session_bucket", return_value="pre_market"), patch.object(ah, "now_eastern", return_value=datetime.fromisoformat("2026-11-30T05:01:00-05:00")), patch.object(ah.yf, "Ticker") as ticker:
            ticker.return_value.info = {"regularMarketPrice": 160.15, "regularMarketTime": datetime.fromisoformat("2026-11-27T13:00:00-05:00").timestamp()}
            quote = ah.fetch_quote_snapshot("XLK")
            self.assertEqual(quote["regular"], 160.15)
            self.assertEqual(quote["regular_date"], "2026-11-27")

    def test_snapshot_premarket_fallback_after_holiday(self):
        now = datetime.fromisoformat("2026-11-27T04:10:00-05:00")
        for timestamp, expected in [("2026-11-27T04:09:00-05:00", 160.53),
                                    ("2026-11-25T08:00:00-05:00", None)]:
            with self.subTest(timestamp=timestamp), patch.object(
                ah, "_BATCH_QUOTES", {"XLK": {"regular": 155.81, "post": 156.92, "post_source": "yahoo_post"}}
            ), patch.object(ah, "_USE_ROBINHOOD", False), patch.object(
                ah, "now_eastern", return_value=now
            ), patch.object(ah, "current_extended_session_bucket", return_value="pre_market"), patch.object(ah.yf, "Ticker") as ticker:
                ticker.return_value.info = {"preMarketPrice": 160.53, "preMarketTime": datetime.fromisoformat(timestamp).timestamp()}
                quote = ah.fetch_quote_snapshot("XLK")
                self.assertEqual(quote["premarket"], expected)
                if expected is not None:
                    self.assertEqual(ah.choose_after_hours_price("XLK", quote, {}), (160.53, "yahoo_pre"))
                    self.assertEqual(quote["yahoo_pre_asof"], timestamp)

    def test_xqqi_proxy_uses_qqq_percentage_return(self):
        quotes = {
            "XQQI": {"regular": 40.0, "regular_date": "2026-11-17"},
            "QQQ": {"regular": 500.0, "post": 505.0, "post_source": "yahoo_post", "regular_date": "2026-11-17", "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
        }
        with patch.object(ah, "current_extended_session_bucket", return_value="overnight"):
            result = ah.build_leveraged_proxy_snapshot("XQQI", {}, False, quotes)
        self.assertAlmostEqual(result["leveraged_return"], 0.015)
        self.assertAlmostEqual(40 * (1 + result["leveraged_return"]), 40.60)
        self.assertEqual(result["underlying"], "QQQ")
        quotes["XQQI"]["regular_date"] = "2026-11-16"
        self.assertEqual(ah.build_leveraged_proxy_snapshot("XQQI", {}, False, quotes), {})

    def test_xqqi_rejects_ah_fallback_during_premarket(self):
        quotes = {
            "XQQI": {"regular_date": "2026-11-17"},
            "QQQ": {"regular": 500.0, "post": 510.0, "post_source": "yahoo_post", "regular_date": "2026-11-17", "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
        }
        with patch.object(ah, "current_extended_session_bucket", return_value="pre_market"):
            self.assertEqual(ah.build_leveraged_proxy_snapshot("XQQI", {}, False, quotes), {})

    def test_summary_uses_only_after_hours_and_handles_missing(self):
        quotes = {
            "XLK": {"post": 166.88, "yahoo_post_asof": "2026-11-17T19:56:00-05:00", "premarket": 170.0},
            "SPY": {"premarket": 700.0},
            "QQQ": {"post": 665.93, "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
        }
        with patch.object(ah, "_BATCH_QUOTES", quotes), patch("sys.stdout", new_callable=StringIO) as output:
            ah.print_final_ah_quotes()
        self.assertIn("XLK: $166.88", output.getvalue())
        self.assertIn("SPY: N/A", output.getvalue())
        self.assertIn("QQQ: $665.93", output.getvalue())
        self.assertNotIn("170.00", output.getvalue())

    def quotes(self, now, timestamps, prices):
        index = pd.DatetimeIndex(timestamps, tz="America/New_York")
        hist = pd.DataFrame({"Close": prices}, index=index)
        with patch.object(ah.yf, "download", return_value=hist), patch.object(
            ah, "now_eastern", return_value=datetime.fromisoformat(now)
        ):
            return ah.build_batch_quote_cache(["XLK"])["XLK"]

    def test_summary_signed_changes_and_invalid_baseline(self):
        quotes = {
            "XLK": {"post": 102.0, "regular": 100.0, "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
            "SPY": {"post": 495.0, "regular": 500.0, "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
            "QQQ": {"post": 600.0, "regular": 0.0, "yahoo_post_asof": "2026-11-17T19:59:00-05:00"},
        }
        with patch.object(ah, "_BATCH_QUOTES", quotes), patch("sys.stdout", new_callable=StringIO) as output:
            ah.print_final_ah_quotes()
        self.assertIn("+2.00 USD (+2.00%)", output.getvalue())
        self.assertIn("-5.00 USD (-1.00%)", output.getvalue())
        self.assertIn("N/A (no closing reference)", output.getvalue())

    def test_completed_postmarket_survives_midnight(self):
        quote = self.quotes(
            "2026-11-18T00:30:00-05:00",
            ["2026-11-17 15:59", "2026-11-17 19:59"],
            [163.0, 165.0],
        )
        self.assertEqual(quote["regular"], 163.0)
        self.assertEqual(quote["post"], 165.0)
        self.assertIn("2026-11-17", quote["yahoo_post_asof"])
        self.assertIsNone(quote["overnight"])

    def test_premarket_uses_previous_regular_anchor(self):
        quote = self.quotes(
            "2026-11-18T08:30:00-05:00",
            ["2026-11-17 15:59", "2026-11-17 19:59", "2026-11-18 08:29"],
            [163.0, 165.0, 166.0],
        )
        self.assertEqual(quote["regular"], 163.0)
        self.assertEqual(quote["post"], 165.0)
        self.assertEqual(quote["premarket"], 166.0)
        with patch.object(ah, "current_extended_session_bucket", return_value="pre_market"):
            self.assertEqual(ah.choose_after_hours_price("XLK", quote, {}), (166.0, "yahoo_pre"))

    def test_old_overnight_bar_not_reused(self):
        quote = self.quotes(
            "2026-11-18T00:30:00-05:00",
            ["2026-11-17 00:15", "2026-11-17 15:59", "2026-11-17 19:59"],
            [160.0, 163.0, 165.0],
        )
        self.assertIsNone(quote["overnight"])


if __name__ == "__main__":
    unittest.main()
