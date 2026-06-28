from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import Mock, patch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import backtest_predictor
import football_news_context
import football_news_context_v3_async
import http_cache
import worldcup_predictor


class HttpInfrastructureTests(unittest.TestCase):
    def test_news_cache_ttl_remains_minute_based(self) -> None:
        rss = "<rss><channel></channel></rss>"
        with patch.object(football_news_context, "fetch_cached_text", return_value=rss) as fetch:
            self.assertEqual(football_news_context.google_news_rss("Germany Brazil", 7), [])
        self.assertEqual(fetch.call_args.kwargs["max_age_seconds"], 7 * 60)
        self.assertEqual(fetch.call_args.kwargs["timeout"], 25)

    def test_async_news_cache_ttl_remains_minute_based(self) -> None:
        with patch.object(
            football_news_context_v3_async,
            "read_text_cache",
            return_value="cached",
        ) as read:
            value = asyncio.run(
                football_news_context_v3_async.fetch_text_async(
                    None,
                    "https://example.test/news",
                    "news.xml",
                    7,
                )
            )
        self.assertEqual(value, "cached")
        self.assertEqual(read.call_args.args[1], 7 * 60)

    def test_backtest_timeout_remains_30_seconds(self) -> None:
        with patch.object(backtest_predictor, "fetch_cached_text", return_value="") as fetch:
            self.assertEqual(backtest_predictor.load_latest(2), [])
        self.assertEqual(fetch.call_args.kwargs["timeout"], 30)
        self.assertEqual(fetch.call_args.kwargs["max_age_seconds"], 2 * 3600)

    def test_provider_specific_headers_are_preserved(self) -> None:
        with patch.object(worldcup_predictor, "fetch_cached_json", return_value={}) as fetch:
            worldcup_predictor.fetch_fotmob_json("matches", {"date": "20260618"}, 0.25)
            fotmob_headers = fetch.call_args.kwargs["headers"]
            self.assertEqual(fotmob_headers["Accept"], "application/json")
            self.assertIn("Mozilla/5.0", fotmob_headers["User-Agent"])

            worldcup_predictor.api_football_get("fixtures", "secret", {"id": "123"}, 0.25)
            api_headers = fetch.call_args.kwargs["headers"]
            self.assertEqual(api_headers["x-apisports-key"], "secret")
            self.assertEqual(api_headers["User-Agent"], "worldcup-predictor/0.1")
            self.assertEqual(fetch.call_args.kwargs["retries"], 3)
            self.assertEqual(fetch.call_args.kwargs["retry_http_statuses"], (429,))
            self.assertEqual(fetch.call_args.kwargs["backoff_base_seconds"], 2.0)
            self.assertIs(fetch.call_args.kwargs["before_request"], worldcup_predictor.wait_for_api_football_slot)

            worldcup_predictor.football_data_get("matches", "free-secret", {"dateFrom": "2026-06-21"}, 0.25)
            football_data_headers = fetch.call_args.kwargs["headers"]
            self.assertEqual(football_data_headers["X-Auth-Token"], "free-secret")
            self.assertEqual(football_data_headers["User-Agent"], "worldcup-predictor/0.1")

    def test_xhs_headers_remain_mobile(self) -> None:
        self.assertIn("iPhone", http_cache.XHS_MOBILE_HEADERS["User-Agent"])
        self.assertIn("MicroMessenger", http_cache.XHS_MOBILE_HEADERS["User-Agent"])

    def test_odds_request_uses_shared_http_without_changing_timeout(self) -> None:
        with patch.object(worldcup_predictor, "request_json", return_value=[]) as request:
            worldcup_predictor.fetch_the_odds_api("key", "Germany", "Brazil")
        self.assertEqual(request.call_args.kwargs["headers"], http_cache.PREDICTOR_HEADERS)
        self.assertEqual(request.call_args.kwargs["timeout"], 25)

    def test_odds_empty_event_list_reports_event_not_found(self) -> None:
        with patch.object(worldcup_predictor, "request_json", return_value=[]):
            result = worldcup_predictor.fetch_the_odds_api("key", "Germany", "Brazil")
        self.assertEqual(result["_meta"]["source"], "The Odds API")
        self.assertEqual(result["_meta"]["status"], "event_not_found")

    def test_odds_missing_key_reports_explicit_status_without_request(self) -> None:
        with patch.object(worldcup_predictor, "request_json") as request:
            result = worldcup_predictor.fetch_the_odds_api("", "Germany", "Brazil")
        request.assert_not_called()
        self.assertEqual(result["_meta"]["status"], "missing_key")

    def test_odds_matching_event_without_valid_bookmakers_reports_status(self) -> None:
        event = {"home_team": "Germany", "away_team": "Brazil", "bookmakers": []}
        with patch.object(worldcup_predictor, "request_json", return_value=[event]):
            result = worldcup_predictor.fetch_the_odds_api("key", "Germany", "Brazil")
        self.assertEqual(result["_meta"]["status"], "no_valid_bookmakers")

    def test_odds_request_failure_reports_error_type(self) -> None:
        with patch.object(worldcup_predictor, "request_json", side_effect=TimeoutError("timed out")):
            result = worldcup_predictor.fetch_the_odds_api("key", "Germany", "Brazil")
        self.assertEqual(result["_meta"]["status"], "request_failed")
        self.assertEqual(result["_meta"]["error_type"], "TimeoutError")

    def test_odds_consensus_filters_anomalous_bookmaker(self) -> None:
        def bookmaker(key: str, home: float, draw: float, away: float) -> dict:
            return {
                "key": key,
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Germany", "price": home},
                            {"name": "Draw", "price": draw},
                            {"name": "Brazil", "price": away},
                        ],
                    }
                ],
            }

        event = {
            "home_team": "Germany",
            "away_team": "Brazil",
            "bookmakers": [
                bookmaker("a", 2.0, 3.2, 4.0),
                bookmaker("b", 2.1, 3.1, 3.8),
                bookmaker("c", 1.95, 3.3, 4.1),
                bookmaker("outlier", 1.1, 15.0, 20.0),
            ],
        }
        with patch.object(worldcup_predictor, "request_json", return_value=[event]):
            odds = worldcup_predictor.fetch_the_odds_api("key", "Germany", "Brazil")
        self.assertIsNotNone(odds)
        self.assertEqual(odds["_meta"]["bookmakers_total"], 4)
        self.assertEqual(odds["_meta"]["bookmakers_used"], 3)
        self.assertEqual(odds["_meta"]["bookmakers_filtered"], 1)
        self.assertNotIn("outlier", odds["_meta"]["bookmaker_keys"])

    def test_fresh_cache_skips_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "payload.txt"
            cache_path.write_text("cached", encoding="utf-8")
            with patch.object(http_cache, "request_text") as request:
                value = http_cache.fetch_cached_text(
                    "https://example.test/data",
                    cache_path,
                    max_age_seconds=60,
                    headers=http_cache.PREDICTOR_HEADERS,
                    timeout=20,
                )
        self.assertEqual(value, "cached")
        request.assert_not_called()

    def test_fresh_json_cache_skips_network_and_throttle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "payload.json"
            cache_path.write_text('{"cached": true}', encoding="utf-8")
            before_request = Mock()
            with patch.object(http_cache, "request_json") as request:
                value = http_cache.fetch_cached_json(
                    "https://example.test/data",
                    cache_path,
                    max_age_seconds=60,
                    headers=http_cache.PREDICTOR_HEADERS,
                    timeout=20,
                    before_request=before_request,
                )
        self.assertEqual(value, {"cached": True})
        request.assert_not_called()
        before_request.assert_not_called()

    def test_429_retries_with_exponential_backoff_and_retry_after(self) -> None:
        error = HTTPError(
            "https://example.test/data",
            429,
            "Too Many Requests",
            {"Retry-After": "3"},
            None,
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "payload.json"
            with (
                patch.object(http_cache, "request_json", side_effect=[error, {"ok": True}]) as request,
                patch.object(http_cache.time, "sleep") as sleep,
            ):
                value = http_cache.fetch_cached_json(
                    "https://example.test/data",
                    cache_path,
                    max_age_seconds=60,
                    headers=http_cache.PREDICTOR_HEADERS,
                    timeout=20,
                    retries=3,
                    retry_http_statuses=(429,),
                    backoff_base_seconds=2.0,
                )
        self.assertEqual(value, {"ok": True})
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(3.0)

    def test_timeout_retries_before_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "payload.json"
            with (
                patch.object(http_cache, "request_json", side_effect=[TimeoutError("timed out"), {"ok": True}]) as request,
                patch.object(http_cache.time, "sleep") as sleep,
            ):
                value = http_cache.fetch_cached_json(
                    "https://example.test/data",
                    cache_path,
                    max_age_seconds=60,
                    headers=http_cache.PREDICTOR_HEADERS,
                    timeout=20,
                    retries=2,
                    backoff_base_seconds=2.0,
                )
        self.assertEqual(value, {"ok": True})
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(2.0)

    def test_repeated_429_uses_two_four_eight_second_backoff(self) -> None:
        errors = [
            HTTPError("https://example.test/data", 429, "Too Many Requests", {}, None)
            for _ in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "payload.json"
            with (
                patch.object(http_cache, "request_json", side_effect=[*errors, {"ok": True}]),
                patch.object(http_cache.time, "sleep") as sleep,
            ):
                value = http_cache.fetch_cached_json(
                    "https://example.test/data",
                    cache_path,
                    max_age_seconds=60,
                    headers=http_cache.PREDICTOR_HEADERS,
                    timeout=20,
                    retries=3,
                    retry_http_statuses=(429,),
                    backoff_base_seconds=2.0,
                )
        self.assertEqual(value, {"ok": True})
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2.0, 4.0, 8.0])

    def test_api_football_throttle_uses_persisted_batch_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "last_request"
            state_path.write_text("100.0", encoding="utf-8")
            with (
                patch.object(worldcup_predictor.time, "time", side_effect=[102.0, 106.5]),
                patch.object(worldcup_predictor.time, "sleep") as sleep,
            ):
                worldcup_predictor.wait_for_api_football_slot(6.5, state_path)
            self.assertEqual(state_path.read_text(encoding="utf-8"), "106.500000")
        sleep.assert_called_once_with(4.5)


if __name__ == "__main__":
    unittest.main()
