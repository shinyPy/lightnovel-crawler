import json
from threading import Event
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import MagicMock, patch

import httpx

from lncrawl.exceptions import AbortedException
from lncrawl.services.paraphraser import PROVIDER_PRESETS, ParaphraserService


def _make_response(
    status_code: int,
    body: dict,
    headers: Optional[dict] = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers=headers or {"content-type": "application/json"},
        content=json.dumps(body).encode("utf-8"),
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )


def _base_cfg(model: str = "gemini-3.8-flash", temperature: float = 0.7) -> dict:
    return {
        "provider": "gemini",
        "protocol": "gemini",
        "api_key": "test-key",
        "model": model,
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "system_prompt": "Rewrite nicely.",
        "temperature": temperature,
        "max_chunk_chars": 6000,
    }


class TestGeminiProvider(unittest.TestCase):
    def setUp(self):
        self.service = ParaphraserService()

    def test_gemini_presets_and_tiers(self):
        preset = PROVIDER_PRESETS["gemini"]
        self.assertEqual(preset.default_model, "gemini-3.8-flash")
        self.assertIn("gemini-3.8-flash", preset.models)
        self.assertIn("gemini-4-hydrogen", preset.models)
        self.assertIn("gemini-3.5-flash-lite", preset.models)
        self.assertIn("gemini-3.6-flash", preset.models)
        self.assertIn("gemini-4-neon", preset.models)
        self.assertIn("gemini-4-carbon", preset.models)
        self.assertNotIn("gemini-2.0-flash", preset.models)

        tiers = {m.id: m.tier for m in preset.model_info}
        self.assertEqual(tiers["gemini-3.8-flash"], "free")
        self.assertEqual(tiers["gemini-4-hydrogen"], "free")
        self.assertEqual(tiers["gemini-3.5-flash-lite"], "free")
        self.assertEqual(tiers["gemini-3.6-flash"], "free")
        self.assertEqual(tiers["gemini-4-neon"], "paid")
        self.assertEqual(tiers["gemini-4-carbon"], "paid")

        public_presets = {p["id"]: p for p in self.service.get_presets()}
        self.assertEqual(len(public_presets["gemini"]["model_info"]), len(preset.model_info))

    def test_legacy_gemini_2_0_flash_auto_migrates(self):
        user = SimpleNamespace(
            id="u1",
            extra={
                "paraphrase_settings": {
                    "provider": "gemini",
                    "model": "gemini-2.0-flash",
                    "models": {"gemini": "gemini-2.0-flash"},
                    "api_keys": {"gemini": "test-key"},
                }
            },
        )
        cfg = self.service.resolve_provider_config(user)
        self.assertEqual(cfg["model"], "gemini-3.6-flash")

    def test_gemini_4_omits_temperature_and_sets_low_thinking(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["url"] = url
            captured["payload"] = json
            return _make_response(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal reasoning"},
                                    {"text": "<p>Clean output.</p>"},
                                ]
                            }
                        }
                    ]
                },
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            result = self.service._call_gemini(
                _base_cfg(model="gemini-4-hydrogen", temperature=0.8),
                "sys",
                "user",
                signal=Event(),
            )

        self.assertEqual(result, "<p>Clean output.</p>")
        gen_cfg = captured["payload"]["generationConfig"]
        self.assertNotIn("temperature", gen_cfg)
        self.assertEqual(gen_cfg["thinkingConfig"], {"thinkingLevel": "low"})
        self.assertTrue(captured["payload"]["safetySettings"])

    def test_gemini_3_5_flash_lite_includes_temperature_and_minimal_thinking(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["payload"] = json
            return _make_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "<p>Fast output.</p>"}]}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            result = self.service._call_gemini(
                _base_cfg(model="gemini-3.5-flash-lite", temperature=0.6),
                "sys",
                "user",
                signal=Event(),
            )

        self.assertEqual(result, "<p>Fast output.</p>")
        gen_cfg = captured["payload"]["generationConfig"]
        self.assertEqual(gen_cfg["temperature"], 0.6)
        self.assertEqual(gen_cfg["thinkingConfig"], {"thinkingLevel": "minimal"})

    def test_retries_on_429_rpm_and_succeeds(self):
        responses = [
            _make_response(
                429,
                {
                    "error": {
                        "message": "Resource has been exhausted (e.g. check quota).",
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"}],
                    }
                },
            ),
            _make_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "<p>Recovered.</p>"}]}}]},
            ),
        ]
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = responses

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False
        signal.wait.return_value = False

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            result = self.service._call_gemini(_base_cfg(), "sys", "user", signal=signal)

        self.assertEqual(result, "<p>Recovered.</p>")
        signal.wait.assert_called_once_with(2.0)

    def test_does_not_retry_paid_only_limit_zero(self):
        resp = _make_response(
            429,
            {
                "error": {
                    "message": "Quota exceeded for metric: free_tier_requests, limit: 0",
                }
            },
        )
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = resp

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            with self.assertRaises(ValueError) as ctx:
                self.service._call_gemini(
                    _base_cfg(model="gemini-4-neon"),
                    "sys",
                    "user",
                    signal=signal,
                )

        self.assertIn("not available on the Free Tier", str(ctx.exception))
        signal.wait.assert_not_called()

    def test_does_not_retry_daily_rpd_exhaustion(self):
        resp = _make_response(
            429,
            {
                "error": {
                    "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel",
                }
            },
        )
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = resp

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            with self.assertRaises(ValueError) as ctx:
                self.service._call_gemini(_base_cfg(), "sys", "user", signal=signal)

        self.assertIn("daily Free Tier quota", str(ctx.exception))
        signal.wait.assert_not_called()

    def test_abort_during_retry_backoff_raises_aborted(self):
        resp = _make_response(
            429,
            {"error": {"message": "Too many requests per minute"}},
        )
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = resp

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False
        signal.wait.return_value = True

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            with self.assertRaises(AbortedException):
                self.service._call_gemini(_base_cfg(), "sys", "user", signal=signal)


if __name__ == "__main__":
    unittest.main()
