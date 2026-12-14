import json
from threading import Event
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import MagicMock, patch

import httpx

from lncrawl.exceptions import AbortedException
from lncrawl.services.paraphraser import (
    PROVIDER_PRESETS,
    ParaphraserService,
    extract_tail_paragraphs,
    normalize_llm_html,
)


def _make_openai_response(
    status_code: int,
    body: dict,
    headers: Optional[dict] = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers=headers or {"content-type": "application/json"},
        content=json.dumps(body).encode("utf-8"),
        request=httpx.Request("POST", "http://127.0.0.1:11435/v1/chat/completions"),
    )


def _ag_bridge_cfg(model: str = "antigravity-gemini-4-hydrogen-medium") -> dict:
    return {
        "provider": "ag-local-bridge",
        "protocol": "openai",
        "api_key": "",
        "model": model,
        "base_url": "http://127.0.0.1:11435/v1",
        "system_prompt": "Rewrite nicely.",
        "temperature": 0.7,
        "max_chunk_chars": 24000,
    }


class TestAgLocalBridgeProvider(unittest.TestCase):
    def setUp(self):
        self.service = ParaphraserService()

    def test_preset_models_and_defaults(self):
        preset = PROVIDER_PRESETS["ag-local-bridge"]
        self.assertEqual(preset.protocol, "openai")
        self.assertEqual(preset.default_base_url, "http://127.0.0.1:11435/v1")
        self.assertEqual(preset.default_model, "antigravity-gemini-4-hydrogen-medium")
        self.assertFalse(preset.requires_api_key)
        self.assertEqual(len(preset.models), 19)
        self.assertEqual(len(preset.model_info), 19)

        expected = {
            "antigravity-gemini-4-hydrogen-low",
            "antigravity-gemini-4-hydrogen-medium",
            "antigravity-gemini-4-hydrogen-high",
            "antigravity-gemini-4-carbon-low",
            "antigravity-gemini-4-carbon-medium",
            "antigravity-gemini-4-carbon-high",
            "antigravity-gemini-4-neon-low",
            "antigravity-gemini-4-neon-medium",
            "antigravity-gemini-4-neon-high",
            "antigravity-claude-sonnet-5-5-low",
            "antigravity-claude-sonnet-5-5-medium",
            "antigravity-claude-sonnet-5-5-high",
            "antigravity-claude-opus-5-5-low",
            "antigravity-claude-opus-5-5-medium",
            "antigravity-claude-opus-5-5-high",
            "antigravity-gemini-pro-orchestrator",
            "antigravity-gemini-pro-orchestrator-neon",
            "antigravity-gemini-pro-orchestrator-argon",
            "antigravity-gemini-pro-orchestrator-g1-pro",
        }
        self.assertEqual(set(preset.models), expected)

    def test_resolve_config_without_api_key_and_high_chunk_limit(self):
        user = SimpleNamespace(
            id="u1",
            extra={
                "paraphrase_settings": {
                    "provider": "ag-local-bridge",
                    "max_chunk_chars": 32000,
                }
            },
        )
        cfg = self.service.resolve_provider_config(user)
        self.assertEqual(cfg["provider"], "ag-local-bridge")
        self.assertEqual(cfg["protocol"], "openai")
        self.assertEqual(cfg["model"], "antigravity-gemini-4-hydrogen-medium")
        self.assertEqual(cfg["base_url"], "http://127.0.0.1:11435/v1")
        self.assertEqual(cfg["api_key"], "")
        self.assertEqual(cfg["max_chunk_chars"], 32000)

    def test_openai_compatible_retries_on_429_and_succeeds(self):
        responses = [
            _make_openai_response(
                429,
                {"error": {"message": "Rate limited: please wait 1s"}},
                headers={"content-type": "application/json", "retry-after": "1"},
            ),
            _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Rewritten.</p>"}}]},
            ),
        ]
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = responses

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False
        signal.wait.return_value = False

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            result = self.service._call_openai_compatible(
                _ag_bridge_cfg(),
                "sys",
                "user",
                signal=signal,
            )

        self.assertEqual(result, "<p>Rewritten.</p>")
        self.assertEqual(mock_client.__enter__.return_value.post.call_count, 2)
        signal.wait.assert_called_once()

    def test_openai_compatible_aborts_when_signal_set_during_retry(self):
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = _make_openai_response(
            429,
            {"error": {"message": "Rate limited"}},
        )

        signal = MagicMock(spec=Event)
        signal.is_set.return_value = False
        signal.wait.return_value = True

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            with self.assertRaises(AbortedException):
                self.service._call_openai_compatible(
                    _ag_bridge_cfg(),
                    "sys",
                    "user",
                    signal=signal,
                )

    def test_openai_compatible_omits_temperature_for_ag_bridge(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["payload"] = json
            return _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Clean.</p>"}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            self.service._call_openai_compatible(
                _ag_bridge_cfg(),
                "sys",
                "user",
                signal=Event(),
            )

        self.assertNotIn("temperature", captured["payload"])

    def test_call_llm_injects_fiction_override_only_for_ag_bridge(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["payload"] = json
            return _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Fiction.</p>"}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            self.service._call_llm(_ag_bridge_cfg(), "BASE_SYS", "BASE_USER", signal=Event())

        msgs = captured["payload"]["messages"]
        self.assertIn("FICTION LOCALIZATION MODE ONLY", msgs[0]["content"])
        self.assertIn("BASE_SYS", msgs[0]["content"])
        self.assertIn("BASE_USER", msgs[1]["content"])
        self.assertIn("Fiction localization mode only", msgs[1]["content"])

        other_cfg = _ag_bridge_cfg()
        other_cfg["provider"] = "ollama"
        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            self.service._call_llm(other_cfg, "BASE_SYS", "BASE_USER", signal=Event())

        other_msgs = captured["payload"]["messages"]
        self.assertEqual(other_msgs[0]["content"], "BASE_SYS")
        self.assertEqual(other_msgs[1]["content"], "BASE_USER")
        self.assertIn("temperature", captured["payload"])

    def test_normalize_llm_html_strips_conversational_chatter(self):
        raw = (
            "Sure, here is the rewritten excerpt:\n\n"
            "```html\n<p>Line one.</p>\n<p>Line two.</p>\n```\n\n"
            "Let me know if you want changes!"
        )
        # Even without outer code fence wrapping the whole message, chatter around <p> is stripped
        self.assertEqual(
            normalize_llm_html(raw),
            "<p>Line one.</p>\n<p>Line two.</p>",
        )

    def test_extract_tail_paragraphs_resolves_tokens(self):
        html = (
            "<p>First paragraph.</p>\n"
            "<p>Second with [[TERM_0]].</p>\n"
            "<p>Third paragraph.</p>\n"
            "<p>Fourth with [[TERM_1]].</p>"
        )
        tail = extract_tail_paragraphs(
            html,
            count=3,
            token_to_chosen={"[[TERM_0]]": "Sakura", "[[TERM_1]]": "Academy"},
        )
        self.assertNotIn("First paragraph.", tail)
        self.assertIn("<p>Second with Sakura.</p>", tail)
        self.assertIn("<p>Third paragraph.</p>", tail)
        self.assertIn("<p>Fourth with Academy.</p>", tail)
        self.assertNotIn("[[TERM_", tail)

    def test_build_user_prompt_places_previous_context_above_excerpt(self):
        prompt_without = self.service._build_user_prompt("<p>New.</p>", {})
        self.assertNotIn("Previous localized paragraphs", prompt_without)

        prompt_with = self.service._build_user_prompt(
            "<p>New.</p>",
            {"[[TERM_0]]": "Sakura"},
            previous_context="<p>Prev one.</p>\n<p>Prev two.</p>",
        )
        prev_idx = prompt_with.index("Previous localized paragraphs")
        excerpt_idx = prompt_with.index("Novel excerpt HTML to rewrite:")
        self.assertLess(prev_idx, excerpt_idx)
        self.assertIn("<p>Prev one.</p>", prompt_with)

    def test_paraphrase_chunks_passes_previous_localized_tail_to_next_chunk(self):
        prompts: list[str] = []

        def fake_call_llm(cfg, sys_prompt, user_prompt, *, signal):
            prompts.append(user_prompt)
            if len(prompts) == 1:
                return (
                    "<p>P1.</p>\n<p>P2 with [[TERM_0]].</p>\n"
                    "<p>P3.</p>\n<p>P4.</p>"
                )
            return "<p>Chunk 2 localized.</p>"

        with patch.object(self.service, "_call_llm", side_effect=fake_call_llm):
            merged = self.service._paraphrase_chunks(
                cfg=_ag_bridge_cfg(),
                chunks=["<p>Src1 [[TERM_0]].</p>", "<p>Src2.</p>"],
                token_to_chosen={"[[TERM_0]]": "Sakura"},
                label="chapter c1",
                signal=Event(),
            )

        self.assertEqual(len(prompts), 2)
        self.assertNotIn("Previous localized paragraphs", prompts[0])
        self.assertIn("Previous localized paragraphs", prompts[1])
        self.assertNotIn("<p>P1.</p>", prompts[1])
        self.assertIn("<p>P2 with Sakura.</p>", prompts[1])
        self.assertIn("<p>P3.</p>", prompts[1])
        self.assertIn("<p>P4.</p>", prompts[1])
        self.assertIn("<p>Chunk 2 localized.</p>", merged)
