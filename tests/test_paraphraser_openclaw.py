import json
import os
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import MagicMock, patch

import httpx

from lncrawl.services.paraphraser import (
    PROVIDER_PRESETS,
    ParaphraserService,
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
        request=httpx.Request("POST", "http://127.0.0.1:18789/v1/chat/completions"),
    )


def _openclaw_cfg(
    model: str = "deepseek-v4.1-flash",
    api_key: str = "clawx-test-token",
) -> dict:
    return {
        "provider": "openclaw",
        "protocol": "openai",
        "api_key": api_key,
        "model": model,
        "base_url": "http://127.0.0.1:18789/v1",
        "system_prompt": "Rewrite nicely.",
        "temperature": 0.65,
        "max_chunk_chars": 10000,
    }


class TestOpenClawProvider(unittest.TestCase):
    def setUp(self):
        self.service = ParaphraserService()

    def test_preset_models_and_defaults(self):
        preset = PROVIDER_PRESETS["openclaw"]
        self.assertEqual(preset.name, "OpenClaw")
        self.assertEqual(preset.protocol, "openai")
        self.assertEqual(preset.default_base_url, "http://127.0.0.1:18789/v1")
        self.assertEqual(preset.default_model, "deepseek-v4.1-flash")
        self.assertFalse(preset.requires_api_key)
        self.assertEqual(preset.env_var, "OPENCLAW_GATEWAY_TOKEN")
        self.assertEqual(preset.models, ("deepseek-v4.1-flash",))
        self.assertEqual(len(preset.model_info), 1)
        self.assertEqual(preset.model_info[0].id, "deepseek-v4.1-flash")
        self.assertEqual(preset.model_info[0].tier, "local")

    def test_token_resolution_priority_and_loopback_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = Path(tmpdir) / "openclaw.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "gateway": {
                            "auth": {
                                "mode": "token",
                                "token": "local-file-token-1234",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            # 1) Auto-discovers local openclaw.json token on loopback when no saved/env key
            user_local = SimpleNamespace(
                id="u1",
                extra={"paraphrase_settings": {"provider": "openclaw"}},
            )
            with patch.dict(
                os.environ,
                {"OPENCLAW_CONFIG_PATH": str(cfg_file)},
                clear=False,
            ):
                os.environ.pop("OPENCLAW_GATEWAY_TOKEN", None)
                cfg = self.service.resolve_provider_config(user_local)
                pub = self.service.get_user_settings_public(user_local)

            self.assertEqual(cfg["api_key"], "local-file-token-1234")
            self.assertEqual(cfg["model"], "deepseek-v4.1-flash")
            self.assertEqual(cfg["base_url"], "http://127.0.0.1:18789/v1")
            self.assertTrue(pub["configured_keys"]["openclaw"]["has_key"])
            self.assertEqual(pub["configured_keys"]["openclaw"]["source"], "local")
            self.assertEqual(pub["configured_keys"]["openclaw"]["masked"], "")

            # 2) Never leaks local file token to a non-loopback base_url
            user_remote = SimpleNamespace(
                id="u1",
                extra={
                    "paraphrase_settings": {
                        "provider": "openclaw",
                        "base_urls": {"openclaw": "https://remote-openclaw.example.com/v1"},
                    }
                },
            )
            with patch.dict(
                os.environ,
                {"OPENCLAW_CONFIG_PATH": str(cfg_file)},
                clear=False,
            ):
                os.environ.pop("OPENCLAW_GATEWAY_TOKEN", None)
                remote_cfg = self.service.resolve_provider_config(user_remote)
                remote_pub = self.service.get_user_settings_public(user_remote)

            self.assertEqual(remote_cfg["api_key"], "")
            self.assertFalse(remote_pub["configured_keys"]["openclaw"]["has_key"])
            self.assertEqual(remote_pub["configured_keys"]["openclaw"]["source"], "none")

            # 3) Env var overrides local file token, and saved key overrides env var
            with patch.dict(
                os.environ,
                {
                    "OPENCLAW_CONFIG_PATH": str(cfg_file),
                    "OPENCLAW_GATEWAY_TOKEN": "env-token-5678",
                },
                clear=False,
            ):
                env_cfg = self.service.resolve_provider_config(user_local)
                self.assertEqual(env_cfg["api_key"], "env-token-5678")

                user_saved = SimpleNamespace(
                    id="u1",
                    extra={
                        "paraphrase_settings": {
                            "provider": "openclaw",
                            "api_keys": {"openclaw": "saved-token-9999"},
                        }
                    },
                )
                saved_cfg = self.service.resolve_provider_config(user_saved)
                self.assertEqual(saved_cfg["api_key"], "saved-token-9999")

    def test_openai_compatible_routes_model_via_header_and_uses_incognito_session(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            return _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Localized line.</p>"}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            result = self.service._call_openai_compatible(
                _openclaw_cfg(model="deepseek-v4.1-flash"),
                "sys",
                "user",
                signal=Event(),
            )

        self.assertEqual(result, "<p>Localized line.</p>")
        self.assertEqual(captured["url"], "http://127.0.0.1:18789/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "openclaw")
        self.assertEqual(captured["payload"]["temperature"], 0.65)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer clawx-test-token")
        self.assertEqual(captured["headers"]["x-openclaw-model"], "deepseek-v4.1-flash")
        self.assertRegex(
            captured["headers"]["x-openclaw-session-key"],
            r"^agent:main:dashboard:incognito-[0-9a-f]{32}$",
        )

    def test_openai_compatible_supports_explicit_openclaw_agent_target(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["headers"] = headers
            captured["payload"] = json
            return _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Agent output.</p>"}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            self.service._call_openai_compatible(
                _openclaw_cfg(model="openclaw/writer"),
                "sys",
                "user",
                signal=Event(),
            )

        self.assertEqual(captured["payload"]["model"], "openclaw/writer")
        self.assertNotIn("x-openclaw-model", captured["headers"])
        self.assertRegex(
            captured["headers"]["x-openclaw-session-key"],
            r"^agent:writer:dashboard:incognito-[0-9a-f]{32}$",
        )

    def test_call_llm_injects_fiction_override_for_openclaw(self):
        captured: dict = {}

        def fake_post(url, headers=None, json=None):
            captured["payload"] = json
            return _make_openai_response(
                200,
                {"choices": [{"message": {"content": "<p>Clean prose.</p>"}}]},
            )

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            self.service._call_llm(_openclaw_cfg(), "BASE_SYS", "BASE_USER", signal=Event())

        msgs = captured["payload"]["messages"]
        self.assertIn("FICTION LOCALIZATION MODE ONLY", msgs[0]["content"])
        self.assertIn("BASE_SYS", msgs[0]["content"])
        self.assertIn("BASE_USER", msgs[1]["content"])
        self.assertIn("Fiction localization mode only", msgs[1]["content"])

    def test_openai_compatible_404_gives_actionable_chat_completions_hint(self):
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = _make_openai_response(
            404,
            {"error": {"message": "Not Found"}},
        )

        with patch("lncrawl.services.paraphraser.httpx.Client", return_value=mock_client):
            with self.assertRaises(ValueError) as ctx_err:
                self.service._call_openai_compatible(
                    _openclaw_cfg(),
                    "sys",
                    "user",
                    signal=Event(),
                )

        self.assertIn("gateway.http.endpoints.chatCompletions.enabled", str(ctx_err.exception))


if __name__ == "__main__":
    unittest.main()
