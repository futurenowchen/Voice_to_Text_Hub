import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


APP = Path(__file__).with_name("app.py")
TRANSCRIBE = "gemini-transcribe-1"
FLASH = "gemini-3.1-flash-lite"


def model(name, actions=None):
    return SimpleNamespace(name=name, supported_actions=actions)


class AppModelRoutingTests(unittest.TestCase):
    def setUp(self):
        self.st = Mock()
        self.st.secrets = {"GEMINI_API_KEY": "unused-in-offline-test"}
        self.st.selectbox.side_effect = lambda *_, options, index, **__: options[index]
        self.st.file_uploader.return_value = []
        self.st.expander.return_value = Mock(__enter__=Mock(), __exit__=Mock())
        self.client = Mock()
        self.client.models.list.return_value = [
            model(f"models/{FLASH}", ["generateContent"]),
            model(f"models/{TRANSCRIBE}", None),
        ]
        self.uploaded = SimpleNamespace(
            name="files/test", state="ACTIVE", uri="https://example.invalid/audio", mime_type="audio/wav"
        )
        self.client.files.upload.return_value = self.uploaded
        self.client.interactions.create.return_value = SimpleNamespace(output_text="你好。")
        self.client.models.generate_content.return_value = SimpleNamespace(text="備選逐字稿。")
        self.google = ModuleType("google")
        self.google.genai = SimpleNamespace(Client=Mock(return_value=self.client))

    def run_app(self):
        with patch.dict(sys.modules, {"streamlit": self.st, "google": self.google}):
            return runpy.run_path(str(APP), run_name="__main__")

    def start_batch(self):
        self.st.file_uploader.return_value = [
            SimpleNamespace(name="sample.wav", getvalue=lambda: b"offline synthetic sample")
        ]
        self.st.button.return_value = True

    def test_fresh_session_defaults_to_exact_transcribe_id(self):
        # The distinct live model or a preview suffix must not shadow exact match.
        self.client.models.list.return_value += [
            model("models/gemini-transcribe-1-preview", ["generateContent"]),
            model("models/gemini-transcribe-live-1", None),
        ]
        app = self.run_app()
        self.assertEqual(TRANSCRIBE, app["target_model"])
        options = self.st.selectbox.call_args.kwargs["options"]
        self.assertIn(FLASH, options)
        self.assertNotIn("gemini-transcribe-live-1", options)
        self.assertEqual("transcription_model", self.st.selectbox.call_args.kwargs["key"])

    def test_accepts_bare_model_id_and_removes_duplicate_prefix_variant(self):
        self.client.models.list.return_value.append(model(TRANSCRIBE, ["generateContent"]))
        app = self.run_app()
        self.assertEqual(TRANSCRIBE, app["target_model"])
        self.assertEqual(1, app["available_models"].count(TRANSCRIBE))

    def test_unlisted_transcribe_warns_and_keeps_existing_fallback(self):
        self.client.models.list.return_value = [model(f"models/{FLASH}", ["generateContent"])]
        self.assertEqual(FLASH, self.run_app()["target_model"])
        self.assertIn("Gemini Transcribe 1", self.st.warning.call_args.args[0])

    def test_default_calls_audio_only_interactions_and_reads_transcript(self):
        self.start_batch()
        self.run_app()
        self.google.genai.Client.assert_called_once_with(
            api_key="unused-in-offline-test", http_options={"api_version": "v1beta"}
        )
        self.client.interactions.create.assert_called_once_with(
            model=TRANSCRIBE,
            input=[{"type": "audio", "uri": self.uploaded.uri, "mime_type": self.uploaded.mime_type}],
            store=False,
        )
        self.client.models.generate_content.assert_not_called()
        self.client.files.delete.assert_called_once_with(name="files/test")
        self.assertIn("你好。", self.st.download_button.call_args.kwargs["data"])

    def test_manual_model_goes_to_old_generate_content_route(self):
        self.start_batch()
        self.st.selectbox.side_effect = lambda *_, **__: FLASH
        self.assertEqual(FLASH, self.run_app()["target_model"])
        args = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(FLASH, args["model"])
        self.assertIn("繁體中文", args["contents"][0])
        self.assertIs(self.uploaded, args["contents"][1])
        self.client.interactions.create.assert_not_called()
        self.assertIn("備選逐字稿。", self.st.download_button.call_args.kwargs["data"])

    def test_empty_catalog_stops_before_upload(self):
        self.client.models.list.return_value = []
        self.run_app()
        self.st.selectbox.assert_not_called()
        self.client.files.upload.assert_not_called()
        self.assertIn("找不到可用", self.st.error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
