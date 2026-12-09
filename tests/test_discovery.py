import contextlib
import io
import unittest
from unittest.mock import patch

from ollama_speedtest import list_models, main


class DiscoveryTests(unittest.TestCase):
    def test_tags_capabilities_filter_without_loading_models(self):
        response = {"models": [
            {"name": "embed", "capabilities": ["embedding"]},
            {"name": "chat", "capabilities": ["completion", "vision"]},
            {"name": "both", "capabilities": ["embedding", "completion"]},
            {"name": "decision", "capabilities": ["decision"]},
        ]}
        with patch("ollama_speedtest.request_json", return_value=response) as request:
            self.assertEqual(list_models("host", 10), ["both", "chat"])
        request.assert_called_once_with("host", "/api/tags", timeout=10)

    def test_show_fallback_for_older_tag_responses(self):
        with patch("ollama_speedtest.request_json", side_effect=[
            {"models": [{"name": "embed"}, {"name": "chat"}]},
            {"capabilities": ["embedding"]}, {"capabilities": ["completion"]},
        ]) as request:
            self.assertEqual(list_models("host", 10), ["chat"])
        self.assertEqual([call.args[1] for call in request.call_args_list], ["/api/tags", "/api/show", "/api/show"])

    def test_missing_capabilities_remain_compatible(self):
        with patch("ollama_speedtest.request_json", side_effect=[
            {"models": [{"name": "legacy"}]}, {},
        ]):
            self.assertEqual(list_models("host", 10), ["legacy"])

    def test_explicit_embedding_model_is_rejected_before_benchmark(self):
        error = io.StringIO()
        with patch("ollama_speedtest.request_json", return_value={"capabilities": ["embedding"]}), \
                patch("ollama_speedtest.run_benchmarks") as run, contextlib.redirect_stderr(error):
            self.assertEqual(main(["--cli", "--model", "embed"]), 2)
        run.assert_not_called()
        self.assertIn("do not support text generation: embed", error.getvalue())

    def test_only_embedding_models_gives_actionable_message(self):
        with patch("ollama_speedtest.request_json", return_value={"models": [
            {"name": "embed", "capabilities": ["embedding"]},
        ]}), contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(main(["--cli"]), 1)
        self.assertIn("No text-generation models", error.getvalue())


if __name__ == "__main__":
    unittest.main()
