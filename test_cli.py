import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import requests


HF = "ai_terminal.py"
OR = "fastai.py"
HF_ENV = {"HUGGINGFACE_API_TOKEN": "dummy", "HUGGINGFACE_MODEL": "org/chat"}
OR_ENV = {"OPENROUTER_API_KEY": "dummy"}


class CLITest(unittest.TestCase):
    def setUp(self):
        self.post = self.enterContext(patch("requests.post"))
        self.response = self.post.return_value
        self.response.__enter__.return_value = self.response
        self.response.status_code = 200
        self.response.headers = {}
        self.response.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}

    def run_cli(self, script, env, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("os.environ", env), patch.object(sys, "argv", [script, *args]):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    runpy.run_path(script, run_name="__main__")
                except SystemExit as exc:
                    status = exc.code
                else:
                    status = 0
        return status, stdout.getvalue(), stderr.getvalue()

    def test_hugging_face_uses_explicit_model(self):
        result = self.run_cli(HF, HF_ENV, "two", "words")
        self.assertEqual(result, (0, "Hi\n", ""))
        self.post.assert_called_once()
        options = self.post.call_args.kwargs
        self.assertEqual(options["json"]["model"], "org/chat")
        self.assertEqual(
            options["json"]["messages"], [{"role": "user", "content": "two words"}]
        )
        self.assertGreater(options["timeout"], 0)

    def test_openrouter_free_default_and_explicit_override(self):
        self.response.iter_lines.return_value = [
            b": keep-alive",
            b'',
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            b'data:{"choices":[{"delta":{"content":"lo"}}]}',
            b'data: {"choices":[],"usage":{"total_tokens":42}}',
            b'data: [DONE]',
        ]
        for env, model in (
            (OR_ENV, "nvidia/nemotron-3.5-lightning:free"),
            ({**OR_ENV, "OPENROUTER_MODEL": "other/chat:free"}, "other/chat:free"),
        ):
            with self.subTest(model=model):
                status, out, err = self.run_cli(OR, env, "example")
                self.assertEqual((status, err), (0, ""))
                self.assertIn("Hello", out)
                options = self.post.call_args.kwargs
                self.assertTrue(options["stream"])
                self.assertTrue(options["json"]["stream"])
                self.assertEqual(options["json"]["model"], model)

    def test_missing_configuration_stops_before_request(self):
        for script, env, variable in (
            (HF, {}, "HUGGINGFACE_API_TOKEN"),
            (OR, {}, "OPENROUTER_API_KEY"),
            (HF, {"HUGGINGFACE_API_TOKEN": "dummy"}, "HUGGINGFACE_MODEL"),
            (OR, {**OR_ENV, "OPENROUTER_MODEL": "  "}, "OPENROUTER_MODEL"),
        ):
            with self.subTest(script=script, variable=variable):
                status, out, err = self.run_cli(script, env, "example")
                self.assertEqual((status, out), (1, ""))
                self.assertIn(variable, err)
        self.post.assert_not_called()

    def test_http_error_reports_provider_reason_without_fallback(self):
        self.response.status_code = 404
        self.response.json.return_value = {"error": {"message": "No endpoints found"}}
        for script, env, variable in (
            (OR, OR_ENV, "OPENROUTER_MODEL"),
            (HF, HF_ENV, "HUGGINGFACE_MODEL"),
        ):
            with self.subTest(script=script):
                self.post.reset_mock()
                status, out, err = self.run_cli(script, env, "example")
                self.assertEqual((status, out), (1, ""))
                self.assertIn("404", err)
                self.assertIn("No endpoints found", err)
                self.assertIn(variable, err)
                self.post.assert_called_once()

    def test_timeout_and_non_json_http_error(self):
        self.post.side_effect = requests.Timeout("timed out")
        status, _, err = self.run_cli(HF, HF_ENV, "example")
        self.assertEqual(status, 1)
        self.assertIn("timed out", err)
        self.post.side_effect = None
        self.response.status_code = 502
        self.response.json.side_effect = ValueError()
        status, _, err = self.run_cli(OR, OR_ENV, "example")
        self.assertEqual(status, 1)
        self.assertIn("502", err)

    def test_invalid_completion(self):
        for payload in ({"error": "Model retired"}, {"choices": []}, None):
            with self.subTest(payload=payload):
                self.response.json.return_value = payload
                status, out, err = self.run_cli(HF, HF_ENV, "example")
                self.assertEqual((status, out), (1, ""))
                expected = "Model retired" if payload and "error" in payload else "Invalid"
                self.assertIn(expected, err)

    def test_json_error_instead_of_stream(self):
        self.response.headers = {"Content-Type": "application/json; charset=utf-8"}
        self.response.json.return_value = {"error": {"message": "Quota exceeded"}}
        status, out, err = self.run_cli(OR, OR_ENV, "example")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("Quota exceeded", err)

    def test_empty_stream_is_an_error(self):
        self.response.iter_lines.return_value = [b"data: [DONE]"]
        status, _, err = self.run_cli(OR, OR_ENV, "example")
        self.assertEqual(status, 1)
        self.assertIn("no text", err)

    def test_partial_stream_fails_on_error_or_disconnect(self):
        for event, reason in (
            (b'data: {"error":{"message":"No capacity"}}', "No capacity"),
            (b'data: {"choices":[{"finish_reason":"error"}]}', "error"),
            (b'data: {bad json}', "JSON"),
            (b'', "[DONE]"),
        ):
            with self.subTest(event=event):
                self.response.iter_lines.return_value = [
                    b'data: {"choices":[{"delta":{"content":"Partial"}}]}',
                    event,
                ]
                status, out, err = self.run_cli(OR, OR_ENV, "example")
                self.assertEqual(status, 1)
                self.assertIn("Partial", out)
                self.assertIn(reason, err)
                self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
