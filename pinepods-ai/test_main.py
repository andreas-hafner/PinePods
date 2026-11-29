import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import main


class SpeakerTextReviewConfigTest(unittest.TestCase):
    def test_review_is_off_without_a_model_or_outside_the_models_dir(self):
        with tempfile.TemporaryDirectory() as models, patch.object(main, "MODELS_DIR", os.path.realpath(models)):
            for name in ("", "missing.gguf", "../outside.gguf", "/etc/passwd"):
                with self.subTest(name=name), patch.object(main, "SPEAKER_LLM", name):
                    self.assertIsNone(main._speaker_text_review())

    def test_review_uses_the_local_model_with_a_json_schema(self):
        with tempfile.TemporaryDirectory() as models:
            models = os.path.realpath(models)
            open(os.path.join(models, "turns.gguf"), "wb").close()
            llama = MagicMock()
            llama.create_chat_completion.return_value = {"choices": [{"message": {"content": '{"1": "unclear"}'}}]}
            cache = MagicMock()
            cache.use.return_value.__enter__.return_value = llama
            with patch.object(main, "MODELS_DIR", models), patch.object(main, "SPEAKER_LLM", "turns.gguf"), \
                    patch.object(main, "_llama_models", cache):
                review = main._speaker_text_review()
                schema = {"type": "object"}
                self.assertEqual(json.loads(review("system", "user", schema)), {"1": "unclear"})
            cache.use.assert_called_once_with("turns.gguf")
            kwargs = llama.create_chat_completion.call_args.kwargs
            self.assertEqual(kwargs["response_format"], {"type": "json_object", "schema": schema})
            self.assertEqual(kwargs["temperature"], 0)
            self.assertFalse(main._llm_lock.locked())


if __name__ == "__main__":
    unittest.main()
