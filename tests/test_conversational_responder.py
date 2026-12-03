"""
Unit Tests for Conversational Response Generator & Bidirectional Translation
Academic Stress & Clinical Referral Ecosystem
Central University of Karnataka
"""

import unittest
from core.generator import ConversationalResponseGenerator
from core.translator import MultilingualTranslator


class TestConversationalResponder(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.generator = ConversationalResponseGenerator()
        cls.translator = MultilingualTranslator()

    def test_generator_pure_english_contract(self):
        """Validates generator operates strictly with English prompt context (no language parameter)."""
        res = self.generator.generate(
            query_english="Tomorrow is my compiler design lab viva and I am panicking over backlogs.",
            stress_tier="Medium",
            stressors=["Exam & Viva Anxiety"],
            recommended_cbt="15-minute chunking",
            use_slm=False
        )
        self.assertIn("english_reply", res)
        self.assertIsInstance(res["english_reply"], str)
        self.assertTrue(len(res["english_reply"]) > 20)
        self.assertIn("Compiler", res["english_reply"])
        self.assertLess(res["latency_ms"], 100.0)

    def test_generator_local_slm_inference(self):
        """Validates dynamic on-device generative SLM produces empathetic response without templates."""
        res = self.generator.generate(
            query_english="Tomorrow is my compiler design lab viva and I am panicking over backlogs.",
            stress_tier="Medium",
            stressors=["Exam & Viva Anxiety"],
            recommended_cbt="15-minute chunking",
            use_slm=True
        )
        self.assertIn("english_reply", res)
        self.assertIsInstance(res["english_reply"], str)
        self.assertTrue(len(res["english_reply"]) > 20)
        self.assertEqual(res["engine"], "SmolLM2-135M-Instruct (Local SLM)")
        self.assertGreater(res["completion_tokens"], 5)
        self.assertLess(res["latency_ms"], 15000.0)

    def test_reverse_translation_hindi(self):
        """Validates English reply is translated accurately to Hindi."""
        english_reply = "Take a deep breath and start with one topic at a time. You can do this."
        trans_res = self.translator.translate_from_english(english_reply, target_language="hi-IN")
        self.assertTrue(trans_res["is_translated"])
        self.assertEqual(trans_res["target_language"], "hi-IN")
        self.assertTrue(any('\u0900' <= char <= '\u097F' for char in trans_res["translated_text"]))

    def test_reverse_translation_english_passthrough(self):
        """Validates English target bypasses translation overhead."""
        english_reply = "Your stress levels are low and well managed."
        trans_res = self.translator.translate_from_english(english_reply, target_language="en-IN")
        self.assertFalse(trans_res["is_translated"])
        self.assertEqual(trans_res["translated_text"], english_reply)

    def test_reverse_translation_offline_resilience(self):
        """Validates reverse translation produces valid Indic output even with zero network connectivity."""
        from unittest.mock import patch
        with patch("deep_translator.MyMemoryTranslator.translate", side_effect=Exception("Offline Network Down")):
            trans_res = self.translator.translate_from_english(
                "Take a deep breath and start with one topic at a time. You can do this.",
                target_language="hi-IN"
            )
            self.assertTrue(trans_res["is_translated"])
            self.assertEqual(trans_res["target_language"], "hi-IN")
            self.assertTrue(any('\u0900' <= char <= '\u097F' for char in trans_res["translated_text"]))


if __name__ == "__main__":
    unittest.main()

