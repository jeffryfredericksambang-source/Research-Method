"""Unit tests for non-ML components of the paraphrasing system."""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paraphrasing_system import (
    ParaphrasingMethod,
    ParaphraseConfig,
    SynonymReplacer,
    RuleBasedParaphraser,
    DocumentParaphraser,
)


class TestParaphrasingMethod(unittest.TestCase):
    def test_enum_values(self):
        expected = {
            "SYNONYM_REPLACEMENT", "SENTENCE_RESTRUCTURING", "NLTK_SPACY",
            "T5_MODEL", "BERT_MODEL", "RULE_BASED", "HYBRID",
        }
        self.assertEqual({m.name for m in ParaphrasingMethod}, expected)


class TestParaphraseConfig(unittest.TestCase):
    def test_defaults(self):
        config = ParaphraseConfig()
        self.assertEqual(config.method, ParaphrasingMethod.HYBRID)
        self.assertEqual(config.excluded_keywords, set())
        self.assertFalse(config.preserve_structure)
        self.assertEqual(config.min_similarity, 0.7)
        self.assertEqual(config.max_iterations, 3)
        self.assertEqual(config.model_name, "t5-base")
        self.assertEqual(config.device, "cpu")

    def test_excluded_keywords_none_becomes_empty_set(self):
        config = ParaphraseConfig(excluded_keywords=None)
        self.assertIsInstance(config.excluded_keywords, set)
        self.assertEqual(len(config.excluded_keywords), 0)

    def test_custom_excluded_keywords(self):
        keywords = {"training", "hrm"}
        config = ParaphraseConfig(excluded_keywords=keywords)
        self.assertEqual(config.excluded_keywords, keywords)


class TestSynonymReplacer(unittest.TestCase):
    def setUp(self):
        self.replacer = SynonymReplacer(excluded_keywords={"training"})

    def test_excluded_keywords_preserved(self):
        result = self.replacer.replace_synonyms("training is important")
        self.assertIn("training", result.lower())

    def test_stop_words_preserved(self):
        result = self.replacer.replace_synonyms("the cat is on the mat")
        self.assertIn("the", result.lower())

    def test_get_synonyms_returns_list(self):
        synonyms = self.replacer.get_synonyms("happy", "JJ")
        self.assertIsInstance(synonyms, list)
        self.assertLessEqual(len(synonyms), 5)

    def test_get_synonyms_no_underscores(self):
        synonyms = self.replacer.get_synonyms("good", "JJ")
        for s in synonyms:
            self.assertNotIn("_", s)

    def test_replace_synonyms_returns_string(self):
        result = self.replacer.replace_synonyms("The employee works hard.")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

    def test_proper_nouns_preserved(self):
        result = self.replacer.replace_synonyms("John manages the team")
        self.assertIn("John", result)


class TestRuleBasedParaphraser(unittest.TestCase):
    def setUp(self):
        self.paraphraser = RuleBasedParaphraser()

    def test_expand_dont(self):
        self.assertEqual(self.paraphraser.expand_contractions("I don't know"), "I do not know")

    def test_expand_cant(self):
        self.assertEqual(self.paraphraser.expand_contractions("I can't do it"), "I cannot do it")

    def test_expand_wont(self):
        self.assertEqual(self.paraphraser.expand_contractions("She won't come"), "She will not come")

    def test_expand_isnt(self):
        self.assertEqual(self.paraphraser.expand_contractions("It isn't ready"), "It is not ready")

    def test_expand_arent(self):
        self.assertEqual(self.paraphraser.expand_contractions("They aren't here"), "They are not here")

    def test_expand_capitalized(self):
        self.assertEqual(self.paraphraser.expand_contractions("Don't stop"), "Do not stop")

    def test_paraphrase_returns_string(self):
        result = self.paraphraser.paraphrase("I can't believe it.")
        self.assertIsInstance(result, str)

    def test_excluded_keywords_stored(self):
        p = RuleBasedParaphraser(excluded_keywords={"hrm"})
        self.assertIn("hrm", p.excluded_keywords)


class TestDocumentParaphraserSynonymMode(unittest.TestCase):
    def setUp(self):
        config = ParaphraseConfig(
            method=ParaphrasingMethod.SYNONYM_REPLACEMENT,
            excluded_keywords={"training"},
        )
        self.paraphraser = DocumentParaphraser(config)

    def test_paraphrase_document_returns_string(self):
        result = self.paraphraser.paraphrase_document("Employees need good training.")
        self.assertIsInstance(result, str)

    def test_paraphrase_document_nonempty(self):
        result = self.paraphraser.paraphrase_document("Learning improves performance.")
        self.assertTrue(len(result) > 0)

    def test_excluded_keyword_in_output(self):
        result = self.paraphraser.paraphrase_document("Good training builds skills.")
        self.assertIn("training", result.lower())


class TestDocumentParaphraserRuleBasedMode(unittest.TestCase):
    def setUp(self):
        config = ParaphraseConfig(method=ParaphrasingMethod.RULE_BASED)
        self.paraphraser = DocumentParaphraser(config)

    def test_contraction_expansion(self):
        result = self.paraphraser.paraphrase_document("I can't believe it won't work.")
        self.assertIn("cannot", result)
        self.assertIn("will not", result)

    def test_returns_string(self):
        result = self.paraphraser.paraphrase_document("It isn't a problem.")
        self.assertIsInstance(result, str)


if __name__ == "__main__":
    unittest.main()
