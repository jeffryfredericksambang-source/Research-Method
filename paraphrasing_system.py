"""
Comprehensive Paraphrasing System
Supports multiple approaches: synonym replacement, sentence restructuring, NLP, ML models, rule-based
"""

import nltk
import spacy
from nltk.corpus import wordnet, stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.tag import pos_tag
import re
from typing import Any, List, Dict, Set
from dataclasses import dataclass
from enum import Enum

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

class ParaphrasingMethod(Enum):
    """Enum for different paraphrasing methods"""
    SYNONYM_REPLACEMENT = "synonym_replacement"
    SENTENCE_RESTRUCTURING = "sentence_restructuring"
    NLTK_SPACY = "nltk_spacy"
    T5_MODEL = "t5_model"
    BERT_MODEL = "bert_model"
    RULE_BASED = "rule_based"
    HYBRID = "hybrid"

@dataclass
class ParaphraseConfig:
    """Configuration for paraphrasing"""
    method: ParaphrasingMethod = ParaphrasingMethod.HYBRID
    excluded_keywords: Set[str] = None
    preserve_structure: bool = False
    min_similarity: float = 0.7
    max_iterations: int = 3
    model_name: str = "t5-base"
    device: str = "cpu"

    def __post_init__(self):
        if self.excluded_keywords is None:
            self.excluded_keywords = set()

class SynonymReplacer:
    """Handles synonym-based paraphrasing"""

    def __init__(self, excluded_keywords: Set[str] = None):
        self.excluded_keywords = excluded_keywords or set()
        self.stop_words = set(stopwords.words('english'))

    def get_synonyms(self, word: str, pos: str = None) -> List[str]:
        """Get synonyms for a word using WordNet"""
        synonyms = set()

        for synset in wordnet.synsets(word, pos=self._wordnet_pos(pos)):
            for lemma in synset.lemmas():
                if lemma.name() != word and '_' not in lemma.name():
                    synonyms.add(lemma.name())

        return list(synonyms)[:5]  # Return top 5 synonyms

    def _wordnet_pos(self, pos_tag):
        """Convert NLTK POS tag to WordNet POS tag"""
        if pos_tag and pos_tag[0].upper() == 'V':
            return wordnet.VERB
        elif pos_tag and pos_tag[0].upper() == 'N':
            return wordnet.NOUN
        elif pos_tag and pos_tag[0].upper() == 'J':
            return wordnet.ADJ
        elif pos_tag and pos_tag[0].upper() == 'R':
            return wordnet.ADV
        return None

    def replace_synonyms(self, text: str) -> str:
        """Replace words with their synonyms, excluding keywords"""
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)

        paraphrased_tokens = []
        for word, pos in pos_tags:
            # Skip excluded keywords, stop words, and proper nouns
            if (word.lower() in self.excluded_keywords or
                word.lower() in self.stop_words or
                pos == 'NNP' or pos == 'NNPS'):
                paraphrased_tokens.append(word)
            else:
                synonyms = self.get_synonyms(word, pos)
                if synonyms:
                    paraphrased_tokens.append(synonyms[0])
                else:
                    paraphrased_tokens.append(word)

        return ' '.join(paraphrased_tokens)

class SentenceRestructurer:
    """Handles sentence restructuring"""

    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")

    def restructure_sentence(self, sentence: str) -> str:
        """Restructure sentence while preserving meaning"""
        doc = self.nlp(sentence)

        # Extract key information
        subject = None
        verb = None
        obj = None

        for token in doc:
            if token.dep_ == "nsubj":
                subject = token
            elif token.pos_ == "VERB":
                verb = token
            elif token.dep_ == "dobj":
                obj = token

        if subject and verb:
            # Restructure: "The cat sat on the mat" -> "On the mat sat the cat"
            reconstructed = self._reconstruct_with_variations(doc, subject, verb, obj)
            return reconstructed

        return sentence

    def _reconstruct_with_variations(self, doc, subject, verb, obj):
        """Create sentence variations"""
        variations = [
            f"{subject.text} {verb.text}",
            f"{verb.text} {subject.text}",
        ]

        if obj:
            variations.append(f"{obj.text}, {subject.text} {verb.text}")

        return variations[0]  # Return first variation

class NLTKSpacyParaphraser:
    """Advanced paraphrasing using NLTK and spaCy"""

    def __init__(self, excluded_keywords: Set[str] = None):
        self.synonym_replacer = SynonymReplacer(excluded_keywords)
        self.restructurer = SentenceRestructurer()
        self.excluded_keywords = excluded_keywords or set()

    def paraphrase(self, text: str) -> str:
        """Paraphrase using combined NLTK and spaCy approaches"""
        sentences = sent_tokenize(text)
        paraphrased_sentences = []

        for i, sentence in enumerate(sentences):
            # Alternate between restructuring and synonym replacement
            if i % 2 == 0:
                paraphrased = self.restructurer.restructure_sentence(sentence)
            else:
                paraphrased = self.synonym_replacer.replace_synonyms(sentence)

            paraphrased_sentences.append(paraphrased)

        return ' '.join(paraphrased_sentences)

class T5Paraphraser:
    """Paraphrasing using T5 model"""

    def __init__(self, model_name: str = "t5-base", device: str = "cpu"):
        import torch
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        self.torch = torch
        self.device = device
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
        self.model.eval()

    def paraphrase(self, text: str, num_beams: int = 5, num_return_sequences: int = 1) -> str:
        """Paraphrase text using T5 model"""
        input_text = f"paraphrase: {text}"

        encoding = self.tokenizer.encode_plus(
            input_text,
            max_length=256,
            padding="max_length",
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        with self.torch.no_grad():
            outputs = self.model.generate(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
                max_length=256,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                temperature=1.5
            )

        paraphrases = [self.tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
        return paraphrases[0] if paraphrases else text

class BERTParaphraser:
    """Paraphrasing using BERT-based models"""

    def __init__(self, model_name: str = "facebook/bart-large-cnn", device: str = "cpu"):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.model.eval()

    def paraphrase(self, text: str) -> str:
        """Paraphrase using BART model"""
        inputs = self.tokenizer.encode(text, return_tensors="pt").to(self.device)

        with self.torch.no_grad():
            summary_ids = self.model.generate(
                inputs,
                max_length=150,
                min_length=50,
                num_beams=4,
                do_sample=True,
                temperature=1.2
            )

        paraphrase = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return paraphrase

class RuleBasedParaphraser:
    """Rule-based paraphrasing with custom grammar"""

    def __init__(self, excluded_keywords: Set[str] = None):
        self.excluded_keywords = excluded_keywords or set()
        self.grammar_rules = self._init_grammar_rules()

    def _init_grammar_rules(self) -> Dict[str, Any]:
        """Initialize custom grammar rules"""
        return {
            "contractions": {
                "don't": "do not",
                "can't": "cannot",
                "won't": "will not",
                "isn't": "is not",
                "aren't": "are not",
            },
            # Reserved for future passive-voice transformations
            "passive_voice": {
                "is": "was",
                "are": "were",
            },
            "word_order": [
                (r"(\w+) is (\w+)", r"\2 is \1"),
                (r"(\w+) and (\w+)", r"\2 and \1"),
            ]
        }

    def expand_contractions(self, text: str) -> str:
        """Expand contractions in text"""
        for contraction, expansion in self.grammar_rules["contractions"].items():
            text = text.replace(contraction, expansion)
            text = text.replace(contraction.capitalize(), expansion.capitalize())
        return text

    def apply_grammar_rules(self, text: str) -> str:
        """Apply custom grammar transformation rules"""
        for pattern, replacement in self.grammar_rules["word_order"]:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def paraphrase(self, text: str) -> str:
        """Apply rule-based paraphrasing"""
        text = self.expand_contractions(text)
        text = self.apply_grammar_rules(text)
        return text

class HybridParaphraser:
    """Hybrid approach combining multiple paraphrasing methods"""

    def __init__(self, config: ParaphraseConfig):
        self.config = config
        self.synonym_replacer = SynonymReplacer(config.excluded_keywords)
        self.nltk_spacy_paraphraser = NLTKSpacyParaphraser(config.excluded_keywords)
        self.rule_based_paraphraser = RuleBasedParaphraser(config.excluded_keywords)

        # Initialize ML models only if needed
        self.t5_paraphraser = None
        self.bert_paraphraser = None

    def paraphrase(self, text: str) -> str:
        """Apply hybrid paraphrasing combining multiple methods"""
        result = text

        # Step 1: Apply rule-based transformations
        result = self.rule_based_paraphraser.paraphrase(result)

        # Step 2: Apply NLTK/spaCy paraphrasing
        result = self.nltk_spacy_paraphraser.paraphrase(result)

        # Step 3: Apply synonym replacement
        sentences = sent_tokenize(result)
        paraphrased_sentences = [
            self.synonym_replacer.replace_synonyms(sent) for sent in sentences
        ]
        result = ' '.join(paraphrased_sentences)

        return result

class DocumentParaphraser:
    """Main document-level paraphraser"""

    def __init__(self, config: ParaphraseConfig = None):
        self.config = config or ParaphraseConfig()
        self.paraphrasers = self._init_paraphrasers()

    def _init_paraphrasers(self):
        """Initialize appropriate paraphrasers based on config"""
        paraphrasers = {}

        if self.config.method in [ParaphrasingMethod.HYBRID, ParaphrasingMethod.SYNONYM_REPLACEMENT]:
            paraphrasers['synonym'] = SynonymReplacer(self.config.excluded_keywords)

        if self.config.method in [ParaphrasingMethod.HYBRID, ParaphrasingMethod.NLTK_SPACY]:
            paraphrasers['nltk_spacy'] = NLTKSpacyParaphraser(self.config.excluded_keywords)

        if self.config.method == ParaphrasingMethod.T5_MODEL:
            paraphrasers['t5'] = T5Paraphraser(self.config.model_name, self.config.device)

        if self.config.method == ParaphrasingMethod.BERT_MODEL:
            paraphrasers['bert'] = BERTParaphraser(device=self.config.device)

        if self.config.method in [ParaphrasingMethod.HYBRID, ParaphrasingMethod.RULE_BASED]:
            paraphrasers['rule_based'] = RuleBasedParaphraser(self.config.excluded_keywords)

        if self.config.method == ParaphrasingMethod.HYBRID:
            paraphrasers['hybrid'] = HybridParaphraser(self.config)

        return paraphrasers

    def paraphrase_document(self, text: str) -> str:
        """Paraphrase entire document"""
        if self.config.method == ParaphrasingMethod.HYBRID:
            return self.paraphrasers['hybrid'].paraphrase(text)
        elif self.config.method == ParaphrasingMethod.SYNONYM_REPLACEMENT:
            return self.paraphrasers['synonym'].replace_synonyms(text)
        elif self.config.method == ParaphrasingMethod.NLTK_SPACY:
            return self.paraphrasers['nltk_spacy'].paraphrase(text)
        elif self.config.method == ParaphrasingMethod.T5_MODEL:
            return self.paraphrasers['t5'].paraphrase(text)
        elif self.config.method == ParaphrasingMethod.BERT_MODEL:
            return self.paraphrasers['bert'].paraphrase(text)
        elif self.config.method == ParaphrasingMethod.RULE_BASED:
            return self.paraphrasers['rule_based'].paraphrase(text)

        return text

    def paraphrase_file(self, input_path: str, output_path: str, method: str = None) -> None:
        """Paraphrase a document file"""
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()

        paraphrased = self.paraphrase_document(content)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(paraphrased)

        print(f"✓ Document paraphrased and saved to {output_path}")
