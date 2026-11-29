import string
import unicodedata
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet as wn
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

# Negations are not removed (same as in last assignment)
NEGATIONS = {"no", "not", "nor"}

TAG_MAP = {
    "N": wn.NOUN,   # NN, NNS, NNP...
    "V": wn.VERB,   # VB, VBD, VBG...
    "J": wn.ADJ,    # JJ, JJR, JJS
    "R": wn.ADV,    # RB, RBR, RBS
}

# NLTK tools are created once at module level and NOT stored inside the
# TextNormalizer object. GridSearchCV copies (pickles) the model to run in
# parallel, and some NLTK objects keep open files that cannot be pickled.
LEMMATIZER = WordNetLemmatizer()


@lru_cache(maxsize=None)
def get_stemmer(language):
    """Snowball stemmer for the language (created only once)."""
    return SnowballStemmer(language)


@lru_cache(maxsize=None)
def get_stopwords(language):
    """NLTK stopwords for the language, without the negations."""
    return frozenset(stopwords.words(language)) - NEGATIONS


"""
EJERCICIO 3
"""
class TextNormalizer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer that turns each review into a list of
    normalized tokens: lowercase, without punctuation and lemmatized.
    """

    def __init__(self, language="english", remove_stopwords=False, stemming=False):
        """
        Parameters:
        - language: str, language of the stopwords and the stemmer.
        - remove_stopwords: bool, remove stopwords (negations are kept).
        - stemming: bool, use stemming instead of lemmatization.
        """
        # scikit-learn needs every parameter saved with the same name,
        # so GridSearchCV can read and change them
        self.language = language
        self.remove_stopwords = remove_stopwords
        self.stemming = stemming

    def _is_punct(self, token):
        """Return True if the token is made only of punctuation signs."""
        return all(
            unicodedata.category(char).startswith("P") or char in string.punctuation
            for char in token
        )


    def is_stopword(self, token):
        """Return True if the token is a stopword."""
        return token.lower() in get_stopwords(self.language)

    def lemmatize(self, token, pos_tag):
        """
        Lemmatize the token using its PoS tag.
        Unknown tags are treated as nouns.
        """
        tag = TAG_MAP.get(pos_tag[0], wn.NOUN) if pos_tag else wn.NOUN
        return LEMMATIZER.lemmatize(token, tag)

    def normalize(self, document):
        """
        Tokenize and PoS tag the text (if it is not tagged yet), skip
        punctuation and return the tokens lemmatized and in lowercase.

        Parameters:
        - document: str (cleaned text) or PoS tagged review
          (output of JsonCorpusReader.tokenized).

        Returns:
        - list of str, normalized tokens.
        """
        # raw text -> tokenize and tag it with the same structure as tokenized()
        if isinstance(document, str):
            document = [
                [nltk.pos_tag(nltk.word_tokenize(sent))
                 for sent in nltk.sent_tokenize(par) if sent.strip()]
                for par in document.split("\n\n") if par.strip()
            ]

        tokens = []
        for paragraph in document:
            for sentence in paragraph:
                for token, tag in sentence:
                    if self._is_punct(token):
                        continue
                    if self.remove_stopwords and self.is_stopword(token):
                        continue
                    token = token.lower()
                    if self.stemming:
                        tokens.append(get_stemmer(self.language).stem(token))
                    else:
                        tokens.append(self.lemmatize(token, tag))
        return tokens

    # Methods needed by the scikit-learn pipeline
    def fit(self, X, y=None):
        """Nothing to learn: the normalization is the same for every text."""
        return self

    def transform(self, documents):
        """Normalize every document. Returns a list of token lists."""
        return [self.normalize(document) for document in documents]