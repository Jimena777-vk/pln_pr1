from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from text_normalizer import TextNormalizer


def identity(tokens):
    """
    Return the input unchanged. The TextNormalizer already gives lists of
    tokens, so the vectorizer must not tokenize or lowercase them again.
    (A named function instead of a lambda so the model can be pickled.)
    """
    return tokens


"""
EJERCICIO 4
"""
class SentimentClassifier(BaseEstimator, ClassifierMixin):
    """
    Full classification pipeline for the reviews:
        1. normalize the texts (TextNormalizer)
        2. vectorize them (TF-IDF)
        3. reduce the dimensionality (optional)
        4. classify them
    """

    def __init__(self, classifier=None, ngram_range=(1, 1), min_df=1,
                 reduction=None, n_components=100,
                 remove_stopwords=False, stemming=False,
                 balanced=True, memory=None):
        """
        Parameters:
        - classifier: scikit-learn classifier (default: LogisticRegression).
        - ngram_range: tuple, n-grams used by TF-IDF, e.g. (1, 2).
        - min_df: int, ignore terms that appear in fewer documents.
        - reduction: None, "svd" (TruncatedSVD) or "chi2" (SelectKBest).
        - n_components: int, size of the vectors after the reduction.
        - remove_stopwords / stemming: options of the TextNormalizer.
        - balanced: bool, give more weight to the minority classes.
        - memory: folder to cache the normalized texts (optional).
        """
        # scikit-learn: __init__ only saves the parameters with the same names
        self.classifier = classifier
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.reduction = reduction
        self.n_components = n_components
        self.remove_stopwords = remove_stopwords
        self.stemming = stemming                                                                
        self.balanced = balanced
        self.memory = memory

    def _build_pipeline(self):
        """Create the pipeline with the current parameters."""
        classifier = clone(self.classifier) if self.classifier is not None \
            else LogisticRegression(max_iter=1000)

        steps = [
            # 1. normalize
            ("normalize", TextNormalizer(remove_stopwords=self.remove_stopwords,
                                         stemming=self.stemming)),
            # 2. vectorize (input is already a list of tokens)
            ("vectorize", TfidfVectorizer(tokenizer=identity, preprocessor=identity,
                                          lowercase=False, token_pattern=None,
                                          ngram_range=self.ngram_range,
                                          min_df=self.min_df)),
        ]

        # 3. reduce the dimensionality (optional)
        if self.reduction == "svd":
            # SVD gives negative values, which MultinomialNB does not accept
            if isinstance(classifier, MultinomialNB):
                raise ValueError("MultinomialNB cannot be used with SVD (negative values)")
            steps.append(("reduce", TruncatedSVD(n_components=self.n_components,
                                                 random_state=42)))
        elif self.reduction == "chi2":
            steps.append(("reduce", SelectKBest(chi2, k=self.n_components)))
        elif self.reduction is not None:
            raise ValueError(f"Unknown reduction: {self.reduction}")

        # 4. classifier
        steps.append(("classifier", classifier))

        return Pipeline(steps, memory=self.memory)

    def fit(self, X, y):
        """
        Train the pipeline.

        Parameters:
        - X: list of reviews (PoS tagged or text).
        - y: list of labels.
        """
        self.pipeline_ = self._build_pipeline()

        fit_params = {}
        if self.balanced:
            # weight of each review = inverse of the size of its class
            fit_params["classifier__sample_weight"] = compute_sample_weight("balanced", y)

        self.pipeline_.fit(X, y, **fit_params)
        self.classes_ = self.pipeline_.classes_
        return self

    def predict(self, X):
        """Predict the label of each review."""
        return self.pipeline_.predict(X)

    def predict_proba(self, X):
        """Probability of each class (only if the classifier supports it)."""
        return self.pipeline_.predict_proba(X)

    # score() comes from ClassifierMixin (accuracy)