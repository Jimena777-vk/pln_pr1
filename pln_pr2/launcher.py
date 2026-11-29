from json_corpus_reader import JsonCorpusReader
from corpus_loader import CorpusLoader
from sklearn_pipeline import SentimentClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

import json
import numpy as np

"""
EJERCICIO 5
"""
# Folder where the pipeline caches the normalized texts, so GridSearchCV
# does not lemmatize the same reviews again for every configuration
CACHE_DIR = "cache"


def to_json(obj):
    """
    Convert the objects that json cannot save into basic types:
    numpy arrays -> lists, numpy numbers -> numbers, models -> text.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)   # e.g. LogisticRegression(max_iter=1000)


def save_to_json(results, file_path):
    """Save the results of all the folds as one JSON file."""
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(results, f, default=to_json, ensure_ascii=False, indent=4)


def summarize(cv_results):
    """One row per configuration: parameters and mean/std of each metric."""
    rows = []
    for i, params in enumerate(cv_results["params"]):
        rows.append({
            "params": params,
            "mean_f1_macro": cv_results["mean_test_f1_macro"][i],
            "std_f1_macro": cv_results["std_test_f1_macro"][i],
            "mean_accuracy": cv_results["mean_test_accuracy"][i],
            "rank": cv_results["rank_test_f1_macro"][i],
        })
    return sorted(rows, key=lambda row: row["rank"])


if __name__ == "__main__":
    all_results = []

    corpus_reader = JsonCorpusReader(root='test_data/corpus')
    corpus_loader = CorpusLoader(corpus_reader)

    linear_models = [LogisticRegression(max_iter=1000),
                     SGDClassifier(loss='log_loss', random_state=42)]
    ngrams = [(1, 1), (1, 2)]
    sizes = [100, 300]

    # n_components only matters when there is a reduction, so the
    # configurations without reduction are kept in separate grids
    param_grid = [
        # LogisticRegression and SGDClassifier: no reduction
        {'classifier': linear_models, 'reduction': [None], 'ngram_range': ngrams},
        # LogisticRegression and SGDClassifier: chi2 or SVD
        {'classifier': linear_models, 'reduction': ['chi2', 'svd'],
         'n_components': sizes, 'ngram_range': ngrams},
        # MultinomialNB: no reduction
        {'classifier': [MultinomialNB()], 'reduction': [None], 'ngram_range': ngrams},
        # MultinomialNB: only chi2 (SVD gives negative values)
        {'classifier': [MultinomialNB()], 'reduction': ['chi2'],
         'n_components': sizes, 'ngram_range': ngrams},
    ]

    print('initiating fold iteration')
    for fold_idx, (X_train, X_test, y_train, y_test) in enumerate(corpus_loader):
        classifier = SentimentClassifier(memory=CACHE_DIR)

        grid_search = GridSearchCV(
            estimator=classifier,
            param_grid=param_grid,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            # the corpus is imbalanced: the best model is chosen with the
            # macro F1 (all classes count the same); accuracy is also saved
            scoring={'f1_macro': 'f1_macro', 'accuracy': 'accuracy'},
            refit='f1_macro',
            n_jobs=-1,       # uses 4 CPU cores to check ram usage
            verbose=1
        )

        print('beginning fit')
        grid_search.fit(X_train, y_train)
        y_pred = grid_search.predict(X_test)

        fold_result = {
            "fold": fold_idx + 1,
            "best_params": grid_search.best_params_,
            "best_cv_f1_macro": grid_search.best_score_,
            "test_f1_macro": f1_score(y_test, y_pred, average='macro'),
            "test_accuracy": accuracy_score(y_test, y_pred),
            "configurations": summarize(grid_search.cv_results_),
        }
        all_results.append(fold_result)

        print(f"Fold {fold_idx + 1}: best = {grid_search.best_params_}")
        print(f"  test F1 macro = {fold_result['test_f1_macro']:.3f}, "
              f"test accuracy = {fold_result['test_accuracy']:.3f}")

        # saved after every fold, so nothing is lost if the run stops
        save_to_json(all_results, 'test_results.json')
