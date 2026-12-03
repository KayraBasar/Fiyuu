# -*- coding: utf-8 -*-
"""
Boruta Feature Selection

Uses Boruta algorithm with Random Forest for feature selection.
Includes NumPy 2.x alias shim for BorutaPy compatibility.
"""

import os
import sys
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# NumPy 2.x uyumluluk yaması (BorutaPy eski np.int / np.float / np.bool referanslarını kullanır)
for _alias, _target in (("int", int), ("float", float), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

from boruta import BorutaPy  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BORUTA_RF_CONFIG, SEED  # noqa: E402


def boruta_select(
    X_normalized: np.ndarray,
    y: np.ndarray,
    columns: list,
    k: int,
    figures_dir: str = None,
    plot_func: Callable = None,
    max_iter: int = 50,
) -> np.ndarray:
    """Select top-k features using Boruta algorithm with Random Forest."""
    rf_model = RandomForestClassifier(**BORUTA_RF_CONFIG)

    boruta_selector = BorutaPy(
        rf_model,
        n_estimators='auto',
        max_iter=max_iter,
        verbose=0,
        random_state=SEED,
    )
    boruta_selector.fit(X_normalized, y)

    boruta_scores = pd.DataFrame(boruta_selector.ranking_)
    boruta_columns = pd.DataFrame(columns)

    feature_scores = pd.concat([boruta_columns, boruta_scores], axis=1)
    feature_scores.columns = ['Boruta_Specs', 'Boruta_Scores']

    best_features = feature_scores.nsmallest(k, 'Boruta_Scores')
    selected_indices = best_features.index.values

    if plot_func is not None and figures_dir is not None:
        plot_func("BorutaKBest (n_largest are selected)", boruta_selector.ranking_, figures_dir)

    return selected_indices
