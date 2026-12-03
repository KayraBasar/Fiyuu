# -*- coding: utf-8 -*-
"""
Classifier Factory

Creates and configures all classifier models including sklearn and deep learning (SCM_DL).
Supports dynamic `output_dim` for arbitrary number of classes (e.g. 10+ whistle commands).
"""

import os
import sys
from typing import Any, List, Tuple

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))
from SCM_DL_BaseModel import SCM_DL_Base, ShallowDL  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RFE_CLASSIFIERS, SCM_DL_CONFIG, SHALLOW_DL_CONFIG  # noqa: E402


def get_sklearn_classifiers() -> List[Tuple[Any, str]]:
    """Create fresh sklearn classifiers (RFC, ETC, SVC with probability, DTC)."""
    svc_cfg = dict(RFE_CLASSIFIERS['SVC'])
    svc_cfg.setdefault('probability', True)
    classifiers = [
        (RandomForestClassifier(**RFE_CLASSIFIERS['RFC']), 'RFC'),
        (ExtraTreesClassifier(**RFE_CLASSIFIERS['ETC']), 'ETC'),
        (SVC(**svc_cfg), 'SVC'),
        (DecisionTreeClassifier(**RFE_CLASSIFIERS['DTC']), 'DTC'),
    ]
    return classifiers


def create_scm_dl_model(
    input_dim: int,
    output_dim: int = None,
    epochs: int = None,
    batch_size: int = None,
    verbose: int = 0,
    show_summary: bool = False,
) -> SCM_DL_Base:
    """Create and build the SCM_DL_Base model with dynamic class count."""
    out_classes = int(output_dim or SCM_DL_CONFIG['output_dim'])
    ep = int(epochs or SCM_DL_CONFIG['epochs'])
    bs = int(batch_size or SCM_DL_CONFIG['batch_size'])

    model = SCM_DL_Base(
        layer_units=SCM_DL_CONFIG['layer_units'],
        activations=SCM_DL_CONFIG['activations'],
        input_dim=input_dim,
        output_dim=out_classes,
        Optmzr=SCM_DL_CONFIG['optimizer'],
        Lossf=SCM_DL_CONFIG['loss'],
        epochs=ep,
        batch_size=bs,
        validation_split=SCM_DL_CONFIG['validation_split'],
        learning_rate=SCM_DL_CONFIG['learning_rate'],
        deepname='SCM_DL_Base',
        verbose=verbose,
    )
    model.build_model()
    model.compile_model(model.Optmzr, model.learning_rate, model.Lossf)
    if show_summary:
        model.summary()
    return model


def create_shallow_dl_model(
    input_dim: int,
    output_dim: int = None,
    epochs: int = None,
    verbose: int = 0,
) -> ShallowDL:
    """Create and build the ShallowDL model."""
    out_classes = int(output_dim or SHALLOW_DL_CONFIG['output_dim'])
    ep = int(epochs or SHALLOW_DL_CONFIG['epochs'])
    model = ShallowDL(
        layer_units=SHALLOW_DL_CONFIG['layer_units'],
        activations=SHALLOW_DL_CONFIG['activations'],
        input_dim=input_dim,
        output_dim=out_classes,
        Optmzr=SHALLOW_DL_CONFIG['optimizer'],
        Lossf=SHALLOW_DL_CONFIG['loss'],
        epochs=ep,
        batch_size=SHALLOW_DL_CONFIG['batch_size'],
        validation_split=SHALLOW_DL_CONFIG['validation_split'],
        learning_rate=SHALLOW_DL_CONFIG['learning_rate'],
        deepname='ShallowDL',
        verbose=verbose,
    )
    model.build_model()
    model.compile_model(model.Optmzr, model.learning_rate, model.Lossf)
    return model


def get_all_classifiers(input_dim: int, output_dim: int = None) -> List[Tuple[Any, str]]:
    """Get all classifiers including sklearn and SCM_DL."""
    classifiers = get_sklearn_classifiers()
    classifiers.append((create_scm_dl_model(input_dim, output_dim=output_dim), 'SCM_DL'))
    return classifiers
