# -*- coding: utf-8 -*-
"""
Visualization Functions

Thread-safe plotting for feature ranks and class distributions.
"""

import os
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_feature_ranks(
    method_name: str,
    ranks: list,
    figures_dir: str,
) -> None:
    """Visualize feature ranking as a bar chart (thread-safe Agg backend)."""
    os.makedirs(figures_dir, exist_ok=True)
    fig = Figure(figsize=(10, 6), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_title(method_name)
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Ranking / Score")
    clean_ranks = [0.0 if pd.isna(v) else float(v) for v in ranks]
    ax.bar(range(len(clean_ranks)), clean_ranks, color="#2563eb")
    fig.tight_layout()
    safe_name = method_name.replace("/", "_").replace(":", "_")
    fig.savefig(os.path.join(figures_dir, f"{safe_name}.png"))


def plot_class_distribution(
    df: pd.DataFrame,
    dataset_name: str,
    target_column: str = 'Branch',
    save_path: str = None,
) -> None:
    """Visualize class distribution in the dataset."""
    class_distribution = df[target_column].value_counts()
    fig = Figure(figsize=(8, 6), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    class_distribution.plot(kind='bar', color='skyblue', ax=ax)
    ax.set_title(f'Class Distribution of {dataset_name}')
    ax.set_xlabel('Classes')
    ax.set_ylabel('Count')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
