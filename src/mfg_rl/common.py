"""共通の道具箱（出力先・乱数・グラフの日本語設定）。

どのファイルからも使う「土台」をここにまとめる。Week2〜4のプロジェクトと同じ作法。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# プロジェクトのルート（このファイルから2つ上が src、その1つ上がルート）。
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

SEED = 42  # 再現性のための共通の乱数の種


def ensure_dirs() -> None:
    """出力フォルダを作る（無ければ作る・あっても何も壊さない＝冪等）。"""
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)


def new_rng(seed: int = SEED) -> np.random.Generator:
    """毎回同じ結果になるよう、種を指定した乱数生成器を返す。"""
    return np.random.default_rng(seed)


def setup_japanese_font() -> None:
    """グラフの日本語が「□□□」(豆腐)に化けないよう、日本語フォントを設定する。

    Mac に入っていそうなフォントを順に探す。見つからなければ英数字だけは出る。
    """
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "YuGothic",
                  "Yu Gothic", "AppleGothic", "Noto Sans CJK JP"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False  # マイナス記号の化け防止
