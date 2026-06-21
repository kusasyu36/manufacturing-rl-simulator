"""学習の実行 — Q学習を回し、学習曲線とベースライン比較を図に保存する。

実行:
    python -m mfg_rl.train
出力:
    outputs/q_table.npy            … 学習したQ表（evaluate / 再利用で読む）
    outputs/figures/01_learning_curve.png … 学習が進むほどコストが下がる様子
    outputs/figures/02_baseline_vs_rl.png … 固定ルール vs RL のKPI比較
"""

from __future__ import annotations

import numpy as np

from .agent import QLearningAgent
from .baseline import evaluate_policy, naive_constant_policy, order_up_to_policy
from .common import OUTPUT_DIR, ensure_dirs, setup_japanese_font
from .env import InventoryEnv

Q_PATH = OUTPUT_DIR / "q_table.npy"


def _moving_average(x, w: int = 200):
    """学習曲線をなめらかにする移動平均（ギザギザを均して傾向を見る）。"""
    if len(x) < w:
        return np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0))
    return (c[w:] - c[:-w]) / w


def train(episodes: int = 40000, seed: int = 0, plot: bool = True, save: bool = True) -> dict:
    ensure_dirs()
    env = InventoryEnv(seed=seed)
    agent = QLearningAgent(env, seed=seed)
    print(f"Q学習 中…（{episodes}エピソード）")
    history = agent.train(episodes=episodes)  # 各エピソードの合計報酬(=-コスト)

    # 評価（初見エピソードでの平均）。
    S = int(env.demand_mean * 3)
    rl = evaluate_policy(env, agent.greedy_policy())
    naive = evaluate_policy(env, naive_constant_policy(env))
    ou = evaluate_policy(env, order_up_to_policy(S))

    print("\n=== 平均成績（初見300エピソード）===")
    rows = [("素朴一定発注", naive), (f"order-up-to(S={S})", ou), ("RL(Q学習)", rl)]
    for nm, r in rows:
        print(f"  {nm:<18} 平均コスト {r['mean_cost']:7.1f} / "
              f"充足率 {r['mean_fill_rate']*100:4.1f}% / 発注回数 {r['mean_orders']:.1f}")
    gain = (naive["mean_cost"] - rl["mean_cost"]) / naive["mean_cost"] * 100
    print(f"→ RL は素朴ルールよりコスト {gain:.1f}% 改善")

    if save:
        np.save(Q_PATH, agent.Q)
        print(f"Q表を保存: {Q_PATH}")
    if plot:
        _plot_learning(history)
        _plot_comparison(naive, ou, rl, S)

    return {"history": history, "rl": rl, "naive": naive, "ou": ou, "agent": agent}


def _plot_learning(history) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .common import FIGURE_DIR
    setup_japanese_font()
    # 報酬は -コスト なので、見やすいよう「年間コスト」に直す。
    cost_hist = -np.asarray(history, dtype=float)
    smooth = _moving_average(cost_hist, 200)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(cost_hist, color="#cbd5e1", lw=0.6, label="各エピソードのコスト")
    ax.plot(range(len(smooth)), smooth, color="#4f8cff", lw=2, label="移動平均(200)")
    ax.set_title("RL 学習カーブ（学習が進むほど年間コストが下がる）")
    ax.set_xlabel("エピソード")
    ax.set_ylabel("年間 合計コスト")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_learning_curve.png", dpi=120)
    plt.close()
    print(f"学習カーブを保存: {FIGURE_DIR / '01_learning_curve.png'}")


def _plot_comparison(naive, ou, rl, S) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .common import FIGURE_DIR
    setup_japanese_font()
    names = ["素朴\n一定発注", f"order-up-to\n(S={S})", "RL\n(Q学習)"]
    costs = [naive["mean_cost"], ou["mean_cost"], rl["mean_cost"]]
    orders = [naive["mean_orders"], ou["mean_orders"], rl["mean_orders"]]
    colors = ["#9ca3af", "#9ca3af", "#39d98a"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(names, costs, color=colors)
    axes[0].set_title("平均 年間コスト（低いほど良い）")
    axes[0].set_ylabel("コスト")
    for i, v in enumerate(costs):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom")

    axes[1].bar(names, orders, color=colors)
    axes[1].set_title("平均 発注回数（RLはまとめ発注で少ない）")
    axes[1].set_ylabel("発注回数 / 年")
    for i, v in enumerate(orders):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_baseline_vs_rl.png", dpi=120)
    plt.close()
    print(f"比較図を保存: {FIGURE_DIR / '02_baseline_vs_rl.png'}")


def main() -> None:
    train()


if __name__ == "__main__":
    main()
