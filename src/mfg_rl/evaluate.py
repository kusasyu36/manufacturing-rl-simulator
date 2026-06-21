"""評価 — 学習済みQ表を読み、初見条件でベースラインと比べてKPIを出す。

KPIの意味（製造/在庫の現場で見る指標）:
  - 平均年間コスト : 低いほど良い（発注費＋在庫保持費＋欠品損失の合計）
  - 充足率(fill)   : 需要のうち在庫でまかなえた割合。高いほど機会損失が少ない。
  - 発注回数       : 年に何回発注したか。固定費がかかるので少ないほど段取りが楽。

実行:
    python -m mfg_rl.evaluate   （先に train でQ表を作っておくこと）
"""

from __future__ import annotations

import numpy as np

from .agent import QLearningAgent
from .baseline import evaluate_policy, naive_constant_policy, order_up_to_policy
from .common import FIGURE_DIR, ensure_dirs, setup_japanese_font
from .env import InventoryEnv
from .train import Q_PATH, train


def load_agent(env: InventoryEnv) -> QLearningAgent:
    """保存済みQ表を読み込む。無ければその場で学習する。"""
    agent = QLearningAgent(env, seed=0)
    if Q_PATH.exists():
        agent.Q = np.load(Q_PATH)
        print(f"学習済みQ表を読み込み: {Q_PATH}")
    else:
        print("Q表が無いので学習します…")
        agent = train(plot=False)["agent"]
    return agent


def plot_trajectory(env: InventoryEnv, agent: QLearningAgent, seed: int = 2024) -> None:
    """RLの1年の在庫推移を描く（いつ・どれだけ発注しているか一目で）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_japanese_font()
    policy = agent.greedy_policy()
    env.rng = np.random.default_rng(seed)
    env.reset()
    on_hands, orders = [env.on_hand], [0]
    done = False
    while not done:
        a = policy(env)
        _, _, done, info = env.step(a)
        on_hands.append(info["on_hand"])
        orders.append(info["order"])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(on_hands, marker="o", ms=3, label="手元在庫", color="#4f8cff")
    ax.bar(range(len(orders)), orders, alpha=0.4, label="発注量", color="#39d98a")
    ax.set_title("RL方策の1年（減ってきたらまとめて発注＝(s,S)的なふるまい）")
    ax.set_xlabel("期(週)")
    ax.set_ylabel("数量")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "03_rl_trajectory.png", dpi=120)
    plt.close()
    print(f"在庫推移を保存: {FIGURE_DIR / '03_rl_trajectory.png'}")


def run_evaluate() -> dict:
    ensure_dirs()
    env = InventoryEnv(seed=0)
    agent = load_agent(env)

    S = int(env.demand_mean * 3)
    rl = evaluate_policy(env, agent.greedy_policy())
    naive = evaluate_policy(env, naive_constant_policy(env))
    ou = evaluate_policy(env, order_up_to_policy(S))

    print("\n=== 評価（初見300エピソードの平均）===")
    print(f"{'方策':<20}{'年間コスト':>10}{'充足率':>9}{'発注回数':>9}")
    for nm, r in [("素朴一定発注", naive), (f"order-up-to(S={S})", ou), ("RL(Q学習)", rl)]:
        print(f"{nm:<20}{r['mean_cost']:>10.1f}{r['mean_fill_rate']*100:>8.1f}%{r['mean_orders']:>9.1f}")
    gain_n = (naive["mean_cost"] - rl["mean_cost"]) / naive["mean_cost"] * 100
    gain_o = (ou["mean_cost"] - rl["mean_cost"]) / ou["mean_cost"] * 100
    print(f"\nRL改善: 素朴ルール比 {gain_n:.1f}% / order-up-to比 {gain_o:.1f}%（コスト削減）")

    plot_trajectory(env, agent)
    return {"rl": rl, "naive": naive, "ou": ou}


def main() -> None:
    run_evaluate()


if __name__ == "__main__":
    main()
