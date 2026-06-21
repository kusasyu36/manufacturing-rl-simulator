"""②固定ルールのベースライン方策（人が決めた発注ルール）。

RL が「これより賢くなれるか」を測るための比較相手。現場でよく使う発注ルール。

■ 素朴な一定発注（naive）
  在庫を見ず、毎期「平均需要ぶん」だけ発注する。一番素朴で、現場でもありがち。
  → 在庫の増減に対応できず、固定発注コストも毎期払うので割高になりやすい。

■ order-up-to（補充点まで毎期発注）
  毎期、在庫を目標水準 S まで戻すように発注する。
  → 品切れは減るが、毎期発注するので固定費 K を払い続けて割高。

RL の狙いは『減ってきたらまとめて発注((s,S)的)』を自分で見つけ、固定費を節約すること。
"""

from __future__ import annotations

from .env import InventoryEnv, run_episode


def naive_constant_policy(env: InventoryEnv):
    """毎期、平均需要ぶんを発注する素朴ルール（在庫を見ない）。"""
    qty = int(round(env.demand_mean))

    def policy(e: InventoryEnv) -> int:
        return min(qty, e.max_order)
    return policy


def order_up_to_policy(S: int):
    """毎期、手元在庫を S まで戻す方策を作って返す。"""
    def policy(env: InventoryEnv) -> int:
        need = S - env.on_hand
        return max(0, min(need, env.max_order))
    return policy


def s_S_policy(s: int, S: int):
    """手元在庫が s 未満のときだけ S まで発注する（まとめ発注）。"""
    def policy(env: InventoryEnv) -> int:
        if env.on_hand < s:
            return max(0, min(S - env.on_hand, env.max_order))
        return 0
    return policy


def evaluate_policy(env: InventoryEnv, policy, episodes: int = 300,
                    seed0: int = 1000) -> dict:
    """方策を多数の初見エピソードで評価し、平均コストなどを返す。"""
    costs, fills, orders = [], [], []
    for i in range(episodes):
        res = run_episode(env, policy, seed=seed0 + i)
        costs.append(res["total_cost"])
        fills.append(res["fill_rate"])
        orders.append(res["n_orders"])
    n = len(costs)
    return {
        "mean_cost": sum(costs) / n,
        "mean_fill_rate": sum(fills) / n,
        "mean_orders": sum(orders) / n,
    }


def main() -> None:
    env = InventoryEnv(seed=0)
    S = int(env.demand_mean * 3)
    naive = evaluate_policy(env, naive_constant_policy(env))
    up = evaluate_policy(env, order_up_to_policy(S))

    print("=== 固定ルール・ベースラインの成績（初見300エピソードの平均）===")
    print(f"素朴一定発注           : 平均コスト {naive['mean_cost']:7.1f} / "
          f"充足率 {naive['mean_fill_rate']*100:4.1f}% / 発注回数 {naive['mean_orders']:.1f}")
    print(f"order-up-to(S={S})      : 平均コスト {up['mean_cost']:7.1f} / "
          f"充足率 {up['mean_fill_rate']*100:4.1f}% / 発注回数 {up['mean_orders']:.1f}")


if __name__ == "__main__":
    main()
