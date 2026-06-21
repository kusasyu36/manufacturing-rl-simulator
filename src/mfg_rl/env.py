"""①RLの舞台 — 在庫管理シミュレーション環境（発注の最適化）。

■ 何の問題？（たとえ話）
  あなたは工場/お店の在庫担当。商品を「いつ・いくつ」発注するか毎期決める。
    - 多く持ちすぎると … 倉庫代(在庫保持費 h)がかさむ。
    - 少なすぎて品切れ … お客を逃す(機会損失＝欠品ペナルティ p)。
    - 発注するたびに    … 段取り費/手数料(固定発注コスト K)がかかる ← これが肝！
  K があるので「毎期チマチマ発注」は手数料で損。かといって溜め込むと倉庫代で損。
  この綱引きの最適点＝『まとめてドカッと発注し、減ってきたらまた発注』((s,S)発注)。

■ RLの登場人物
  - 状態(state)  : 手元在庫 on_hand（これだけで次の判断ができる＝マルコフ性）
  - 行動(action) : 今いくつ発注するか（0〜max_order）。発注は即届く(即時補充)。
  - 報酬(reward) : マイナスのコスト（発注費＋保持費＋欠品費）。コスト小＝報酬大。
  - エピソード    : 52期(1年・週次)の営業

■ 現実の要素
  - 需要はランダム（ポアソン分布）。たまに需要が急増(セール/流行)する。
  - 固定発注コスト K があるので、賢い発注は『まとめ発注』になる。

※ 本実装は「即時補充」の古典形(状態＝手元在庫の1次元)。リードタイム(発注の遅れ)を
  入れると状態が増えて難しくなる(発展課題)。まずは王道の形でRLの本質を掴む。

実行（固定ルールでランダムに動かして動作確認）:
    python -m mfg_rl.env
"""

from __future__ import annotations

import numpy as np

from .common import new_rng


class InventoryEnv:
    """発注を最適化する在庫管理環境（Gym 風 API）。状態＝手元在庫。

    使い方:
        env = InventoryEnv()
        obs = env.reset()
        obs, reward, done, info = env.step(order_qty)
    """

    def __init__(self, demand_mean: float = 8.0,
                 holding_cost: float = 1.0, stockout_penalty: float = 8.0,
                 order_fixed_cost: float = 40.0, order_unit_cost: float = 1.0,
                 max_order: int = 25, capacity: int = 50, horizon: int = 52,
                 surge_prob: float = 0.08, surge_mult: float = 2.0,
                 seed: int = 0) -> None:
        self.demand_mean = demand_mean      # 平均需要（1期あたり）
        self.h = holding_cost               # 在庫1個を1期持つ費用
        self.p = stockout_penalty           # 品切れ1個あたりの機会損失
        self.K = order_fixed_cost           # 1回発注するごとの固定費（ここが肝）
        self.c = order_unit_cost            # 発注1個あたりの費用
        self.max_order = max_order          # 1回に発注できる上限
        self.capacity = capacity            # 倉庫の上限（在庫の最大量）
        self.horizon = horizon              # 1エピソードの期数
        self.surge_prob = surge_prob        # 需要が急増する確率
        self.surge_mult = surge_mult        # 急増時の需要の倍率
        self.rng = new_rng(seed)

        self.n_actions = max_order + 1       # 行動 = 0,1,...,max_order
        self.obs_dim = 1                     # 観測 = [手元在庫]

        self.on_hand = 0
        self.t = 0

    def _get_obs(self) -> np.ndarray:
        return np.array([self.on_hand], dtype=np.float32)

    # ── Gym 風 API ───────────────────────────────────────────
    def reset(self) -> np.ndarray:
        """新しい1年の始まり。手元在庫は平均需要ぶんから開始。"""
        self.on_hand = int(round(self.demand_mean))
        self.t = 0
        return self._get_obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """1期ぶん進める: 発注(即入荷) → 需要 → 出荷 → コスト計算。

        ■ コストの内訳（reward は -コスト）
          発注費 : 発注したら K（固定）＋ c×個数
          欠品費 : 品切れ1個ごとに p（売り逃し）
          保持費 : 期末に残った在庫1個ごとに h（倉庫代）
        """
        self.t += 1
        order = int(np.clip(action, 0, self.max_order))

        # 1) 発注（即入荷）。倉庫上限 capacity を超えては積めない。
        inv = min(self.on_hand + order, self.capacity)
        order_cost = (self.K + self.c * order) if order > 0 else 0.0

        # 2) 需要発生（ポアソン）。たまに急増する。
        lam = self.demand_mean * (self.surge_mult if self.rng.random() < self.surge_prob else 1.0)
        demand = int(self.rng.poisson(lam))

        # 3) 出荷: 在庫の範囲で売る。売り逃した分が欠品。
        sales = min(inv, demand)
        unmet = demand - sales
        self.on_hand = inv - sales

        # 4) コスト集計 → 報酬（マイナスのコスト）。
        holding = self.h * self.on_hand
        stockout = self.p * unmet
        cost = order_cost + holding + stockout
        reward = -cost

        done = self.t >= self.horizon
        info = {"demand": demand, "sales": sales, "unmet": unmet,
                "on_hand": self.on_hand, "order": order, "cost": cost}
        return self._get_obs(), float(reward), done, info


def run_episode(env: InventoryEnv, policy, seed: int | None = None) -> dict:
    """方策(policy)で1エピソード動かし、合計コストや充足率などを集計する。

    policy: env を受け取り「発注量」を返す関数。
    """
    if seed is not None:
        env.rng = new_rng(seed)
    env.reset()
    total_cost = 0.0
    total_demand = 0
    total_unmet = 0
    n_orders = 0
    done = False
    while not done:
        action = policy(env)
        _, _, done, info = env.step(action)
        total_cost += info["cost"]
        total_demand += info["demand"]
        total_unmet += info["unmet"]
        n_orders += int(info["order"] > 0)
    fill_rate = 1.0 - (total_unmet / total_demand) if total_demand else 1.0
    return {"total_cost": total_cost, "fill_rate": fill_rate,
            "n_orders": n_orders, "total_unmet": total_unmet}


def main() -> None:
    """素朴ルール（毎期 平均需要ぶんを発注。在庫を見ない）で1年回してみる。"""
    env = InventoryEnv(seed=0)

    def naive_policy(e: InventoryEnv) -> int:
        return int(round(e.demand_mean))

    res = run_episode(env, naive_policy, seed=0)
    print(f"観測次元={env.obs_dim} 行動数={env.n_actions} 固定発注費K={env.K}")
    print(f"素朴ルール(毎期一定発注)の1年: 合計コスト={res['total_cost']:.1f} / "
          f"充足率={res['fill_rate']*100:.1f}% / 発注回数={res['n_orders']}")


if __name__ == "__main__":
    main()
