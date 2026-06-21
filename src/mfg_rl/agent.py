"""③RLエージェント — Q学習で発注方策を自分で見つける。

■ Q学習とは（たとえ話）
  「この状況で、この行動を取ると、最終的にどれくらい得か」を表にメモしていく学び方。
  この表を Q表(Q-table) と呼ぶ。最初は真っ白。試行錯誤しながら、
    Q[状況, 行動] ← 実際の報酬 ＋ 次の状況での一番良い見込み
  で少しずつメモを更新する。慣れたら、各状況でメモが一番良い行動を選ぶ。

■ 状態の取り方が超重要（RLは状態設計で勝負が決まる）
  この環境では「手元在庫(on_hand)」だけ分かれば次の発注を最適に決められる
  （＝マルコフ性）。だから状態は手元在庫の1次元。状態を増やしすぎると
  状態数が爆発して、同じ試行回数では学びきれなくなる。
  （実際の開発でも、最初に複雑な状態にして学習が回らず、1次元に絞って解決した。）

■ 学習率は「訪問回数」で下げる（ノイズに負けないコツ）
  需要はランダム(ポアソン＋急増)なので、報酬は毎回バラつく。学習率を一定にすると
  Q値がノイズで揺れ続け、良い手と悪い手を見分けられない。そこで
    学習率 = c / (c + その(状態,行動)を試した回数)
  と、試すほど慎重に更新する。これで推定が落ち着き、はっきり最適手が出る。

■ 探索と活用（epsilon-greedy）
  最初は色々試す（探索）。慣れたら良い手を使う（活用）。epsilon を徐々に下げる。

実行（学習して、固定ルールと比べる）:
    python -m mfg_rl.agent
"""

from __future__ import annotations

import numpy as np

from .common import new_rng
from .env import InventoryEnv


class QLearningAgent:
    """状態＝手元在庫(0..capacity)、行動＝発注量 の表形式 Q学習。"""

    def __init__(self, env: InventoryEnv, gamma: float = 0.99,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 lr_const: float = 8.0, seed: int = 0) -> None:
        self.env = env
        self.gamma = gamma          # 割引率（将来をどれだけ重視するか）
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.lr_const = lr_const     # 学習率 = lr_const / (lr_const + 訪問回数)
        self.n_states = env.capacity + 1   # 手元在庫 0..capacity
        self.n_actions = env.n_actions
        # Q表(状態×行動)と、各(状態,行動)を何回試したかの回数表。
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.N = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.rng = new_rng(seed)

    def _state(self) -> int:
        """手元在庫を状態番号に（範囲外は端に丸める）。"""
        return int(np.clip(self.env.on_hand, 0, self.n_states - 1))

    def act(self, state: int, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))  # 探索
        return int(np.argmax(self.Q[state]))               # 活用

    def train(self, episodes: int = 40000) -> list[float]:
        """多数のエピソードでQ表を育てる。各エピソードの合計報酬を返す。"""
        history = []
        for ep in range(episodes):
            # epsilon を 1.0 → 0.05 へ直線的に下げる（だんだん活用重視）。
            frac = ep / max(1, episodes - 1)
            eps = self.eps_start + (self.eps_end - self.eps_start) * frac

            self.env.reset()
            state = self._state()
            done = False
            ep_reward = 0.0
            while not done:
                action = self.act(state, eps)
                _, reward, done, _ = self.env.step(action)
                next_state = self._state()
                best_next = 0.0 if done else np.max(self.Q[next_state])
                td_target = reward + self.gamma * best_next
                # 訪問回数ベースの学習率（試すほど慎重に）。
                self.N[state, action] += 1
                alpha = self.lr_const / (self.lr_const + self.N[state, action])
                self.Q[state, action] += alpha * (td_target - self.Q[state, action])
                state = next_state
                ep_reward += reward
            history.append(ep_reward)
        return history

    def greedy_policy(self):
        """学習後の方策（各状態でQが最大の発注量）を関数で返す。"""
        def policy(env: InventoryEnv) -> int:
            s = int(np.clip(env.on_hand, 0, self.n_states - 1))
            return int(np.argmax(self.Q[s]))
        return policy

    def order_table(self) -> list[int]:
        """各 手元在庫 に対して学習した発注量の一覧（(s,S)っぽさの確認用）。"""
        return [int(np.argmax(self.Q[s])) for s in range(self.n_states)]


def main() -> None:
    from .baseline import evaluate_policy, naive_constant_policy, order_up_to_policy

    env = InventoryEnv(seed=0)
    agent = QLearningAgent(env, seed=0)
    print("Q学習 中…（4万エピソード）")
    agent.train(episodes=40000)

    rl = evaluate_policy(env, agent.greedy_policy())
    naive = evaluate_policy(env, naive_constant_policy(env))
    S = int(env.demand_mean * 3)
    ou = evaluate_policy(env, order_up_to_policy(S))

    print("\n=== 平均成績（初見300エピソード）===")
    for nm, r in [("素朴一定発注", naive), (f"order-up-to(S={S})", ou), ("RL(Q学習)", rl)]:
        print(f"  {nm:<18} 平均コスト {r['mean_cost']:7.1f} / "
              f"充足率 {r['mean_fill_rate']*100:4.1f}% / 発注回数 {r['mean_orders']:.1f}")
    gain = (naive["mean_cost"] - rl["mean_cost"]) / naive["mean_cost"] * 100
    print(f"→ RL は素朴ルールよりコスト {gain:.1f}% 改善（発注をまとめて固定費を節約）")
    print(f"  発注表(手元0,5,…,50→発注量): {agent.order_table()[0:51:5]}")


if __name__ == "__main__":
    main()
