"""agent（Q学習）のテスト。学習で賢くなり、ベースラインに勝つことを確認。"""

from __future__ import annotations

import numpy as np

from mfg_rl.agent import QLearningAgent
from mfg_rl.baseline import evaluate_policy, naive_constant_policy, order_up_to_policy
from mfg_rl.env import InventoryEnv


def test_state_in_range():
    env = InventoryEnv(seed=0)
    env.reset()
    agent = QLearningAgent(env, seed=0)
    assert 0 <= agent._state() <= env.capacity


def test_learning_improves_and_beats_baselines():
    """学習後のRLが、素朴ルール・order-up-to の両方よりコストが低い。"""
    env = InventoryEnv(seed=0)
    agent = QLearningAgent(env, seed=0)
    history = agent.train(episodes=15000)

    # 学習が進むほどコスト(=-報酬)が下がっている（前半 vs 後半の平均）。
    cost = -np.asarray(history)
    assert cost[:2000].mean() > cost[-2000:].mean()

    rl = evaluate_policy(env, agent.greedy_policy(), episodes=200)
    naive = evaluate_policy(env, naive_constant_policy(env), episodes=200)
    ou = evaluate_policy(env, order_up_to_policy(int(env.demand_mean * 3)), episodes=200)

    assert rl["mean_cost"] < naive["mean_cost"]
    assert rl["mean_cost"] < ou["mean_cost"]


def test_rl_batches_orders():
    """RLは毎期発注(52回)より少ない発注回数＝まとめ発注を学ぶ。"""
    env = InventoryEnv(seed=0)
    agent = QLearningAgent(env, seed=0)
    agent.train(episodes=15000)
    rl = evaluate_policy(env, agent.greedy_policy(), episodes=200)
    assert rl["mean_orders"] < 52
