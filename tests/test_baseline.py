"""baseline（固定ルール方策）のテスト。"""

from __future__ import annotations

from mfg_rl.env import InventoryEnv
from mfg_rl.baseline import (evaluate_policy, naive_constant_policy,
                             order_up_to_policy, s_S_policy)


def test_naive_constant():
    env = InventoryEnv(seed=0)
    pol = naive_constant_policy(env)
    assert pol(env) == round(env.demand_mean)


def test_order_up_to_targets_S():
    """order-up-to は手元在庫を S に近づける量を発注する。"""
    env = InventoryEnv(seed=0)
    env.reset()
    env.on_hand = 5
    pol = order_up_to_policy(20)
    assert pol(env) == min(20 - 5, env.max_order)
    env.on_hand = 25  # すでに S 超えなら発注しない
    assert pol(env) == 0


def test_s_S_only_orders_below_s():
    env = InventoryEnv(seed=0)
    env.reset()
    pol = s_S_policy(s=10, S=30)
    env.on_hand = 12  # s 以上 → 発注しない
    assert pol(env) == 0
    env.on_hand = 8   # s 未満 → 発注する
    assert pol(env) > 0


def test_evaluate_keys():
    env = InventoryEnv(seed=0)
    r = evaluate_policy(env, naive_constant_policy(env), episodes=20)
    assert {"mean_cost", "mean_fill_rate", "mean_orders"} <= set(r)
    assert r["mean_cost"] > 0
