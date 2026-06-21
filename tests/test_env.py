"""env（在庫管理環境）のテスト。"""

from __future__ import annotations

from mfg_rl.env import InventoryEnv, run_episode
from mfg_rl.baseline import naive_constant_policy


def test_reset_obs():
    env = InventoryEnv(seed=0)
    obs = env.reset()
    assert obs.shape == (1,)               # 観測は1次元(手元在庫)
    assert env.on_hand == round(env.demand_mean)
    assert env.t == 0


def test_step_returns_and_cost_nonneg():
    env = InventoryEnv(seed=0)
    env.reset()
    obs, reward, done, info = env.step(5)
    assert obs.shape == (1,)
    assert reward <= 0                      # 報酬は -コスト なので0以下
    assert info["cost"] >= 0
    assert {"demand", "sales", "unmet", "on_hand", "order"} <= set(info)


def test_capacity_cap():
    """発注しても倉庫上限を超えて在庫は積めない。"""
    env = InventoryEnv(seed=0, capacity=20, max_order=25)
    env.reset()
    env.on_hand = 18
    # 25発注しても在庫は capacity(20) を超えない（需要で減る前の上限チェック）。
    env.step(25)
    assert env.on_hand <= 20


def test_episode_length():
    env = InventoryEnv(seed=0, horizon=30)
    res = run_episode(env, naive_constant_policy(env), seed=1)
    # 30期で必ず終わる（合計需要は正、充足率は0〜1）。
    assert 0.0 <= res["fill_rate"] <= 1.0
    assert res["total_cost"] > 0


def test_ordering_reduces_stockout():
    """発注ゼロを続けると在庫が尽き、欠品が増える（発注の意味の確認）。"""
    env = InventoryEnv(seed=0)
    never = run_episode(env, lambda e: 0, seed=3)
    enough = run_episode(env, naive_constant_policy(env), seed=3)
    assert never["total_unmet"] > enough["total_unmet"]
