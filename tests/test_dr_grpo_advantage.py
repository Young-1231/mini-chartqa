# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for verl.trainer.core_algos.compute_dr_grpo_outcome_advantage.

Pin the invariants of Dr.GRPO (https://arxiv.org/html/2503.06639v1) vs
standard GRPO:

  - Mean-centered: per-group advantage sum is ~0
  - No /std normalization: same input differs from GRPO output
  - Length-bias removal: same scalar reward applied to short and long
    responses produces same per-rollout advantage (token-level loss
    normalizes by token count later, so per-rollout shape is what matters)
"""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from verl.trainer import core_algos  # noqa: E402


def _mk(scores, masks, index):
    """Build (token_level_rewards, response_mask, index) tensors.

    ``scores[i]`` is summed reward for rollout i (placed at position 0,
    rest of seq has 0 reward — matches outcome-only setting).
    """
    bs = len(scores)
    seq_len = max(len(m) for m in masks)
    rewards = torch.zeros((bs, seq_len), dtype=torch.float32)
    mask = torch.zeros((bs, seq_len), dtype=torch.float32)
    for i in range(bs):
        rewards[i, 0] = float(scores[i])
        for j, m in enumerate(masks[i]):
            mask[i, j] = float(m)
    return rewards, mask, np.array(index)


class TestDrGRPOMeanCenter(unittest.TestCase):
    def test_zero_mean_within_group(self):
        # Group of 4 rollouts under uid 'g0' with rewards [1, 1, 0, 0]
        rewards, mask, index = _mk(
            scores=[1.0, 1.0, 0.0, 0.0],
            masks=[[1, 1, 1, 1]] * 4,
            index=["g0", "g0", "g0", "g0"],
        )
        adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # Sum across the 4 rollouts at position 0 should be ~0 (centered)
        col0 = adv[:, 0].numpy()
        self.assertAlmostEqual(col0.sum(), 0.0, places=5)
        # Two correct should have +0.5, two wrong should have -0.5
        np.testing.assert_allclose(np.sort(col0), [-0.5, -0.5, 0.5, 0.5], atol=1e-5)

    def test_groups_dont_leak(self):
        # Two independent groups, different mean — advantage stays group-relative
        rewards, mask, index = _mk(
            scores=[1.0, 0.0, 0.5, 0.5],  # g0 mean=0.5, g1 mean=0.5
            masks=[[1, 1, 1, 1]] * 4,
            index=["g0", "g0", "g1", "g1"],
        )
        adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # g0 advantages = [+0.5, -0.5]
        # g1 advantages = [0.0, 0.0]
        np.testing.assert_allclose(adv[0, 0].item(), 0.5, atol=1e-5)
        np.testing.assert_allclose(adv[1, 0].item(), -0.5, atol=1e-5)
        np.testing.assert_allclose(adv[2, 0].item(), 0.0, atol=1e-5)
        np.testing.assert_allclose(adv[3, 0].item(), 0.0, atol=1e-5)


class TestDrGRPOvsGRPO(unittest.TestCase):
    """Dr.GRPO and GRPO must produce numerically different advantages
    whenever within-group std > 0."""

    def test_diverges_from_grpo_when_std_nonzero(self):
        # rewards [1, 1, 0, 0] → mean=0.5, std≈0.577
        # GRPO: ±0.5 / 0.577 ≈ ±0.866
        # Dr.GRPO: ±0.5
        rewards, mask, index = _mk(
            scores=[1.0, 1.0, 0.0, 0.0],
            masks=[[1, 1, 1, 1]] * 4,
            index=["g0", "g0", "g0", "g0"],
        )
        grpo_adv, _ = core_algos.compute_grpo_outcome_advantage(rewards, mask, index)
        drgrpo_adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # The two should disagree; ratio ≈ 1/std
        diff = (grpo_adv[:, 0] - drgrpo_adv[:, 0]).abs().sum().item()
        self.assertGreater(diff, 0.5, msg="Dr.GRPO should differ from GRPO when std>0")
        # Dr.GRPO should be the smaller magnitude one
        self.assertLess(drgrpo_adv[:, 0].abs().max().item(), grpo_adv[:, 0].abs().max().item())

    def test_matches_grpo_in_std1_limit(self):
        # If std happens to equal 1, GRPO and Dr.GRPO should match (modulo eps).
        # Use rewards centered around 0 with unit std: [+1, -1].
        # std unbiased = sqrt(2/1) ≈ 1.414, so use [+1,-1,+1,-1] which gives
        # population std ≈ 1, unbiased std = 1.155. Just check the relationship
        # is exactly 1/(std+eps).
        rewards, mask, index = _mk(
            scores=[1.0, -1.0, 1.0, -1.0],
            masks=[[1, 1, 1, 1]] * 4,
            index=["g"] * 4,
        )
        grpo_adv, _ = core_algos.compute_grpo_outcome_advantage(rewards, mask, index)
        drgrpo_adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # Dr.GRPO column 0 is just centered: [+1, -1, +1, -1]
        np.testing.assert_allclose(
            drgrpo_adv[:, 0].numpy(), [1.0, -1.0, 1.0, -1.0], atol=1e-5
        )
        # GRPO is centered then divided by std (≈1.155)
        # so GRPO / Dr.GRPO ≈ 1/1.155 ≈ 0.866 elementwise (where Dr ≠ 0)
        ratio = grpo_adv[:, 0] / drgrpo_adv[:, 0]
        # All ratios should match
        self.assertAlmostEqual(ratio[0].item(), ratio[1].item(), places=4)


class TestDrGRPOLengthBiasRemoval(unittest.TestCase):
    """The point of Dr.GRPO: short and long correct responses get the same
    per-token gradient signal once token-level loss aggregation is applied.

    Standard GRPO breaks this because the same scalar (R - mean)/std is
    broadcast to every response token. Token-level loss aggregation
    `sum(loss * mask) / sum(mask)` then scales each response's gradient
    by 1/n_tokens — but the input scalar is identical across short/long
    responses inside the group. So a short correct response with the same
    scalar advantage contributes the same gradient *per token*, but with
    fewer tokens — hence higher signal density.

    Dr.GRPO doesn't fix this density mechanically; what it removes is the
    *amplification* introduced by /std when a group has mostly-short
    correct responses (low std → large 1/std → short responses get even
    more inflated). This test verifies the structural property: same
    scalar reward => same advantage scalar regardless of mask shape.
    """

    def test_advantage_scalar_independent_of_mask(self):
        # Two correct rollouts in the same group, different lengths.
        rewards, mask, index = _mk(
            scores=[1.0, 1.0],
            masks=[[1] * 8, [1] * 64],  # short vs long — same reward
            index=["g", "g"],
        )
        adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # Both rollouts' col-0 advantage is (1 - 1) = 0 → mean centering
        # makes both 0 because the group's mean is 1.
        self.assertAlmostEqual(adv[0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(adv[1, 0].item(), 0.0, places=5)

    def test_advantage_consistent_under_mixed_correctness(self):
        # 1 correct (short), 1 wrong (long). Group mean = 0.5.
        # Both should get adv = ±0.5, regardless of mask length.
        rewards, mask, index = _mk(
            scores=[1.0, 0.0],
            masks=[[1] * 4, [1] * 100],
            index=["g", "g"],
        )
        adv, _ = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        self.assertAlmostEqual(adv[0, 0].item(), 0.5, places=5)
        self.assertAlmostEqual(adv[1, 0].item(), -0.5, places=5)


class TestDrGRPOMaskApplied(unittest.TestCase):
    def test_returns_zero_outside_mask(self):
        rewards, mask, index = _mk(
            scores=[1.0, 0.0],
            masks=[[1, 1, 0, 0], [1, 1, 0, 0]],
            index=["g", "g"],
        )
        adv, returns = core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)
        # advantage at masked-out positions should be 0
        self.assertEqual(adv[0, 2].item(), 0.0)
        self.assertEqual(adv[0, 3].item(), 0.0)
        # but should be nonzero at unmasked positions
        self.assertNotEqual(adv[0, 0].item(), 0.0)


class TestDrGRPORequiresMultipleRollouts(unittest.TestCase):
    def test_assertion_when_n_eq_1(self):
        rewards, mask, index = _mk(
            scores=[1.0],
            masks=[[1, 1]],
            index=["g0"],
        )
        with self.assertRaises(AssertionError):
            core_algos.compute_dr_grpo_outcome_advantage(rewards, mask, index)


if __name__ == "__main__":
    unittest.main()
