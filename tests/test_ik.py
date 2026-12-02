from __future__ import annotations

import numpy as np

from pickplace.controller import min_jerk, slerp_rotation
from pickplace.ik import DifferentialIK, orientation_error, top_down_rotation
from pickplace.scene import HOME_QPOS


def test_ik_converges_to_reachable_top_down_targets(model, handles):
    ik = DifferentialIK(model, handles)
    rng = np.random.default_rng(0)
    for _ in range(40):
        target = np.array([rng.uniform(0.3, 0.65), rng.uniform(-0.35, 0.3), rng.uniform(0.02, 0.35)])
        rot = top_down_rotation(rng.uniform(-np.pi / 4, np.pi / 4))
        result = ik.solve(target, rot, HOME_QPOS)
        assert result.converged(pos_tol=1e-3, rot_tol=1e-2), (target, result)
        assert np.all(result.qpos >= ik.lower - 1e-9) and np.all(result.qpos <= ik.upper + 1e-9)
        pos, r = ik.forward(result.qpos)
        assert np.linalg.norm(pos - target) < 1e-3


def test_ik_recovers_pose_of_random_configuration(model, handles):
    """FK of a random in-limit configuration is reachable by construction."""
    ik = DifferentialIK(model, handles)
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = np.clip(HOME_QPOS + rng.normal(0.0, 0.3, 7), ik.lower, ik.upper)
        pos, rot = ik.forward(q)
        result = ik.solve(pos, rot, HOME_QPOS, max_iters=300)
        assert result.converged(), result


def test_ik_respects_joint_limits_for_unreachable_target(model, handles):
    ik = DifferentialIK(model, handles)
    result = ik.solve(np.array([2.0, 0.0, 0.3]), top_down_rotation(0.0), HOME_QPOS)
    assert not result.converged()
    assert np.all(result.qpos >= ik.lower) and np.all(result.qpos <= ik.upper)


def test_min_jerk_profile_boundaries():
    assert min_jerk(0.0) == 0.0 and min_jerk(1.0) == 1.0
    assert abs(min_jerk(0.5) - 0.5) < 1e-12
    eps = 1e-4  # zero velocity at both ends
    assert min_jerk(eps) / eps < 1e-6 and (1.0 - min_jerk(1.0 - eps)) / eps < 1e-6


def test_slerp_endpoints_and_midpoint():
    r0, r1 = top_down_rotation(0.0), top_down_rotation(0.6)
    assert np.allclose(slerp_rotation(r0, r1, 0.0), r0, atol=1e-9)
    assert np.allclose(slerp_rotation(r0, r1, 1.0), r1, atol=1e-9)
    assert np.allclose(slerp_rotation(r0, r1, 0.5), top_down_rotation(0.3), atol=1e-9)
    assert np.isclose(np.linalg.norm(orientation_error(r1, r0)), 0.6)
