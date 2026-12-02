"""Shared fixtures: compiling the model once per test session keeps the suite fast."""

from __future__ import annotations

import mujoco
import pytest

from pickplace.scene import SceneHandles, load_model


@pytest.fixture(scope="session")
def model() -> mujoco.MjModel:
    return load_model()


@pytest.fixture(scope="session")
def handles(model: mujoco.MjModel) -> SceneHandles:
    return SceneHandles.from_model(model)
