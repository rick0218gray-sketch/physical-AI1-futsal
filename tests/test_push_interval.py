"""Cadence of the random pushes in the locomotion training (go2_soccer_loco_train.Go2PushEnv).

Runs the real Go2PushEnv.step() on a scripted base env. torch, rsl_rl and the Genesis-based parents are always replaced
by small stand-ins: only *when* a push happens is checked, so this test needs no torch and also runs in CI.
"""
import importlib.util
import os
import sys
import types

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "locomotion", "go2_soccer_loco_train.py")


class AnyTensor:
    """Accepts the few tensor operations used to build a push; the values do not matter here."""

    def _same(self, *_args):
        return self

    __add__ = __sub__ = __mul__ = __rmul__ = __lt__ = float = _same


class ScriptedCmdEnv:
    """Stands in for Go2CmdEnv: counts steps, resets env 0 at the given steps and records every push."""

    def __init__(self, env0_resets):
        self.num_envs = 2
        self.env0_resets = env0_resets
        self.episode_length_buf = [0, 0]
        self.t = 0
        self.push_steps = []
        self.robot = self

    def step(self, _actions):
        self.t += 1
        self.episode_length_buf = [k + 1 for k in self.episode_length_buf]
        if self.t in self.env0_resets:
            self.episode_length_buf[0] = 0
        return "step result"

    def get_dofs_velocity(self, _dofs):
        return AnyTensor()

    def set_dofs_velocity(self, _vel, _dofs):
        self.push_steps.append(self.t)


@pytest.fixture
def push_env_class(monkeypatch):
    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("torch", rand=lambda *_args, **_kwargs: AnyTensor())
    stub("rsl_rl")
    stub("rsl_rl.runners", OnPolicyRunner=object)
    stub("go2_cmd_train", Go2CmdEnv=ScriptedCmdEnv, get_cmd_cfgs=None)
    stub("go2_train", get_train_cfg=None)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script prepends locomotion/
    spec = importlib.util.spec_from_file_location("push_env_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Go2PushEnv


@pytest.mark.parametrize("env0_resets", [(), (100, 130, 400, 555)], ids=["env0 never resets", "env0 resets"])
def test_push_interval_does_not_depend_on_env0_resets(push_env_class, env0_resets):
    """A push every 3 s = 150 steps. It used to follow env 0's episode clock, so every reset of env 0 (a fall or a
    time-out) shifted the cadence and pushed right at the reset (fixed after submission, see README)."""
    env = push_env_class(env0_resets)
    for _ in range(900):
        assert env.step(None) == "step result"
    assert env.push_steps == [150, 300, 450, 600, 750, 900]
