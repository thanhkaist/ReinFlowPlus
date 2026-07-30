# Unit tests for the E6 FPO port (model/flow/ft_ppo/ppoflow.py).
# Tests the CFM-ratio math through PPOFlow.fpo_cfm_per_sample_losses using a
# minimal velocity net with the FlowMLP call signature.
# Run: python util/test_fpo_loss.py
import copy

import torch
import torch.nn as nn

from model.flow.ft_ppo.ppoflow import PPOFlow


class TinyVelocityNet(nn.Module):
    """Same call contract as FlowMLP.forward(action, time, cond) -> (B,Ta,Da)."""

    def __init__(self, Ta=2, Da=3, To=1, Do=4):
        super().__init__()
        self.Ta, self.Da = Ta, Da
        self.net = nn.Sequential(
            nn.Linear(Ta * Da + 1 + To * Do, 32), nn.SiLU(), nn.Linear(32, Ta * Da)
        )

    def forward(self, action, time, cond, **kwargs):
        B = action.shape[0]
        x = torch.cat(
            [action.reshape(B, -1), time.reshape(B, 1), cond["state"].reshape(B, -1)],
            dim=-1,
        )
        return self.net(x).reshape(B, self.Ta, self.Da)


def make_host():
    """A bare object carrying just what the fpo methods need."""
    host = object.__new__(PPOFlow)
    host.device = torch.device("cpu")
    host.inference_steps = 4
    return host


def sample_batch(B=16, N=8, Ta=2, Da=3, Do=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    cond = {"state": torch.randn(B, 1, Do, generator=g)}
    actions = torch.randn(B, Ta, Da, generator=g)
    t = torch.rand(B, N, 1, 1, generator=g) * 0.75
    eps = torch.randn(B, N, Ta, Da, generator=g)
    return cond, actions, t, eps


def test_ratio_one_when_params_equal():
    host = make_host()
    net = TinyVelocityNet()
    cond, actions, t, eps = sample_batch()
    old = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps)
    new = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps)
    logr = old.mean(1) - new.mean(1)
    assert torch.allclose(logr, torch.zeros_like(logr), atol=1e-7)
    assert torch.allclose(logr.exp(), torch.ones_like(logr))
    print("PASS ratio == 1 exactly when params unchanged (paired (t,eps))")


def test_ratio_differs_after_update():
    host = make_host()
    net = TinyVelocityNet()
    net_old = copy.deepcopy(net)
    cond, actions, t, eps = sample_batch()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    old = host.fpo_cfm_per_sample_losses(net_old, cond, actions, t, eps)
    new = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps)
    logr = old.mean(1) - new.mean(1)
    assert (logr.abs() > 1e-5).any()
    print("PASS ratio moves after a parameter update")


def test_gradient_reduces_cfm_loss_for_positive_advantage():
    # maximizing r = exp(old - new) for A>0 must push CFM loss of that action DOWN
    host = make_host()
    net = TinyVelocityNet()
    cond, actions, t, eps = sample_batch(B=8)
    old = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps).detach()
    new = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps)
    ratio = (old.mean(1) - new.mean(1)).exp()
    adv = torch.ones(8)
    loss = -(adv * ratio).mean()
    loss.backward()
    lr = 1e-3
    with torch.no_grad():
        for p in net.parameters():
            p.sub_(lr * p.grad)
    after = host.fpo_cfm_per_sample_losses(net, cond, actions, t, eps)
    assert after.mean() < new.mean(), (after.mean(), new.mean())
    print("PASS positive advantage -> gradient step reduces the action's CFM loss")


def test_convention_velocity_target():
    # a perfect velocity net v(x_t,t,s) == a - eps for the given (a, eps) pair
    # must give exactly zero CFM loss in 'u' mode.
    host = make_host()
    cond, actions, t, eps = sample_batch(B=4, N=2)

    class Oracle(nn.Module):
        def forward(self, action, time, cond, **kw):
            return target_flat

    B, N = eps.shape[0], eps.shape[1]
    target_flat = (actions.unsqueeze(1) - eps).reshape(B * N, *eps.shape[2:])
    out = host.fpo_cfm_per_sample_losses(Oracle(), cond, actions, t, eps, "u")
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-10)
    print("PASS convention: v* = a - eps gives zero loss (t-direction correct)")


if __name__ == "__main__":
    test_ratio_one_when_params_equal()
    test_ratio_differs_after_update()
    test_gradient_reduces_cfm_loss_for_positive_advantage()
    test_convention_velocity_target()
    print("ALL PASS")
