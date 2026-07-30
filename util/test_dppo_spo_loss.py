# Unit tests for the E4 objective swap in model/diffusion/diffusion_ppo.py.
# Run: python util/test_dppo_spo_loss.py
import torch
from model.diffusion.diffusion_ppo import ppo_clip_pg_loss, spo_penalty_pg_loss


def grad_wrt_logratio(loss_fn, logratio, adv, coef):
    lr = logratio.clone().requires_grad_(True)
    loss = loss_fn(lr.exp(), adv, coef)
    loss.backward()
    return lr.grad.clone()


def test_agree_at_r_equals_1():
    # At r=1 the penalty term and the clip are both inactive: identical loss value
    # and identical gradient (both reduce to plain policy gradient -adv*r).
    logratio = torch.zeros(64)
    adv = torch.randn(64)
    lp = ppo_clip_pg_loss(logratio.exp(), adv, 0.01)
    ls = spo_penalty_pg_loss(logratio.exp(), adv, 0.01)
    assert torch.allclose(lp, ls, atol=1e-6), (lp, ls)
    gp = grad_wrt_logratio(ppo_clip_pg_loss, logratio, adv, 0.01)
    gs = grad_wrt_logratio(spo_penalty_pg_loss, logratio, adv, 0.01)
    assert torch.allclose(gp, gs, atol=1e-6)
    print("PASS agree at r=1")


def test_differ_outside_band():
    # Outside the band, PPO's gradient is exactly zero on the clipped side while
    # the penalty keeps a (restoring) gradient. This is the whole point of E4.
    eps = 0.01
    logratio = torch.full((8,), 0.05)  # r ~ 1.051 > 1+eps
    adv = torch.ones(8)                # positive advantage -> clipped side for PPO
    gp = grad_wrt_logratio(ppo_clip_pg_loss, logratio, adv, eps)
    gs = grad_wrt_logratio(spo_penalty_pg_loss, logratio, adv, eps)
    assert torch.allclose(gp, torch.zeros_like(gp), atol=1e-8), gp
    assert (gs.abs() > 1e-4).all(), gs
    # Penalty gradient points back toward r=1 when the quadratic dominates:
    # d/dlogr [-(adv*r - |adv|/(2e)(r-1)^2)] = -r(adv - |adv|(r-1)/e) > 0 here
    assert (gs > 0).all(), gs
    print("PASS differ outside band (PPO grad 0, penalty grad restoring)")


def test_negative_adv_unclipped_side():
    # r > 1+eps with adv < 0 is the UNclipped side for PPO (max picks -adv*r);
    # both objectives keep gradient, but they differ because of the quadratic.
    eps = 0.01
    logratio = torch.full((8,), 0.05)
    adv = -torch.ones(8)
    gp = grad_wrt_logratio(ppo_clip_pg_loss, logratio, adv, eps)
    gs = grad_wrt_logratio(spo_penalty_pg_loss, logratio, adv, eps)
    assert (gp.abs() > 1e-4).all()
    assert not torch.allclose(gp, gs, atol=1e-6)
    print("PASS differ on negative-advantage unclipped side")


def test_per_sample_eps_tensor():
    # DPPO schedules clip_coef per denoising index -> per-sample tensor must work.
    torch.manual_seed(0)
    logratio = torch.randn(32) * 0.05
    adv = torch.randn(32)
    eps = torch.linspace(0.001, 0.01, 32)
    lp = ppo_clip_pg_loss(logratio.exp(), adv, eps)
    ls = spo_penalty_pg_loss(logratio.exp(), adv, eps)
    assert lp.ndim == 0 and ls.ndim == 0
    assert torch.isfinite(lp) and torch.isfinite(ls)
    print("PASS per-sample eps tensor")


def test_penalty_matches_trustflow_form():
    # Cross-check against an independent implementation of Eq. 11.
    torch.manual_seed(1)
    r = (torch.randn(100) * 0.1).exp()
    adv = torch.randn(100)
    eps = 0.01
    expected = -(adv * r - adv.abs() / (2 * eps) * (r - 1) ** 2).mean()
    got = spo_penalty_pg_loss(r, adv, eps)
    assert torch.allclose(expected, got, atol=1e-7)
    print("PASS penalty matches Eq. 11 form")


if __name__ == "__main__":
    test_agree_at_r_equals_1()
    test_differ_outside_band()
    test_negative_adv_unclipped_side()
    test_per_sample_eps_tensor()
    test_penalty_matches_trustflow_form()
    print("ALL PASS")
