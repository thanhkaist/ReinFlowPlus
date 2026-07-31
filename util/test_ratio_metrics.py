# Unit tests for util/ratio_metrics.py on synthetic ratio tensors (E3, Phase 1).
# Run: python util/test_ratio_metrics.py
import math
import torch
from util.ratio_metrics import compute_ratio_metrics


def approx(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"{a} != {b} (tol={tol})"


def test_known_ratios():
    # ratios: 1.0 (in band), 1.03, 0.97, 1.07, 0.8, 1.25
    ratios = torch.tensor([1.0, 1.03, 0.97, 1.07, 0.8, 1.25], dtype=torch.float64)
    logratio = ratios.log()
    m = compute_ratio_metrics(logratio, clip_coef=0.05, trust_region_mode="ppo")
    # |r-1| = [0, .03, .03, .07, .2, .25]
    approx(m["clip_frac"], 3 / 6)          # > 0.05: 1.07, 0.8, 1.25
    approx(m["oob_frac@0.01"], 5 / 6)      # all but r=1.0
    approx(m["oob_frac@0.05"], 3 / 6)
    approx(m["oob_frac@0.1"], 2 / 6)       # 0.8, 1.25
    approx(m["oob_frac@0.2"], 1 / 6)       # only 1.25 (|0.8-1|=0.2 is not > 0.2)
    approx(m["var_log_r"], logratio.var(unbiased=False).item())
    approx(m["mean_abs_log_r"], logratio.abs().mean().item())


def test_clip_frac_nan_for_spo():
    logratio = torch.zeros(10)
    m = compute_ratio_metrics(logratio, clip_coef=0.05, trust_region_mode="spo")
    assert math.isnan(m["clip_frac"]), "clip_frac must be NaN when there is no clip operator"
    approx(m["oob_frac@0.01"], 0.0)
    approx(m["var_log_r"], 0.0)


def test_aspo_has_clip_frac():
    logratio = torch.log(torch.tensor([1.2, 1.0]))
    m = compute_ratio_metrics(logratio, clip_coef=0.1, trust_region_mode="aspo")
    approx(m["clip_frac"], 0.5)


def test_joint_logratio_passthrough():
    logratio = torch.randn(1000) * 0.01
    joint = logratio * 24.0  # e.g. undoing (K+1)*act_dim normalization
    m = compute_ratio_metrics(logratio, 0.05, "ppo", logratio_joint=joint)
    approx(m["var_log_r_joint"], joint.var(unbiased=False).item(), tol=1e-5)
    approx(m["mean_abs_log_r_joint"], joint.abs().mean().item(), tol=1e-5)
    # variance scales quadratically with the undone normalization factor
    approx(m["var_log_r_joint"] / max(m["var_log_r"], 1e-12), 576.0, tol=1e-2)


def test_oob_frac_joint_matches_manual_calc():
    # oob_frac_joint@tau must equal a direct threshold check on exp(logratio_joint),
    # not on the normalized logratio -- this is the paper-faithful (Eq. 7 sum) stat.
    logratio = torch.zeros(6)  # normalized ratio stays exactly at 1 (in-band) throughout
    joint = torch.log(torch.tensor([1.0, 1.03, 0.97, 1.07, 0.8, 1.25]))
    m = compute_ratio_metrics(logratio, 0.05, "ppo", logratio_joint=joint)
    approx(m["oob_frac_joint@0.01"], 5 / 6)
    approx(m["oob_frac_joint@0.05"], 3 / 6)
    approx(m["oob_frac_joint@0.1"], 2 / 6)
    approx(m["oob_frac_joint@0.2"], 1 / 6)
    # and the normalized-ratio oob_frac (unaffected by joint) stays at 0
    approx(m["oob_frac@0.01"], 0.0)


def test_oob_frac_joint_absent_without_joint_arg():
    m = compute_ratio_metrics(torch.zeros(4), 0.05, "ppo")
    assert "oob_frac_joint@0.01" not in m


def test_oob_frac_joint_handles_large_magnitude_without_nan():
    # logratio_joint is unnormalized/unclamped and can be large (K * act_dim
    # undone); exp() must not produce nan/inf that corrupts the fraction.
    joint = torch.tensor([50.0, -50.0, 0.0, 0.001])
    m = compute_ratio_metrics(torch.zeros(4), 0.05, "ppo", logratio_joint=joint)
    for tau in (0.01, 0.05, 0.1, 0.2):
        v = m[f"oob_frac_joint@{tau}"]
        assert not math.isnan(v) and not math.isinf(v)
    approx(m["oob_frac_joint@0.2"], 2 / 4)  # only the two extreme entries trip every tau


def test_var_additivity_mimics_compounding():
    # Var[log r] of a sum of K independent per-step log ratios grows linearly in K —
    # the statistic must reflect that when fed joint log ratios of different lengths.
    torch.manual_seed(0)
    per_step = 0.02
    for K in (1, 4, 16):
        joint = (torch.randn(200000, K) * per_step).sum(dim=1)
        m = compute_ratio_metrics(joint, 0.05, "ppo")
        expected = K * per_step ** 2
        assert abs(m["var_log_r"] - expected) / expected < 0.05, (K, m["var_log_r"], expected)


if __name__ == "__main__":
    test_known_ratios()
    test_clip_frac_nan_for_spo()
    test_aspo_has_clip_frac()
    test_joint_logratio_passthrough()
    test_var_additivity_mimics_compounding()
    test_oob_frac_joint_matches_manual_calc()
    test_oob_frac_joint_absent_without_joint_arg()
    test_oob_frac_joint_handles_large_magnitude_without_nan()
    print("All ratio-metric tests passed.")
