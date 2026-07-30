# Ratio diagnostics for E3 (clip fraction vs denoising steps K).
# Computed identically for ReinFlow (trust_region_mode='ppo') and TrustFlow ('spo'/'aspo')
# so the two methods are compared on the same fixed reference thresholds rather than
# each method's own epsilon.
import math
import torch

# Fixed reference thresholds for out-of-band fraction P(|r-1| > tau).
OOB_THRESHOLDS = (0.01, 0.05, 0.1, 0.2)


@torch.no_grad()
def compute_ratio_metrics(
    logratio: torch.Tensor,
    clip_coef: float,
    trust_region_mode: str,
    logratio_joint: torch.Tensor = None,
):
    """
    inputs:
        logratio: log importance ratio actually used in the surrogate loss
            (i.e. after any logprob clamping / horizon / action-dim normalization).
        clip_coef: the PPO clip epsilon. clip_frac is only meaningful for modes
            that have a clip operator ('ppo', 'aspo').
        trust_region_mode: 'ppo' | 'spo' | 'aspo'.
        logratio_joint: optional unnormalized, unclamped joint log ratio of the
            whole denoising chain. This is the epsilon-free statistic for the
            compounding mechanism (Var[log r] vs K).
    returns:
        dict of floats. clip_frac is NaN for modes without a clip operator.
    """
    ratio = logratio.exp()
    metrics = {}
    if trust_region_mode in ("ppo", "aspo"):
        metrics["clip_frac"] = ((ratio - 1.0).abs() > clip_coef).float().mean().item()
    else:
        metrics["clip_frac"] = math.nan
    for tau in OOB_THRESHOLDS:
        metrics[f"oob_frac@{tau}"] = ((ratio - 1.0).abs() > tau).float().mean().item()
    metrics["var_log_r"] = logratio.var(unbiased=False).item()
    metrics["mean_abs_log_r"] = logratio.abs().mean().item()
    if logratio_joint is not None:
        metrics["var_log_r_joint"] = logratio_joint.var(unbiased=False).item()
        metrics["mean_abs_log_r_joint"] = logratio_joint.abs().mean().item()
    return metrics
