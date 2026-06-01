# MIT License
#
# Copyright (c) 2025 ReinFlow Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging
from typing import Dict, Optional

import torch
from omegaconf import OmegaConf
from torch.distributions.normal import Normal

from model.flow.ft_ppo.ppoflow import PPOFlow

log = logging.getLogger(__name__)


class PPOFlowInferenceExperiment(PPOFlow):
    """PPOFlow variant for test-time sampling ablations.

    The main PPOFlow eval path in ReinFlowPlus uses a zero initial latent. This
    subclass keeps the ablation definitions explicit: ``standard`` samples the
    initial latent, ``zero_latent`` starts from zero, and candidate modes sample
    multiple initial latents and select or aggregate the resulting actions.
    """

    SUPPORTED_MODES = {
        "standard",
        "zero_latent",
        "candidate_mean",
        "candidate_vote",
        "candidate_logprob",
    }

    DEFAULT_INFERENCE_CFG = {
        "enabled": True,
        "apply_during_train": False,
        "apply_during_eval": True,
        "mode": "standard",
        "num_candidates": 4,
        "vote_radius_mode": "adaptive_median",
        "account_for_initial_stochasticity": True,
    }

    def __init__(self, experiment: Optional[dict] = None, **kwargs):
        super().__init__(**kwargs)
        self.inference_cfg = self._normalize_inference_cfg(experiment)
        self.inference_mode = self.inference_cfg["mode"]
        self.num_candidates = int(self.inference_cfg["num_candidates"])
        self.last_inference_stats = {}

        if self.inference_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported PPOFlow inference mode {self.inference_mode}. "
                f"Expected one of {sorted(self.SUPPORTED_MODES)}."
            )
        if self.num_candidates < 2 and self.inference_mode.startswith("candidate_"):
            raise ValueError("Candidate inference modes require num_candidates >= 2.")
        if self.inference_cfg["vote_radius_mode"] != "adaptive_median":
            raise ValueError("Only vote_radius_mode=adaptive_median is implemented.")

        log.info(
            "Configured PPOFlowInferenceExperiment mode=%s num_candidates=%s "
            "apply_during_train=%s apply_during_eval=%s",
            self.inference_mode,
            self.num_candidates,
            self.inference_cfg["apply_during_train"],
            self.inference_cfg["apply_during_eval"],
        )

    def _normalize_inference_cfg(self, experiment):
        cfg = dict(self.DEFAULT_INFERENCE_CFG)
        if experiment is None:
            return cfg
        if OmegaConf.is_config(experiment):
            experiment = OmegaConf.to_container(experiment, resolve=True)
        inference_cfg = experiment.get("inference", experiment)
        if inference_cfg is None:
            return cfg
        cfg.update(dict(inference_cfg))
        cfg["enabled"] = bool(cfg["enabled"])
        cfg["apply_during_train"] = bool(cfg["apply_during_train"])
        cfg["apply_during_eval"] = bool(cfg["apply_during_eval"])
        cfg["mode"] = str(cfg["mode"])
        cfg["num_candidates"] = int(cfg["num_candidates"])
        cfg["account_for_initial_stochasticity"] = bool(
            cfg["account_for_initial_stochasticity"]
        )
        return cfg

    def _should_apply_inference_experiment(self, eval_mode: bool):
        if not self.inference_cfg["enabled"]:
            return False
        return (
            self.inference_cfg["apply_during_eval"]
            if eval_mode
            else self.inference_cfg["apply_during_train"]
        )

    @torch.no_grad()
    def _sample_first_point_zero(self, batch_size: int):
        xt = torch.zeros(
            batch_size,
            self.horizon_steps,
            self.action_dim,
            device=self.device,
        )
        dist = Normal(
            torch.zeros(batch_size, self.act_dim_total, device=self.device),
            torch.ones(batch_size, self.act_dim_total, device=self.device),
        )
        log_prob = dist.log_prob(xt.reshape(batch_size, -1)).sum(-1)
        return xt, log_prob

    def _repeat_condition(self, cond: Dict[str, torch.Tensor], repeats: int):
        repeated = {}
        for key, value in cond.items():
            repeated[key] = (
                value[:, None]
                .repeat(1, repeats, *([1] * (value.dim() - 1)))
                .view(value.shape[0] * repeats, *value.shape[1:])
            )
        return repeated

    @torch.no_grad()
    def _get_actions_single(
        self,
        cond: dict,
        eval_mode: bool,
        save_chains=False,
        normalize_denoising_horizon=False,
        normalize_act_space_dimension=False,
        clip_intermediate_actions=True,
        account_for_initial_stochasticity=True,
        ret_logprob=True,
        initial_latent_mode="standard",
    ):
        batch_size = cond["state"].shape[0]
        dt = (
            (1 / self.inference_steps)
            * torch.ones(
                batch_size,
                self.horizon_steps,
                self.action_dim,
                device=self.device,
            )
        )
        steps = torch.linspace(
            0,
            1 - 1 / self.inference_steps,
            self.inference_steps,
            device=self.device,
        ).repeat(batch_size, 1)

        if save_chains:
            x_chain = torch.zeros(
                (
                    batch_size,
                    self.inference_steps + 1,
                    self.horizon_steps,
                    self.action_dim,
                ),
                device=self.device,
            )
        if ret_logprob:
            log_prob = 0.0
            log_prob_steps = 0
            if self.logprob_debug_sample:
                log_prob_list = []

        if initial_latent_mode == "zero":
            xt, log_prob_init = self._sample_first_point_zero(batch_size)
        else:
            xt, log_prob_init = self.sample_first_point(batch_size)

        if ret_logprob and account_for_initial_stochasticity:
            log_prob += log_prob_init
            log_prob_steps += 1
            if self.logprob_debug_sample:
                log_prob_list.append(log_prob_init.mean().item())

        if save_chains:
            x_chain[:, 0] = xt

        for i in range(self.inference_steps):
            t = steps[:, i]
            vt, nt = self.actor_ft.forward(
                xt,
                t,
                cond,
                learn_exploration_noise=False,
                step=i,
            )
            xt += vt * dt
            if clip_intermediate_actions:
                xt = xt.clamp(-self.denoised_clip_value, self.denoised_clip_value)

            std = nt.unsqueeze(-1).reshape(xt.shape)
            std = self._clamp_sampling_std(std)
            dist = Normal(xt, std)
            if not eval_mode:
                xt = (
                    dist.sample()
                    .clamp_(
                        dist.loc - self.randn_clip_value * dist.scale,
                        dist.loc + self.randn_clip_value * dist.scale,
                    )
                    .to(self.device)
                )

            if i == self.inference_steps - 1:
                xt = xt.clamp_(self.act_min, self.act_max)
            if ret_logprob:
                logprob_transition = dist.log_prob(xt).sum(dim=(-2, -1)).to(self.device)
                if self.logprob_debug_sample:
                    log_prob_list.append(logprob_transition.mean().item())
                log_prob += logprob_transition
                log_prob_steps += 1
            if save_chains:
                x_chain[:, i + 1] = xt

        if ret_logprob:
            if normalize_denoising_horizon:
                log_prob = log_prob / log_prob_steps
            if normalize_act_space_dimension:
                log_prob = log_prob / self.act_dim_total
            if self.logprob_debug_sample:
                transform_logprob = (
                    torch.log(1 - torch.tanh(x_chain[-1]) ** 2 + 1e-7)
                    .sum(dim=(-2, -1))
                    .mean()
                    .item()
                )
                print(f"log_prob_list={log_prob_list}, transform={transform_logprob}")

        return self._pack_action_result(
            xt,
            x_chain if save_chains else None,
            log_prob if ret_logprob else None,
            save_chains,
            ret_logprob,
        )

    def _pack_action_result(self, actions, chains, logprob, save_chains, ret_logprob):
        if ret_logprob:
            if save_chains:
                return actions, chains, logprob
            return actions, logprob
        if save_chains:
            return actions, chains
        return actions

    def _select_candidate_by_index(self, tensor: torch.Tensor, indices: torch.Tensor):
        batch_indices = torch.arange(tensor.shape[0], device=tensor.device)
        return tensor[batch_indices, indices]

    def _select_vote_indices(self, candidates: torch.Tensor):
        batch_size, num_candidates = candidates.shape[:2]
        flat_candidates = candidates.reshape(batch_size, num_candidates, -1)
        distances = torch.cdist(flat_candidates, flat_candidates)

        if num_candidates == 2:
            radius = distances[:, 0, 1].view(batch_size, 1, 1)
        else:
            eye = torch.eye(num_candidates, dtype=torch.bool, device=candidates.device)
            non_diag = distances.masked_select(~eye[None]).view(
                batch_size,
                num_candidates * (num_candidates - 1),
            )
            radius = non_diag.median(dim=1).values.view(batch_size, 1, 1)

        neighbor_count = (distances <= radius).sum(dim=-1).float()
        mean_distance = distances.mean(dim=-1)
        scale = mean_distance.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        score = neighbor_count - 1e-3 * (mean_distance / scale)
        indices = score.argmax(dim=1)
        return indices, neighbor_count, mean_distance

    @torch.no_grad()
    def _get_candidate_actions(
        self,
        cond: dict,
        eval_mode: bool,
        save_chains=False,
        normalize_denoising_horizon=False,
        normalize_act_space_dimension=False,
        clip_intermediate_actions=True,
        account_for_initial_stochasticity=True,
        ret_logprob=True,
    ):
        batch_size = cond["state"].shape[0]
        backbone_model = self.actor_ft.policy if hasattr(self.actor_ft, "policy") else self.actor_ft
        if hasattr(backbone_model, "encode_obs"):
            precomputed_feat = backbone_model.encode_obs(cond)
            repeated_feat = (
                precomputed_feat[:, None]
                .repeat(1, self.num_candidates, 1)
                .view(batch_size * self.num_candidates, -1)
            )
            repeated_cond = {"_precomputed_feat": repeated_feat}
            for key, value in cond.items():
                if key == "rgb":
                    continue
                repeated_cond[key] = (
                    value[:, None]
                    .repeat(1, self.num_candidates, *([1] * (value.dim() - 1)))
                    .view(batch_size * self.num_candidates, *value.shape[1:])
                )
        else:
            repeated_cond = self._repeat_condition(cond, self.num_candidates)

        sampled_actions, sampled_chains, sampled_logprob = self._get_actions_single(
            repeated_cond,
            eval_mode=eval_mode,
            save_chains=True,
            normalize_denoising_horizon=normalize_denoising_horizon,
            normalize_act_space_dimension=normalize_act_space_dimension,
            clip_intermediate_actions=clip_intermediate_actions,
            account_for_initial_stochasticity=account_for_initial_stochasticity,
            ret_logprob=True,
            initial_latent_mode="standard",
        )

        candidates = sampled_actions.view(
            batch_size,
            self.num_candidates,
            self.horizon_steps,
            self.action_dim,
        )
        candidate_chains = sampled_chains.view(
            batch_size,
            self.num_candidates,
            self.inference_steps + 1,
            self.horizon_steps,
            self.action_dim,
        )
        candidate_logprob = sampled_logprob.view(batch_size, self.num_candidates)

        stats = {
            "mode": self.inference_mode,
            "num_candidates": float(self.num_candidates),
            "candidate_action_std": candidates.std(unbiased=False).item(),
            "candidate_logprob_mean": candidate_logprob.mean().item(),
            "candidate_logprob_std": candidate_logprob.std(unbiased=False).item(),
        }

        if self.inference_mode == "candidate_mean":
            selected_actions = candidates.mean(dim=1)
            selected_chains = candidate_chains.mean(dim=1)
            selected_logprob = candidate_logprob.mean(dim=1)
            stats["selected_index_mean"] = -1.0
        elif self.inference_mode == "candidate_logprob":
            indices = candidate_logprob.argmax(dim=1)
            selected_actions = self._select_candidate_by_index(candidates, indices)
            selected_chains = self._select_candidate_by_index(candidate_chains, indices)
            selected_logprob = self._select_candidate_by_index(candidate_logprob, indices)
            stats["selected_index_mean"] = indices.float().mean().item()
            stats["selected_logprob_mean"] = selected_logprob.mean().item()
        elif self.inference_mode == "candidate_vote":
            indices, neighbor_count, mean_distance = self._select_vote_indices(candidates)
            selected_actions = self._select_candidate_by_index(candidates, indices)
            selected_chains = self._select_candidate_by_index(candidate_chains, indices)
            selected_logprob = self._select_candidate_by_index(candidate_logprob, indices)
            stats["selected_index_mean"] = indices.float().mean().item()
            stats["vote_neighbor_count_mean"] = (
                self._select_candidate_by_index(neighbor_count, indices).mean().item()
            )
            stats["vote_mean_distance"] = mean_distance.mean().item()
        else:
            raise ValueError(f"Unsupported candidate inference mode {self.inference_mode}.")

        self.last_inference_stats = stats
        return self._pack_action_result(
            selected_actions,
            selected_chains if save_chains else None,
            selected_logprob if ret_logprob else None,
            save_chains,
            ret_logprob,
        )

    @torch.no_grad()
    def get_actions(
        self,
        cond: dict,
        eval_mode: bool,
        save_chains=False,
        normalize_denoising_horizon=False,
        normalize_act_space_dimension=False,
        clip_intermediate_actions=True,
        account_for_initial_stochasticity=True,
        ret_logprob=True,
    ):
        if not self._should_apply_inference_experiment(eval_mode):
            return super().get_actions(
                cond=cond,
                eval_mode=eval_mode,
                save_chains=save_chains,
                normalize_denoising_horizon=normalize_denoising_horizon,
                normalize_act_space_dimension=normalize_act_space_dimension,
                clip_intermediate_actions=clip_intermediate_actions,
                account_for_initial_stochasticity=account_for_initial_stochasticity,
                ret_logprob=ret_logprob,
            )

        account_for_initial_stochasticity = self.inference_cfg[
            "account_for_initial_stochasticity"
        ]
        if self.inference_mode == "standard":
            self.last_inference_stats = {
                "mode": self.inference_mode,
                "num_candidates": 1.0,
            }
            return self._get_actions_single(
                cond=cond,
                eval_mode=eval_mode,
                save_chains=save_chains,
                normalize_denoising_horizon=normalize_denoising_horizon,
                normalize_act_space_dimension=normalize_act_space_dimension,
                clip_intermediate_actions=clip_intermediate_actions,
                account_for_initial_stochasticity=account_for_initial_stochasticity,
                ret_logprob=ret_logprob,
                initial_latent_mode="standard",
            )
        if self.inference_mode == "zero_latent":
            self.last_inference_stats = {
                "mode": self.inference_mode,
                "num_candidates": 1.0,
            }
            return self._get_actions_single(
                cond=cond,
                eval_mode=eval_mode,
                save_chains=save_chains,
                normalize_denoising_horizon=normalize_denoising_horizon,
                normalize_act_space_dimension=normalize_act_space_dimension,
                clip_intermediate_actions=clip_intermediate_actions,
                account_for_initial_stochasticity=account_for_initial_stochasticity,
                ret_logprob=ret_logprob,
                initial_latent_mode="zero",
            )
        return self._get_candidate_actions(
            cond=cond,
            eval_mode=eval_mode,
            save_chains=save_chains,
            normalize_denoising_horizon=normalize_denoising_horizon,
            normalize_act_space_dimension=normalize_act_space_dimension,
            clip_intermediate_actions=clip_intermediate_actions,
            account_for_initial_stochasticity=account_for_initial_stochasticity,
            ret_logprob=ret_logprob,
        )
