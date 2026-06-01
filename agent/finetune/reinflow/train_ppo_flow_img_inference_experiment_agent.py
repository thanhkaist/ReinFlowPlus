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

import csv
import logging
import os
import re

import torch
from tqdm import tqdm

from agent.finetune.reinflow.train_ppo_flow_img_agent import TrainPPOImgFlowAgent

log = logging.getLogger(__name__)


class TrainPPOImgFlowInferenceExperimentAgent(TrainPPOImgFlowAgent):
    """Run the full test-time sampling ablation for image-based PPO ReFlow."""

    N_VALUES = [2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    CANDIDATE_MODES = ["candidate_mean", "candidate_vote", "candidate_logprob"]
    FIELDNAMES = [
        "env",
        "method",
        "N",
        "mean_reward",
        "std_reward",
        "num_episodes",
        "success_rate",
        "std_success_rate",
    ]

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ablation_cfg = cfg.get("experiment", {}).get("inference", {})
        log.info(
            "Configured PPO image ReFlow inference ablation: env=%s steps=%s",
            self._result_env_name(),
            self.ablation_cfg.get("max_eval_steps", cfg.train.n_steps),
        )

    def _result_env_name(self):
        env_name = self.ablation_cfg.get("results_env_name", self.cfg.env.name)
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(env_name)).strip("_")

    def _csv_path(self):
        default_name = f"ablation_results_{self._result_env_name()}.csv"
        filename = self.ablation_cfg.get("results_filename", default_name)
        return os.path.join(self.logdir, filename)

    def _sweep_configs(self):
        configs = [("standard", "baseline"), ("zero_latent", "baseline")]
        for mode in self.CANDIDATE_MODES:
            for num_candidates in self.N_VALUES:
                configs.append((mode, num_candidates))
        return configs

    def _load_completed_configs(self, csv_path):
        completed = set()
        if not os.path.exists(csv_path):
            return completed
        try:
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    completed.add((row["method"], str(row["N"])))
        except Exception as exc:
            log.warning("Could not read existing ablation CSV %s: %s", csv_path, exc)
        return completed

    def _ensure_csv(self, csv_path):
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        if os.path.exists(csv_path):
            return
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()

    def _set_sweep_mode(self, mode, num_candidates):
        self.model.inference_mode = mode
        self.model.num_candidates = int(num_candidates) if num_candidates != "baseline" else 1
        if hasattr(self.model, "inference_cfg"):
            self.model.inference_cfg["mode"] = mode
            self.model.inference_cfg["num_candidates"] = self.model.num_candidates

    def _run_eval_rollout(self):
        self.buffer.reset()
        self.reset_env(buffer_device=self.buffer_device)
        self.buffer.update_full_obs()
        max_steps = int(self.ablation_cfg.get("max_eval_steps", self.n_steps))

        for step in tqdm(range(max_steps), desc="Ablation eval"):
            with torch.no_grad():
                cond = {
                    key: torch.from_numpy(self.prev_obs_venv[key])
                    .float()
                    .to(self.device)
                    for key in self.obs_dims
                }
                action_samples, chains_venv = self.get_samples(
                    cond=cond,
                    ret_device=self.buffer_device,
                    normalize_denoising_horizon=self.normalize_denoising_horizon,
                    normalize_act_space_dimension=self.normalize_act_space_dim,
                    clip_intermediate_actions=self.clip_intermediate_actions,
                    account_for_initial_stochasticity=self.account_for_initial_stochasticity,
                )

            action_venv = action_samples[:, : self.act_steps]
            obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(
                action_venv
            )
            self.buffer.add(
                step,
                self.prev_obs_venv,
                chains_venv,
                reward_venv,
                terminated_venv,
                truncated_venv,
            )
            self.prev_obs_venv = obs_venv

        self.buffer.summarize_episode_reward()

    def _result_row(self, mode, num_candidates):
        return {
            "env": self._result_env_name(),
            "method": mode,
            "N": str(num_candidates),
            "mean_reward": getattr(self.buffer, "avg_episode_reward", float("nan")),
            "std_reward": getattr(self.buffer, "std_episode_reward", float("nan")),
            "num_episodes": getattr(self.buffer, "num_episode_finished", 0),
            "success_rate": getattr(self.buffer, "success_rate", float("nan")),
            "std_success_rate": getattr(self.buffer, "std_success_rate", float("nan")),
        }

    def run(self):
        self.init_buffer()
        self.prepare_run()
        self.prepare_video_path()
        self.eval_mode = True
        self.model.eval()

        csv_path = self._csv_path()
        self._ensure_csv(csv_path)
        completed_configs = self._load_completed_configs(csv_path)
        log.info("Writing inference ablation results to %s", csv_path)

        for mode, num_candidates in self._sweep_configs():
            if (mode, str(num_candidates)) in completed_configs:
                log.info("Skipping completed sweep: mode=%s N=%s", mode, num_candidates)
                continue

            log.info("Starting sweep: mode=%s N=%s", mode, num_candidates)
            self._set_sweep_mode(mode, num_candidates)
            with torch.no_grad():
                self._run_eval_rollout()

            row = self._result_row(mode, num_candidates)
            log.info(
                "Sweep result mode=%s N=%s mean=%.3f std=%.3f episodes=%s",
                mode,
                num_candidates,
                float(row["mean_reward"]),
                float(row["std_reward"]),
                row["num_episodes"],
            )
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writerow(row)

        log.info("Finished all inference ablation sweeps for %s", self._result_env_name())
