# MIT License

# Copyright (c) 2025 ReinFlow Authors

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.



import torch
from torch import nn
import copy
import torch.nn.functional as F
from torch import Tensor
import logging
log = logging.getLogger(__name__)
from collections import namedtuple
from typing import Tuple
from torch.distributions.normal import Normal
from model.flow.mlp_flow import FlowMLP, NoisyFlowMLP
from util.ratio_metrics import compute_ratio_metrics
Sample = namedtuple("Sample", "trajectories chains")

class PPOFlow(nn.Module):
    def __init__(self, 
                 device,
                 policy,
                 critic,
                 actor_policy_path,
                 act_dim,
                 horizon_steps,
                 act_min, 
                 act_max,
                 obs_dim,
                 cond_steps,
                 noise_scheduler_type,
                 inference_steps,
                 ft_denoising_steps,
                 randn_clip_value,
                 min_sampling_denoising_std,
                 min_logprob_denoising_std,
                 logprob_min,
                 logprob_max,
                 clip_ploss_coef,
                 clip_ploss_coef_base,
                 clip_ploss_coef_rate,
                 clip_vloss_coef,
                 denoised_clip_value,
                 max_logprob_denoising_std,
                 time_dim_explore,
                 learn_explore_time_embedding,
                 use_time_independent_noise,
                 noise_hidden_dims,
                 logprob_debug_sample,
                 logprob_debug_recalculate,
                 explore_net_activation_type
                 ):
        
        super().__init__()
        self.device = device
        self.inference_steps = inference_steps          # number of steps for inference.
        self.ft_denoising_steps = ft_denoising_steps    # could be adjusted
        self.action_dim = act_dim
        self.horizon_steps = horizon_steps
        self.act_dim_total = self.horizon_steps * self.action_dim
        self.act_min = act_min
        self.act_max = act_max
        
        self.obs_dim = obs_dim
        self.cond_steps = cond_steps
        
        self.noise_scheduler_type:str = noise_scheduler_type

        # prevent extreme values sampled from gaussian. deviation from mean should stay within `randn_clip_value` times of std.
        self.randn_clip_value:float = randn_clip_value
        
        # Minimum std used in denoising process when sampling action - helps exploration
        self.min_sampling_denoising_std:float = min_sampling_denoising_std

        # Minimum and maximum std used in calculating denoising logprobs - for stability
        self.min_logprob_denoising_std:float = min_logprob_denoising_std
        self.max_logprob_denoising_std:float = max_logprob_denoising_std
        
        # Minimum and maximum logprobability in each batch, cutoff within this range to prevent policy collapse
        self.logprob_min:float= logprob_min
        self.logprob_max:float= logprob_max
        
        self.clip_ploss_coef:float = clip_ploss_coef
        self.clip_ploss_coef_base:float = clip_ploss_coef_base
        self.clip_ploss_coef_rate:float = clip_ploss_coef_rate
        self.clip_vloss_coef:float = clip_vloss_coef
        
        # clip intermediate actions during inference
        self.denoised_clip_value:float = denoised_clip_value
        self.logprob_debug_sample=logprob_debug_sample
        self.logprob_debug_recalculate=logprob_debug_recalculate
        
        # noise network settings
        self.learn_explore_time_embedding=learn_explore_time_embedding
        self.time_dim_explore=time_dim_explore
        self.use_time_independent_noise=use_time_independent_noise
        self.noise_hidden_dims=noise_hidden_dims
        self.explore_net_activation_type=explore_net_activation_type
        
        self.actor_old: FlowMLP = policy
        self.load_policy(actor_policy_path, use_ema=True)  # it was false for previous experiments for hopper walker halfcheetah
        for param in self.actor_old.parameters():
            param.requires_grad = False             # don't train this copy, just use it to load checkpoint. 
        self.actor_old.to(self.device)
        
        policy_copy = copy.deepcopy(self.actor_old)
        for param in policy_copy.parameters():
            param.requires_grad = True
        
        self.init_actor_ft(policy_copy)
        logging.info("Cloned policy for fine-tuning")
        
        self.critic = critic
        self.critic = self.critic.to(self.device)
        
        self.report_network_params()
    
    def init_actor_ft(self, policy_copy):
        self.actor_ft = NoisyFlowMLP(policy=policy_copy,
                                    denoising_steps=self.inference_steps,
                                    learn_explore_noise_from = self.inference_steps - self.ft_denoising_steps,
                                    inital_noise_scheduler_type=self.noise_scheduler_type,
                                    min_logprob_denoising_std = self.min_logprob_denoising_std,
                                    max_logprob_denoising_std = self.max_logprob_denoising_std,
                                    learn_explore_time_embedding=self.learn_explore_time_embedding,
                                    time_dim_explore=self.time_dim_explore,
                                    use_time_independent_noise=self.use_time_independent_noise,
                                    device=self.device,
                                    noise_hidden_dims=self.noise_hidden_dims,
                                    activation_type=self.explore_net_activation_type
                                    )
    
    def check_gradient_flow(self):
        print(f"{next(self.actor_ft.policy.parameters()).requires_grad}") #True
        print(f"{next(self.actor_ft.mlp_logvar.parameters()).requires_grad}")#True
        print(f"{next(self.actor_ft.time_embedding_explore.parameters()).requires_grad}")#True
        print(f"{self.actor_ft.logvar_min.requires_grad}")#False
        print(f"{self.actor_ft.logvar_max.requires_grad}")#False
        
    def report_network_params(self):
        logging.info(
            f"Number of network parameters: Total: {sum(p.numel() for p in self.parameters())/1e6} M. Actor:{sum(p.numel() for p in self.actor_old.parameters())/1e6} M. Actor (finetune) : {sum(p.numel() for p in self.actor_ft.parameters())/1e6} M. Critic: {sum(p.numel() for p in self.critic.parameters())/1e6} M"
        )
    
    def load_policy(self, network_path, use_ema=False):
        log.info(f"loading policy from %s" % network_path)
        if network_path:
            print(f"network_path={network_path}, self.device={self.device}")
            model_data = torch.load(network_path, map_location=self.device, weights_only=True)
            actor_network_data = {k.replace("network.", ""): v for k, v in model_data["model"].items()}
            if use_ema:
                ema_actor_network_data = {k.replace("network.", ""): v for k, v in model_data["ema"].items()}
                self.actor_old.load_state_dict(ema_actor_network_data)
                logging.info("Loaded ema actor policy from %s", network_path)
            else:
                self.actor_old.load_state_dict(actor_network_data)
                logging.info("Loaded actor policy from %s", network_path)
            print(f"actor_network_data={actor_network_data.keys()}")
        else:
            logging.warning("No actor policy path provided. Not loading any actor policy. Start from randomly initialized policy.")

    def _clamp_sampling_std(self, std: torch.Tensor) -> torch.Tensor:
        """Keep sampling-time and replay-time std handling identical."""
        return torch.clamp(std, min=self.min_sampling_denoising_std)
    
    @torch.no_grad()
    def sample_first_point(self, B:int)->Tuple[torch.Tensor, torch.Tensor]:
        '''
        B: batchsize
        outputs:
            xt: torch.Tensor of shape `[batchsize, self.horizon_steps, self.action_dim]`
            log_prob: torch.Tensor of shape `[batchsize]`
        '''
        dist = Normal(torch.zeros(B, self.horizon_steps* self.action_dim), 1.0)
        xt= dist.sample()
        log_prob = dist.log_prob(xt).sum(-1).to(self.device)                    # mean() or sum() 
        xt=xt.reshape(B, self.horizon_steps, self.action_dim).to(self.device)
        return xt, log_prob
    
    def get_logprobs(self, 
                     cond:dict, 
                     x_chain:Tensor, 
                     get_entropy =False, 
                     normalize_denoising_horizon=False, 
                     normalize_act_space_dimension=False,
                     clip_intermediate_actions=True,
                     verbose_entropy_stats=True,
                     debug=True,
                     account_for_initial_stochasticity=False,
                     get_chains_stds=True
                     ):
        '''
        inputs:
            x_chain: torch.Tensor of shape `[batchsize, self.inference_steps+1, self.horizon_steps, self.action_dim]`
           
        outputs:
            log_prob. tensor of shape `[batchsize]`
            entropy_rate_est: tensor of shape `[batchsize]`
            chains_stds.mean(): tensor of shape `[batchsize]`
            
        explanation:
            p(x0|s)       = N(x0|0, 1)
            p(xt+1|xt, s) = N(xt+1 | xt + v(xt, s)1/K; sigma_t^2)
            
            log p(xK|s) = log p(x0) + \sum_{t=0}^{K-1} log p(xt+1|xt, s)
            H(X0:K)     = H(x0|s)     + \sum_{t=0}^{K-1} H(Xt+1|X_t, s)
            entropy rate H(X) = H(X0:K)/(K+1) asymptotically converges to the entropy per symbol when K goes to infinity.
            we view the actions at each dimension and horizon as conditionally independent on the state s and previous action. (open-loop execution)
        '''
        logprob = 0.0
        joint_entropy=0.0 
        entropy_rate_est=0.0
        logprob_steps = 0
        
        B = x_chain.shape[0]
        chains_prev = x_chain[:, :-1,:, :].flatten(-2,-1)                       # [batchsize, self.inference_steps, self.horizon_steps x self.action_dim]
        chains_next = x_chain[:, 1:, :, :].flatten(-2,-1)                       # [batchsize, self.inference_steps, self.horizon_steps x self.action_dim]
        chains_stds = torch.zeros_like(chains_prev, device=self.device)         # [batchsize, self.inference_steps, self.horizon_steps x self.action_dim]
        
        # initial probability
        init_dist = Normal(torch.zeros(B, self.horizon_steps* self.action_dim, device=self.device), 1.0)
        logprob_init = init_dist.log_prob(x_chain[:,0].reshape(B,-1)).sum(-1)   # [batchsize]
        if get_entropy:
            entropy_init = init_dist.entropy().sum(-1)                          # [batchsize]
        if account_for_initial_stochasticity:
            logprob+=logprob_init
            if get_entropy:
                joint_entropy+=entropy_init
            logprob_steps+=1
        
        # transition probabilities
        chains_vel  = torch.zeros_like(chains_prev, device=self.device)         # [batchsize, self.inference_steps, self.horizon_steps x self.action_dim]

        dt = 1.0/self.inference_steps
        steps = torch.linspace(0, 1-dt, self.inference_steps).repeat(B, 1).to(self.device)  # [batchsize, self.inference_steps]. the points sampled by linspace include the left and right boundaries. so we use 1-dt as the right boundary.  
        for i in range(self.inference_steps):
            t       = steps[:,i]
            xt      = x_chain[:,i]                                              # [batchsize, self.horizon_steps , self.action_dim]
            vt, nt  =self.actor_ft.forward(xt, t, cond, True, i)                # [batchsize, self.horizon_steps, self.action_dim]
            chains_vel[:,i]  = vt.flatten(-2,-1)                                # [batchsize, self.horizon_steps x self.action_dim]
            chains_stds[:,i] = self._clamp_sampling_std(nt)                      # [batchsize, self.horizon_steps x self.action_dim]
            logprob_steps+=1
        chains_mean = (chains_prev + chains_vel * dt)                           # [batchsize, self.inference_steps, self.horizon_steps x self.action_dim]
        if clip_intermediate_actions:
            chains_mean = chains_mean.clamp(-self.denoised_clip_value, self.denoised_clip_value)
        
        # transition distribution
        chains_dist = Normal(chains_mean, chains_stds)
        
        # logprobability and entropy of the transitions
        logprob_trans = chains_dist.log_prob(chains_next).sum(-1)               # [batchsize, self.inference_steps] sum up self.horizon_steps x self.action_dim 
        if get_entropy:
            entropy_trans = chains_dist.entropy().sum(-1)                       # [batchsize, self.inference_steps] Sum over all dimensions
        
        # logprobability of the whole markov chain.
        logprob += logprob_trans.sum(-1)                          # [batchsize] accumulate over inference steps (Markov property)
        if self.logprob_debug_recalculate: 
            log.info(f"logprob_init={logprob_init.mean().item()}, logprob_trans={logprob_trans.mean().item()}")
        # entropy rate estimate of the whole markov chain
        if get_entropy:
            joint_entropy +=entropy_trans.sum(-1)
        
        if get_entropy:
            entropy_rate_est = joint_entropy/logprob_steps
        if normalize_denoising_horizon:
            logprob = logprob / logprob_steps
            
        if normalize_act_space_dimension:
            logprob = logprob/self.act_dim_total
            if get_entropy:
                entropy_rate_est = entropy_rate_est/self.act_dim_total
        
        if verbose_entropy_stats and get_entropy:
            log.info(f"entropy_rate_est={entropy_rate_est.shape} Entropy Percentiles: 10%={entropy_rate_est.quantile(0.1):.2f}, 50%={entropy_rate_est.median():.2f}, 90%={entropy_rate_est.quantile(0.9):.2f}")
        
        if get_entropy:
            if get_chains_stds:
                return logprob, entropy_rate_est, chains_stds.mean()
            return logprob, entropy_rate_est, 
        else:
            if get_chains_stds:
                return logprob, chains_stds.mean()
            return logprob
    
    @torch.no_grad()
    def get_actions(self,
                    cond:dict,
                    eval_mode:bool,
                    save_chains=False,
                    normalize_denoising_horizon=False,
                    normalize_act_space_dimension=False,
                    clip_intermediate_actions=True,
                    account_for_initial_stochasticity=True,
                    ret_logprob=True,
                    inject_step_noise=True
                    ):
        '''
        inputs:
            cond: dict, contatinin...
                'state': obs. observation in robotics. torch.Tensor(batchsize, cond_steps, obs_dim)
            deterministic: bool, whether use deterministic inference or stochastic interpolate
            save_chains: whether to return predictions at each step
            normalize_denoising_horizon: bool, whether to normalize time horizon when calculating the log probability.  When toggled, could reduce some hyper parameter tuning when the action space changes. 
            normalize_act_space_dimension: bool, whether to normalize action dimension when calculating the log probability. When toggled, could reduce some hyper parameter tuning when the action space changes. 
            clip_intermediate_actions: bool, whether to clip intermediate actions during the flow. 
        outputs:
            1. (xt, x_chain, log_prob) when `save_chains` =True
            2. (xt, log_prob) when `save_chains` = False
            xt. tensor of shape `[batchsize, self.horizon_steps, self.action_dim]`
            x_chains. tensor of shape `[self.inference_steps +1 ,self.data_shape]`: x0, x1, x2, ... xK
            logprob. tensor of shape `[batchsize]` or None
        '''
        # when doing deterministic sampling should calculate logprob again.
        B=cond["state"].shape[0]
        dt = (1/self.inference_steps)* torch.ones(B, self.horizon_steps, self.action_dim, device=self.device)
        steps = torch.linspace(0, 1-1/self.inference_steps,self.inference_steps).repeat(B, 1).to(self.device)  # [batchsize, num_steps]
        if save_chains:
            x_chain=torch.zeros((B, self.inference_steps+1, self.horizon_steps, self.action_dim), device=self.device)
        if ret_logprob:
            log_prob=0.0 
            log_prob_steps=0
            if self.logprob_debug_sample: 
                log_prob_list = []
        
        # sample first point

        # THANH: if self.eval_mode we zero out the noise for evaluation, so the first point is always the mean of the initial distribution. In this case, we don't need to calculate logprob for the first point since it's always the same and doesn't contribute to policy improvement. If not self.eval_mode, we sample from the initial distribution and calculate logprob accordingly, and also account for the initial stochasticity in policy improvement.
        # E6 (FPO): inject_step_noise=False gives FPO-style rollouts — stochastic
        # initial point + deterministic Euler integration, no per-step noise.
        if eval_mode:
            xt = torch.zeros(B, self.horizon_steps, self.action_dim, device=self.device)
            # log_prob at 0 for d-dimensional gaussian with std=1 is -0.5*d*log(2*pi) approximately -1.418*d. 
            log_prob_init = -0.5* self.act_dim_total * torch.log(torch.tensor(2*3.1415926, device=self.device)).expand(B)
        else:
            xt, log_prob_init = self.sample_first_point(B)
        if ret_logprob and account_for_initial_stochasticity:
            log_prob+=log_prob_init
            log_prob_steps+=1
            if self.logprob_debug_sample:
                log_prob_list.append(log_prob_init.mean().item())
        
        xt:torch.Tensor
        if save_chains:
            x_chain[:, 0] = xt
        
        for i in range(self.inference_steps):
            t = steps[:,i]
            vt, nt =self.actor_ft.forward(xt, t, cond, learn_exploration_noise=False, step=i)
            xt += vt* dt
            if clip_intermediate_actions: # Discourage excessive exploration
                xt = xt.clamp(-self.denoised_clip_value, self.denoised_clip_value)
            
            # add noise during training, also prevent too deterministic policies
            std = nt.unsqueeze(-1).reshape(xt.shape)
            std = self._clamp_sampling_std(std)    # each value in [self.min_sampling_denoising_std, self.max_logprob_denoising_std]
            dist = Normal(xt, std)
            if not eval_mode and inject_step_noise:
                xt = dist.sample().clamp_(dist.loc - self.randn_clip_value * dist.scale,
                                          dist.loc + self.randn_clip_value * dist.scale).to(self.device)
            
            # prevent last action overflow
            if i == self.inference_steps-1:
                xt = xt.clamp_(self.act_min, self.act_max)                      
            if ret_logprob:
                # compute logprobs for eval or train
                logprob_transition = dist.log_prob(xt).sum(dim=(-2,-1)).to(self.device)
                if self.logprob_debug_sample: 
                    log_prob_list.append(logprob_transition.mean().item())
                log_prob += logprob_transition
                log_prob_steps+=1
            if save_chains:
                x_chain[:, i+1] = xt
        
        if ret_logprob:
            if normalize_denoising_horizon:
                log_prob = log_prob/log_prob_steps
            if normalize_act_space_dimension:
                log_prob = log_prob/self.act_dim_total
            if self.logprob_debug_sample:
                transform_logprob=torch.log(1-torch.tanh(x_chain[-1])**2+1e-7).sum(dim=(-2,-1)).mean().item()
                print(f"log_prob_list={log_prob_list}, transform={transform_logprob}")
        
        if ret_logprob:
            if save_chains:
                return (xt, x_chain, log_prob)  
            return (xt, log_prob)
        else:
            if save_chains:
                return (xt, x_chain)
            return xt
      
    # ================= E6: FPO (Flow Policy Optimization) port =================
    # Faithful port of McAllister et al. (arXiv:2507.21053), official code
    # akanazawa/fpo playground/src/flow_policy/fpo.py, into the offline->online
    # fine-tuning setting. Conventions mapped to ReinFlow's (t=0 noise -> t=1
    # data): x_t = (1-t)*eps + t*a, velocity target a - eps ("u" output mode;
    # their default eps-supervised mode available via fpo_output_mode).
    # Their (t, eps) are drawn once per sample at ROLLOUT time; since params do
    # not change between rollout end and update start, drawing them in
    # fpo_prepare_iteration() with pre-update params is mathematically identical.

    def fpo_cfm_per_sample_losses(self, velocity_net, cond, actions, t, eps,
                                  output_mode="u"):
        """
        cond: {'state': (B, To, Do)}; actions: (B, Ta, Da);
        t: (B, N, 1, 1) in [0,1); eps: (B, N, Ta, Da).
        returns per-(sample, draw) CFM losses (B, N).
        """
        B, N = eps.shape[0], eps.shape[1]
        a = actions.unsqueeze(1)                      # (B,1,Ta,Da)
        x_t = (1.0 - t) * eps + t * a                 # (B,N,Ta,Da)
        x_flat = x_t.reshape(B * N, *x_t.shape[2:])
        t_flat = t.reshape(B * N)
        cond_flat = {
            k: v.unsqueeze(1).expand(B, N, *v.shape[1:]).reshape(B * N, *v.shape[1:])
            for k, v in cond.items()
        }
        v_pred = velocity_net.forward(x_flat, t_flat, cond_flat)
        if isinstance(v_pred, tuple):
            v_pred = v_pred[0]
        target = (a - eps).reshape(B * N, *eps.shape[2:])
        if output_mode == "u":
            per = ((v_pred - target) ** 2).mean(dim=(-2, -1))
        elif output_mode == "eps":
            # their "u_but_supervise_as_eps" mapped to our convention:
            # eps_pred = x_t - t*... in THEIR t; in ours: x0_pred = x_t - t*v ... =>
            # eps_pred = x_t - t * v_pred_in_our_conv? Our x_t = (1-t)eps + t a,
            # v = a - eps  =>  eps = x_t - t*v.  Supervise eps_pred vs eps.
            eps_pred = x_flat - t.reshape(B * N, 1, 1) * v_pred
            per = ((eps_pred - eps.reshape(B * N, *eps.shape[2:])) ** 2).mean(dim=(-2, -1))
        else:
            raise ValueError(output_mode)
        return per.reshape(B, N)

    @torch.no_grad()
    def fpo_prepare_iteration(self, obs, chains, n_samples=8, output_mode="u",
                              chunk=8192):
        """Draw (t, eps) once per dataset sample and compute the old-params CFM
        loss (== rollout-time loss; params unchanged since rollout)."""
        actions = chains[:, -1]
        n = actions.shape[0]
        Ta, Da = actions.shape[1], actions.shape[2]
        # discretize_t_for_training=True: t from the K-step inference grid
        grid = torch.linspace(0, 1 - 1 / self.inference_steps, self.inference_steps,
                              device=self.device)
        idx = torch.randint(0, self.inference_steps, (n, n_samples), device=self.device)
        self._fpo_t = grid[idx].reshape(n, n_samples, 1, 1)
        self._fpo_eps = torch.randn(n, n_samples, Ta, Da, device=self.device)
        olds = []
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            olds.append(self.fpo_cfm_per_sample_losses(
                self.actor_ft.policy,
                {k: v[s:e] for k, v in obs.items()},
                actions[s:e], self._fpo_t[s:e], self._fpo_eps[s:e],
                output_mode=output_mode))
        self._fpo_old = torch.cat(olds, dim=0)
        self._fpo_output_mode = output_mode

    def _loss_fpo(self, obs, chains, returns, oldvalues, advantages, fpo_inds,
                  fpo_clip_coef):
        actions = chains[:, -1]
        t = self._fpo_t[fpo_inds]
        eps = self._fpo_eps[fpo_inds]
        old = self._fpo_old[fpo_inds]                 # (B, N)
        new = self.fpo_cfm_per_sample_losses(
            self.actor_ft.policy, obs, actions, t, eps,
            output_mode=self._fpo_output_mode)
        # average_losses_before_exp=True (their default)
        logratio = old.mean(dim=1) - new.mean(dim=1)
        logratio = torch.clamp(logratio, -10, 10)     # safety clamp (codebase-wide)
        ratio = logratio.exp()

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        with torch.no_grad():
            approx_kl = ((ratio - 1) - logratio).mean()
            ratio_metrics = compute_ratio_metrics(
                logratio=logratio, clip_coef=fpo_clip_coef,
                trust_region_mode="ppo", logratio_joint=None)

        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(
            ratio, 1 - fpo_clip_coef, 1 + fpo_clip_coef
        )
        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
        clipfrac = ((ratio - 1.0).abs() > fpo_clip_coef).float().mean().item()

        newvalues = self.critic(obs).view(-1)
        v_loss = 0.5 * ((newvalues - returns) ** 2).mean()
        Q_values = oldvalues.mean().item()

        nan = float('nan')
        entropy_loss = torch.tensor(0.0, device=self.device)
        bc_loss = torch.tensor(0.0, device=self.device)
        return (pg_loss, entropy_loss, v_loss, bc_loss,
                clipfrac, approx_kl.item(), ratio.mean().item(),
                nan, nan, nan, nan, nan, nan,
                nan, Q_values, ratio_metrics)

    def loss(
        self,
        obs,
        chains,
        returns,
        oldvalues,
        advantages,
        oldlogprobs,
        use_bc_loss=False,
        bc_loss_type='W2',
        normalize_denoising_horizon=False,
        normalize_act_space_dimension=False,
        verbose=True,
        clip_intermediate_actions=True,
        account_for_initial_stochasticity=True,
        trust_region_mode="spo",      # "ppo" | "spo" | "spo_uniform" | "aspo" | "fpo"
        spo_clip_coef=0.05,
        fpo_inds=None,
        fpo_clip_coef=0.05
    ):
        if trust_region_mode == "fpo":
            return self._loss_fpo(obs, chains, returns, oldvalues, advantages,
                                  fpo_inds, fpo_clip_coef)

        # ====== LOGPROBS ======
        newlogprobs, entropy, noise_std = self.get_logprobs(
            obs,
            chains,
            get_entropy=True,
            normalize_denoising_horizon=normalize_denoising_horizon,
            normalize_act_space_dimension=normalize_act_space_dimension,
            verbose_entropy_stats=verbose,
            clip_intermediate_actions=clip_intermediate_actions,
            account_for_initial_stochasticity=account_for_initial_stochasticity
        )

        if verbose:
            log.info(f"oldlogprobs.min={oldlogprobs.min():5.3f}, max={oldlogprobs.max():5.3f}, std={oldlogprobs.std():5.3f}")
            log.info(f"newlogprobs.min={newlogprobs.min():5.3f}, max={newlogprobs.max():5.3f}, std={newlogprobs.std():5.3f}")

        # Unnormalized, unclamped joint log ratio of the whole denoising chain.
        # newlogprobs/oldlogprobs may be normalized by the number of logprob steps
        # (K, +1 with initial stochasticity) and by act_dim_total; undo both so
        # Var[log r] is comparable across K (E3 mechanism statistic).
        with torch.no_grad():
            joint_scale = 1.0
            if normalize_denoising_horizon:
                joint_scale *= self.inference_steps + (1 if account_for_initial_stochasticity else 0)
            if normalize_act_space_dimension:
                joint_scale *= self.act_dim_total
            logratio_joint = (newlogprobs - oldlogprobs) * joint_scale

        # Clamp logprobs
        newlogprobs = newlogprobs.clamp(min=self.logprob_min, max=self.logprob_max)
        oldlogprobs = oldlogprobs.clamp(min=self.logprob_min, max=self.logprob_max)

        # ====== ADVANTAGE NORMALIZATION ======
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        if verbose:
            with torch.no_grad():
                log.info(f"Adv mean={advantages.mean():.3f}, std={advantages.std():.3f}")

        # ====== RATIO ======
        logratio = newlogprobs - oldlogprobs
        logratio = torch.clamp(logratio, -10, 10)   # ổn định training
        ratio = logratio.exp()

        # ====== KL & CLIPFRAC ======
        with torch.no_grad():
            approx_kl = ((ratio - 1) - logratio).mean()
            ratio_metrics = compute_ratio_metrics(
                logratio=logratio,
                clip_coef=self.clip_ploss_coef,
                trust_region_mode=trust_region_mode,
                logratio_joint=logratio_joint,
            )

        # ====== POLICY LOSS ======
        if trust_region_mode == "ppo":
            pg_loss1 = -advantages * ratio
            pg_loss2 = -advantages * torch.clamp(
                ratio, 1 - self.clip_ploss_coef, 1 + self.clip_ploss_coef
            )
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            clipfrac = ((ratio - 1.0).abs() > self.clip_ploss_coef).float().mean().item()

        elif trust_region_mode == "spo":
            spo_obj = advantages * ratio - (advantages.abs() / (2.0 * spo_clip_coef)) * (ratio - 1.0) ** 2
            pg_loss = (-spo_obj).mean()

            clipfrac = 0.0

        elif trust_region_mode == "spo_uniform":
            # E2 ablation: quadratic penalty WITHOUT the per-sample |A| weighting.
            # lambda = batch mean of |A| (detached), so the average penalty strength
            # matches full TrustFlow and only the advantage-adaptivity is removed.
            lam = advantages.abs().mean().detach()
            spo_obj = advantages * ratio - (lam / (2.0 * spo_clip_coef)) * (ratio - 1.0) ** 2
            pg_loss = (-spo_obj).mean()

            clipfrac = 0.0

        elif trust_region_mode == "aspo":
            # PPO part
            pg_loss1 = -advantages * ratio
            pg_loss2 = -advantages * torch.clamp(
                ratio, 1 - self.clip_ploss_coef, 1 + self.clip_ploss_coef
            )
            ppo_loss = torch.max(pg_loss1, pg_loss2)

            # SPO part
            spo_obj = advantages * ratio - (advantages.abs() / (2.0 * spo_clip_coef)) * (ratio - 1.0) ** 2
            spo_loss = -spo_obj

            # Combine
            pg_loss = torch.where(advantages > 0, ppo_loss, spo_loss).mean()

            # clipfrac chỉ tính phần PPO
            positive_mask = advantages > 0
            if positive_mask.any():
                clipfrac = ((ratio - 1.0).abs() > self.clip_ploss_coef)[positive_mask].float().mean().item()
            else:
                clipfrac = 0.0

        else:
            raise ValueError(f"Invalid trust_region_mode: {trust_region_mode}")

        # ====== VALUE LOSS ======
        newvalues = self.critic(obs).view(-1)
        v_loss = 0.5 * ((newvalues - returns) ** 2).mean()

        if self.clip_vloss_coef:
            v_clipped = torch.clamp(
                newvalues,
                oldvalues - self.clip_vloss_coef,
                oldvalues + self.clip_vloss_coef
            )
            v_loss = 0.5 * torch.max(
                (newvalues - returns) ** 2,
                (v_clipped - returns) ** 2
            ).mean()

        # ====== ENTROPY ======
        entropy_loss = -entropy.mean()

        # ====== BC LOSS ======
        bc_loss = 0.0
        if use_bc_loss:
            if bc_loss_type == 'W2':
                z = torch.zeros(
                    (obs['state'].shape[0], self.horizon_steps, self.action_dim),
                    device=self.device
                )
                a_old = self.actor_old.sample_action(
                    cond=obs,
                    inference_steps=self.inference_steps,
                    clip_intermediate_actions=True,
                    act_range=[self.act_min, self.act_max],
                    z=z
                )
                a_new = self.actor_ft.policy.sample_action(
                    cond=obs,
                    inference_steps=self.inference_steps,
                    clip_intermediate_actions=True,
                    act_range=[self.act_min, self.act_max],
                    z=z
                )
                bc_loss = F.mse_loss(a_old.detach(), a_new)
            else:
                raise NotImplementedError

        return (
            pg_loss,
            entropy_loss,
            v_loss,
            bc_loss,
            clipfrac,
            approx_kl.item(),
            ratio.mean().item(),
            oldlogprobs.min(),
            oldlogprobs.max(),
            oldlogprobs.std(),
            newlogprobs.min(),
            newlogprobs.max(),
            newlogprobs.std(),
            noise_std.item(),
            newvalues.mean().item(),
            ratio_metrics,
        )



