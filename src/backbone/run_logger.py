# -*- coding: utf-8 -*-
"""Training path without evaluation during training, a checkpoint every 10k steps, and loggers per update (loss,
gradient, KL, log std) and per rollout (episode outcomes, reward). The loggers use no RNG, so training results are
unchanged."""
from __future__ import annotations

import os
import csv
import json
import math
import time
import traceback

import numpy as np

import backbone_utils as U

HER_LOG_STATE = {"p": None, "n": 0, "row": None, "active_id": None}
HER_COLUMNS = ["update", "timesteps", "lr", "clip_range", "n_orig", "n_her", "n_minibatch", "epoch_done", "stop_kl",
               "loss_policy", "loss_value", "entropy", "approx_kl", "frac_clip", "loss_total", "norm_grad_total_pre_clip",
               "frac_minibatch_clipped", "n_minibatch_grad", "gn_ppo", "gn_entropy", "gn_total_actor", "n_step_optimizer",
               "log_std_v_post", "log_std_w_post"]
EP_COLUMNS = ["update", "timesteps", "n_ep_done", "n_success", "n_collision", "n_timeout", "frac_success", "frac_collision",
              "len_ep_mean", "return_ep_mean", "n_ep_cumulative", "n_success_cumulative", "n_collision_cumulative",
              "n_timeout_cumulative", "n_step_rollout", "n_reward_not_valid", "reward_min", "reward_max", "n_reward_progress"]
DN_COLUMNS = ["update", "timesteps", "n_orig", "n_minibatch_per_epoch", "adam_max", "n_adam", "adam_cumulative", "stop_kl",
              "target_kl", "use_her", "n_her_loss", "term_active", "stop_kl_loss"]


def _adam(model):
    n = 0
    opt = model.policy.optimizer
    for grp in opt.param_groups:
        for p in grp["params"]:
            s = opt.state.get(p)
            if s and "step" in s:
                n = max(n, int(float(s["step"])))
    return n


def _write_row(p, column, row):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=column, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in column})


# ---------------------------------------------------------------------------------------------------------------
# (4) instrumented HERPPO.train
# ---------------------------------------------------------------------------------------------------------------
def _actor_params(self):
    import torch as th
    p = self.policy
    out = list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())
    if isinstance(getattr(p, "log_std", None), th.nn.Parameter):
        out.append(p.log_std)
    return out


def train_herppo_logged(self):
    import torch as th
    import torch.nn.functional as F
    log_enabled = HER_LOG_STATE["active_id"] == id(self) and bool(HER_LOG_STATE["p"])
    self.policy.set_training_mode(True)
    self._update_learning_rate(self.policy.optimizer)
    clip_range = self.clip_range(self._current_progress_remaining)
    rb = self.rollout_buffer
    od, ad = rb.observations.shape[-1], rb.actions.shape[-1]

    # original transitions (with SB3-computed advantages / returns / old log-probs)
    o_obs = rb.observations.reshape(-1, od); o_act = rb.actions.reshape(-1, ad)
    o_lp = rb.log_probs.reshape(-1); o_adv = rb.advantages.reshape(-1); o_ret = rb.returns.reshape(-1)

    her = self._build_her(np.array(rb.observations), np.array(rb.actions), np.array(rb.episode_starts))
    if her is not None:
        h_obs, h_act, h_lp, h_adv, h_ret = her
        obs = np.concatenate([o_obs, h_obs]); act = np.concatenate([o_act, h_act])
        oldlp = np.concatenate([o_lp, h_lp]); adv = np.concatenate([o_adv, h_adv]); ret = np.concatenate([o_ret, h_ret])
    else:
        obs, act, oldlp, adv, ret = o_obs, o_act, o_lp, o_adv, o_ret

    dev = self.device
    obs_t = th.as_tensor(obs, device=dev); act_t = th.as_tensor(act, device=dev)
    oldlp_t = th.as_tensor(oldlp, device=dev); adv_t = th.as_tensor(adv, device=dev); ret_t = th.as_tensor(ret, device=dev)
    N = obs_t.shape[0]; bs = self.batch_size; idx = np.arange(N); go = True
    if log_enabled:                                                       # logger
        accum, gaccum = {}, {}
        n_mb = n_grad_mb = stop_kl = epochs_done = n_step = 0

        def accumulate(k, v):
            accum[k] = accum.get(k, 0.0) + float(v)

    for _ in range(self.n_epochs):
        np.random.shuffle(idx)
        for s in range(0, N, bs):
            b = th.as_tensor(idx[s:s + bs], device=dev)
            values, logp, entropy = self.policy.evaluate_actions(obs_t[b], act_t[b])
            values = values.flatten()
            a = adv_t[b]
            if self.normalize_advantage and len(a) > 1:
                a = (a - a.mean()) / (a.std() + 1e-8)
            ratio = th.exp(logp - oldlp_t[b])
            pl = -th.min(a * ratio, a * th.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
            vl = F.mse_loss(ret_t[b], values)
            el = -th.mean(entropy) if entropy is not None else -logp.mean()
            loss = pl + self.ent_coef * el + self.vf_coef * vl
            with th.no_grad():
                lr = logp - oldlp_t[b]
                approx_kl = th.mean((th.exp(lr) - 1) - lr).item()
            if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                go = False
                if log_enabled:
                    stop_kl = 1
                break
            if log_enabled:                                               # logger (no RNG, no side effects)
                with th.no_grad():
                    n_mb += 1
                    accumulate("loss_policy", pl); accumulate("loss_value", vl); accumulate("entropy", -el)
                    accumulate("approx_kl", approx_kl)
                    accumulate("frac_clip", th.mean((th.abs(ratio - 1) > clip_range).float()))
                    accumulate("loss_total", loss)
                if n_grad_mb == 0:
                    params = _actor_params(self)
                    for name, t in (("ppo", pl), ("entropy", self.ent_coef * el), ("total_actor", loss)):
                        gs = th.autograd.grad(t, params, retain_graph=True, allow_unused=True)
                        v = th.cat([(g if g is not None else th.zeros_like(p_)).reshape(-1) for g, p_ in zip(gs, params)])
                        gaccum["gn_" + name] = float(v.norm())
                    n_grad_mb += 1
            self.policy.optimizer.zero_grad(); loss.backward()
            tn = th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            if log_enabled:
                accumulate("norm_grad_total_pre_clip", tn)
                accumulate("frac_minibatch_clipped", float(float(tn) > self.max_grad_norm))
            self.policy.optimizer.step()
            if log_enabled:
                n_step += 1
        if log_enabled and go:
            epochs_done += 1
        if not go:
            break
    if log_enabled:                                                       # one row per update
        nan = float("nan")
        row = {k: (v / n_mb if n_mb else nan) for k, v in accum.items()}
        row.update(gaccum)
        ls_ = getattr(self.policy, "log_std", None)
        row.update(update=HER_LOG_STATE["n"], timesteps=int(self.num_timesteps),
                     lr=float(self.policy.optimizer.param_groups[0]["lr"]), clip_range=float(clip_range),
                     n_orig=int(o_obs.shape[0]), n_her=int(N - o_obs.shape[0]), n_minibatch=n_mb, epoch_done=epochs_done,
                     stop_kl=stop_kl, n_minibatch_grad=n_grad_mb, n_step_optimizer=n_step,
                     log_std_v_post=(float(ls_.detach()[0]) if ls_ is not None else nan),
                     log_std_w_post=(float(ls_.detach()[1]) if ls_ is not None else nan))
        HER_LOG_STATE["row"] = row
        HER_LOG_STATE["n"] += 1
        _write_row(HER_LOG_STATE["p"], HER_COLUMNS, row)


SB3_TESTED_VERSION = "2.8.0"
PPO_ORIG = {}


def train_ppo_log(self) -> None:
    import torch as th
    from gymnasium import spaces
    from torch.nn import functional as F
    from stable_baselines3.common.utils import explained_variance
    log_enabled = HER_LOG_STATE["active_id"] == id(self) and bool(HER_LOG_STATE["p"])
    # Switch to train mode (this affects batch norm / dropout)
    self.policy.set_training_mode(True)
    # Update optimizer learning rate
    self._update_learning_rate(self.policy.optimizer)
    # Compute current clip range
    clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
    # Optional: clip range for the value function
    if self.clip_range_vf is not None:
        clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

    entropy_losses = []
    pg_losses, value_losses = [], []
    clip_fractions = []

    continue_training = True
    if log_enabled:                                                       # logger
        accum, gaccum = {}, {}
        n_mb = n_grad_mb = stop_kl = epochs_done = n_step = 0

        def accumulate(k, v):
            accum[k] = accum.get(k, 0.0) + float(v)
    # train for n_epochs epochs
    for epoch in range(self.n_epochs):
        approx_kl_divs = []
        # Do a complete pass on the rollout buffer
        for rollout_data in self.rollout_buffer.get(self.batch_size):
            actions = rollout_data.actions
            if isinstance(self.action_space, spaces.Discrete):
                # Convert discrete action from float to long
                actions = rollout_data.actions.long().flatten()

            values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
            values = values.flatten()
            # Normalize advantage
            advantages = rollout_data.advantages
            # Normalization does not make sense if mini batchsize == 1, see GH issue #325
            if self.normalize_advantage and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # ratio between old and new policy, should be one at the first iteration
            ratio = th.exp(log_prob - rollout_data.old_log_prob)

            # clipped surrogate loss
            policy_loss_1 = advantages * ratio
            policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
            policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

            # Logging
            pg_losses.append(policy_loss.item())
            clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
            clip_fractions.append(clip_fraction)

            if self.clip_range_vf is None:
                # No clipping
                values_pred = values
            else:
                # Clip the difference between old and new value
                # NOTE: this depends on the reward scaling
                values_pred = rollout_data.old_values + th.clamp(
                    values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                )
            # Value loss using the TD(gae_lambda) target
            value_loss = F.mse_loss(rollout_data.returns, values_pred)
            value_losses.append(value_loss.item())

            # Entropy loss favor exploration
            if entropy is None:
                # Approximate entropy when no analytical form
                entropy_loss = -th.mean(-log_prob)
            else:
                entropy_loss = -th.mean(entropy)

            entropy_losses.append(entropy_loss.item())

            loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

            # Calculate approximate form of reverse KL Divergence for early stopping
            # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
            # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
            # and Schulman blog: http://joschu.net/blog/kl-approx.html
            with th.no_grad():
                log_ratio = log_prob - rollout_data.old_log_prob
                approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                approx_kl_divs.append(approx_kl_div)

            if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                continue_training = False
                if log_enabled:
                    stop_kl = 1
                if self.verbose >= 1:
                    print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                break

            if log_enabled:                                               # logger (no RNG, no side effects)
                n_mb += 1
                accumulate("loss_policy", pg_losses[-1]); accumulate("loss_value", value_losses[-1]); accumulate("entropy", -entropy_losses[-1])
                accumulate("approx_kl", float(approx_kl_div)); accumulate("frac_clip", clip_fraction); accumulate("loss_total", loss.item())
                if n_grad_mb == 0:
                    params = _actor_params(self)
                    for name, t in (("ppo", policy_loss), ("entropy", self.ent_coef * entropy_loss), ("total_actor", loss)):
                        gs = th.autograd.grad(t, params, retain_graph=True, allow_unused=True)
                        v = th.cat([(g if g is not None else th.zeros_like(p_)).reshape(-1) for g, p_ in zip(gs, params)])
                        gaccum["gn_" + name] = float(v.norm())
                    n_grad_mb += 1
            # Optimization step
            self.policy.optimizer.zero_grad()
            loss.backward()
            # Clip grad norm
            tn = th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            if log_enabled:
                accumulate("norm_grad_total_pre_clip", tn)
                accumulate("frac_minibatch_clipped", float(float(tn) > self.max_grad_norm))
            self.policy.optimizer.step()
            if log_enabled:
                n_step += 1

        self._n_updates += 1
        if log_enabled and continue_training:
            epochs_done += 1
        if not continue_training:
            break

    explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

    # Logs
    self.logger.record("train/entropy_loss", np.mean(entropy_losses))
    self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
    self.logger.record("train/value_loss", np.mean(value_losses))
    self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
    self.logger.record("train/clip_fraction", np.mean(clip_fractions))
    self.logger.record("train/loss", loss.item())
    self.logger.record("train/explained_variance", explained_var)
    if hasattr(self.policy, "log_std"):
        self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

    self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
    self.logger.record("train/clip_range", clip_range)
    if self.clip_range_vf is not None:
        self.logger.record("train/clip_range_vf", clip_range_vf)
    if log_enabled:                                                       # one row per update (also the LAST update,
        nan = float("nan")                                          #  which SB3 never dumps to progress.csv)
        row = {k: (v / n_mb if n_mb else nan) for k, v in accum.items()}
        row.update(gaccum)
        ls_ = getattr(self.policy, "log_std", None)
        row.update(update=HER_LOG_STATE["n"], timesteps=int(self.num_timesteps),
                     lr=float(self.policy.optimizer.param_groups[0]["lr"]), clip_range=float(clip_range),
                     n_orig=int(self.rollout_buffer.buffer_size * self.rollout_buffer.n_envs), n_her=0, n_minibatch=n_mb,
                     epoch_done=epochs_done, stop_kl=stop_kl, n_minibatch_grad=n_grad_mb, n_step_optimizer=n_step,
                     log_std_v_post=(float(ls_.detach()[0]) if ls_ is not None else nan),
                     log_std_w_post=(float(ls_.detach()[1]) if ls_ is not None else nan))
        HER_LOG_STATE["row"] = row                                  # (no model attribute: PPO zip data unchanged)
        HER_LOG_STATE["n"] += 1
        _write_row(HER_LOG_STATE["p"], HER_COLUMNS, row)


def install_ppo():
    """Replace stable_baselines3.PPO.train with train_ppo_log (SB3 PPO class only; HERPPO/PaperVariantHERPPO override
    train themselves and do not call super().train()). This instrumented copy follows PPO.train of SB3 2.8.0. Idempotent."""
    from stable_baselines3 import PPO
    if PPO_ORIG.get("installed"):
        return PPO
    orig = PPO.train
    if orig.__qualname__ != "PPO.train" or orig.__module__ != "stable_baselines3.ppo.ppo":
        raise RuntimeError("[bb] PPO.train is not the original SB3 function: %s %s" % (orig.__qualname__, orig.__module__))
    import stable_baselines3
    if stable_baselines3.__version__ != SB3_TESTED_VERSION:
        import warnings
        warnings.warn("stable-baselines3 %s is installed; the instrumented PPO.train in run_logger follows version %s. Results may differ from the paper." % (stable_baselines3.__version__, SB3_TESTED_VERSION))
    PPO.train = train_ppo_log
    PPO_ORIG.update(installed=True, train=orig)
    return PPO


def install_her(PH):
    """Replace ppo_her.HERPPO.train with train_herppo_logged. MUST run before her_variants.install. Idempotent."""
    H = PH.HERPPO
    if getattr(PH, "_bb_log_installed", False):
        return PH
    if getattr(PH, "_hv_installed", False):
        raise RuntimeError("[bb] run_logger.install_her must be called BEFORE her_variants.install")
    orig = H.train
    if orig.__qualname__ != "HERPPO.train" or orig.__module__ != "ppo_her":
        raise RuntimeError("[bb] HERPPO.train is not the original ppo_her function: " + orig.__qualname__)
    H.train = train_herppo_logged
    PH._bb_log_installed = True
    PH._bb_train_her_orig = orig
    return PH


def activate_her(model, p_csv):
    if os.path.exists(p_csv):
        os.replace(p_csv, p_csv + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
    HER_LOG_STATE.update(p=p_csv, n=0, row=None, active_id=id(model))


# ---------------------------------------------------------------------------------------------------------------
# (2) checkpoints without eval, (3) rollout logger
# ---------------------------------------------------------------------------------------------------------------
def ckpt_cb_class(T):
    base = T.CurveCB_b5L1

    class CkptNoEvalCB(base):
        """CurveCB_b5L1 (runner timing logger) WITHOUT eval; saves a checkpoint every ckpt_every steps."""

        def __init__(self, dir_run, run, ckpt_every=U.CKPT_EVERY, ckpt_steps=None):
            super().__init__(None, 0.0, 0.0, 0.0, 0, 10 ** 15)
            self.dir_ckpt = os.path.join(dir_run, "models", "ckpt")
            self.run = run
            self.ckpt_every = int(ckpt_every)
            self.ckpt_steps = set(int(x) for x in (ckpt_steps or U.CKPT_STEPS))
            self.saved_ckpts = []

        def _do_eval(self):
            raise RuntimeError("[bb] evaluation during training is not used (the model is tested after training, test C)")

        def _on_step(self):
            n = int(self.num_timesteps)
            if n in self.ckpt_steps and not any(d["timesteps"] == n for d in self.saved_ckpts):
                t = time.perf_counter()
                os.makedirs(self.dir_ckpt, exist_ok=True)
                p = os.path.join(self.dir_ckpt, self.run + "_ckpt%06d.zip" % n)
                T.save_model(self.model, p)
                ts = time.perf_counter() - t
                self.w["save"] += ts
                if self._inside:
                    self.w["save_in"] += ts
                self.saved_ckpts.append(dict(timesteps=n, file=os.path.basename(p), n_update_before=(n - 1) // 2048, save_time_s=ts))
                self._write(self._snap("ckpt"))
            return True

    return CkptNoEvalCB


def rollout_logger_class():
    from stable_baselines3.common.callbacks import BaseCallback

    class RolloutLogger(BaseCallback):
        def __init__(self, scheme, p_ep, p_dn=None, method_name=None):
            super().__init__()
            self.scheme, self.p_ep, self.p_dn, self.method_name = scheme, p_ep, p_dn, method_name
            self.k = 0
            self.totals = dict(ep=0, succ=0, tab=0, to=0)
            self.a0 = None
            self.n_violations = 0
            self.example_violation = []
            self.d_prev = None
            self.max_dense_diff = 0.0

        def _env_distance(self, i):
            b = self.training_env.envs[i].unwrapped
            return float(np.linalg.norm(np.asarray(b.goal, np.float64) - np.asarray(b.pos, np.float64))), float(b.k)

        def _on_rollout_start(self):
            self._close_update()
            self.ep_len, self.ep_ret = [], []
            self.n_succ = self.n_coll = self.n_to = self.n_ep = 0
            self.n_step = 0
            self.n_wrong = 0
            self.rmin, self.rmax = float("inf"), float("-inf")
            self.n_prog = 0
            if U.is_dense(self.scheme):
                self.d_prev = [self._env_distance(i)[0] for i in range(self.training_env.num_envs)]

        def _on_step(self):
            infos, dones = self.locals["infos"], self.locals["dones"]
            rw = np.asarray(self.locals["rewards"], np.float64)
            self.n_step += len(infos)
            for i, inf in enumerate(infos):
                r = float(rw[i])
                ev = inf.get("event")
                self.rmin, self.rmax = min(self.rmin, r), max(self.rmax, r)
                if self.scheme == "sparse":
                    ok = (r == 1.0 and ev == "goal") or (r == -1.0 and ev == "collision") or (r == 0.0 and ev not in ("goal", "collision"))
                else:
                    if ev == "goal":
                        ok = r == 1.0
                    elif ev == "collision":
                        ok = r == -1.0
                    else:
                        d = float(np.linalg.norm(np.asarray(inf["desired_goal"], np.float64) - np.asarray(inf["achieved_goal"], np.float64)))
                        k = self._env_distance(i)[1]
                        expected = float(np.float32(U.step_penalty(self.scheme) + U.DENSE_PROGRESS_COEF * (self.d_prev[i] - d) / k))
                        self.max_dense_diff = max(self.max_dense_diff, abs(r - expected))
                        ok = r == expected
                        self.n_prog += int(r != float(np.float32(U.step_penalty(self.scheme))))
                    self.d_prev[i] = self._env_distance(i)[0]               # after the step (after auto-reset if done)
                if not ok:
                    self.n_wrong += 1
                    if len(self.example_violation) < 5:
                        self.example_violation.append(dict(timesteps=int(self.num_timesteps), env=i, r=r, event=ev))
                if bool(dones[i]):
                    self.n_ep += 1
                    if ev == "goal":
                        self.n_succ += 1
                    elif ev == "collision":
                        self.n_coll += 1
                    elif bool(inf.get("TimeLimit.truncated", False)):
                        self.n_to += 1
                    e = inf.get("episode")
                    if e is not None:
                        self.ep_len.append(float(e["l"]))
                        self.ep_ret.append(float(e["r"]))
            return True

        def _on_rollout_end(self):
            for k_, v in (("ep", self.n_ep), ("succ", self.n_succ), ("tab", self.n_coll), ("to", self.n_to)):
                self.totals[k_] += v
            nan = float("nan")
            row = dict(update=self.k, timesteps=int(self.num_timesteps), n_ep_done=self.n_ep, n_success=self.n_succ,
                       n_collision=self.n_coll, n_timeout=self.n_to, frac_success=(self.n_succ / self.n_ep if self.n_ep else nan),
                       frac_collision=(self.n_coll / self.n_ep if self.n_ep else nan),
                       len_ep_mean=(float(np.mean(self.ep_len)) if self.ep_len else nan),
                       return_ep_mean=(float(np.mean(self.ep_ret)) if self.ep_ret else nan), n_ep_cumulative=self.totals["ep"],
                       n_success_cumulative=self.totals["succ"], n_collision_cumulative=self.totals["tab"], n_timeout_cumulative=self.totals["to"],
                       n_step_rollout=self.n_step, n_reward_not_valid=self.n_wrong, reward_min=self.rmin, reward_max=self.rmax,
                       n_reward_progress=self.n_prog)
            _write_row(self.p_ep, EP_COLUMNS, row)
            self.n_violations += self.n_wrong
            if self.n_wrong:
                raise RuntimeError(
                                   "[bb] TECHNICAL STOP reward scheme %s: %d steps break the reward rule (examples %s; "
                                   "max |r - dense formula| %.3g)"
                                   % (self.scheme, self.n_wrong, json.dumps(self.example_violation), self.max_dense_diff))
            if U.is_dense(self.scheme) and self.n_step >= 2048 and self.n_prog == 0:
                raise RuntimeError("[bb] TECHNICAL STOP: dense scheme but no progress reward in this rollout")
            self.a0 = (_adam(self.model), int(self.num_timesteps))
            self.k += 1

        def _close_update(self):
            """Write the `update_dn` row for the train() call after the last rollout (dense)."""
            if self.a0 is None or self.p_dn is None:
                self.a0 = None
                return
            a0, timesteps = self.a0
            self.a0 = None
            m = self.model
            a1 = _adam(m)
            n_orig = int(m.n_steps) * int(m.n_envs)
            br = getattr(m, "_last_loss_row", None)
            n_her_loss = None
            terms = []
            loss_kl_stop = None
            if br is not None:
                n_her_loss = int(br.get("n_her", -1))
                loss_kl_stop = int(br.get("stop_kl", 0))
                for s_ in ("caps_t", "caps_s", "jacx", "gradcaps_t", "az_before_lambda", "loss_limit"):
                    v = br.get(s_)
                    if v is not None and not (isinstance(v, float) and math.isnan(v)):
                        terms.append(s_)
            n_mb = int(math.ceil(n_orig / float(m.batch_size)))
            row = dict(update=self.k - 1, timesteps=timesteps, n_orig=n_orig, n_minibatch_per_epoch=n_mb,
                       adam_max=int(m.n_epochs) * n_mb, n_adam=a1 - a0, adam_cumulative=a1,
                       stop_kl=int((a1 - a0) < int(m.n_epochs) * n_mb),
                       target_kl=("" if m.target_kl is None else float(m.target_kl)), use_her=int(bool(getattr(m, "use_her", False))),
                       n_her_loss=("" if n_her_loss is None else n_her_loss), term_active="|".join(terms),
                       stop_kl_loss=("" if loss_kl_stop is None else loss_kl_stop))
            _write_row(self.p_dn, DN_COLUMNS, row)
            problems = []
            if bool(getattr(m, "use_her", False)):
                problems.append("use_her True")
            if self.method_name != "PPO":
                if br is None:
                    problems.append("PaperVariantHERPPO loss row is missing")
                else:
                    if n_her_loss != 0:
                        problems.append("loss n_her %r != 0" % n_her_loss)
                    expected = {"GCP": ["gradcaps_t"], "JACX": ["jacx"]}.get(self.method_name)
                    if self.method_name == "CAPSL2":
                        b = m.bb_weights
                        expected = (["caps_t"] if b["lambda_t"] > 0 else []) + (["caps_s"] if b["lambda_s"] > 0 else [])
                    if self.method_name in U.AZ_METHODS:
                        import antizigzag as AZ
                        import ppo_her as PH_
                        b = U.normalize_weights(self.method_name, m.bb_weights)
                        expected = sorted(AZ.term_expected(self.method_name, b))  # backbone terms + az_before_lambda (= sparse)
                        problems += PH_._bb_funcs["check_az"](m, br, b)  # per-update AZ invariants (= sparse check_az)
                    if int(br.get("n_minibatch", 0)) > 0 and sorted(terms) != sorted(expected):
                        problems.append("PURITY terms %s != %s" % (terms, expected))
                    if loss_kl_stop != row["stop_kl"]:
                        problems.append("loss stop_kl %r != value inferred from Adam %r" % (loss_kl_stop, row["stop_kl"]))
            elif m.target_kl is not None or row["stop_kl"]:
                problems.append("PPO dense: target_kl %r / stop %r (must be None / 0)" % (m.target_kl, row["stop_kl"]))
            if problems:
                raise RuntimeError("[bb] TECHNICAL STOP dense update %d: %s" % (self.k - 1, "; ".join(problems)))

        def _on_training_end(self):
            self._close_update()

    return RolloutLogger


# ---------------------------------------------------------------------------------------------------------------
# (1) training path without eval
# ---------------------------------------------------------------------------------------------------------------
TRAIN_INFO = {}


def install_train_one(T, scheme, method_name):
    """Replace T._train_one with train_one_bb (once per process)."""
    def train_one_bb(task):
        env, reward, method, seed = task
        run = f"{method}_{T.CFG['infix_run']}_{reward}_{env}_s{seed}"
        ROOT = T.ROOT
        for d in ("training_reward", "models"):
            os.makedirs(os.path.join(ROOT, d), exist_ok=True)
        finp = os.path.join(ROOT, "models", run + "_final.zip")
        if os.path.exists(finp) and os.path.getsize(finp) > 0:
            return (run, "skip", 0.0, None)
        try:
            import torch
            from stable_baselines3.common.logger import configure as sb3_configure
            from stable_baselines3.common.callbacks import CallbackList
            torch.set_num_threads(1)
            if reward != scheme or method != method_name:
                raise RuntimeError("[bb] task %s/%s != run %s/%s" % (reward, method, scheme, method_name))
            app = T.build_app(reward)
            spec = T.spec_for(env)
            spec_train = T.noise_spec_for("train")
            spec_eval = T.noise_spec_for("eval")
            if spec_train is not None or spec_eval is not None:
                raise RuntimeError("[bb] training/eval noise must be None (IDEAL condition)")
            venv = T.make_train_venv(app, spec, seed, reward, method=method, noise=spec_train)
            model = T.build_model(method, reward, venv, seed, app)
            if T.CFG.get("log_loss") and hasattr(model, "log_loss"):
                pr = T.loss_path(run)
                if os.path.exists(pr):
                    os.replace(pr, pr + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
                model.log_loss = pr
                model.log_grad = T.CFG.get("log_grad", False)
            elif type(model).__name__ == "HERPPO":
                activate_her(model, T.loss_path(run))
            elif type(model).__name__ == "PPO":
                if type(model).train is not train_ppo_log:
                    raise RuntimeError("[bb] PPO.train has not been replaced by train_ppo_log (run_logger.install_ppo)")
                activate_her(model, T.loss_path(run))
            else:
                raise RuntimeError("[bb] model %s has no per-update loss logger" % type(model).__name__)
            model.set_logger(sb3_configure(os.path.join(ROOT, "training_reward", run), ["csv"]))
            lck = os.environ.get("BB_CKPT_STEP_EVAL")
            lck = [int(x) for x in lck.split(",")] if lck else None
            cb = ckpt_cb_class(T)(ROOT, run, ckpt_steps=lck)
            TRAIN_INFO["ckpt_step_eval"] = lck
            pe = os.path.join(ROOT, "train_ep", run + ".csv")
            pdn = os.path.join(ROOT, "update_dn", run + ".csv") if U.is_dense(scheme) else None
            for p_ in (pe, pdn):
                if p_ and os.path.exists(p_):
                    os.replace(p_, p_ + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
            pcr = rollout_logger_class()(scheme, pe, pdn, method_name)
            if os.environ.get("BB_SAVE_INITIAL") == "1":              # optional: save the initial model (no RNG)
                pa = os.path.join(ROOT, "models", "initial", run + "_initial.zip")
                T.save_model(model, pa)
                TRAIN_INFO["save_initial"] = pa
            t0 = time.time()
            model.learn(int(app.train.total_steps), callback=CallbackList([cb, pcr]), reset_num_timesteps=True, log_interval=1)
            T.save_model(model, finp)
            T._write_noise_note(run, venv, spec_train, spec_eval, seed, cb)
            T._write_variant_note(run, model)
            try:
                venv.close()
            except Exception:
                pass
            TRAIN_INFO.update(ckpt=cb.saved_ckpts, n_violation_reward=pcr.n_violations, n_rollout=pcr.k,
                              max_delta_reward_dense=(pcr.max_dense_diff if U.is_dense(scheme) else None),
                              num_timesteps=int(model.num_timesteps), n_row_loss_her=HER_LOG_STATE["n"])
            wall = time.time() - t0
            return (run, "done", wall, None)
        except Exception:
            traceback.print_exc()
            TRAIN_INFO["error"] = traceback.format_exc()[-3000:]
            return (run, "error", 0.0, None)

    if not hasattr(T, "_train_one_orig"):
        T._train_one_orig = T._train_one
    T._train_one = train_one_bb
    T._bb_train_one = True
    return T
