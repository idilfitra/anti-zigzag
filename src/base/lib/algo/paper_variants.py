"""PaperVariantHERPPO: one PPO(+HER) class for all smoothers in the policy loss (CAPS-L2, Grad-CAPS, Action-Jacobian,
and the AZ term: lambda_zig * mean(g * penalty) over consecutive step pairs), so all methods share one code path."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # algo/ folder

import csv  # loss component logger

import numpy as np
import torch as th
import torch.nn.functional as F

from caps_her import CAPSHERPPO
from az_variants import AZ_OPTIONS, normalize_options, az_penalty  # AZ variant framework
from az_variants import sr_mean, factor_competence, loss_limit  # lambda_k + bound loss on the action mean

# loss logger CSV columns (one row per update = per train() call)
LOSS_COLUMNS = [
    "update", "timesteps", "lr", "clip_range", "lambda_zig", "factor_schedule", "lambda_zig_effective",
    "n_orig", "n_her", "n_pair", "n_minibatch", "epoch_done", "stop_kl",
    # mean over the minibatches USED for optimizer steps (dry run: all computed minibatches)
    "loss_policy", "loss_value", "entropy", "approx_kl", "frac_clip",
    "caps_t", "caps_t_x_lambda", "caps_s", "caps_s_x_lambda",
    "az_no_gate", "az_before_lambda", "az_after_lambda", "gate_az_mean",
    "loss_total", "norm_grad_total_pre_clip", "frac_minibatch_clipped",
    # pre-update statistics over the ENTIRE original rollout (policy before the update, mean mu)
    "v_mean_action", "v_mean_frac_vmax", "abs_w_mean", "abs_w_mean_clean", "v_executed_frac_vmax",
    "log_std_v", "log_std_w",
    "frac_reversed", "frac_reversed_gated", "frac_reversed_clean",
    "gate_noise_mean", "gate_clean_mean", "az_full_noise", "az_full_clean",
    # gradient norms w.r.t. ACTOR parameters (mean over measured minibatches; only if log_grad)
    "n_minibatch_grad", "gn_ppo", "gn_entropy", "gn_caps_t", "gn_caps_s", "gn_az", "gn_total_actor",
    "cos_az_ppo", "cos_az_caps",
    # norm of the gradient MEAN across measured minibatches (equals gn_* if only 1 minibatch is measured)
    "gnm_ppo", "gnm_entropy", "gnm_caps_t", "gnm_caps_s", "gnm_az", "gnm_total_actor",
    # competence-based lambda (SRbar = mean of ep_success_buffer at this train() call; lambda_k =
    # lambda USED by the AZ term = lambda_zig * factor_schedule * factor_competence = lambda_zig_effective)
    "sr_mean", "n_buffer_success", "factor_competence", "lambda_k",
    # Gaussian mean bound loss (minibatch mean; n_row_limit = NUMBER of PPO minibatch obs rows
    # used, = epoch_done x (n_orig + n_her) without a KL stop); gn_/gnm_limit like the other gn_*
    "loss_limit", "loss_limit_x_cb", "frac_mu_outside_limit", "n_row_limit", "gn_limit", "gnm_limit",
    # log sigma floor: min log_std AFTER each optimizer.step (+ clamp), number of steps where the clamp
    # was active, log_std after this update
    "n_step_optimizer", "n_step_floor_active", "log_std_min_post", "log_std_v_post", "log_std_w_post",
    # other backbone terms (minibatch mean; empty when the term is off): Action-Jacobian
    # jacx = E||d mu/d s||_F^2, jacx_x_w = jacx_w * jacx; Grad-CAPS temporal gradcaps_t (Eq. 18), x lambda_gc;
    # actor gradient norm per term (gn_/gnm_ as above) and cosine of AZ vs the sum of ALL active backbone terms
    # (caps_t + caps_s + jacx + gradcaps)
    "jacx", "jacx_x_w", "gradcaps_t", "gradcaps_t_x_lambda", "gn_jacx", "gn_gradcaps", "gnm_jacx", "gnm_gradcaps",
    "cos_az_backbone",
]


class PaperVariantHERPPO(CAPSHERPPO):
    """PPO with optional smoothness terms in the policy loss: CAPS (temporal and spatial), exact
    Action-Jacobian, Grad-CAPS, and the AZ term (gated omega sign penalty).

    Grad-CAPS (Lee, Cao et al. 2024, arXiv:2407.04315, Eq. 18): replaces the CAPS
    temporal term with the displacement-normalized 2nd-order difference
        L_temp = ||da_t - da_{t+1}||_2 * tanh(1/(delta_t + eps)),  delta_t = a_{t+1} - a_{t-1}
    For vector actions we read the normalizer as 1/(||delta_t||_2 + eps) (the paper's examples
    are scalar; norm-of-elementwise-reciprocal would explode whenever ANY component is still).
    Computed on the policy mean at REAL consecutive state triples, like all other terms here."""

    def __init__(self, *args, caps_unsquared=False, jacx_w=0.0,
                 gradcaps_lambda=0.0, gradcaps_eps=1e-2,
                 lambda_zig=0.0, zig_tanh=True, gate_zig=True,
                 gate_goaldist=True, goaldist_thr=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.caps_unsquared = bool(caps_unsquared)
        self.jacx_w = float(jacx_w)                  # (2) exact ||J||_F^2 weight (0 = off)
        self.gradcaps_lambda = float(gradcaps_lambda)  # (3) Grad-CAPS temporal weight (0 = off)
        self.gradcaps_eps = float(gradcaps_eps)
        # (4) AZ term (gated omega sign penalty)
        self.lambda_zig = float(lambda_zig)
        self.zig_tanh = bool(zig_tanh)
        self.gate_zig = bool(gate_zig)
        self.gate_goaldist = bool(gate_goaldist)
        self.goaldist_thr = float(goaldist_thr)
        # AZ variant options (defaults = exactly the original AZ); changed via set_az_variant(**opts)
        for _k, _v in AZ_OPTIONS.items():
            setattr(self, _k, _v)
        self.log_loss = None        # loss logger CSV path (None = off)
        self.log_grad = False    # False | True (first minibatch of each update) | "all"
        self._dry_run = False          # True = compute & log the loss WITHOUT optimizer steps (diagnostic)
        self._ob = None               # CleanObsBuffer (created in learn when needed)
        self._n_az_updates = 0      # CSV row counter
        self._last_loss_row = None  # last logged row (for diagnostics)

    # ------------------------------------------------------------------------------------------
    # AZ variant framework
    # ------------------------------------------------------------------------------------------
    def set_az_variant(self, **opts):
        """Set variant options (see az_variants.AZ_OPTIONS / ALLOWED_OLD_KEYS); validates types & values."""
        for k, v in normalize_options(opts).items():
            setattr(self, k, v)
        return self

    def az_options(self):
        return {k: getattr(self, k) for k in AZ_OPTIONS}

    def _needs_clean_obs(self):
        return (self.az_gate_obs == "clean" or self.az_pair_obs == "clean"
                or bool(self.log_loss))

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_ob", "log_loss", "log_grad", "_dry_run",
                                                  "_n_az_updates", "_last_loss_row"]

    def learn(self, total_timesteps, callback=None, **kwargs):
        """add CleanObsBuffer ONLY when a clean-obs option / the logger is active (this callback uses no
        RNG and changes nothing; defaults + logger off -> exactly the original HERPPO.learn path)."""
        if self._needs_clean_obs():
            from stable_baselines3.common.callbacks import CallbackList
            from az_variants import CleanObsBuffer
            self._ob = CleanObsBuffer()
            if isinstance(callback, list):
                callback = CallbackList(callback)
            callback = self._ob if callback is None else CallbackList([callback, self._ob])
        return super().learn(total_timesteps, callback=callback, **kwargs)

    def _az_schedule_factor(self):
        x0, L = int(self.az_warmup_start), int(self.az_warmup_step)
        if x0 <= 0 and L <= 0:
            return None                               # no schedule: lambda_zig used as is (original path)
        t = float(self.num_timesteps)
        if t < x0:
            return 0.0
        return 1.0 if L <= 0 else min(1.0, (t - x0) / float(L))

    def _clean_obs_rollout(self, rb):
        """(T, E, D) clean obs aligned with rb.observations, or None if the buffer is not active."""
        if self._ob is None:
            return None
        C = self._ob.as_arrays()
        if C is None:
            return None
        if C.shape != tuple(rb.observations.shape):
            raise RuntimeError("[az_noise] clean obs shape %s != rollout %s" % (C.shape, rb.observations.shape))
        return C

    def _pairs_from(self, O, starts):
        """= CAPSHERPPO._caps_pairs for an arbitrary (T, E, D) array (identical episode-boundary mask)."""
        es = np.asarray(starts)
        T, E = es.shape
        cur, nxt = [], []
        for e in range(E):
            for t in range(T - 1):
                if es[t + 1, e] < 0.5:
                    cur.append(O[t, e]); nxt.append(O[t + 1, e])
        if not cur:
            return None, None
        dev = self.device
        return (th.as_tensor(np.asarray(cur, np.float32), device=dev),
                th.as_tensor(np.asarray(nxt, np.float32), device=dev))

    def _actor_params(self):
        p = self.policy
        out = list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())
        if isinstance(getattr(p, "log_std", None), th.nn.Parameter):
            out.append(p.log_std)
        return out

    def _pk_az(self):
        return dict(zig_tanh=self.zig_tanh, k=self.az_k, tau=self.az_tau, h=self.az_h, temperature=self.az_temperature)

    def _pre_stats(self, rb, Oreal, Ocur, Onxt, Ccur, Cnxt):
        """pre-update statistics (no_grad, no RNG) over the ENTIRE original rollout."""
        nan = float("nan")
        st = {k: nan for k in ("frac_reversed", "frac_reversed_gated", "frac_reversed_clean",
                               "gate_noise_mean", "gate_clean_mean", "az_full_noise",
                               "az_full_clean", "abs_w_mean_clean")}
        with th.no_grad():
            mu = self._policy_mean(Oreal)
            st["v_mean_action"] = float(mu[:, 0].mean())
            st["v_mean_frac_vmax"] = float((0.5 * (mu[:, 0].clamp(-1, 1) + 1.0)).mean())       # v / v_max
            st["abs_w_mean"] = float(mu[:, 1].abs().mean())
            a = np.clip(np.asarray(rb.actions).reshape(-1, rb.actions.shape[-1]), -1.0, 1.0)
            st["v_executed_frac_vmax"] = float(np.mean(0.5 * (a[:, 0] + 1.0)))
            ls = getattr(self.policy, "log_std", None)
            st["log_std_v"] = float(ls[0]) if ls is not None else nan
            st["log_std_w"] = float(ls[1]) if ls is not None else nan
            pk = self._pk_az()
            if Ocur is not None:
                wc = self._policy_mean(Ocur)[:, 1]; wn = self._policy_mean(Onxt)[:, 1]
                flip = (wc * wn < 0).float()
                g = self._smooth_gate(Ocur)
                st["frac_reversed"] = float(flip.mean())
                st["frac_reversed_gated"] = float((g * flip).sum() / g.sum().clamp_min(1e-12))
                st["gate_noise_mean"] = float(g.mean())
                st["az_full_noise"] = float((g * az_penalty(self.az_penalty_name, wc, wn, **pk)).mean())
            if Ccur is not None:
                wcb = self._policy_mean(Ccur)[:, 1]; wnb = self._policy_mean(Cnxt)[:, 1]
                gb = self._smooth_gate(Ccur)
                st["frac_reversed_clean"] = float((wcb * wnb < 0).float().mean())
                st["gate_clean_mean"] = float(gb.mean())
                st["az_full_clean"] = float((gb * az_penalty(self.az_penalty_name, wcb, wnb, **pk)).mean())
                st["abs_w_mean_clean"] = float(wcb.abs().mean())
        return st

    def _grad_norm(self, terms, params, vec_sum=None):
        vecs = {}
        for name, t in terms:
            if t is None or not getattr(t, "requires_grad", False):
                vecs[name] = None
                continue
            gs = th.autograd.grad(t, params, retain_graph=True, allow_unused=True)
            vecs[name] = th.cat([(g if g is not None else th.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])
            if vec_sum is not None:
                vec_sum[name] = vecs[name].detach().clone() if name not in vec_sum else vec_sum[name] + vecs[name]
        out = {"gn_" + n: (float(v.norm()) if v is not None else 0.0) for n, v in vecs.items()}

        def cos(a, b):
            if a is None or b is None:
                return float("nan")
            na, nb = float(a.norm()), float(b.norm())
            return float((a @ b) / (na * nb)) if na > 0 and nb > 0 else float("nan")
        cs = [v for v in (vecs.get("caps_t"), vecs.get("caps_s")) if v is not None]
        out["cos_az_ppo"] = cos(vecs.get("az"), vecs.get("ppo"))
        out["cos_az_caps"] = cos(vecs.get("az"), (cs[0] + cs[1]) if len(cs) == 2 else (cs[0] if cs else None))
        bb = [v for v in (vecs.get("caps_t"), vecs.get("caps_s"), vecs.get("jacx"), vecs.get("gradcaps")) if v is not None]
        jbb = None
        for v in bb:
            jbb = v if jbb is None else jbb + v
        out["cos_az_backbone"] = cos(vecs.get("az"), jbb)
        return out

    def _write_loss(self, row):
        p = self.log_loss
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        new = not os.path.exists(p)
        with open(p, "a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=LOSS_COLUMNS, extrasaction="ignore")
            if new:
                wr.writeheader()
            wr.writerow({k: row.get(k, "") for k in LOSS_COLUMNS})

    def _smooth_gate(self, obs):
        """CAAS gate (clearance x bearing) x goal-distance factor."""
        g = self._caas_gate(obs)
        if self.gate_goaldist:
            dist = th.linalg.norm(obs[:, 12:14], dim=1)
            g = g * (dist / self.goaldist_thr).clamp(0.0, 1.0)
        return g

    def _caps_dist(self, mu_a, mu_b):
        """CAPS distance D: squared form ||.||^2, or the paper's Euclidean ||.||_2."""
        d2 = ((mu_a - mu_b) ** 2).sum(1)
        return (d2 + 1e-8).sqrt() if self.caps_unsquared else d2

    def _caps_triples(self):
        rb = self.rollout_buffer
        od = rb.observations.shape[-1]
        es = np.asarray(rb.episode_starts)                       # (T, E)
        O = np.asarray(rb.observations).reshape(es.shape[0], es.shape[1], od)
        T, E = es.shape
        p0, p1, p2 = [], [], []
        for e in range(E):
            for t in range(1, T - 1):
                if es[t, e] < 0.5 and es[t + 1, e] < 0.5:        # triple inside ONE episode
                    p0.append(O[t - 1, e]); p1.append(O[t, e]); p2.append(O[t + 1, e])
        if not p0:
            return None, None, None
        dev = self.device
        return (th.as_tensor(np.asarray(p0, np.float32), device=dev),
                th.as_tensor(np.asarray(p1, np.float32), device=dev),
                th.as_tensor(np.asarray(p2, np.float32), device=dev))

    def _jacx_fro2(self, obs):
        """Exact per-sample ||d mu/d s||_F^2 via autodiff (Xie et al. 2026, Sec. 4).
        Summing mu[:,k] over the batch gives each sample's k-th Jacobian row because samples
        are independent; create_graph=True so the penalty is differentiable w.r.t. theta."""
        o = obs.detach().clone().requires_grad_(True)
        mu = self._policy_mean(o)                                   # (B, act_dim)
        f2 = th.zeros(o.shape[0], device=o.device)
        for k in range(mu.shape[1]):
            gk = th.autograd.grad(mu[:, k].sum(), o, create_graph=True)[0]  # (B, obs_dim)
            f2 = f2 + (gk ** 2).sum(1)
        return f2

    def train(self):
        """CAPSHERPPO.train() + options: unsquared D, exact Action-Jacobian term, Grad-CAPS, and the AZ term."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        rb = self.rollout_buffer
        od, ad = rb.observations.shape[-1], rb.actions.shape[-1]
        o_obs = rb.observations.reshape(-1, od); o_act = rb.actions.reshape(-1, ad)
        o_lp = rb.log_probs.reshape(-1); o_adv = rb.advantages.reshape(-1); o_ret = rb.returns.reshape(-1)
        her = self._build_her(np.array(rb.observations), np.array(rb.actions),
                              np.array(rb.episode_starts)) if self.use_her else None
        if her is not None:
            h_obs, h_act, h_lp, h_adv, h_ret = her
            obs = np.concatenate([o_obs, h_obs]); act = np.concatenate([o_act, h_act])
            oldlp = np.concatenate([o_lp, h_lp]); adv = np.concatenate([o_adv, h_adv]); ret = np.concatenate([o_ret, h_ret])
        else:
            obs, act, oldlp, adv, ret = o_obs, o_act, o_lp, o_adv, o_ret
        dev = self.device
        obs_t = th.as_tensor(obs, device=dev); act_t = th.as_tensor(act, device=dev)
        oldlp_t = th.as_tensor(oldlp, device=dev); adv_t = th.as_tensor(adv, device=dev); ret_t = th.as_tensor(ret, device=dev)
        Ocur, Onxt = self._caps_pairs()
        Op0, Op1, Op2 = self._caps_triples() if self.gradcaps_lambda > 0 else (None, None, None)
        Oreal = th.as_tensor(o_obs, device=dev)
        # ----  CLEAN obs aligned with the buffer (loss only), lambda schedule, logger ----
        Cbuf = self._clean_obs_rollout(rb)
        Ccur, Cnxt = (self._pairs_from(Cbuf, rb.episode_starts) if Cbuf is not None else (None, None))
        use_clean = (self.az_gate_obs == "clean" or self.az_pair_obs == "clean")
        if use_clean and self.lambda_zig > 0 and Ocur is not None and (Ccur is None or Ccur.shape != Ocur.shape):
            raise RuntimeError("[az_noise] clean-obs option is active but clean obs pairs are missing/misaligned")
        f_sched = self._az_schedule_factor()
        lam_zig = self.lambda_zig if f_sched is None else self.lambda_zig * f_sched
        # competence-based lambda: SRbar is read from ep_success_buffer (no side effects, no
        # RNG); lambda changes ONLY if az_sr_ref > 0 (default 0 -> lam_zig exactly as above)
        sr_k, n_sr = sr_mean(getattr(self, "ep_success_buffer", None))
        f_comp = factor_competence(sr_k, self.az_sr_ref)
        if self.az_sr_ref > 0:
            lam_zig = lam_zig * f_comp
        if self.az_logstd_min is not None and not isinstance(getattr(self.policy, "log_std", None), th.nn.Parameter):
            raise RuntimeError("[az_noise] az_logstd_min needs policy.log_std (DiagGaussian without gSDE)")
        log_enabled = bool(self.log_loss) or self._dry_run
        if log_enabled:
            accum = {}
            gaccum = {}
            gvec = {}
            n_mb = 0
            n_grad_mb = 0
            stop_kl = 0
            epochs_done = 0
            n_rows_lim = 0
            n_step = 0
            n_floor = 0
            ls_min_post = float("inf")

            def accumulate(k, v):
                accum[k] = accum.get(k, 0.0) + float(v)
            pre = self._pre_stats(rb, Oreal, Ocur, Onxt, Ccur, Cnxt)
        N = obs_t.shape[0]; bs = self.batch_size; idx = np.arange(N); go = True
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
                t_ct = t_cs = t_az = t_lim = None   # lambda-weighted terms (for the logger)
                t_jx = t_gc = None                 # Action-Jacobian / Grad-CAPS terms (logger)
                # ---- CAPS smoothness (D per self.caps_unsquared) ----
                if self.caps_lambda_t > 0 and Ocur is not None:
                    ti = th.randint(0, Ocur.shape[0], (min(bs, Ocur.shape[0]),), device=dev)
                    oc = Ocur[ti]
                    d = self._caps_dist(self._policy_mean(oc), self._policy_mean(Onxt[ti]))
                    if self.smooth_mode == "caas":
                        d = self._caas_gate(oc) * d
                    m_ct = d.mean()
                    t_ct = self.caps_lambda_t * m_ct
                    loss = loss + t_ct
                if self.caps_lambda_s > 0:
                    si = th.randint(0, Oreal.shape[0], (min(bs, Oreal.shape[0]),), device=dev)
                    o_s = Oreal[si]; o_sn = o_s + th.randn_like(o_s) * self.caps_sigma
                    d = self._caps_dist(self._policy_mean(o_s), self._policy_mean(o_sn))
                    if self.smooth_mode == "caas":
                        d = self._caas_gate(o_s) * d
                    m_cs = d.mean()
                    t_cs = self.caps_lambda_s * m_cs
                    loss = loss + t_cs
                # ---- exact Action Jacobian penalty (Xie et al. 2026) ----
                if self.jacx_w > 0:
                    ji = th.randint(0, Oreal.shape[0], (min(bs, Oreal.shape[0]),), device=dev)
                    m_jx = self._jacx_fro2(Oreal[ji]).mean()
                    t_jx = self.jacx_w * m_jx
                    loss = loss + t_jx
                # ---- Grad-CAPS temporal term (Lee et al. 2024, Eq. 18) ----
                if self.gradcaps_lambda > 0 and Op0 is not None:
                    gi = th.randint(0, Op0.shape[0], (min(bs, Op0.shape[0]),), device=dev)
                    m0 = self._policy_mean(Op0[gi]); m1 = self._policy_mean(Op1[gi]); m2 = self._policy_mean(Op2[gi])
                    num = (((m0 - 2.0 * m1 + m2) ** 2).sum(1) + 1e-8).sqrt()   # ||da_t - da_{t+1}||_2
                    disp = (((m2 - m0) ** 2).sum(1) + 1e-8).sqrt()             # ||delta_t||_2
                    m_gc = (num * th.tanh(1.0 / (disp + self.gradcaps_eps))).mean()
                    t_gc = self.gradcaps_lambda * m_gc
                    loss = loss + t_gc
                # ---- AZ term (gated omega sign penalty) ----
                # variants: penalty az_penalty_name (default 'orig' = default formula), pair obs (az_pair_obs)
                #            and gate obs (az_gate_obs) 'noise' (default) or 'clean',
                #            effective lambda per the warm-up schedule (no schedule = exactly self.lambda_zig).
                if self.lambda_zig > 0 and Ocur is not None:
                    zi = th.randint(0, Ocur.shape[0], (min(bs, Ocur.shape[0]),), device=dev)
                    oc = Ocur[zi]; on = Onxt[zi]
                    if self.az_pair_obs == "clean":
                        ow_c, ow_n = Ccur[zi], Cnxt[zi]
                    else:
                        ow_c, ow_n = oc, on
                    og = Ccur[zi] if self.az_gate_obs == "clean" else oc
                    wc = self._policy_mean(ow_c)[:, 1]; wn = self._policy_mean(ow_n)[:, 1]
                    pen = az_penalty(self.az_penalty_name, wc, wn, **self._pk_az())
                    pen0 = pen
                    gz = None
                    if self.gate_zig:
                        gz = self._smooth_gate(og)
                        pen = gz * pen
                    m_az = pen.mean()
                    t_az = lam_zig * m_az
                    loss = loss + t_az
                # ----  Gaussian mean bound loss on PPO minibatch obs (original + HER), no RNG ----
                if self.az_cb > 0:
                    mu_lim = self._policy_mean(obs_t[b])
                    m_lim = loss_limit(mu_lim, self.az_limit_mu).mean()
                    t_lim = self.az_cb * m_lim
                    loss = loss + t_lim
                with th.no_grad():
                    lr = logp - oldlp_t[b]; approx_kl = th.mean((th.exp(lr) - 1) - lr).item()
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    go = False
                    if log_enabled:
                        stop_kl = 1
                    break
                if log_enabled:                                   # logger (no RNG, no side effects)
                    with th.no_grad():
                        n_mb += 1
                        accumulate("loss_policy", pl); accumulate("loss_value", vl); accumulate("entropy", -el)
                        accumulate("approx_kl", approx_kl)
                        accumulate("frac_clip", th.mean((th.abs(ratio - 1) > clip_range).float()))
                        if t_ct is not None:
                            accumulate("caps_t", m_ct); accumulate("caps_t_x_lambda", t_ct)
                        if t_cs is not None:
                            accumulate("caps_s", m_cs); accumulate("caps_s_x_lambda", t_cs)
                        if t_az is not None:
                            accumulate("az_no_gate", pen0.mean()); accumulate("az_before_lambda", m_az)
                            accumulate("az_after_lambda", t_az)
                            if gz is not None:
                                accumulate("gate_az_mean", gz.mean())
                        if t_lim is not None:
                            accumulate("loss_limit", m_lim); accumulate("loss_limit_x_cb", t_lim)
                            accumulate("frac_mu_outside_limit", (mu_lim.abs() > self.az_limit_mu).float().mean())
                            n_rows_lim += int(mu_lim.shape[0])
                        if t_jx is not None:
                            accumulate("jacx", m_jx); accumulate("jacx_x_w", t_jx)
                        if t_gc is not None:
                            accumulate("gradcaps_t", m_gc); accumulate("gradcaps_t_x_lambda", t_gc)
                        accumulate("loss_total", loss)
                    if self.log_grad and (self.log_grad == "all" or n_grad_mb == 0):
                        gn = self._grad_norm([("ppo", pl), ("entropy", self.ent_coef * el), ("caps_t", t_ct),
                                              ("caps_s", t_cs), ("az", t_az), ("limit", t_lim),
                                              ("jacx", t_jx), ("gradcaps", t_gc),
                                              ("total_actor", loss)],
                                             self._actor_params(), gvec)
                        if self._dry_run:
                            gs = th.autograd.grad(loss, list(self.policy.parameters()), retain_graph=True,
                                                  allow_unused=True)
                            gn["norm_all"] = float(th.sqrt(sum((g ** 2).sum() for g in gs if g is not None)))
                        for k, v in gn.items():
                            gaccum[k] = gaccum.get(k, 0.0) + v
                        n_grad_mb += 1
                if self._dry_run:                            # diagnostic: no optimizer step
                    continue
                self.policy.optimizer.zero_grad(); loss.backward()
                tn = th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                if log_enabled:
                    accumulate("norm_grad_total_pre_clip", tn)
                    accumulate("frac_minibatch_clipped", float(float(tn) > self.max_grad_norm))
                self.policy.optimizer.step()
                if self.az_logstd_min is not None:          # log sigma floor after EVERY step
                    with th.no_grad():
                        if log_enabled:
                            n_floor += int(bool((self.policy.log_std < self.az_logstd_min).any()))
                        self.policy.log_std.clamp_(min=self.az_logstd_min)
                if log_enabled:                                   # logger (no RNG, no side effects)
                    n_step += 1
                    ls_ = getattr(self.policy, "log_std", None)
                    if ls_ is not None:
                        ls_min_post = min(ls_min_post, float(ls_.detach().min()))
            if log_enabled and go:
                epochs_done += 1
            if not go:
                break
        if log_enabled:                                           # write one row per update
            nan = float("nan")
            row = {k: (v / n_mb if n_mb else nan) for k, v in accum.items()}
            for k, v in gaccum.items():
                row[k] = v / n_grad_mb if n_grad_mb else nan
            for k, v in gvec.items():                       # norm of the gradient MEAN across measured minibatches
                row["gnm_" + k] = float((v / n_grad_mb).norm()) if n_grad_mb else nan
            if self._dry_run and "norm_all" in gaccum:
                row["norm_grad_total_pre_clip"] = gaccum["norm_all"] / n_grad_mb
                row["frac_minibatch_clipped"] = nan
            row.update(pre)
            row.update(update=self._n_az_updates, timesteps=int(self.num_timesteps),
                         lr=float(self.policy.optimizer.param_groups[0]["lr"]), clip_range=float(clip_range),
                         lambda_zig=self.lambda_zig, factor_schedule=(1.0 if f_sched is None else f_sched),
                         lambda_zig_effective=lam_zig, n_orig=int(o_obs.shape[0]),
                         n_her=int(N - o_obs.shape[0]), n_pair=(int(Ocur.shape[0]) if Ocur is not None else 0),
                         n_minibatch=n_mb, epoch_done=epochs_done, stop_kl=stop_kl, n_minibatch_grad=n_grad_mb)
            ls_ = getattr(self.policy, "log_std", None)
            row.update(sr_mean=sr_k, n_buffer_success=n_sr, factor_competence=f_comp, lambda_k=lam_zig,
                         n_row_limit=n_rows_lim, n_step_optimizer=n_step, n_step_floor_active=n_floor,
                         log_std_min_post=(ls_min_post if n_step else nan),
                         log_std_v_post=(float(ls_[0]) if ls_ is not None else nan),
                         log_std_w_post=(float(ls_[1]) if ls_ is not None else nan))
            self._last_loss_row = row
            if self.log_loss:
                self._write_loss(row)
            self._n_az_updates += 1


if __name__ == "__main__":
    # micro-sanity: both flags produce finite losses and a JACX gradient that reaches theta
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from nav_env_fwd import FwdLidarNavEnv
    venv = DummyVecEnv([(lambda s=i: Monitor(FwdLidarNavEnv(n_obstacles=8, seed=s))) for i in range(2)])
    m = PaperVariantHERPPO("MlpPolicy", venv, target_kl=0.05, size=10.0, goal_radius=0.5,
                           n_steps=64, batch_size=64, n_epochs=1, seed=0, verbose=0,
                           caps_lambda_t=0.05, caps_lambda_s=0.05, caps_unsquared=True,
                           jacx_w=1e-3, gradcaps_lambda=0.05)
    obs = th.as_tensor(np.random.randn(8, 16).astype(np.float32))
    f2 = m._jacx_fro2(obs)
    assert f2.shape == (8,) and th.isfinite(f2).all(), f2
    g = th.autograd.grad(f2.mean(), list(m.policy.parameters()), allow_unused=True)
    assert any(gi is not None and th.isfinite(gi).all() for gi in g), "no grad reached theta"
    m.learn(256)
    print("paper_variants sanity OK: unsquared-D + exact-Jacobian train step runs, grads finite")
