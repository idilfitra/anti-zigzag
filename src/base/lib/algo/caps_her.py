"""PPO+HER with CAPS regularization (Mysore et al., ICRA 2021): the temporal term ||mu(s_t) - mu(s_{t+1})||^2 and the
spatial term ||mu(s) - mu(s + eps)||^2 are added to the policy loss."""
import numpy as np
import torch as th
import torch.nn.functional as F
from ppo_her import HERPPO


class CAPSHERPPO(HERPPO):
    def __init__(self, *args, caps_lambda_t=0.5, caps_lambda_s=0.5, caps_sigma=0.05,
                 use_her=True, smooth_mode="caps", caas_clear_thr=0.3, caas_bear_thr=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.caps_lambda_t = float(caps_lambda_t)
        self.caps_lambda_s = float(caps_lambda_s)
        self.caps_sigma = float(caps_sigma)
        self.use_her = bool(use_her)   # False -> plain PPO (for the DENSE-reward arms), same code path
        # smooth_mode: 'caps' (uniform temporal+spatial) | 'caas' (context-gated lambda(s)) |
        #              'jac'  (spatial/Jacobian-only = Lipschitz-family representative; set lambda_t=0)
        self.smooth_mode = smooth_mode
        self.caas_clear_thr = float(caas_clear_thr)   # lidar clearance below which we relax smoothing (agile)
        self.caas_bear_thr = float(caas_bear_thr)     # |bearing|/pi above which we relax smoothing (turning)

    def _caas_gate(self, obs):
        """g(s) in [0,1]: HIGH (smooth) when path is clear AND goal is ahead; LOW (agile) near
        obstacles or when a turn is needed. obs[:,0:10]=lidar sector-mins (1=clear), obs[:,15]=bearing/pi."""
        clearance = obs[:, 0:10].min(dim=1).values
        bearing = obs[:, 15].abs()
        cf = (clearance / self.caas_clear_thr).clamp(0.0, 1.0)
        sf = (1.0 - bearing / self.caas_bear_thr).clamp(0.0, 1.0)
        return cf * sf

    def _policy_mean(self, obs_t):
        return self.policy.get_distribution(obs_t).distribution.mean

    def _caps_pairs(self):
        """Real consecutive (s_t, s_{t+1}) pairs from the rollout, masked at episode boundaries."""
        rb = self.rollout_buffer
        od = rb.observations.shape[-1]
        es = np.asarray(rb.episode_starts)                  # (T, E)
        O = np.asarray(rb.observations).reshape(es.shape[0], es.shape[1], od)
        T, E = es.shape; cur, nxt = [], []
        for e in range(E):
            for t in range(T - 1):
                if es[t + 1, e] < 0.5:                      # (t, t+1) within same episode
                    cur.append(O[t, e]); nxt.append(O[t + 1, e])
        if not cur:
            return None, None
        dev = self.device
        return (th.as_tensor(np.asarray(cur, np.float32), device=dev),
                th.as_tensor(np.asarray(nxt, np.float32), device=dev))

    def train(self):
        """HER-augmented PPO update (Crowder) with CAPS smoothness added to the policy loss."""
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
        Oreal = th.as_tensor(o_obs, device=dev)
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
                # ---- CAPS smoothness ----
                if self.caps_lambda_t > 0 and Ocur is not None:
                    ti = th.randint(0, Ocur.shape[0], (min(bs, Ocur.shape[0]),), device=dev)
                    oc = Ocur[ti]
                    d2 = ((self._policy_mean(oc) - self._policy_mean(Onxt[ti])) ** 2).sum(1)
                    if self.smooth_mode == "caas":
                        d2 = self._caas_gate(oc) * d2          # context-gated: smooth only where clear & straight
                    loss = loss + self.caps_lambda_t * d2.mean()
                if self.caps_lambda_s > 0:
                    si = th.randint(0, Oreal.shape[0], (min(bs, Oreal.shape[0]),), device=dev)
                    o_s = Oreal[si]; o_sn = o_s + th.randn_like(o_s) * self.caps_sigma
                    d2 = ((self._policy_mean(o_s) - self._policy_mean(o_sn)) ** 2).sum(1)
                    if self.smooth_mode == "caas":
                        d2 = self._caas_gate(o_s) * d2
                    loss = loss + self.caps_lambda_s * d2.mean()
                with th.no_grad():
                    lr = logp - oldlp_t[b]; approx_kl = th.mean((th.exp(lr) - 1) - lr).item()
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    go = False; break
                self.policy.optimizer.zero_grad(); loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            if not go:
                break
