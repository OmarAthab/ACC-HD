"""
b2_dqn_env.py  -  Baseline B2: Double DQN handover agent trained in a mobility environment
==========================================================================================
Replaces the earlier B2, which was trained on independent dataset windows: there the
action did not change the next state (the next window was fixed by the data), so the
agent was a contextual bandit, not reinforcement learning. Here the agent interacts
with an environment in which its action changes its own serving cell, and the next
state is recomputed relative to that cell.

Environment (one episode = one UE trajectory of the training split)
  * trajectories: raw RSRP and SINR per simulator step (Delta t = 0.1 s) of every cell,
    stored by the dataset builder (<split>_traj.npz);
  * decision every `stride` simulator steps (the dataset's window stride, 0.2 s);
  * state s_t: the same window features every learned model receives (window of W
    steps: RSRP of every cell relative to the serving cell, SINR, serving one-hot),
    but relative to the AGENT's own serving-cell history, standardised with the
    statistics fitted on the training split (feature_standardisation.json);
  * action a_t: the next serving cell (a_t = current cell means "stay");
  * reward r_t = alpha1 * (RSRP_{t+1}[a_t] - max_c RSRP_{t+1}[c]) / 10 dB
                 - alpha3 * 1[a_t != serving_t],
    i.e. measured RSRP of the chosen cell at the next decision (expressed relative
    to the strongest cell, a policy-independent offset that keeps the scale stable)
    minus a handover cost; alpha1 = 1, alpha3 = 0.3 (a 3 dB gain pays for one
    handover), as in the previous B2 and the reward of the reference DDQN handover
    paper without its load term (cell load is not simulated);
  * the episode starts on the label-rule serving cell of the first decision step.
Learning: Double DQN (online network selects a', target network evaluates it),
epsilon-greedy exploration (linear decay), uniform replay buffer, periodic target
sync, Adam, Huber loss; the network is the MLP of the previous B2. All training UEs
run in parallel as a vectorised environment. Model selection: greedy-policy return
on the validation UEs (environment rollouts, no labels), with early stopping.
Output for the common evaluation: softmax of Q on the dataset windows, the same
input every learned model receives, so B2 goes through the same replay and the same
trigger tuning as the other methods.
"""

import copy
import json

import numpy as np
import torch
import torch.nn as nn

from baselines.b2_dqn import QNet, predict  # noqa: F401  (predict re-exported)
from models.train import get_device


class TrajEnv:
    """Vectorised handover environment over a set of UE trajectories."""

    def __init__(self, traj, stats, window_len, stride, horizon, clip=6.0):
        self.rsrp = traj["rsrp"].astype(np.float32)          # (U, T, K) dBm
        self.sinr = traj["sinr"].astype(np.float32)          # (U, T, K) dB
        self.init_serv = traj["serving"].astype(np.int64)    # (U, T) label-rule serving
        self.U, self.T, self.K = self.rsrp.shape
        self.W, self.stride = int(window_len), int(stride)
        self.m_rel, self.s_rel = stats["rel_rsrp_db"]
        self.m_snr, self.s_snr = stats["sinr_db"]
        self.clip = float(clip)
        # decision steps exactly as the dataset windows: now = start + W - 1
        last = self.T - 1 - int(horizon)
        self.steps = np.arange(self.W - 1, last, self.stride)
        self.sinr_std = np.clip((self.sinr - self.m_snr) / self.s_snr, -self.clip, self.clip)
        self.eye = np.eye(self.K, dtype=np.float32)

    def state(self, u, t, serv_win):
        """Features of window ending at step t for UEs u, with serving history serv_win
        (len(u), W). Returns (len(u), W, 3K) float32."""
        tt = t[:, None] - (self.W - 1) + np.arange(self.W)[None, :]          # (n, W)
        r = self.rsrp[u[:, None], tt]                                        # (n, W, K)
        rs = np.take_along_axis(r, serv_win[:, :, None], axis=2)             # (n, W, 1)
        rel = np.clip((r - rs - self.m_rel) / self.s_rel, -self.clip, self.clip)
        snr = self.sinr_std[u[:, None], tt]
        return np.concatenate([rel, snr, self.eye[serv_win]], axis=2).astype(np.float32)

    def reward(self, u, t_next, a, cur, alpha1, alpha3):
        r = self.rsrp[u, t_next]                                             # (n, K)
        gain = (r[np.arange(len(u)), a] - r.max(1)) / 10.0
        return (alpha1 * gain - alpha3 * (a != cur)).astype(np.float32)


@torch.no_grad()
def _q(net, x, device, bs=4096):
    out = []
    for i in range(0, len(x), bs):
        out.append(net(torch.as_tensor(x[i:i + bs].reshape(len(x[i:i + bs]), -1)).to(device)).cpu().numpy())
    return np.concatenate(out, 0)


def rollout(net, env, device, alpha1=1.0, alpha3=0.3, eps=0.0, rng=None, collect=None):
    """Run every UE of `env` through one episode. eps > 0: epsilon-greedy.
    collect: callable(u, t, serv_win, a, r, t_next, serv_win_next, done) for training.
    Returns (mean reward per decision, handovers per UE)."""
    U = env.U; u = np.arange(U)
    serv_hist = np.repeat(env.init_serv[:, env.steps[0]][:, None], env.W, axis=1)   # (U, W)
    tot_r = 0.0; n_ho = 0; n_dec = 0
    for j, t in enumerate(env.steps[:-1]):
        t_next = env.steps[j + 1]
        tv = np.full(U, t)
        x = env.state(u, tv, serv_hist)
        with torch.no_grad():
            q = net(torch.as_tensor(x.reshape(U, -1)).to(device)).cpu().numpy()
        a = q.argmax(1)
        if eps > 0:
            rnd = rng.random(U) < eps
            a = np.where(rnd, rng.integers(0, env.K, U), a)
        cur = serv_hist[:, -1]
        r = env.reward(u, np.full(U, t_next), a, cur, alpha1, alpha3)
        # serving history of the next window: the agent's cell from step t+1 onwards
        shift = t_next - t
        nxt = np.concatenate([serv_hist[:, shift:], np.repeat(a[:, None], shift, axis=1)], axis=1)
        if collect is not None:
            collect(u, tv, serv_hist, a, r, np.full(U, t_next), nxt, j + 1 == len(env.steps) - 1)
        tot_r += float(r.sum()); n_ho += int((a != cur).sum()); n_dec += U
        serv_hist = nxt
    return tot_r / max(1, n_dec), n_ho / max(1, U)


def train_dqn_env(traj_tr, traj_va, stats, window_len, stride, horizon, *, seed=0,
                  max_epochs=60, patience=8, batch_size=256, lr=1e-3, gamma=0.9,
                  target_sync=1000, buffer_size=300_000, eps_start=1.0, eps_end=0.05,
                  eps_decay_epochs=5, updates_per_step=1, alpha1=1.0, alpha3=0.3,
                  hidden=128, log=print):
    """Train the environment-based Double DQN. Returns (online net, training log)."""
    device = get_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env = TrajEnv(traj_tr, stats, window_len, stride, horizon)
    env_va = TrajEnv(traj_va, stats, window_len, stride, horizon)
    in_dim = env.W * 3 * env.K
    online = QNet(in_dim, env.K, hidden).to(device)
    target = copy.deepcopy(online).eval()
    opt = torch.optim.Adam(online.parameters(), lr=lr)
    huber = nn.SmoothL1Loss()

    # replay buffer of compact transitions (states are rebuilt from the trajectories)
    W = env.W
    B_u = np.zeros(buffer_size, np.int32); B_t = np.zeros(buffer_size, np.int32)
    B_sw = np.zeros((buffer_size, W), np.int16); B_a = np.zeros(buffer_size, np.int16)
    B_r = np.zeros(buffer_size, np.float32); B_tn = np.zeros(buffer_size, np.int32)
    B_swn = np.zeros((buffer_size, W), np.int16); B_d = np.zeros(buffer_size, bool)
    ptr = [0, 0]                                 # write position, fill level
    n_upd = [0]

    def update():
        if ptr[1] < 10 * batch_size:
            return
        idx = rng.integers(0, ptr[1], batch_size)
        s = env.state(B_u[idx], B_t[idx], B_sw[idx].astype(np.int64))
        sn = env.state(B_u[idx], B_tn[idx], B_swn[idx].astype(np.int64))
        s = torch.as_tensor(s.reshape(batch_size, -1)).to(device)
        sn = torch.as_tensor(sn.reshape(batch_size, -1)).to(device)
        a = torch.as_tensor(B_a[idx].astype(np.int64)).to(device)
        r = torch.as_tensor(B_r[idx]).to(device)
        done = torch.as_tensor(B_d[idx].astype(np.float32)).to(device)
        with torch.no_grad():
            a_n = online(sn).argmax(1, keepdim=True)                         # online selects
            q_n = target(sn).gather(1, a_n).squeeze(1)                       # target evaluates
            y = r + gamma * (1.0 - done) * q_n
        q = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = huber(q, y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 10.0)
        opt.step()
        n_upd[0] += 1
        if n_upd[0] % target_sync == 0:
            target.load_state_dict(online.state_dict())

    def collect(u, t, sw, a, r, tn, swn, done):
        n = len(u); i = (ptr[0] + np.arange(n)) % buffer_size
        B_u[i] = u; B_t[i] = t; B_sw[i] = sw; B_a[i] = a; B_r[i] = r
        B_tn[i] = tn; B_swn[i] = swn; B_d[i] = done
        ptr[0] = (ptr[0] + n) % buffer_size; ptr[1] = min(buffer_size, ptr[1] + n)
        for _ in range(updates_per_step):
            update()

    best, best_state, bad, hist = -np.inf, None, 0, []
    for ep in range(1, max_epochs + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * (ep - 1) / max(1, eps_decay_epochs))
        online.train()
        r_tr, ho_tr = rollout(online, env, device, alpha1, alpha3, eps=eps, rng=rng, collect=collect)
        online.eval()
        r_va, ho_va = rollout(online, env_va, device, alpha1, alpha3)
        hist.append({"epoch": ep, "eps": eps, "train_reward": r_tr, "train_ho_per_ue": ho_tr,
                     "val_reward": r_va, "val_ho_per_ue": ho_va, "updates": n_upd[0]})
        log(f"    [B2-DDQN-env] epoch {ep:3d} eps={eps:.2f} train r={r_tr:+.4f} "
            f"val r={r_va:+.4f} val HO/UE={ho_va:.1f}")
        if ep > eps_decay_epochs and r_va > best + 1e-5:
            best, bad = r_va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
        elif ep > eps_decay_epochs:
            bad += 1
            if bad >= patience:
                log(f"    [B2-DDQN-env] early stop at epoch {ep} (best val reward {best:+.4f})")
                break
    if best_state is not None:
        online.load_state_dict(best_state)
    online.eval()
    return online, hist


def load_traj(path):
    z = np.load(path)
    return {k: z[k] for k in ("rsrp", "sinr", "serving", "targets")}


def load_stats(data_dir):
    return json.load(open(data_dir / "feature_standardisation.json"))
