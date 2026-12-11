"""Plysona: personalize Maia3-5M to one player from their own moves.

Recipe (the constants below are the ones behind the README results):
  1. Take the player's most recent `moves` positions (default 3,200).
  2. Fine-tune a copy of Maia3-5M for one pass over them (batch 64, AdamW, lr 3e-5), together with a small
     piece-routed adapter in every block (13 piece classes x 16 hidden units, lr 2e-3).
  3. Do step 2 four times with four data orders (a shuffle; its reverse; the same shuffle with its quarters
     swapped in pairs and reshuffled within each quarter; its reverse) and average the four results.
  The player's skill is given to the model as Maia3's rating embedding of their average rating.
  4. Store the weight changes in 4 bits (groups of 64) and keep a compact memory of the player's positions:
     at prediction time, the 128 most similar past positions nudge the prediction toward what the player
     did there.
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from .base import N_MOVES
from .data import Positions, history_boards, legal_indices, MOVES, _mirror

NC, HID = 13, 16                      # adapter: one 16-unit block per piece class (incl. empty square)
LR_BASE, LR_ADAPTER, BATCH = 3e-5, 2e-3, 64
EVAL_BATCH, K, TAU, MEM_SCALE, TOP_RES = 1024, 128, 0.1, 8.0, 16
# Per-block output gain of the adapter at prediction time, as a function of how full the board is.
GAIN_A = [0.24920688569545746, -0.426179975271225, -0.007709931582212448, 0.4151979684829712,
          -0.14947126805782318, -0.1859215795993805, -0.911536455154419, -0.9602039456367493]
GAIN_B = [1.2870032787322998, 1.2536344528198242, 1.5742874145507812, 1.596888542175293,
          1.5687893629074097, 1.4563957452774048, 1.4728329181671143, 1.1440821886062622]


# ----------------------------------------------------------------------------- 4-bit storage
def _q4(t, gsz=64):
    """Group-wise 4-bit quantization. Returns packed codes, fp16 scales, and the dequantized tensor."""
    f = t.float().flatten()
    n = f.numel()
    g = torch.cat([f, f.new_zeros((-n) % gsz)]).view(-1, gsz)
    s = (g.abs().amax(1, keepdim=True) / 7).half().float()
    q = torch.where(s > 0, torch.round(g / s.clamp(min=1e-30)).clamp(-7, 7), torch.zeros_like(g))
    deq = (q * s).flatten()[:n].view_as(t).to(t.dtype)
    codes = (q.flatten().to(torch.int16) + 8).to(torch.uint8).cpu()
    packed = codes[0::2] | (codes[1::2] << 4)
    return dict(codes=packed, scale=s.half().flatten().cpu(), shape=tuple(t.shape)), deq


def _dq4(d, device):
    c = d["codes"].to(device)
    q = torch.stack([c & 15, c >> 4], 1).flatten().float() - 8
    s = d["scale"].to(device).float()
    n = math.prod(d["shape"])
    return (q.view(-1, len(q) // len(s)) * s[:, None]).flatten()[:n].view(d["shape"])


# ----------------------------------------------------------------------------- helpers
def _batch(pos, idx, device):
    idx = np.asarray(idx, np.int64)
    lens = [len(pos.legal[i]) for i in idx]
    legal = torch.zeros(len(idx), N_MOVES, dtype=torch.bool, device=device)
    legal[torch.from_numpy(np.repeat(np.arange(len(idx)), lens)).to(device),
          torch.from_numpy(np.concatenate([pos.legal[i] for i in idx])).to(device)] = True
    return dict(boards=torch.from_numpy(np.ascontiguousarray(pos.boards[idx])).to(device),
                oppo_elo=torch.from_numpy(pos.oppo_elo[idx]).to(device),
                move=torch.from_numpy(pos.move[idx]).to(device), legal=legal)


def _adapter_init(seed, n_layers, device):
    g = torch.Generator(device="cpu").manual_seed(seed + 1700)
    return [(torch.randn(NC * HID, 256, generator=g) / 16.0).to(device) for _ in range(n_layers)]


def _orders(n, seed):
    """The four data orders: a shuffle, its reverse, a half-swapped version, and its reverse."""
    m0 = np.random.default_rng(seed).permutation(np.arange(n))
    r = np.random.default_rng(194000 + seed)
    qs = [b[r.permutation(len(b))] for b in np.array_split(m0, 4)]
    m2 = np.concatenate([qs[1], qs[0], qs[3], qs[2]])
    return [m0, m0[::-1].copy(), m2, m2[::-1].copy()]


_PROJ = {}


def _proj(device):
    """Fixed random projection for memory keys; one copy per device, shared by all players."""
    key = str(device)
    if key not in _PROJ:
        _PROJ[key] = (torch.randn(16384, 512, generator=torch.Generator().manual_seed(12345)) / math.sqrt(512)).to(device)
    return _PROJ[key]


class _Adapter:
    """Adds the piece-routed adapter to every block's feed-forward output via hooks."""

    def __init__(self, model, W1, W2, gain=False):
        self.ctx, self.hooks = {}, []
        for l, blk in enumerate(model.transformer.layers):
            def pre(mod, inp, l=l):
                self.ctx[l] = inp[0]

            def post(mod, inp, out, l=l):
                h = F.gelu(F.linear(self.ctx[l], W1[l]))
                h = (h.view(*h.shape[:2], NC, HID) * F.one_hot(self.ctx["cls"], NC).to(h.dtype).unsqueeze(-1)).reshape(h.shape)
                o = F.linear(h, W2[l])
                if gain:
                    o = o * self.ctx["gain"][l].to(o.dtype)
                return out + o
            self.hooks += [blk.linear1.register_forward_pre_hook(pre), blk.linear2.register_forward_hook(post)]
        self.gain = gain
        self.ga = torch.tensor(GAIN_A, device=W1[0].device)
        self.gb = torch.tensor(GAIN_B, device=W1[0].device)

    def set_boards(self, boards):
        self.ctx["cls"] = boards[:, 7].long()
        if self.gain:
            occ = (boards[:, 7] != 0).float().mean(1) - 0.35
            self.ctx["gain"] = torch.exp((self.ga[:, None] + self.gb[:, None] * occ[None, :]).clamp(-1.0, 1.0))[:, :, None, None]

    def remove(self):
        for h in self.hooks:
            h.remove()


def _fit(base, pos, order, I0, emb, device):
    """One pass over `pos` in the given order. Returns the weight change and the adapter."""
    m = copy.deepcopy(base)
    theta0 = {n: p.detach().clone() for n, p in base.trainable()}
    W1 = [w.clone().requires_grad_(True) for w in I0]
    W2 = [torch.zeros(256, NC * HID, device=device, requires_grad=True) for _ in I0]
    for _, p in m.trainable():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=[p for _, p in m.trainable()], lr=LR_BASE),
                             dict(params=W1 + W2, lr=LR_ADAPTER)], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    ad = _Adapter(m, W1, W2, gain=False)
    for s in range(0, len(order), BATCH):
        rb = np.sort(order[s:s + BATCH])
        b = _batch(pos, rb, device)
        opt.zero_grad()
        ad.set_boards(b["boards"])
        z = m(b["boards"], emb.expand(len(rb), -1), b["oppo_elo"])
        loss = F.cross_entropy(z.float().masked_fill(~b["legal"], -1e4), b["move"].long(), reduction="sum") / len(rb)
        loss.backward()
        opt.step()
    ad.remove()
    with torch.no_grad():
        delta = {n: (p.detach() - theta0[n]).float() for n, p in m.trainable()}
        W1, W2 = [w.detach().float() for w in W1], [w.detach().float() for w in W2]
    return delta, W1, W2


# ----------------------------------------------------------------------------- the personalized model
class Plysona:
    """One player's model. Players loaded on the same base share its weights: only the 4-bit weight
    changes, the adapter and the memory are kept per player (about 5 MB in GPU memory)."""

    def __init__(self, base, state, device=None):
        self.base, self.state = base, state
        self.device = device or next(base.parameters()).device
        dev = self.device
        I0 = _adapter_init(state["seed"], len(base.transformer.layers), dev)
        self.W1 = [_dq4(d, dev) + i for d, i in zip(state["adapter_W1"], I0)]
        self.W2 = [_dq4(d, dev) for d in state["adapter_W2"]]
        self.emb = base.interpolate_elo(torch.tensor([state["elo"]], device=dev)).detach()
        self.proj = _proj(dev)
        mem = state["memory"]
        if mem is None:                     # set by train(), which builds the memory next
            return
        self.mu = mem["mu"].to(dev)
        self.keys = (mem["key_codes"].to(dev).float() * (mem["key_amax"].to(dev).float() / 127.0)[:, None]).half()
        self.res_idx = mem["res_idx"].to(dev).long()
        self.res_val = mem["res_val"].to(dev)

    # --- training -------------------------------------------------------------------------------
    @classmethod
    def train(cls, base, pos: Positions, moves=3200, seed=0, device=None):
        """Personalize `base` to a player, given their positions (oldest first, as read_games returns them)."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dev = device or next(base.parameters()).device
        sup = pos.take(np.arange(len(pos))[::-1][:moves])            # most recent first
        n = len(sup)
        # the player's rating: average over all but the newest ~10% of these moves (split between games)
        ts = sup.game_ts
        o = np.argsort(ts, kind="stable")
        cut = ts[o][int(n * 0.9)]
        older = np.where(ts < cut)[0]
        if len(older) < n * 0.5 or len(older) == n:
            older = o[:-max(1, int(n * 0.1))]
        elo = float(sup.self_elo[older].mean())
        emb = base.interpolate_elo(torch.tensor([elo], device=dev)).detach()

        I0 = _adapter_init(seed, len(base.transformer.layers), dev)
        fits = [_fit(base, sup, od, I0, emb, dev) for od in _orders(n, seed)]
        delta = {k: torch.stack([f[0][k] for f in fits]).mean(0) for k in fits[0][0]}
        W1 = [torch.stack([f[1][l] for f in fits]).mean(0) for l in range(len(I0))]
        W2 = [torch.stack([f[2][l] for f in fits]).mean(0) for l in range(len(I0))]

        state = dict(seed=seed, elo=elo, n_moves=n,
                     delta={k: _q4(v)[0] for k, v in delta.items()},
                     adapter_W1=[_q4(w - i)[0] for w, i in zip(W1, I0)],
                     adapter_W2=[_q4(w)[0] for w in W2],
                     memory=None)
        self = cls(base, state, dev)
        self._build_memory(sup)
        return self

    def _build_memory(self, sup):
        z, x = self._forward(sup)
        mv = torch.from_numpy(sup.move).to(self.device).long()
        r = (F.one_hot(mv, N_MOVES).float() - torch.softmax(z, -1)).half()
        _, ix = r.float().abs().topk(TOP_RES, 1)
        val = r.float().gather(1, ix).half()
        self.mu = x.float().mean((0, 1))
        k = F.normalize(self._raw_keys(x), dim=-1)
        amax = k.abs().amax(1).half()
        codes = torch.round(k / (amax.float() / 127.0).clamp(min=1e-30)[:, None]).to(torch.int8)
        self.state["memory"] = dict(mu=self.mu.cpu(), key_codes=codes.cpu(), key_amax=amax.cpu(),
                                    res_idx=ix.to(torch.int16).cpu(), res_val=val.cpu())
        self.keys = (codes.float() * (amax.float() / 127.0)[:, None]).half()
        self.res_idx, self.res_val = ix, val

    # --- prediction -------------------------------------------------------------------------------
    def _raw_keys(self, x):
        return torch.cat([(x[j:j + 1024].float() - self.mu).flatten(1) @ self.proj for j in range(0, len(x), 1024)])

    def _forward(self, pos):
        # the shared base weights plus this player's change, applied for this call only
        with torch.no_grad():
            weights = {n: p + _dq4(self.state["delta"][n], self.device) for n, p in self.base.trainable()}
        ad = _Adapter(self.base, self.W1, self.W2, gain=True)
        cap = {}
        hk = self.base.transformer.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("x", o))
        zs, xs = [], []
        with torch.no_grad():
            for s in range(0, len(pos), EVAL_BATCH):
                b = _batch(pos, np.arange(s, min(s + EVAL_BATCH, len(pos))), self.device)
                ad.set_boards(b["boards"])
                z = functional_call(self.base, weights, (b["boards"], self.emb.expand(len(b["move"]), -1), b["oppo_elo"]))
                zs.append(z.float().masked_fill(~b["legal"], -1e9))
                xs.append(cap["x"].half())
        ad.remove()
        hk.remove()
        return torch.cat(zs), torch.cat(xs)

    def _memory_delta(self, x, legal):
        kq = []
        for j in range(0, len(x), 1024):
            k = F.normalize((x[j:j + 1024].float() - self.mu).flatten(1) @ self.proj, dim=-1)
            s = k.abs().amax(1, keepdim=True).half().float() / 127.0
            kq.append((torch.round(k / s.clamp(min=1e-30)) * s).half())
        kq = torch.cat(kq)
        V, I = [], []
        for j in range(0, len(kq), 1024):
            v, i = (kq[j:j + 1024].float() @ self.keys.T.float()).topk(min(K, len(self.keys)), 1)
            V.append(v); I.append(i)
        V, I = torch.cat(V), torch.cat(I)
        w = torch.exp((V - V.amax(1, keepdim=True)) / TAU)
        w = w / w.sum(1, keepdim=True)
        out = []
        for j in range(0, len(V), 64):
            Ij = I[j:j + 64]
            res = torch.zeros(*Ij.shape, N_MOVES, dtype=torch.half, device=self.device)   # neighbours' residuals
            res.scatter_(2, self.res_idx[Ij], self.res_val[Ij])
            out.append(torch.einsum("qk,qkv->qv", w[j:j + 64], res.float()))
        return MEM_SCALE * torch.cat(out) * legal

    def log_probs(self, pos: Positions):
        """(n, 4352) log-probabilities over moves for each position."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        z, x = self._forward(pos)
        legal = torch.cat([_batch(pos, np.arange(s, min(s + EVAL_BATCH, len(pos))), self.device)["legal"]
                           for s in range(0, len(pos), EVAL_BATCH)])
        return (z + self._memory_delta(x, legal)).log_softmax(-1)

    def predict(self, board, opponent_elo, top=5):
        """Most likely moves for a python-chess Board (its move stack gives the history)."""
        legal = legal_indices(board)
        pos = Positions(boards=history_boards(board)[None], move=np.zeros(1, np.int64),
                        self_elo=np.array([round(self.state["elo"])]), oppo_elo=np.array([int(opponent_elo)]),
                        game_ts=np.zeros(1, np.int64), legal=[legal])
        p = self.log_probs(pos)[0].exp().cpu()
        best = sorted(legal, key=lambda i: -p[i])[:top]
        uci = [MOVES[i] if board.turn else _mirror(MOVES[i]) for i in best]
        return [(u, float(p[i])) for u, i in zip(uci, best)]

    # --- files ----------------------------------------------------------------------------------
    def save(self, path):
        torch.save(self.state, path)

    @classmethod
    def load(cls, path, base, device=None):
        return cls(base, torch.load(path, map_location="cpu", weights_only=False), device)
