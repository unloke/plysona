"""The base model: Maia3-5M, with the player's skill passed as a learned vector.

Plysona uses the released Maia3-5M weights unchanged. The only difference from Maia3's own
forward pass is that the side to move is described by a skill vector (computed from the
player's average rating) instead of a single game rating.
"""
import math
import types

import chess
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from maia3.models import MAIA3Model

MAIA3_5M = dict(history=8, use_padding=True, include_time_info=False, dim_emb=128, num_blocks=8, mlp_ratio=2.0,
                dropout=0.0, use_gab=True, use_relative_bias=False, use_absolute_pe=False, use_rms_norm=True,
                omit_qkv_biases=True, activation="gelu", dim_vit=256, head_hid_dim=256, num_heads=8, gab_gen_size=64,
                gab_per_square_dim=0, gab_intermediate_dim=64)
UNUSED = ("last_ln.", "fc_value", "fc_ponder")   # value / ponder heads: present in the checkpoint, never used
N_MOVES = 4352                                    # 64 x 64 from-to moves + 256 promotions
_R7 = [chess.square(f, 6) for f in range(8)]
_R8 = [chess.square(f, 7) for f in range(8)]


class Maia3Policy(MAIA3Model):
    def forward(self, boards, self_emb, oppo_elo):
        """boards (B, 8, 64) int8 piece codes, oldest board first; self_emb (B, 128); oppo_elo (B,).
        Returns move logits (B, 4352)."""
        tokens = F.one_hot(boards.long(), 13)[..., 1:].to(self_emb.dtype)
        tokens = tokens.permute(0, 2, 1, 3).reshape(boards.shape[0], 64, -1)
        oppo = self.interpolate_elo(oppo_elo.float()).to(tokens.dtype)
        se = self_emb.to(tokens.dtype).unsqueeze(1).expand(-1, 64, -1)
        x = self.token_projection(torch.cat([tokens, se, oppo.unsqueeze(1).expand(-1, 64, -1)], -1))
        for blk in self.transformer.layers:
            x = blk(x)
        x = self.transformer.norm(x)
        hd = self.cfg.head_hid_dim
        sq_from, sq_to = self.proj_sq_from(x), self.proj_sq_to(x)
        sb = torch.einsum("bid,bjd->bij", sq_from, sq_to) / math.sqrt(hd)
        pb = self.promo_bias_proj(sq_to[:, _R8]) * math.sqrt(hd)
        promo = (sb[:, _R7][:, :, _R8].unsqueeze(-1) + pb.unsqueeze(1)).reshape(x.size(0), 256)
        return torch.cat([sb.reshape(x.size(0), 4096), promo], 1)

    def trainable(self):
        """(name, tensor) pairs that personalization updates: everything except the unused heads."""
        return [(n, p) for n, p in self.named_parameters() if not n.startswith(UNUSED)]


def load_base(device="cpu", repo_id="UofTCSSLab/Maia3-5M", filename="maia3-5m.pt"):
    """Download (once) and load Maia3-5M from Hugging Face."""
    ck = torch.load(hf_hub_download(repo_id, filename), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        ck = ck["model_state_dict"]
    elif isinstance(ck, dict) and "model" in ck:
        ck = ck["model"]
    sd = {k.replace("smolgen", "gab"): v for k, v in ck.items()}   # older checkpoints say "smolgen"
    torch.manual_seed(0)
    model = Maia3Policy(types.SimpleNamespace(**MAIA3_5M))
    missing, _ = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(UNUSED)]
    if missing:
        raise RuntimeError(f"checkpoint is missing weights: {missing[:5]}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
