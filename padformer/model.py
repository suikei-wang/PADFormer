from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed, Block

from .pos_embed import get_2d_sincos_pos_embed


class PADFormer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 top_k=10, spatial_weight=0.3, spatial_sigma=2.0,
                 num_global_tokens=32):
        super().__init__()
        self.top_k = top_k
        self.spatial_weight = spatial_weight
        self.spatial_sigma = spatial_sigma
        self.num_global_tokens = num_global_tokens

        # ---- shared ViT encoder (MAE) ----
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.grid = int(num_patches ** 0.5)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                                     for _ in range(depth)])
        self.norm = norm_layer(embed_dim)

        # ---- decoder ----
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.ref_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)
        # anomaly-agnostic tokens: T_global (32 x d') and T_local (M x 1 x d')
        self.global_ref_tokens = nn.Parameter(torch.zeros(1, num_global_tokens, decoder_embed_dim))
        self.local_ref_tokens = nn.Parameter(torch.zeros(1, num_patches, 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True,
                                                   norm_layer=norm_layer) for _ in range(decoder_depth)])
        self.ref_cross_attention = nn.ModuleList([nn.MultiheadAttention(decoder_embed_dim, decoder_num_heads,
                                                                        batch_first=True) for _ in range(decoder_depth)])
        self.ref_cross_norm = nn.ModuleList([norm_layer(decoder_embed_dim) for _ in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans)

        # ---- STN localization net: 7x7 (32ch) and 5x5 (10ch) convs, each + 2x2 maxpool ----
        self.localization = nn.Sequential(
            nn.Conv2d(decoder_embed_dim * 2, 32, kernel_size=7, padding=3), nn.MaxPool2d(2, 2), nn.ReLU(True),
            nn.Conv2d(32, 10, kernel_size=5, padding=2), nn.MaxPool2d(2, 2), nn.ReLU(True))
        conv_out = max(1, (self.grid // 4) ** 2 * 10)
        self.fc_loc = nn.Sequential(nn.Linear(conv_out, 32), nn.ReLU(True), nn.Linear(32, 6))

        self.initialize_weights()

    # ------------------------------------------------------------------ init
    def initialize_weights(self):
        self.pos_embed.data.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid, cls_token=True)).float().unsqueeze(0))
        self.decoder_pos_embed.data.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.grid, cls_token=True)).float().unsqueeze(0))
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        for p in (self.cls_token, self.mask_token, self.global_ref_tokens, self.local_ref_tokens):
            nn.init.normal_(p, std=.02)
        self.apply(self._init_weights)
        # STN starts as the identity transform
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # ------------------------------------------------------------- patch ops
    def patchify(self, imgs):
        p = self.patch_embed.patch_size[0]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        return torch.einsum('nchpwq->nhwpqc', x).reshape(imgs.shape[0], h * w, p ** 2 * 3)

    def unpatchify(self, x):
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** .5)
        x = torch.einsum('nhwpqc->nchpwq', x.reshape(x.shape[0], h, w, p, p, 3))
        return x.reshape(x.shape[0], 3, h * p, h * p)

    @staticmethod
    def random_masking(x, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        ids_shuffle = torch.argsort(torch.rand(N, L, device=x.device), dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        x_masked = torch.gather(x, 1, ids_shuffle[:, :len_keep].unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :len_keep] = 0
        return x_masked, torch.gather(mask, 1, ids_restore), ids_restore

    # --------------------------------------------------------------- encoder
    def encode(self, x, mask_ratio=0.0):
        x = self.patch_embed(x) + self.pos_embed[:, 1:, :]
        mask = ids_restore = None
        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore

    # ------------------------------------------------ STN + patch selection
    def stn(self, query, refs):
        """query: [B, M, D]; refs: [B, N, M, D] -> aligned refs [B, N*M, D].
        One affine theta per sample, predicted from query + mean ref, applied only to refs."""
        B, M, D = query.shape
        N, h = refs.shape[1], self.grid
        combined = torch.cat([query, refs.mean(dim=1)], dim=-1).transpose(1, 2).reshape(B, 2 * D, h, h)
        theta = self.fc_loc(self.localization(combined).flatten(1)).view(B, 2, 3)
        refs_2d = refs.permute(0, 1, 3, 2).reshape(B * N, D, h, h)
        theta = theta.unsqueeze(1).expand(B, N, 2, 3).reshape(B * N, 2, 3)
        grid = F.affine_grid(theta, refs_2d.size(), align_corners=False)
        warped = F.grid_sample(refs_2d, grid, align_corners=False)
        return warped.view(B, N, D, M).permute(0, 1, 3, 2).reshape(B, N * M, D)

    def select_top_k(self, query, refs):
        """Hybrid feature/spatial similarity (Eqs. 1-3), returns s_j: [B, M, k, D]."""
        B, M, D = query.shape
        aligned = self.stn(query, refs.view(B, -1, M, D))
        sim = torch.bmm(F.normalize(query, dim=-1), F.normalize(aligned, dim=-1).transpose(1, 2))
        ys, xs = torch.meshgrid(torch.arange(self.grid), torch.arange(self.grid), indexing='ij')
        pos = torch.stack([xs.flatten(), ys.flatten()], 1).float().to(query.device)
        ref_pos = pos.repeat(aligned.shape[1] // M, 1)
        s_spatial = torch.exp(-torch.cdist(pos, ref_pos) / self.spatial_sigma)
        sim = (1 - self.spatial_weight) * sim + self.spatial_weight * s_spatial.unsqueeze(0)
        idx = torch.topk(sim, k=min(self.top_k, aligned.shape[1]), dim=-1).indices      # [B, M, k]
        return torch.gather(aligned.unsqueeze(1).expand(-1, M, -1, -1), 2,
                            idx.unsqueeze(-1).expand(-1, -1, -1, D))

    # --------------------------------------------------------------- decoder
    def decode(self, x, ids_restore, ref_feats):
        x = self.decoder_embed(x)
        refs = self.ref_embed(torch.cat([r[:, 1:, :] for r in ref_feats], dim=1))   # [B, N*M, d']
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1) + self.decoder_pos_embed

        B, M, D, k = x.shape[0], ids_restore.shape[1], x.shape[2], self.top_k
        # attention mask: every query sees all global/local tokens, but only its own k selected patches
        off = self.num_global_tokens + M
        attn_mask = torch.zeros(M + 1, off + M * k, dtype=torch.bool, device=x.device)
        own = (torch.arange(M * k, device=x.device).unsqueeze(0) // k) == torch.arange(M, device=x.device).unsqueeze(1)
        attn_mask[1:, off:] = ~own
        g = self.global_ref_tokens.expand(B, -1, -1)
        l = self.local_ref_tokens.expand(B, -1, -1, -1).reshape(B, M, D)

        for blk, xattn, norm in zip(self.decoder_blocks, self.ref_cross_attention, self.ref_cross_norm):
            x = blk(x)
            sel = self.select_top_k(x[:, 1:, :], refs).reshape(B, M * k, D)
            kv = torch.cat([g, l, sel], dim=1)
            x = norm(x + xattn(x, kv, kv, attn_mask=attn_mask)[0])
        return self.decoder_pred(self.decoder_norm(x))[:, 1:, :]

    def forward(self, img, ref_imgs, mask_ratio=0.4):
        """img: [B,3,H,W] (ImageNet-normalized); ref_imgs: list of N tensors [B,3,H,W].
        Returns predicted patches [B, M, p*p*3] and the binary mask [B, M] (1 = masked)."""
        latent, mask, ids_restore = self.encode(img, mask_ratio)
        ref_feats = [self.encode(r)[0] for r in ref_imgs]
        return self.decode(latent, ids_restore, ref_feats), mask


def padformer_base(**kw):
    return PADFormer(embed_dim=768, depth=12, num_heads=12, **kw)


def padformer_large(**kw):
    return PADFormer(embed_dim=1024, depth=24, num_heads=16, **kw)


MODELS = {'base': padformer_base, 'large': padformer_large}


def load_checkpoint(model, path):
    """Load a PADFormer checkpoint or MAE-pretrained encoder weights (non-matching keys are ignored)."""
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = sd.get('model', sd)
    sd = {k.replace('module.', '', 1): v for k, v in sd.items() if not k.startswith(('perceptual_loss.', 'lpips_loss.'))}
    own = model.state_dict()
    sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing, _ = model.load_state_dict(sd, strict=False)
    print(f'Loaded {len(sd)} tensors from {path} ({len(missing)} missing)')
    return model
