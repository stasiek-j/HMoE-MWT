import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

def tensorify_l(l: list | torch.Tensor) -> Any:
    all = l
    # # l is a list of tuples of weights and biases for each layer
    if isinstance(all, list):
        all = []
        for w, b in l:
            assert len(w.shape) == 3, "w should be 3D"
            assert len(b.shape) == 2, "b should be 2D"
            # w as [N, CI, CO] and b as [N, CO]
            b = b.unsqueeze(1)  # [N, 1, CO]
            w = torch.cat([w, b], dim=1)  # [N, CI+1, CO]
            w = rearrange(w, "n ci co -> n co ci")  # [N, CO, CI+1]
            # print(w.shape, b.shape)
            all += [w]
        all = torch.cat(all, dim=1)  # [N, CO, CI+1]
    return all

class WT(nn.Module):

    def __init__(self, dim, conf):
        super(WT, self).__init__()
        self.conf = conf
            
        self.project_in = nn.Linear(dim+1, dim).to(conf['device'])
        self.classifier = nn.Sequential(
            *[ nn.Sequential(SelfAttention(dim=dim, layer_scale=0.1), Block(dim=dim, mult=conf['mlp_mult'], layer_scale=0.1)) \
                    for _ in range(conf['classifier_depth']) ]
        ).to(conf['device'])
        self.to_logits = nn.Linear(dim, conf['class_count']).to(conf['device'])
        depth = len(conf['siren_dim'])
        self.base = nn.Parameter(torch.zeros(size=(1, depth * dim, dim+1)).to(conf['device']))
        if conf['svd']:
            helper = self.forward
            def forward_svd(x):
                x = tensorify_l(x)
                # k = x.shape[1] // 2
                u, s, v = torch.linalg.svd(x[:, :, :-1].float(), full_matrices=False)
                # u, s, v = u.half(), s.half(), v.half()
                mask = torch.zeros_like(s, dtype=torch.bool)
                mask[:, ::2] = True
                s = s * mask
                x = torch.cat([u @ torch.diag_embed(s) @ v, x[:, :, -1:]], dim=-1)
                return helper(x)

            self.forward = forward_svd

    def forward(self, l):
        all = tensorify_l(l)
        # print(all.shape, self.base.shape)
        all = (all + self.base) # [N, CO, CI+1]
        if self.conf['modulation_scale'] > 0:
            all = (all * self.conf['modulation_scale']) # [N, CO, CI+1]
        else:
            all = F.layer_norm(all, all.shape[1:]) # [N, CO, CI+1]
        # print(all.shape)
        all = self.project_in(all) # [N, CO, CI]
        all = self.classifier(all) # [N, 1+CO, CI]
        all = all.mean(dim=1) # [N, CI]
        return self.to_logits(all) # [N, 10]

class MoEFFN(nn.Module):
    
    def __init__(self, dim, dim_feedforward, num_experts=4, top_k=2,
                 dropout=0.1, aux_loss_scaled=False, layer_scale=0.1):
        
        super().__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_scaled = aux_loss_scaled  # if True → scaled aux loss
        self.norm = nn.LayerNorm(dim)
        self.layer_scale = layer_scale
        
        # Gating network
        self.gate = nn.Linear(dim, num_experts)

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, dim),
            )
            
            for _ in range(num_experts)
            
        ])

    def forward(self, x, extra_bias=None):
        
        """
        x: [batch, tokens, d_model]

        """

        x = self.norm(x)
        batch_size, tokens, d_model = x.shape
        num_tokens = tokens * batch_size

        x_flat = x.view(num_tokens, d_model)

        # --- Gating ---
        logits = self.gate(x_flat)                    # [tokens, E]
        
        if extra_bias is not None:
            logits = logits + extra_bias.view(-1, self.num_experts)
        
        probs = F.softmax(logits, dim=-1)             # [tokens, E]

        # Top-k routing
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)   # [tokens, k]
        topk_gates = F.softmax(topk_vals, dim=-1)                      # [tokens, k]

        # --- Auxiliary load-balancing loss ---
        # P_e: mean probability per expert (soft, differentiable)
        P = probs.mean(dim=0)                         # [E], sums to 1

        # f_e: fraction of routed (token,k) assignments per expert
        assignments = topk_idx.reshape(-1)            # [tokens*k]
        counts = torch.bincount(assignments,
                                minlength=self.num_experts).float().to(x.device)
        f = counts / (assignments.numel() + 1e-8)     # [E], sums to 1
        f = f.detach()                                # no grad through hard routing

        aux_loss = self.num_experts*(f * P).sum()                      # ∑ f_e * P_e
        
        if self.aux_loss_scaled:
            aux_loss = self.num_experts * aux_loss    # scaled version: 1 = balanced, E = collapse

        # --- Dispatch to experts ---
        output = x_flat.new_zeros(num_tokens, d_model)

        for expert_id, expert in enumerate(self.experts):
            token_idx, k_pos_idx = (topk_idx == expert_id).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue

            gates_for_tokens = topk_gates[token_idx, k_pos_idx]         # [n]
            expert_output = expert(x_flat[token_idx]) * gates_for_tokens.unsqueeze(1)
            output[token_idx] += expert_output

        output = output.view(batch_size, tokens, d_model)
        output = self.layer_scale * output + x
        
        return output, aux_loss
class LayerMoE(nn.Module):
    """
    Stage-1: layer-wise residual MoE (E1 experts)
    Stage-2: shared token-wise MoE (4 experts), conditioned by adding a bias from Stage-1 gate
    """

    def __init__(self,
                 dim,
                 num_layers,            # L
                 tokens_per_layer,      # TPL
                 num_layer_experts=8,   # E1
                 top_k_layer=2,
                 layer_expert_mult=4,
                 layer_scale=0.1,
                 layer_dropout=0.1,
                 token_expert_mult=4,
                 top_k_token=2,
                 num_token_experts=4,
                 token_dropout=0.1):
        super().__init__()

        self.dim = dim
        self.L = num_layers
        self.TPL = tokens_per_layer
        self.E1 = num_layer_experts
        self.K1    = top_k_layer

        # -------- Stage-1 (layer-wise residual MoE) --------
        self.pre_ln1 = nn.LayerNorm(dim)
        self.layer_gate = nn.Linear(dim, num_layer_experts)
        self.layer_scale = layer_scale

        self.layer_experts = nn.ModuleList([
            Block(dim=dim, mult=layer_expert_mult, layer_scale=layer_scale)
            for _ in range(num_layer_experts)
        ])
        self.layer_dropout = nn.Dropout(layer_dropout)
      
        # -------- Stage-2 (shared token-wise MoE, 4 experts) --------
        self.shared_token_moe = MoEFFN(
            dim=dim,
            dim_feedforward=dim*token_expert_mult,
            num_experts=num_token_experts,
            top_k=top_k_token,
            dropout=token_dropout,
            aux_loss_scaled=False,
            layer_scale=layer_scale
        )

        self.bias_matrix = nn.Parameter(torch.zeros(num_layer_experts, num_token_experts))

    def forward(self, x):
        """
        x: [N, K, C], tokens per layer must be contiguous, K = L * TPL
        """
        N, K, C = x.shape
        assert K == self.L * self.TPL

        # ===== Stage-1 =====
        x_ln = self.pre_ln1(x)                         # [N,K,C]
        x_layers = x_ln.view(N, self.L, self.TPL, C)   # [N,L,TPL,C]
        z = x_layers.mean(dim=2)                       # [N,L,C]

        logits1 = self.layer_gate(z)                   # [N,L,E1]
        probs1  = F.softmax(logits1, dim=-1)           # [N,L,E1]

        # --- Stage-1 aux loss ---
        topk_vals1, topk_idx1 = torch.topk(logits1, self.K1, dim=-1)
        topk_gates1 = F.softmax(topk_vals1, dim=-1)
        
        P1 = probs1.reshape(-1, self.E1).mean(dim=0)
        assignments1 = topk_idx1.reshape(-1)
        counts1 = torch.bincount(assignments1, minlength=self.E1).float().to(x.device)
        f1 = (counts1 / (assignments1.numel() + 1e-8)).detach()
        aux1 = self.E1 * (f1 * P1).sum()

        # ---- Sparse mixing weights w_sparse: [N,K,E1] with only K1 nonzeros per (N,L) ----
        w_sparse = x.new_zeros(N, self.L, self.TPL, self.E1)              # [N,L,TPL,E1]
        # scatter gates into expert dim for every token in the layer
        w_sparse.scatter_(
            dim=-1,
            index=topk_idx1.unsqueeze(2).expand(N, self.L, self.TPL, self.K1),  # [N,L,TPL,K1]
            src=topk_gates1.unsqueeze(2).expand(N, self.L, self.TPL, self.K1)   # [N,L,TPL,K1]
        )
        w_sparse = w_sparse.view(N, K, self.E1)                            # [N,K,E1]

        # ---- Compute expert outputs and mix with sparse weights ----
        # expert_outs_all: [N,K,C,E1]
        expert_outs_all = torch.stack([expert(x_ln) for expert in self.layer_experts], dim=-1)
        mixed = (expert_outs_all * w_sparse.unsqueeze(2)).sum(dim=-1)     # [N,K,C]
        # x_stage1 = x + self.layer_scale*self.layer_dropout(mixed)   
        x_stage1 = x + self.layer_dropout(mixed)  
        # [N,K,C]

        # ===== bias conditioning =====
        bias = w_sparse @ self.bias_matrix

        # ===== Stage-2 with bias =====
        y, aux2 = self.shared_token_moe(x_stage1, extra_bias=bias)  

        return y, (aux1 + aux2)/2.0


class Block(nn.Module):

    def __init__(self, dim, mult, layer_scale):
        super(Block, self).__init__()

        self.m = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )
        self.scale = nn.Parameter(layer_scale * torch.ones((dim,)))

    def forward(self, x):
        return (x + self.scale * self.m(x))

class SelfAttention(nn.Module):

    def __init__(self, dim, layer_scale):
        super().__init__()
        self.dim = dim

        self.head_dim = 64
        self.heads = dim // self.head_dim
        self.scale = self.head_dim ** -0.5

        self.norm = nn.LayerNorm(self.dim)
        self.to_qkv = nn.Linear(self.dim, 3*self.heads*self.head_dim, bias=False)
        self.to_out = nn.Linear(self.heads*self.head_dim, self.dim)

        self.layer_scale = nn.Parameter(layer_scale * torch.ones((self.dim,)))
        self.attn_weights = None

    def forward(self, x):
        # print('input act peek', x[0, 0, :5], 'num tokens', x.shape[1])
        skip = x

        # x as [N, K, C]
        N, K, C = x.shape
        x = self.norm(x)
        # print('post norm peek', x[0, 0, :5])
        qkv = self.to_qkv(x) # [N, K, 3*H]
        qkv = rearrange(qkv, 'n k (qkv h d) -> qkv n h k d', h=self.heads, qkv=3)
        q, k, v = qkv[0], qkv[1], qkv[2] # [N, H, K, D]

        att = torch.einsum('n h i d, n h j d -> n h i j', q, k) # [N, H, K, K]
        att = att * self.scale
        att = F.softmax(att, dim=-1) # [N, H, K, K]
        self.attn_weights = att

        out = torch.einsum('n h i j, n h j d -> n h i d', att, v) # [N, H, K, D]
        out = rearrange(out, 'n h k d -> n k (h d)') # [N, K, H*D]
        out = self.to_out(out) # [N, K, C]
        out = (out * self.layer_scale)

        # print('out range', out.min().item(), out.max().item(), 'peek', out[0, 0, :5])

        return out + skip

class WT_MoE_v2(nn.Module):

    def __init__(self, dim:int, conf:dict[str, Any]):
        
        super(WT_MoE_v2, self).__init__()
        
        self.conf = conf
        self.dropout = conf['drop_out']
        self.scale = conf['scale_mult']

        self.project_in = nn.Linear(dim+1, dim)
        
        self.classifier = nn.Sequential(
            *[ nn.Sequential(SelfAttention(dim=dim, layer_scale=conf['scale_mult']), LayerMoE(dim=dim, 
            num_layers=conf['siren_depth'], tokens_per_layer=dim, num_layer_experts=conf['num_layer_experts'], layer_expert_mult=conf['moe_dim_mult'],  token_expert_mult=conf['moe_dim_mult'],num_token_experts=conf['num_token_experts'], top_k_layer=conf['top_k_layer'], top_k_token=conf['top_k_token'], layer_dropout=conf['drop_out'], token_dropout=conf['drop_out'], layer_scale=conf['scale_mult'])) \
                    for _ in range(conf['classifier_depth']) ])
        
        self.to_logits = nn.Linear(dim, conf['class_count'])
        
        depth = len(conf['siren_dim'])
        
        self.base = nn.Parameter(torch.zeros(size=(1, depth * dim, dim+1)))

    def forward(self, l):
        
        # l is a list of tuples of weights and biases for each layer

        all = tensorify_l(l)
        
        all = (all + self.base) # [N, CO, CI+1]
        
        if self.conf['modulation_scale'] > 0:
            
            all = (all * self.conf['modulation_scale']) # [N, CO, CI+1
            
        else:
            
            all = F.layer_norm(all, all.shape[1:]) # [N, CO, CI+1
            
        # print(all.shape)
        
        all = self.project_in(all) # [N, CO, CI]

        balance_temp = []
        
        for i_layer, layer in enumerate(self.classifier):
        
            all, balance = layer(all)
            balance_temp.append(balance)

        all = all.mean(dim=1) # [N, CI]
        
        return self.to_logits(all), torch.mean(torch.stack(balance_temp)) # [N, 10]

