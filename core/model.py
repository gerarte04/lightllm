import torch
from torch import nn
from torch.nn import functional as F

from core.cache import PagedKVCache, PagedContext
from core.cache_manager import CacheManager
from core.profiling import span
from core.sampler import Sampler
from core.sequence import pad_rows


def get_head_dim(config) -> int:
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


def rope_theta(config) -> float:
    theta = getattr(config, "rope_theta", None)
    return theta if theta is not None else config.rope_parameters["rope_theta"]


def rope_cos_sin(T, d, base):
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))  # θ_i, (d/2,)
    pos = torch.arange(T).float()                                    # m
    freqs = torch.outer(pos, inv_freq)                               # m·θ_i, (T, d/2)
    emb = torch.cat([freqs, freqs], dim=-1)                          # (T, d)
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(x, cos, sin):           # x: (B, n_heads, T, d)
    return x * cos + rotate_half(x) * sin


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GroupQueryAttention(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.num_att_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = get_head_dim(config)
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(config.hidden_size, self.num_att_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_att_heads * self.head_dim, config.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            cache: PagedKVCache = None,
            pad_size: torch.Tensor = None,
            ctx: PagedContext = None
            ) -> torch.Tensor:
        B, T, _ = x.size()

        # The spans partition the layer into disjoint ranges for benchmarks/bench_profiler.py.
        with span("attn_qkv_proj"):
            q = self.q_proj(x).view(B, T, self.num_att_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        with span("attn_rope"):
            q, k = self.q_norm(q), self.k_norm(k)

            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)   # (1,1,T,d)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None and ctx is None:
            raise ValueError("a PagedContext is required when a paged cache is provided")

        if ctx is not None and ctx.num_new_tokens is not None:        # chunked pass: flat tokens
            with span("attn_o_proj"):
                return self.o_proj(self._attend_cached_rows(q, k, v, cache, ctx).unsqueeze(0))     # (1,N,H*D)

        if cache is None or ctx.block_tables is None:               # no cache / prefill: in-batch K/V
            if cache is not None:
                with span("attn_cache_write"):
                    self._write_prefill(k, v, cache, ctx, pad_size)
            keep = self._causal_pad_keep(T, pad_size, x.device)
        else:                                                       # decode: K/V gathered from the cache
            with span("attn_cache_write"):
                self._write_decode(k, v, cache, ctx)
            with span("attn_gather"):
                k, v = cache.gather(self.layer_idx, ctx.block_tables)
            keep = self._decode_keep(ctx.seq_lens, T, k.size(2), x.device)
        with span("attn_sdpa"):
            out = self._attend(q, k, v, keep)
        with span("attn_o_proj"):
            return self.o_proj(out)

    # --- cache writes ------------------------------------------------------
    def _write_prefill(self, k, v, cache, ctx, pad_size):
        """Scatter the real (non-pad) tokens, row-major, into their slots."""
        _, _, T, _ = k.shape
        real = torch.arange(T, device=k.device)[None, :] >= pad_size[:, None]   # (B,T)
        cache.write(self.layer_idx, k.transpose(1, 2)[real], v.transpose(1, 2)[real],
                    ctx.slot_mapping)                                          # (N_real, H, D)

    def _write_decode(self, k, v, cache, ctx):
        B, _, T, _ = k.shape
        k_tok = k.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
        v_tok = v.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
        cache.write(self.layer_idx, k_tok, v_tok, ctx.slot_mapping)

    def _attend_cached_rows(self, q, k, v, cache, ctx):
        """Chunked pass: q, k, v (1, H, N, d) -> (N, H*D)."""
        num_decode, N = ctx.num_decode, q.size(2)
        with span("attn_cache_write"):
            cache.write(self.layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1), ctx.slot_mapping)
        q_tok = q[0].transpose(0, 1)                               # (N, H, d)
        new, lens = ctx.num_new_tokens, ctx.seq_lens
        outputs = []
        if num_decode:
            outputs.append(self._gathered_attention(
                q_tok[:num_decode].unsqueeze(2), cache, ctx, slice(0, num_decode), (lens - new)[:num_decode, None]))
        if N > num_decode:
            width, num_chunks = ctx.chunk_width, lens[num_decode:].size(0)
            q_chunk = q_tok.index_select(0, ctx.chunk_index.flatten())
            q_chunk = q_chunk.view(num_chunks, width, self.num_att_heads, self.head_dim).transpose(1, 2)
            q_pos = (lens[num_decode:] - new[num_decode:])[:, None] + torch.arange(width, device=q.device)
            q_pos = torch.minimum(q_pos, (lens[num_decode:] - 1)[:, None])       # padded queries: last position
            out = self._gathered_attention(q_chunk, cache, ctx, slice(num_decode, None), q_pos)
            outputs.append(out.index_select(0, ctx.chunk_flat))
        return torch.cat(outputs)                                  # (N, H*D)

    def _gathered_attention(self, q, cache, ctx, rows, q_pos):
        """q (R, H, T, d), q_pos (R, T) -> (R*T, H*D)."""
        with span("attn_gather"):
            k, v = cache.gather(self.layer_idx, ctx.block_tables[rows])
        with span("attn_sdpa"):
            k_idx = torch.arange(k.size(2), device=q.device)
            keep = k_idx[None, None, None, :] <= q_pos[:, None, :, None]              # (R,1,T,L)
            return self._attend(q, k, v, keep).flatten(0, 1)

    # --- attention masks (True = attend, for SDPA) -------------------------
    def _causal_pad_keep(self, T, pad_size, device):
        idx = torch.arange(T, device=device)
        blocked = idx[None, :] > idx[:, None]                 # (T,T) causal
        border = pad_size[:, None, None]                      # (B,1,1)
        k_idx = idx[None, None, :]                            # (1,1,T)
        q_idx = idx[None, :, None]                            # (1,T,1)
        blocked = blocked[None] | ((k_idx < border) & (q_idx >= border))
        return (~blocked)[:, None]                            # (B,1,T,T)

    def _decode_keep(self, seq_lens, T, L, device):
        k_idx = torch.arange(L, device=device)                              # (L,)
        q_pos = seq_lens[:, None] - T + torch.arange(T, device=device)[None, :]  # (B,T)
        return (k_idx[None, None, :] <= q_pos[:, :, None])[:, None]             # (B,1,T,L)

    def _attend(self, q, k, v, keep):
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                                             attn_mask=keep,
                                             enable_gqa=self.num_att_heads > self.num_kv_heads)
        out = out.transpose(1, 2).contiguous().view(q.size(0), q.size(2), -1)
        return out                                   # (B,T,H*D): the caller applies o_proj


class Block(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupQueryAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            cache: PagedKVCache = None,
            pad_size: torch.Tensor = None,
            ctx: PagedContext = None
            ) -> torch.Tensor:
        with span("norm_input"):
            h = self.input_layernorm(x)
        x = x + self.self_attn(h, cos, sin, cache, pad_size, ctx)
        with span("norm_post"):
            h = self.post_attention_layernorm(x)
        with span("mlp"):
            return x + self.mlp(h)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Block(config, layer_idx=i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.init_rope_tables()

    def init_rope_tables(self, device=None) -> None:
        """(Re)build the non-persistent RoPE tables, e.g. after loading on the meta device."""
        cos, sin = rope_cos_sin(self.config.max_position_embeddings, get_head_dim(self.config),
                                base=rope_theta(self.config))
        self.register_buffer("cos", cos.to(device), persistent=False)
        self.register_buffer("sin", sin.to(device), persistent=False)

    def forward(
            self,
            x: torch.Tensor,
            cache: PagedKVCache = None,
            pad_size: torch.Tensor = None,
            ctx: PagedContext = None
            ) -> torch.Tensor:
        with span("embed"):
            x = self.embed_tokens(x)
        B, T, _ = x.shape
        if pad_size is None:
            pad_size = torch.zeros((B,), dtype=torch.long, device=x.device)
        if ctx is not None and ctx.positions is not None:                       # chunked pass: flat tokens
            positions = ctx.positions[None, :]                                  # (1,N)
        elif ctx is not None and ctx.block_tables is not None:
            positions = ctx.seq_lens[:, None] - T + torch.arange(T, device=x.device)[None, :]
        else:
            positions = torch.arange(T, device=x.device)[None, :] - pad_size[:, None]   # (B,T)
        positions = positions.clamp(min=0)
        cos, sin = self.cos[positions], self.sin[positions]                            # (B,T,d)
        for layer in self.layers:
            x = layer(x, cos, sin, cache, pad_size, ctx)
        with span("norm_final"):
            return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
            self,
            x: torch.Tensor,
            cache: PagedKVCache = None,
            pad_size: torch.Tensor = None,
            ctx: PagedContext = None,
            logits_to_keep: int | None = None,
            logits_rows: torch.Tensor = None,
            ) -> torch.Tensor:
        """logits_to_keep=N computes the LM head for the last N positions only.

        The full (B,T,V) logits cost B*T*vocab elements; a serving prefill only
        samples the last position, so the runner passes logits_to_keep=1.
        logits_rows: flat positions to compute in a chunked pass instead.
        """
        h = self.model(x, cache, pad_size, ctx)
        if logits_rows is not None:
            h = h[:, logits_rows]
        elif logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        with span("lm_head"):
            return self.lm_head(h)

    @torch.no_grad()
    def naive_generate(
            self,
            input_ids: torch.Tensor,
            max_length: int,
            cache: PagedKVCache = None,
            temperature: float = 1.0,
            top_k: int = 0,
            top_p: float = 1.0,
            repetition_penalty: float = 1.0,
            no_repeat_ngram_size: int = 0,
            eos_token_id: int = None,
            pad_token_id: int = None
            ) -> torch.Tensor:
        self.eval()
        sampler = Sampler(temperature, top_k, top_p, repetition_penalty, no_repeat_ngram_size)
        device = input_ids.device
        B = input_ids.size(0)
        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.config, "pad_token_id", None)
        max_seq_len = getattr(self.config, "max_position_embeddings", None)
        fill_id = pad_token_id if pad_token_id is not None else (eos_token_id if eos_token_id is not None else 0)

        # left padding per row
        if pad_token_id is not None:
            pad_size = (input_ids == pad_token_id).long().cumprod(dim=1).sum(dim=1)
        else:
            pad_size = torch.zeros(B, dtype=torch.long, device=device)

        cur, cur_pad = input_ids, pad_size      # active rows, shrinks over time
        row_ids = torch.arange(B, device=device)
        seq_ids = list(range(B))                # stable cache-manager ids per row
        outputs = [None] * B
        manager = CacheManager(cache) if cache is not None else None

        def finish(done: torch.Tensor) -> bool:
            """Save finished rows, free their blocks, drop them from the batch."""
            nonlocal cur, cur_pad, row_ids, seq_ids
            if not done.any():
                return False
            done_idx = done.nonzero(as_tuple=True)[0].tolist()
            for b in done_idx:
                outputs[row_ids[b]] = cur[b]
                if manager is not None:
                    manager.free(seq_ids[b])
            keep = ~done
            if not keep.any():
                return True
            keep_idx = keep.nonzero(as_tuple=True)[0].tolist()
            cur, cur_pad, row_ids = cur[keep], cur_pad[keep], row_ids[keep]
            seq_ids = [seq_ids[b] for b in keep_idx]
            return False

        if max_seq_len is not None and finish(cur.size(1) - cur_pad >= max_seq_len):
            return pad_rows(outputs, fill_id, device, left=False)[0]

        for step in range(max_length):
            if step == 0 or cache is None:
                tokens = cur
                ctx = None
                if manager is not None:
                    lens = (cur.size(1) - cur_pad).tolist()
                    for sid, n in zip(seq_ids, lens):
                        manager.append_tokens(sid, n)
                    ctx = manager.prefill_context(seq_ids, lens, device)
                logits = self(tokens, cache=cache, pad_size=cur_pad, ctx=ctx)
            else:
                tokens = cur[:, -1:]
                for sid in seq_ids:
                    manager.append_tokens(sid, 1)
                ctx = manager.decode_context(seq_ids, 1, device)
                logits = self(tokens, cache=cache, ctx=ctx)

            next_token = sampler(logits[:, -1, :], history=cur, pad_size=cur_pad)
            cur = torch.cat((cur, next_token), dim=1)

            done = torch.zeros(cur.size(0), dtype=torch.bool, device=device)
            if eos_token_id is not None:
                done |= next_token[:, 0] == eos_token_id
            if max_seq_len is not None:
                done |= cur.size(1) - cur_pad >= max_seq_len
            if finish(done):
                break

        for b, i in enumerate(row_ids):  # rows still active when the loop ended
            outputs[i] = cur[b]
        return pad_rows(outputs, fill_id, device, left=False)[0]
