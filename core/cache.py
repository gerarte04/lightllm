import torch
from dataclasses import dataclass


@dataclass
class PagedContext:
    """Paged cache view for one attention pass (slot_mapping is row-major).

    block_tables set -> decode from the cache; unset -> prefill over in-batch K/V.
    num_new_tokens set -> chunked pass: a flat stream of N tokens, decode rows first.
    """
    slot_mapping: torch.Tensor                  # (N,) int64
    block_tables: torch.Tensor | None = None    # (B, max_blocks) int32
    seq_lens: torch.Tensor | None = None        # (B,) int64, length after write
    num_new_tokens: torch.Tensor | None = None  # chunked pass: (B,) int64, tokens written per row
    num_decode: int = 0                         # rows [0, num_decode) hold one token each
    positions: torch.Tensor | None = None       # (N,) int64
    chunk_width: int = 0                        # width of the padded chunk grid
    chunk_index: torch.Tensor | None = None     # (P, chunk_width), position in the stream of each slot
    chunk_flat: torch.Tensor | None = None      # (Np,), slot in the (P, chunk_width) grid of each real token


class PagedKVCache:
    """Physical KV storage in fixed-size blocks shared by all sequences.

    Layout per layer: [num_blocks, block_size, num_kv_heads, head_dim]; a global
    slot id is block_id * block_size + offset. Pure torch ops (cuda, mps, cpu).
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=self.device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=self.device)

    @property
    def bytes_per_token(self) -> int:
        """K + V bytes held by one token across all layers."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    def write(
        self,
        layer_idx: int,
        key: torch.Tensor,          # [num_tokens, num_kv_heads, head_dim]
        value: torch.Tensor,        # [num_tokens, num_kv_heads, head_dim]
        slot_mapping: torch.Tensor,  # [num_tokens] (int64)
    ) -> None:
        k_flat = self.k_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        v_flat = self.v_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        slots = slot_mapping.to(device=k_flat.device, dtype=torch.long)
        k_flat[slots] = key.to(k_flat.dtype)
        v_flat[slots] = value.to(v_flat.dtype)

    def gather(
        self,
        layer_idx: int,
        block_tables: torch.Tensor,  # [B, max_blocks] physical block ids
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense K/V per row: [B, num_kv_heads, max_blocks*block_size, head_dim].
        Slots past a row's real length hold garbage; the caller masks them."""
        tables = block_tables.to(device=self.k_cache.device, dtype=torch.long)
        k = self.k_cache[layer_idx][tables]   # [B, max_blocks, block_size, H, D]
        v = self.v_cache[layer_idx][tables]
        B, mb, bs, H, D = k.shape
        k = k.reshape(B, mb * bs, H, D).permute(0, 2, 1, 3).contiguous()
        v = v.reshape(B, mb * bs, H, D).permute(0, 2, 1, 3).contiguous()
        return k, v
