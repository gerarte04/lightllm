import torch

from core.cache import PagedKVCache
from core.cache_manager import KV_CACHE_MODES, CacheManager, ContiguousCacheManager
from core.device import resolve_device, resolve_dtype
from core.model import Transformer, get_head_dim
from core.profiling import span
from core.sampler import Sampler
from core.sequence import Batch, BatchPhase, Sequence, SeqStatus, pad_rows


class ModelRunner:
    """Prefill: left-padded prompts, real K/V scattered into paged slots.
    Decode: (B,1) last tokens, K/V written then gathered via block tables.
    Mixed batch (chunked prefill): one flat stream of the decode tokens followed
    by the prompt chunks, every row attending over its K/V in the cache.

    kv_cache_mode: "paged" allocates blocks as a sequence grows, "contiguous"
    reserves its maximum length up front (see ContiguousCacheManager).
    kv_tokens: size the KV pool by a token budget instead of max_seqs * max_len.
    device=None keeps the model's device; "auto" picks cuda -> mps -> cpu.
    """

    def __init__(self, model: Transformer, max_seqs: int, max_len: int = None,
                 device=None, dtype=None, pad_id: int = None, block_size: int = 16,
                 kv_cache_mode: str = "paged", kv_tokens: int = None):
        if kv_cache_mode not in KV_CACHE_MODES:
            raise ValueError(f"unknown kv cache mode {kv_cache_mode!r}; expected one of {KV_CACHE_MODES}")
        self.kv_cache_mode = kv_cache_mode
        self.device = resolve_device(device) if device is not None else next(model.parameters()).device
        self.dtype = resolve_dtype(dtype, self.device) if dtype is not None else next(model.parameters()).dtype
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        cfg = self.model.config
        ctx_len = getattr(cfg, "max_position_embeddings", None)
        self.max_len = min(max_len or ctx_len, ctx_len) if ctx_len else (max_len or 8192)
        self.pad_id = pad_id if pad_id is not None else (
            getattr(cfg, "pad_token_id", None) or getattr(cfg, "eos_token_id", None) or 0)
        blocks_per_seq = (self.max_len + block_size - 1) // block_size
        self.num_blocks = (max_seqs * blocks_per_seq if kv_tokens is None
                           else max(1, -(-kv_tokens // block_size)))      # ceil
        self.cache = PagedKVCache(cfg.num_hidden_layers, self.num_blocks, block_size,
                                  cfg.num_key_value_heads, get_head_dim(cfg), self.dtype, self.device)
        self.cm = (ContiguousCacheManager(self.cache, self.max_len) if kv_cache_mode == "contiguous"
                   else CacheManager(self.cache))

    @torch.no_grad()
    def run(self, batch: Batch) -> list[int]:
        if batch.phase is BatchPhase.MIXED and batch.chunks:
            return self._mixed(batch)
        if batch.phase is BatchPhase.PREFILL:
            return self._prefill(batch.seqs)
        return self._decode(batch.seqs)

    def _prefill(self, seqs: list[Sequence]) -> list[int]:
        # A preempted sequence replays its prompt and the output generated so far.
        rows = [s.prefill_ids for s in seqs]
        with span("reserve"):
            for seq, row in zip(seqs, rows):
                self.cm.append_tokens(seq.seq_id, len(row))
        input_ids, pad_size = pad_rows(rows, self.pad_id, self.device)  # (B,T)
        # prompt blocks were reserved by Scheduler -> CacheManager.allocate
        with span("block_table"):
            ctx = self.cm.prefill_context([s.seq_id for s in seqs], [len(r) for r in rows], self.device)
        # Only the last position is sampled: skip the LM head for the other T-1 positions.
        logits = self.model(input_ids, cache=self.cache, pad_size=pad_size, ctx=ctx, logits_to_keep=1)
        return self._sample(seqs, logits[:, -1, :], history=(input_ids, pad_size))

    def _mixed(self, batch: Batch) -> list[int]:
        num_decode, chunks = batch.num_decode, batch.chunks
        with span("reserve"):
            for seq in batch.seqs[:num_decode]:
                self.cm.append_tokens(seq.seq_id, 1)
            for seq, (_, length) in zip(batch.seqs[num_decode:], chunks):
                self.cm.append_tokens(seq.seq_id, length)
        ids = [s.last_token for s in batch.seqs[:num_decode]]
        last = {seq.seq_id: i for i, seq in enumerate(batch.seqs[:num_decode])}
        offset = num_decode
        for seq, (start, length) in zip(batch.seqs[num_decode:], chunks):
            ids += seq.prefill_ids[start:start + length]
            last[seq.seq_id] = offset + length - 1
            offset += length
        input_ids = torch.tensor(ids, dtype=torch.long, device=self.device)[None]       # (1,N)
        with span("block_table"):
            num_new = [1] * num_decode + [length for _, length in chunks]
            ctx = self.cm.mixed_context([s.seq_id for s in batch.seqs], num_new, num_decode, self.device)
        rows = [last[seq.seq_id] for seq in batch.sampled]
        rows = torch.tensor(rows, dtype=torch.long, device=self.device)
        logits = self.model(input_ids, cache=self.cache, ctx=ctx, logits_rows=rows)[0]  # (R,V)
        return self._sample(batch.sampled, logits, history=self._history(batch.sampled))

    def _decode(self, seqs: list[Sequence]) -> list[int]:
        input_ids = torch.tensor([s.last_token for s in seqs], device=self.device)[:, None]    # (B,1)
        seq_ids = [s.seq_id for s in seqs]
        # Reserve the slot for the new token. A finished row kept by a static batch stays
        # frozen instead: its last token is re-fed into its own last slot, so the row costs
        # compute (the static-batching waste) but grows neither its cache nor its output.
        with span("reserve"):
            for seq in seqs:
                if seq.status is not SeqStatus.FINISHED:
                    self.cm.append_tokens(seq.seq_id, 1)
        with span("block_table"):
            ctx = self.cm.decode_context(seq_ids, 1, self.device)
        logits = self.model(input_ids, cache=self.cache, ctx=ctx)                             # (B,1,V)
        return self._sample(seqs, logits[:, 0, :], history=self._history(seqs))

    def _history(self, seqs: list[Sequence]):
        """Token history for the penalties: (ids, pad_size) or None."""
        if not self._penalties(seqs):
            return None
        return pad_rows([s.prompt_ids + s.output_ids for s in seqs], self.pad_id, self.device)

    def _sample(self, seqs: list[Sequence], logits: torch.Tensor, history=None) -> list[int]:
        """logits (B,V); history is an optional (ids, pad_size) pair."""
        if not self._penalties(seqs):
            history = None
        ids, pad_size = history or (None, None)
        with span("sampling"):
            nxt = self._sampler(seqs)(logits, history=ids, pad_size=pad_size)   # (B,1)
        return nxt[:, 0].tolist()

    @staticmethod
    def _sampler(seqs: list[Sequence]) -> Sampler:
        params = [s.sampling for s in seqs]
        return Sampler(
            temperature=[p.temperature for p in params],
            top_k=[p.top_k for p in params],
            top_p=[p.top_p for p in params],
            repetition_penalty=[p.repetition_penalty for p in params],
            no_repeat_ngram_size=[p.no_repeat_ngram_size for p in params])

    @staticmethod
    def _penalties(seqs: list[Sequence]) -> bool:
        return any(s.sampling.repetition_penalty != 1.0 or s.sampling.no_repeat_ngram_size > 0 for s in seqs)
