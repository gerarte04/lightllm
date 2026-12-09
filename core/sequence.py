from dataclasses import dataclass, field, fields
from enum import Enum, auto

import torch


class SeqStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class BatchPhase(Enum):
    PREFILL = auto()
    DECODE = auto()
    MIXED = auto()        # chunked prefill: decode rows and prefill chunks in one forward pass


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    ignore_eos: bool = False       # keep generating past EOS (OpenAI `ignore_eos`)


SAMPLING_FIELDS = tuple(f.name for f in fields(SamplingParams))


@dataclass
class Sequence:
    """One generation request: prompt, sampled output, state and sampling params."""
    seq_id: int
    prompt_ids: list[int]
    sampling: SamplingParams = field(default_factory=SamplingParams)
    output_ids: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    finish_reason: str | None = None
    resumed: bool = False       # preempted: the next prefill replays the prompt and the output so far

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def prefill_ids(self) -> list[int]:
        """Token ids of the sequence's next prefill."""
        return self.prompt_ids + self.output_ids if self.resumed else self.prompt_ids

    @property
    def last_token(self) -> int:
        return self.output_ids[-1] if self.output_ids else self.prompt_ids[-1]


@dataclass
class Batch:
    """One forward pass. A MIXED batch (chunked prefill) is a flat token stream:
    decode rows first (one token each), then one prompt chunk per prefill row."""
    seqs: list[Sequence]                  # every row of the forward pass
    phase: BatchPhase
    chunks: list[tuple[int, int]] | None = None    # MIXED: (start, length) per prefill row

    @property
    def num_decode(self) -> int:
        return len(self.seqs) - len(self.chunks) if self.chunks is not None else (
            len(self.seqs) if self.phase is BatchPhase.DECODE else 0)

    token_rows: list[Sequence] | None = None    # MIXED: rows that sample a token

    @property
    def sampled(self) -> list[Sequence]:
        """Rows that sample a token."""
        return self.seqs if self.token_rows is None else self.token_rows


def pad_rows(rows: list, fill_id: int, device, left: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad token-id rows to a common width: (B,T) int64 ids and (B,) pad_size."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), fill_id, dtype=torch.long, device=device)
    pad_size = torch.zeros(len(rows), dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        pad_size[i] = width - len(row)
        span = slice(width - len(row), None) if left else slice(None, len(row))
        ids[i, span] = torch.as_tensor(row, dtype=torch.long, device=device)
    return ids, pad_size
