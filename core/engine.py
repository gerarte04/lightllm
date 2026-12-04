import torch

from core.model import Transformer
from core.runner import ModelRunner
from core.scheduler import Scheduler
from core.sequence import Batch, SamplingParams, Sequence


class Engine:
    """Continuous-batching generation loop: schedule -> run -> update."""

    def __init__(self, scheduler: Scheduler, runner: ModelRunner):
        self.scheduler = scheduler
        self.runner = runner
        self._next_id = 0

    def add_request(self, prompt_ids, **sampling) -> Sequence:
        seq = Sequence(seq_id=self._next_id, prompt_ids=list(prompt_ids),
                       sampling=SamplingParams(**sampling))
        self._next_id += 1
        self.scheduler.add(seq)
        return seq

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def step(self) -> Batch | None:
        batch = self.scheduler.schedule()
        if not batch.seqs:
            return None
        next_tokens = self.runner.run(batch)
        self.scheduler.update(batch, next_tokens)
        return batch

    def generate(self, prompts, **sampling) -> list[Sequence]:
        seqs = [self.add_request(p, **sampling) for p in prompts]
        while self.has_unfinished():
            self.step()
        return seqs


def make_engine(
        model: Transformer,
        max_seqs: int,
        max_len: int = None,
        eos_id: int = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
        pad_id: int = None,
        block_size: int = 16
        ) -> Engine:
    """device=None keeps the model's device; "auto" or an unavailable device falls back cuda -> mps -> cpu."""
    eos_id = getattr(model.config, "eos_token_id", 2) if eos_id is None else eos_id
    runner = ModelRunner(model, max_seqs, max_len=max_len, device=device, dtype=dtype,
                         pad_id=pad_id, block_size=block_size)
    scheduler = Scheduler(runner.cm, eos_id=eos_id, max_context=runner.max_len, max_seqs=max_seqs)
    return Engine(scheduler, runner)
