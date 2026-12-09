from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from core.cache_manager import KV_CACHE_MODES
from core.device import resolve_device, resolve_dtype
from core.engine import Engine, make_engine
from core.scheduler import BATCHING_MODES, DEFAULT_CHUNK_SIZE
from core.sequence import SAMPLING_FIELDS, SamplingParams, Sequence, SeqStatus

logger = logging.getLogger("lightllm.api")

# API defaults differ from SamplingParams only in temperature (1.0 vs greedy 0.0).
API_DEFAULTS = SamplingParams(temperature=1.0)


@dataclass
class RequestState:
    seq: Sequence
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    done: bool = False       # final marker queued; the handler owns the release from here


class StepFailure:
    """Final item of a request queue when a failed engine step aborted that request."""

    def __init__(self, message: str):
        self.message = message


OOM_STATUS = 503


class InferenceService:
    """Bridges the synchronous Engine and async HTTP handlers via per-request queues.

    A failed engine step does not kill the generation loop: the error is logged, every
    request the engine held is answered with 503 and the loop keeps serving new ones.
    `/health` reports the failure until a later step succeeds.
    """

    def __init__(self, engine: Engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.active: dict[int, RequestState] = {}
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.failed_steps = 0
        self.last_error: dict | None = None
        self._healthy = True

    async def start(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._executor.shutdown(wait=False)

    async def _run(self):
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self.engine.has_unfinished():
                try:
                    batch = await self._loop.run_in_executor(self._executor, self.engine.step)
                except Exception as e:                     # noqa: BLE001 - the loop must survive any step error
                    self._recover(e)
                    break
                if batch is None:
                    await asyncio.sleep(0)                 # nothing to run: let new requests in
                    continue
                self._healthy = True
                for seq in batch.sampled:
                    st = self.active.get(seq.seq_id)
                    # A request finished early by a static batch stays in its rows; its
                    # stream is closed once and later rows produce nothing for it.
                    if st is None or st.done:
                        continue
                    st.queue.put_nowait(seq.output_ids[-1])
                    if seq.status is SeqStatus.FINISHED:
                        st.queue.put_nowait(None)
                        st.done = True

    def _recover(self, error: Exception) -> None:
        """A step failed: drop every request the engine holds and answer them with an error."""
        self.engine.reset()
        affected = 0
        for st in self.active.values():
            if st.done:
                continue
            st.queue.put_nowait(StepFailure(str(error)))
            st.done = True
            affected += 1
        self.failed_steps += 1
        self._healthy = False
        self.last_error = {
            "type": type(error).__name__,
            "message": str(error),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "affected_requests": affected,
        }
        logger.error("engine step failed: %s: %s (aborted %d request(s); the engine keeps serving)",
                    type(error).__name__, error, affected, exc_info=error)

    def health(self) -> dict:
        """`status` is "error" (and GET /health answers 503) until a step succeeds again."""
        return {"status": "ok" if self._healthy else "error",
                "failed_steps": self.failed_steps, "last_error": self.last_error}

    def submit(self, prompt_ids, sampling: SamplingParams) -> RequestState:
        """Queue a request; raises MemoryError when it cannot fit in the KV cache."""
        seq = self.engine.add_request(prompt_ids, **vars(sampling))
        st = RequestState(seq=seq)
        self.active[seq.seq_id] = st
        if seq.status is SeqStatus.FINISHED:
            st.queue.put_nowait(None)
            st.done = True
        else:
            self._wake.set()
        return st

    def release(self, seq_id: int):
        self.active.pop(seq_id, None)


class TextStream:
    """Incremental detokenization: decode cumulatively, emit the new suffix."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.text = ""

    def push(self, token: int) -> str:
        self.ids.append(token)
        new = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        delta = new[len(self.text):]
        self.text = new
        return delta


class ChatMessage(BaseModel):
    role: str
    content: str


class SamplingRequest(BaseModel):
    """Shared by both request models; None means the API default."""
    max_tokens: int | None = None
    temperature: float | None = 1.0
    top_p: float | None = 1.0
    top_k: int | None = 0
    repetition_penalty: float | None = 1.0
    no_repeat_ngram_size: int | None = 0
    ignore_eos: bool | None = None


class ChatCompletionRequest(SamplingRequest):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False


class CompletionRequest(SamplingRequest):
    model: str | None = None
    prompt: str | list[str] = ""
    stream: bool = False


def _sampling_params(req: SamplingRequest) -> SamplingParams:
    given = {name: getattr(req, name) for name in SAMPLING_FIELDS}
    return replace(API_DEFAULTS, **{k: v for k, v in given.items() if v is not None})


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def build_chat_prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    """Chat-template prompt ids; plain concatenation if the tokenizer has no template."""
    try:
        out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        # transformers >= 5 returns a BatchEncoding; older versions a list of ids.
        if hasattr(out, "input_ids"):
            out = out["input_ids"]
        if hasattr(out, "tolist"):
            out = out.tolist()
        if out and isinstance(out[0], (list, tuple)):   # unwrap a single-conversation batch
            out = out[0]
        return [int(t) for t in out]
    except Exception:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return tokenizer(text).input_ids


def create_app(model, tokenizer, max_seqs: int = 8, max_len: int = None,
               model_name: str = "local-model", device=None, dtype=None,
                batching_mode: str = "continuous", kv_cache_mode: str = "paged",
                kv_tokens: int = None, eos_id=None, preempt: bool = True,
                chunk_size: int = DEFAULT_CHUNK_SIZE) -> FastAPI:
    """`preempt` and `chunk_size` (continuous batching only): see core.engine.make_engine."""
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    engine = make_engine(model, max_seqs=max_seqs, max_len=max_len,
                         eos_id=eos_id, pad_id=tokenizer.pad_token_id,
                         device=device, dtype=dtype,
                         batching_mode=batching_mode, kv_cache_mode=kv_cache_mode,
                         kv_tokens=kv_tokens, preempt=preempt, chunk_size=chunk_size)
    service = InferenceService(engine, tokenizer)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await service.start()
        yield
        await service.stop()

    app = FastAPI(title="lightllm OpenAI-compatible API", lifespan=lifespan)
    app.state.service = service

    def usage(prompt_ids, seq):
        n_out = len(seq.output_ids)
        return {"prompt_tokens": len(prompt_ids), "completion_tokens": n_out,
                "total_tokens": len(prompt_ids) + n_out}

    @app.get("/health")
    async def health():
        """200 while the engine serves; 503 with the last error after a failed step."""
        report = service.health()
        return JSONResponse(report, status_code=200 if report["status"] == "ok" else OOM_STATUS)

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list",
                "data": [{"id": model_name, "object": "model", "owned_by": "local"}]}

    @app.get("/debug/memory")
    def debug_memory():
        """KV-cache accounting of the live requests; see core.engine.Engine.get_memory_stats."""
        return engine.get_memory_stats()

    def submit(prompt_ids, sampling: SamplingParams) -> RequestState:
        try:
            return service.submit(prompt_ids, sampling)
        except MemoryError as e:
            raise HTTPException(status_code=OOM_STATUS, detail=str(e))

    def service_error(failure: StepFailure) -> HTTPException:
        return HTTPException(status_code=OOM_STATUS, detail=failure.message)

    async def collect(st: RequestState) -> list[int]:
        ids = []
        try:
            while True:
                item = await st.queue.get()
                if isinstance(item, StepFailure):
                    raise service_error(item)
                if item is None:
                    break
                ids.append(item)
        finally:
            service.release(st.seq.seq_id)
        return ids

    async def first_item(st: RequestState):
        """First queue item of a stream. Until it arrives the response can still be replaced
        by a plain 503, so a failure before the first token is reported as an HTTP error."""
        item = await st.queue.get()
        if isinstance(item, StepFailure):
            service.release(st.seq.seq_id)
            raise service_error(item)
        return item

    async def tokens(st: RequestState, first):
        """Queue items of a stream from `first` on; a failed step mid-stream ends it with
        an SSE `error` event (the response headers are already sent by then)."""
        item = first
        while item is not None:
            if isinstance(item, StepFailure):
                yield _sse({"error": {"message": item.message, "type": "engine_error",
                                     "code": OOM_STATUS}})
                return
            yield item
            item = await st.queue.get()

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt = req.prompt if isinstance(req.prompt, str) else (req.prompt[0] if req.prompt else "")
        prompt_ids = tokenizer(prompt).input_ids
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="prompt is empty")
        st = submit(prompt_ids, _sampling_params(req))
        rid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.stream:
            ids = await collect(st)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            return JSONResponse({
                "id": rid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "text": text, "logprobs": None,
                             "finish_reason": st.seq.finish_reason}],
                "usage": usage(prompt_ids, st.seq)})

        first = await first_item(st)                     # a failure here is still a plain 503

        async def gen():
            ts = TextStream(tokenizer)
            base = {"id": rid, "object": "text_completion", "created": created, "model": model_name}
            try:
                async for item in tokens(st, first):
                    if isinstance(item, str):            # the engine failed mid-stream
                        yield item
                        break
                    delta = ts.push(item)
                    if delta:
                        yield _sse({**base, "choices": [{"index": 0, "text": delta,
                                                          "logprobs": None, "finish_reason": None}]})
                yield _sse({**base, "choices": [{"index": 0, "text": "", "logprobs": None,
                                                "finish_reason": st.seq.finish_reason}]})
                yield "data: [DONE]\n\n"
            finally:
                service.release(st.seq.seq_id)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages is empty")
        prompt_ids = build_chat_prompt_ids(
            tokenizer, [{"role": m.role, "content": m.content} for m in req.messages])
        st = submit(prompt_ids, _sampling_params(req))
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.stream:
            ids = await collect(st)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            return JSONResponse({
                "id": rid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": st.seq.finish_reason}],
                "usage": usage(prompt_ids, st.seq)})

        first = await first_item(st)                     # a failure here is still a plain 503

        async def gen():
            ts = TextStream(tokenizer)
            base = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name}
            try:
                yield _sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                "finish_reason": None}]})
                async for item in tokens(st, first):
                    if isinstance(item, str):            # the engine failed mid-stream
                        yield item
                        break
                    delta = ts.push(item)
                    if delta:
                        yield _sse({**base, "choices": [{"index": 0, "delta": {"content": delta},
                                                          "finish_reason": None}]})
                yield _sse({**base, "choices": [{"index": 0, "delta": {},
                                                "finish_reason": st.seq.finish_reason}]})
                yield "data: [DONE]\n\n"
            finally:
                service.release(st.seq.seq_id)

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def safetensors_files(model_id: str) -> list[str]:
    """safetensors files of a checkpoint: every shard of model.safetensors.index.json,
    or the single model.safetensors."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        with open(hf_hub_download(model_id, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
    except EntryNotFoundError:
        return ["model.safetensors"]
    return sorted(set(weight_map.values()))


def load_model(model_id: str, device: str = None, dtype: str = None):
    """Load HF weights into core.model.Transformer on the resolved device.

    device=None / "auto" picks cuda -> mps -> cpu (LIGHTLLM_DEVICE overrides); dtype=None keeps float32.
    Sharded checkpoints are supported: the model is built on the meta device and
    each shard is loaded into it directly (strict), so only one shard is held
    in host memory on top of the weights themselves.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer
    from core.model import Transformer

    device = resolve_device(device)
    dtype = resolve_dtype(dtype, device)
    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    with torch.device("meta"):
        model = Transformer(config)
    expected = set(model.state_dict().keys())
    loaded = set()
    for shard in safetensors_files(model_id):
        state = load_file(hf_hub_download(model_id, shard))
        loaded |= set(state.keys())
        model.load_state_dict(state, strict=False, assign=True)
        del state
    if config.tie_word_embeddings:
        # Share one tensor again (assign may have given the checkpoint's copy its own storage).
        model.lm_head.weight = model.model.embed_tokens.weight
        loaded.add("lm_head.weight")
    missing, unexpected = sorted(expected - loaded), sorted(loaded - expected)
    if missing or unexpected:
        raise RuntimeError(f"weight loading failed: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.model.init_rope_tables()                                     # buffers skipped by the meta init
    model = model.to(device=device).to(dtype=dtype).eval()
    return model, tokenizer, config


def eos_token_ids(model_id: str, tokenizer) -> list[int]:
    """Every token that ends a generation: the tokenizer's EOS plus the generation config's
    (Qwen3 stops on both  and <|im_end|>)."""
    ids = {tokenizer.eos_token_id}
    try:
        from transformers import GenerationConfig
        gen = GenerationConfig.from_pretrained(model_id)
        for tok in (gen.eos_token_id if isinstance(gen.eos_token_id, (list, tuple)) else [gen.eos_token_id]):
            if tok is not None:
                ids.add(int(tok))
    except Exception:
        pass
    ids.discard(None)
    return sorted(ids)


def main():
    import argparse
    import logging
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="auto",
                        help="auto | cuda | mps | cpu; auto and unavailable devices "
                             "fall back cuda -> mps -> cpu (default: auto)")
    parser.add_argument("--dtype", default="float32",
                        choices=["float32", "float16", "bfloat16"],
                        help="model precision (default: float32)")
    parser.add_argument("--max-seqs", type=int, default=8)
    parser.add_argument("--max-model-len", "--max-len", dest="max_model_len", type=int, default=2048,
                        help="upper bound on prompt + output tokens per request; also sizes the "
                             "KV cache pool (default: 2048)")
    parser.add_argument("--max-kv-tokens", type=int, default=None,
                        help="size the KV cache pool by a token budget instead of max-seqs * max-model-len")
    parser.add_argument("--block-size", type=int, default=16,
                        help="tokens per KV cache block (default: 16)")
    parser.add_argument("--batching-mode", choices=BATCHING_MODES, default="continuous",
                        help="continuous: requests join the running batch as slots free up; "
                             "static: a batch runs to completion before the next one is formed "
                             "(default: continuous)")
    parser.add_argument("--kv-cache-mode", choices=KV_CACHE_MODES, default="paged",
                        help="paged: blocks are allocated as a sequence grows; contiguous: its "
                             "maximum length is reserved up front in one run of blocks "
                             "(default: paged)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help="continuous batching: token budget of one forward pass, shared by the "
                             "decode tokens and one chunk per prompt (default: %(default)s; "
                             "0 runs every prompt whole)")
    parser.add_argument("--no-preempt", action="store_true",
                        help="continuous batching: do not evict running requests when the KV "
                             "pool runs out of blocks; the affected requests get a 503 instead "
                             "(default: the newest requests are preempted and re-prefilled)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    model, tokenizer, _ = load_model(args.model_id, args.device, args.dtype)
    param = next(model.parameters())
    print(f"model: {args.model_id} | device: {param.device} | dtype: {param.dtype}")
    chunk = args.chunk_size or "whole prompts"
    print(f"batching: {args.batching_mode} | kv cache: {args.kv_cache_mode} | "
          f"max model len: {args.max_model_len} | block size: {args.block_size}")
    print(f"chunked prefill: {chunk if args.batching_mode == 'continuous' else 'off (static batching)'}")
    app = create_app(model, tokenizer, max_seqs=args.max_seqs, max_len=args.max_model_len,
                      model_name=args.model_id, batching_mode=args.batching_mode,
                      kv_cache_mode=args.kv_cache_mode, kv_tokens=args.max_kv_tokens,
                      eos_id=eos_token_ids(args.model_id, tokenizer),
                      preempt=not args.no_preempt, chunk_size=args.chunk_size or None)
    cache = app.state.service.engine.runner.cache
    print(f"kv cache pool: {cache.num_blocks} blocks x {cache.block_size} tokens = "
          f"{2 * cache.k_cache.numel() * cache.k_cache.element_size() / 2**30:.2f} GiB")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
