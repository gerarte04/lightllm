#!/usr/bin/env python3
"""Correctness check: our engine (cb_paged) vs the HuggingFace reference.

30 diverse raw prompts (no chat / thinking template), each longer than
2 * block_size so that every sequence spans several KV blocks. Greedy decoding
(temperature=0, max_tokens=128) with `transformers` as the reference:
  * Exact Match %           - identical generated token ids;
  * Token-level Match %     - share of matching tokens before the first divergence;
  * Max / Mean Abs Logit Diff on the first (prefill) step.

The reference model and the engine are loaded one after the other (the HF
reference runs in a subprocess and is cached), so an 8B model never needs
both copies in VRAM at once.

Usage (normally through scripts/run_all_benchmarks.sh):
    python benchmarks/bench_correctness.py --model Qwen/Qwen3-8B --dtype bfloat16
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: import `benchmarks` and `core`

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.common import (load_engine_model, out_root, resolve_dtype,
                              save_json, set_seed, sync, utc_now)

# Raw completion prompts: code, QA, reasoning, lists, multilingual, long-form.
PROMPTS = [
    "def quicksort(arr):\n    \"\"\"Sort a list of integers in ascending order using the quicksort algorithm. \"\"\"\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n# Now write the same algorithm iteratively using an explicit stack instead of recursion:\ndef quicksort_iterative(arr):\n",
    "Explain how the Transmission Control Protocol (TCP) establishes a connection, manages reliable delivery, and handles congestion. Start with the three-way handshake and finish with connection termination. Use precise terminology and mention the role of sequence numbers, acknowledgements, and the congestion window.",
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of Austria is Vienna. The capital of Poland is Warsaw. The capital of Sweden is Stockholm. The capital of Norway is Oslo. The capital of Finland is Helsinki. The capital of Greece is Athens. The capital of Japan is Tokyo. The capital of South Korea is Seoul. The capital of India is New Delhi. The capital of Australia is Canberra. The capital of Canada is Ottawa. The capital of Brazil is Brasilia. The capital of Argentina is Buenos Aires. The capital of Egypt is Cairo. The capital of Kenya is Nairobi. The capital of Thailand is Bangkok. The capital of Russia is Moscow. The capital of the United Kingdom is London. The capital of Ireland is Dublin. The capital of Iceland is Reykjavik. The capital of Switzerland is Bern. The capital of Mexico is Mexico City. The capital of China is Beijing. The capital of South Africa is Pretoria. The capital of Georgia is Tbilisi. The capital of Malaysia is Kuala Lumpur. Continue this list with twelve more countries and their capitals, then stop.",
    "Q: A train leaves station A at 60 km/h. Two hours later a second train leaves the same station at 90 km/h on the same track. How far from station A does the second train catch up with the first one, and how long after its own departure does this happen?\nA: Let us reason step by step.",
    "Переведи на английский язык и объясни смысл пословицы: «Семь раз отмерь, один раз отрежь». Затем приведи три английские идиомы с похожим значением и объясни, в каких ситуациях уместна каждая из них.",
    "以下の日本語の文章を要約してください：「人工知能の発展により、多くの産業で働き方が変化しつつある。しかし、技術だけではなく、それを使う人間の倫理観や教育も同様に重要である。」要約の後に、この文章に対するあなたの意見を二百字程度で書いてください。",
    "Ein kurzer Essay über den Klimawandel: Beschreibe die wichtigsten Ursachen, die beobachteten Folgen für Mitteleuropa, und nenne drei politische Maßnahmen, die die Emissionen von Treibhausgasen senken könnten. Schreibe in einem sachlichen Stil und verwende Fachbegriffe wie Kohlenstoffdioxid, Emissionen und Erderwärmung.",
    "Un essai court sur l'intelligence artificielle : expliquez ce qu'est un grand modèle de langage, comment il est entraîné, quelles sont ses limites actuelles, et pourquoi l'alignement des modèles avec les valeurs humaines est un problème difficile à résoudre. Utilisez un vocabulaire précis et donnez des exemples concrets.",
    "Write a Python class `LRUCache` with `get(key)` and `put(key, value)` methods that both run in O(1) time. Use an ordered dictionary or a doubly linked list together with a hash map. Include type hints, a docstring, and a small demonstration in the `__main__` block.\n\n```python\nimport collections\n\nclass LRUCache:\n",
    "SELECT the names of the five customers who spent the most money in the last twelve months, together with the total amount they spent and the number of distinct orders they placed. Join the `customers`, `orders`, and `order_items` tables, filter out cancelled orders, group by customer, and sort the result in descending order. Then explain the execution plan a typical query optimizer would choose and which indexes would help. Start with:\n\n```sql\n",
    "In this article we review the design of paged attention and how virtual-memory paging ideas were applied to the key-value cache of large language models. We describe the problem of memory fragmentation in serving systems, compare contiguous preallocation with block-level allocation, and discuss the trade-offs between internal fragmentation, external fragmentation, and the cost of gathering keys and values from non-contiguous blocks. We begin with the observation that the KV cache dominates memory usage at high batch sizes because",
    "Write a bash script that backs up a directory to a remote server over rsync, rotates the last seven daily snapshots using hard links, logs its progress to syslog, and exits non-zero if the free space on the destination drops below ten percent. Comment every non-trivial line.\n\n```bash\n#!/usr/bin/env bash\nset -euo pipefail\n",
    "Prove that the square root of two is irrational. Structure the proof as a contradiction argument, state every assumption explicitly, and finish with a short remark on how the same technique generalises to the n-th root of any integer that is not a perfect n-th power.",
    "A patient presents with a three-day history of fever, dry cough, and shortness of breath. Blood oxygen saturation is 91 percent on room air, and a chest X-ray shows bilateral ground-glass opacities. Outline a differential diagnosis, list the investigations you would order next, and describe your initial management. Then add a paragraph on the ethical duty to disclose uncertainty when communicating with the patient.",
    "Once upon a time, in a small coastal town where the lighthouse had not worked for thirty years, a young engineer named Mara arrived with a suitcase full of tools and a letter from the mayor. The letter contained only one sentence, and it was not the sentence she had expected.",
    "Compare and contrast continuous batching with static batching in LLM serving. Address latency, throughput, memory utilisation, the handling of variable-length sequences, the cost of prefill-decode interference, and the implementation complexity of each approach. Conclude with guidance on when a simpler static scheduler is the right engineering choice.",
    "Escribe un cuento breve en español sobre una biblioteca en la que los libros cambian de contenido dependiendo de quién los lea. El protagonista es una niña de diez años que descubre este secreto un martes por la tarde. Escribe en tercera persona y termina con una moraleja explícita.",
    "Convert the following paragraph into a bullet-point checklist for a code reviewer. Paragraph: Before merging, make sure that every public function has a docstring, that unit tests cover the error paths and not only the happy path, that no secrets or credentials appear in the code or the commit history, that logging does not leak personal data, and that the performance impact on the hot path has been measured rather than guessed. Checklist:",
    "Given the function f(x) = x^3 - 6x^2 + 9x + 1, find its critical points, determine on which intervals it is increasing and decreasing, locate its local extrema and inflection points, and sketch the shape of the graph in words. Show the derivatives explicitly.",
    "Draft a polite but firm email to a colleague who has repeatedly missed agreed deadlines on a shared project. Acknowledge that the work may be harder than planned, ask for a revised estimate by Friday, offer help with prioritisation, and propose a short daily check-in. Keep it under two hundred words. Subject line included.",
    "Träumen Sie davon, eine Sprache zu lernen? Hier sind zehn bewährte Strategien, die von Polyglotten empfohlen werden. Erklären Sie für jede Strategie kurz, warum sie funktioniert, und nennen Sie ein konkretes Beispiel aus dem Alltag eines Lernenden. Beginnen Sie mit dem täglichen Hören von Podcasts und enden Sie mit dem Sprechen mit Muttersprachlern.",
    "Implement an in-order binary tree traversal without recursion. Then extend it to a Morris traversal that uses O(1) extra space. Explain the pointer changes carefully and comment on when the temporary modification of the tree is acceptable. Use Python with type hints.\n\n```python\nclass TreeNode:\n    def __init__(self, val=0, left=None, right=None):\n        self.val = val\n        self.left = left\n        self.right = right\n",
    "List the planets of the solar system in order of distance from the Sun, give their approximate diameters, orbital periods, and number of known moons, and name one distinctive feature of each planet. Present the result as a Markdown table followed by two sentences of commentary.",
    "Summarise the plot of Shakespeare's Hamlet in exactly five sentences, then explain in one paragraph why the play is often described as a tragedy of thought rather than action. Do not reveal anything about the ending in the first four sentences.",
    "An aerial rope-way has two stationary towers 400 metres apart. The cable sags 12 metres at the middle. Assuming the cable hangs in the shape of a parabola, find the length of the cable to two decimal places and show the integral you used. Then state the result for a catenary and explain why the two differ.",
    "写一篇关于城市绿地的短文：说明公园和树木对城市气候、居民健康和生物多样性的影响，并提出三项可以在一年内实施的具体措施。请使用正式的书面语，并在结尾用一个反问句收束全文。",
    "You are given a log file in which each line contains a timestamp and a message. Design an algorithm that finds the first moment at which the number of error messages in any sliding window of five minutes exceeds one hundred. Discuss time and space complexity, and then give a Python implementation using `collections.deque`.",
    "Rewrite the following sentence in three different registers: formal academic English, informal spoken English, and legal English. Sentence: \"If the tenant doesn't pay the rent on time, the landlord can end the lease after giving two weeks' notice.\" Label each version and add one sentence explaining the key lexical choices of each.",
    "Describe the water cycle for a curious ten-year-old: evaporation, condensation, precipitation, and collection, including the role of the sun, the oceans, and mountains. Use a friendly tone and a simple analogy, and end with one experiment the child can do at home with a bowl, plastic wrap, and a coin.",
    "The quick brown fox jumps over the lazy dog. The lazy dog barks at the quick brown fox. A second fox watches from the edge of the forest while the dog runs in circles. Write the next ten sentences of this story, introducing a crow, a farmer, and a thunderstorm, and keep the same repetitive sentence rhythm throughout.",
]

MAX_TOKENS = 128


# ----------------------------------------------------------------------------- reference
def run_reference(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.api import eos_token_ids
    from core.device import resolve_device

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa")
    model = model.to(device).eval()
    eos_ids = eos_token_ids(args.model, tokenizer)
    prompts = select_prompts(args, tokenizer)

    import numpy as np
    logits_all, records = [], []
    started = time.perf_counter()
    for i, (text, prompt_ids) in enumerate(prompts):
        input_ids = torch.tensor([prompt_ids], device=device)
        with torch.no_grad():
            logits = model(input_ids).logits[0, -1].float().cpu()       # first step (prompt)
            out = model.generate(input_ids, max_new_tokens=args.max_tokens, do_sample=False,
                                 eos_token_id=eos_ids)
        gen = out.sequences if hasattr(out, "sequences") else out
        gen_ids = gen[0, input_ids.size(1):].tolist()
        logits_all.append(logits.numpy())
        records.append({"index": i, "prompt": text, "prompt_tokens": len(prompt_ids),
                        "gen_ids": gen_ids, "gen_text": tokenizer.decode(gen_ids, skip_special_tokens=True)})
        print(f"[reference] {i + 1}/{len(prompts)} prompt_tokens={len(prompt_ids)} "
              f"gen_tokens={len(gen_ids)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "correctness_reference_logits.npy", np.stack(logits_all))
    save_json(out_dir / "correctness_reference.json", {
        "model": args.model, "dtype": str(dtype), "device": str(device),
        "attn_implementation": "sdpa", "eos_ids": eos_ids, "max_tokens": args.max_tokens,
        "transformers": __import__("transformers").__version__,
        "elapsed_s": time.perf_counter() - started, "prompts": records})
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def select_prompts(args, tokenizer):
    """The first `num_prompts` prompts that exceed 2 * block_size tokens (asserted)."""
    chosen = []
    for text in PROMPTS:
        ids = tokenizer(text).input_ids
        if len(ids) > 2 * args.block_size:
            chosen.append((text, ids))
        if len(chosen) == args.num_prompts:
            break
    if len(chosen) < args.num_prompts:
        raise SystemExit(f"only {len(chosen)} prompts longer than 2*block_size={2 * args.block_size}")
    return chosen


# ----------------------------------------------------------------------------- engine
def prefill_step_with_logits(engine):
    """Run the engine's prefill step and also return (seq_ids, last-position logits)."""
    import torch
    from core.sequence import BatchPhase, pad_rows

    batch = engine.scheduler.schedule()
    assert batch.phase is BatchPhase.PREFILL and batch.seqs
    runner = engine.runner
    seqs = batch.seqs
    input_ids, pad_size = pad_rows([s.prompt_ids for s in seqs], runner.pad_id, runner.device)
    ctx = runner.cm.prefill_context([s.seq_id for s in seqs], [len(s.prompt_ids) for s in seqs], runner.device)
    with torch.no_grad():
        logits = runner.model(input_ids, cache=runner.cache, pad_size=pad_size, ctx=ctx,
                              logits_to_keep=1)[:, -1, :].float().cpu()
    next_tokens = runner.run(batch)
    engine.scheduler.update(batch, next_tokens)
    return [s.seq_id for s in seqs], logits


def run_engine(args) -> dict:
    import numpy as np
    import torch
    from core.api import eos_token_ids
    from core.device import resolve_device
    from core.engine import make_engine
    from core.sequence import SeqStatus

    out_dir = Path(args.out)
    reference = json.loads((out_dir / "correctness_reference.json").read_text())
    ref_logits = np.load(out_dir / "correctness_reference_logits.npy")

    model, tokenizer, config = load_engine_model(args.model, args.dtype, args.device)
    eos_ids = eos_token_ids(args.model, tokenizer)
    prompts = select_prompts(args, tokenizer)
    assert len(prompts) == len(reference["prompts"]) == len(ref_logits), \
        "reference was generated for a different prompt set; delete correctness_reference.* and rerun"
    for (text, ids), rec in zip(prompts, reference["prompts"]):
        assert ids == tokenizer(rec["prompt"]).input_ids, "prompt order differs from the reference"

    max_len = max(len(ids) for _, ids in prompts) + args.max_tokens + 1
    # KV pool sized for what the batch needs (one slot per token plus a block of slack per sequence).
    kv_tokens = sum(len(ids) + args.max_tokens + 1 + args.block_size for _, ids in prompts)
    engine = make_engine(model, max_seqs=len(prompts), max_len=max_len, eos_id=eos_ids,
                         pad_id=tokenizer.pad_token_id, block_size=args.block_size,
                         batching_mode="continuous", kv_cache_mode="paged", kv_tokens=kv_tokens)
    seqs = [engine.add_request(ids, max_tokens=args.max_tokens, temperature=0.0)
            for _, ids in prompts]
    started = time.perf_counter()
    seq_order, first_logits = prefill_step_with_logits(engine)
    while engine.has_unfinished():
        engine.step()
    sync(engine.runner.device)
    elapsed = time.perf_counter() - started
    index_of = {seq.seq_id: i for i, seq in enumerate(seqs)}

    rows, logits_rows = [], []
    for row, seq_id in enumerate(seq_order):
        i = index_of[seq_id]
        ref_ids = reference["prompts"][i]["gen_ids"]
        our_ids = seqs[i].output_ids
        assert seqs[i].status is SeqStatus.FINISHED
        common = 0
        for a, b in zip(our_ids, ref_ids):
            if a != b:
                break
            common += 1
        ours, ref = first_logits[row], torch.from_numpy(ref_logits[i])
        diff = (ours - ref).abs()
        rows.append({
            "index": i, "prompt": reference["prompts"][i]["prompt"][:120],
            "prompt_tokens": len(prompts[i][1]),
            "ref_tokens": len(ref_ids), "our_tokens": len(our_ids),
            "exact_match": our_ids == ref_ids, "common_prefix": common,
            "first_divergence": common if common < min(len(our_ids), len(ref_ids)) else None,
            "token_match_ratio": common / len(ref_ids) if ref_ids else 1.0,
            "finish_reason": seqs[i].finish_reason,
            "ref_text": tokenizer.decode(ref_ids, skip_special_tokens=True)[:200],
            "our_text": tokenizer.decode(our_ids, skip_special_tokens=True)[:200],
        })
        logits_rows.append({"max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(),
                            "argmax_match": int(ours.argmax()) == int(ref.argmax()),
                            "top1_ref": int(ref.argmax()), "top1_ours": int(ours.argmax())})

    n = len(rows)
    exact = sum(r["exact_match"] for r in rows)
    result = {
        "model": args.model, "dtype": str(resolve_dtype(args.dtype)), "device": str(resolve_device(args.device)),
        "config": "cb_paged", "block_size": args.block_size, "max_tokens": args.max_tokens,
        "num_prompts": n, "eos_ids": eos_ids, "seed": args.seed, "date": utc_now(),
        "reference": {"framework": f"transformers=={reference.get('transformers')}",
                      "dtype": reference["dtype"], "attn_implementation": "sdpa"},
        "batching": f"all {n} prompts decoded together (continuous batching)",
        "exact_match_pct": 100.0 * exact / n,
        "mean_token_level_match_pct": 100.0 * sum(r["token_match_ratio"] for r in rows) / n,
        "mean_common_prefix_tokens": sum(r["common_prefix"] for r in rows) / n,
        "exact_matches": exact,
        "max_abs_logit_diff": max(l["max_abs_diff"] for l in logits_rows),
        "mean_abs_logit_diff": sum(l["mean_abs_diff"] for l in logits_rows) / n,
        "first_token_agreement_pct": 100.0 * sum(l["argmax_match"] for l in logits_rows) / n,
        "logits": logits_rows, "rows": rows,
        "engine_elapsed_s": elapsed,
    }
    save_json(out_dir / "correctness.json", result)
    return result


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", default="bfloat16", help="bfloat16 | float16 | float32 | auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(out_root() / "raw"))
    parser.add_argument("--phase", choices=["all", "reference", "engine"], default="all")
    parser.add_argument("--reuse-reference", action="store_true",
                        help="reuse an existing correctness_reference.json instead of regenerating it")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    if args.phase == "reference":
        run_reference(args)
        return 0
    if args.phase == "engine":
        run_engine(args)
        return 0
    ref_path = Path(args.out) / "correctness_reference.json"
    if not (args.reuse_reference and ref_path.exists()):
        cmd = [sys.executable, __file__, "--phase", "reference", "--model", args.model,
               "--dtype", args.dtype, "--block-size", str(args.block_size),
               "--max-tokens", str(args.max_tokens), "--num-prompts", str(args.num_prompts),
               "--seed", str(args.seed), "--out", args.out]
        if args.device is not None:                     # omitted = the reference resolves the default device
            cmd += ["--device", args.device]
        subprocess.run(cmd, check=True)
    result = run_engine(args)
    print(f"exact match {result['exact_match_pct']:.1f}%  token-level match "
          f"{result['mean_token_level_match_pct']:.1f}%  max |dlogit| {result['max_abs_logit_diff']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
