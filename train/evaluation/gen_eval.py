"""Does the model generate correct data? Generation-based validation.

The validation loss says how well the model predicts the reference text token by token. This runs the model the way
it is used: it gets the page and the prompt only, generates the answer, and the answer is compared with the reference.

    # a saved checkpoint (the adapter you trained), on the validation split
    python -m train.evaluation.gen_eval --config config/train.yaml --checkpoint checkpoints/lora_run/final_0000612.pt
    python -m train.evaluation.gen_eval --config config/train.yaml --no-adapter          # the base model, for comparison
    python -m train.evaluation.gen_eval --rescore generations_step_0000612.jsonl         # saved answers, current scorer
    # robustness: every page degraded one way; compare with --degrade clean (same examples and prompts)
    python -m train.evaluation.gen_eval --config config/train.yaml --checkpoint FILE --degrade phone
With `--degrade` the schema extractions use the extended format, and `rotation_accuracy` is the share of reported
page rotations within 10 degrees of the truth.

During training the same check runs before the first step (the base model) and at the end, and every
`--gen-eval-every` steps if asked: `--gen-eval`.

How an answer is scored (chosen from the reference, so every task is covered):
  * JSON answers (extract, schema, tables, figures, ...): `json_valid` (does it parse), and the F1 of the (path, value)
    pairs against the reference. A value counts fully when it means the same: equal up to case, accents, spacing and
    punctuation, or the same number (`12.50` = `12.5`; but an integer written as a float, `390.0` for `390`, is a type mismatch and earns only the edit similarity of the two texts), date (`30/06/2017` = `2017-06-30`), time
    (`7:30pm` = `19:30`), yes/no, or both empty (`null` = `N/A`, a key left out where the reference is null). It
    counts partly when it is at least 85% similar (a one-character slip) or shares at least half of its words; `strict_f1` is the all-or-nothing
    version, `path_f1` ignores the values (right structure, wrong values still count). Lists of records are
    matched by their `name` / `id` and not by position, so a different order is not an error.
  * short answers (a field's value, a chart question): match after case, spacing and punctuation are removed.
  * long text (OCR): character similarity (difflib ratio) of the normalised text.
The score of every example is between 0 and 1; the summary gives the mean per task and overall. Every generated answer
is written to `generations_step_N.jsonl` so you can read them.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from corpus.progress import Progress

from .scoring import rotation_correct, score_example, summarise

log = logging.getLogger("train.gen")



LOOP_WINDOW, LOOP_TIMES, LOOP_TAIL = 100, 8, 3000     # tuned on the saved answers: all 7 counting loops, no finished answer


def repeats(text: str) -> bool:
    """Is the answer stuck in a loop? Digits are masked (`item_37`, `item_38` are the same), then the last 100 characters
    must occur 8 times in the last 3000: a schema or a list that keeps writing the same block. Tuned on 395 saved answers
    and their references: it flags every real loop and no answer that finished and no reference."""
    tail = re.sub(r"\s+", " ", re.sub(r"\d+", "#", text))[-LOOP_TAIL:]
    return len(tail) >= 2 * LOOP_WINDOW and tail.count(tail[-LOOP_WINDOW:]) >= LOOP_TIMES


class LoopStop(StoppingCriteria):
    """Stops a row of the batch once its answer repeats itself (`repeats`), checked every `every` new tokens, so a loop
    does not run to the token budget. The other rows go on."""

    def __init__(self, tokenizer, start: int, every: int = 128):
        self.tokenizer, self.start, self.every = tokenizer, start, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        new = input_ids.shape[1] - self.start
        if new > 0 and new % self.every == 0:
            for row in range(input_ids.shape[0]):
                text = self.tokenizer.decode(input_ids[row, self.start:], skip_special_tokens=True)
                done[row] = repeats(text)
        return done


def source_of(example_id: str) -> str:
    """`sobench:abc#extract_to_schema0` -> `sobench` (the dataset the record comes from)."""
    return str(example_id).split(":", 1)[0]


def by_source_rows(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("source") or source_of(row["id"])].append(row)
    return groups


class GenerationEvaluator:
    """Generates answers for a fixed set of validation examples and scores them.

    `run(model, step)` is collective under torchrun: every rank generates its share and rank 0 gets everything.
    """

    def __init__(self, root: str | Path, transform, adapter: Callable[[dict], dict] | None, processor=None,
                 split: str = "val", samples_per_task: int = 2, max_new_tokens: int = 2048, batch_size: int = 4,
                 max_documents: int | None = None, precision: str = "auto", out_dir: str | Path | None = None,
                 draws_per_document: int = 6, preset: str = "structured",
                 exclude_languages: list[str] | None = None, degrade: str | None = None, by_source: bool = False,
                 clean: bool = False):
        """clean: read `{split}.clean.jsonl` (train/examples/clean.py), the file SFT trains and validates on, so a field
        whose reference is known to be wrong is not asked about.
        by_source: take `samples_per_task` examples per (task, source) instead of per task, so that every dataset (SO-Bench
        included) is in the check and not only the first ones in the file.
        degrade: None for the plain check; "clean" or a `real` scenario to put every page through it, with schema
        extractions in the extended format so that the page rotation is asked."""
        from ..examples.dataset import DocumentDataset
        from ..processors import DatasetProcessor

        self.transform, self.adapter = transform, adapter
        self.max_new_tokens, self.batch_size, self.precision = max_new_tokens, batch_size, precision
        self.out_dir = Path(out_dir) if out_dir else None
        dataset = DocumentDataset(root, split, processor or DatasetProcessor(preset=preset),
                                  samples_per_document=draws_per_document, max_documents=max_documents,
                                  fits=transform.fits, exclude_languages=exclude_languages,
                                  augment="off" if degrade in (None, "clean") else f"real:{degrade}",
                                  augment_p=1.0 if degrade else 0.0, extended_p=1.0 if degrade else 0.0, clean=clean)
        taken: dict[Any, int] = defaultdict(int)
        self.skipped_long = 0
        self.items: list[dict] = []
        for index in range(len(dataset)):
            item = dataset[index]
            key = (item["task"], source_of(item["id"])) if by_source else item["task"]
            if taken[key] >= samples_per_task:
                continue
            if len(transform.tokenizer.encode(item["label"], add_special_tokens=False)) + 16 > max_new_tokens:
                self.skipped_long += 1                       # the reference is longer than the room to generate
                continue
            taken[key] += 1
            self.items.append(item)
        # similar lengths together: a batch ends when its longest answer does
        self.items.sort(key=lambda it: len(it["label"]))
        log.info("generation check: %d examples (%s), %d skipped as longer than %d new tokens",
                 len(self.items), ", ".join(f"{t}:{n}" for t, n in sorted(taken.items(), key=str)), self.skipped_long,
                 max_new_tokens)

    @classmethod
    def for_items(cls, transform, adapter: Callable[[dict], dict] | None, items: list[dict], max_new_tokens: int = 2048,
                  batch_size: int = 4, precision: str = "auto") -> "GenerationEvaluator":
        """A generator over examples built elsewhere ({"images", "prompt", "label"}), without a dataset split."""
        self = cls.__new__(cls)
        self.transform, self.adapter, self.items = transform, adapter, items
        self.max_new_tokens, self.batch_size, self.precision = max_new_tokens, batch_size, precision
        self.out_dir, self.skipped_long, self.cut_off, self.looped = None, 0, [], []
        return self

    # -- one batch -------------------------------------------------------------------------------
    def _inputs(self, chunk: list[dict]) -> tuple[dict[str, Any], int, int]:
        features = [self.transform(item["images"], item["prompt"], item["label"]) for item in chunk]
        prompt_lengths = [int((f["labels"] != -100).nonzero()[0]) for f in features]   # where the answer starts
        batch = self.transform.make_collator()(features)
        kwargs = self.adapter(batch) if self.adapter is not None else dict(batch)
        pad = self.transform._pad_token_id()
        width = max(prompt_lengths)
        input_ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, (feature, length) in enumerate(zip(features, prompt_lengths)):      # left padding for generation
            input_ids[row, width - length:] = feature["input_ids"][:length]
            attention[row, width - length:] = 1
        kwargs.pop("labels", None)
        kwargs.update(input_ids=input_ids, attention_mask=attention)
        longest_answer = max(len(self.transform.tokenizer.encode(item["label"], add_special_tokens=False))
                             for item in chunk)
        return kwargs, width, min(self.max_new_tokens, max(int(longest_answer * 1.25) + 16, 2 * longest_answer))

    @torch.no_grad()
    def generate(self, model, items: list[dict], budget: int | None = None) -> list[str]:
        """One answer per item. `budget` fixes the number of new tokens; by default it follows the reference's
        length. `self.cut_off` says for every answer whether it stopped without an end-of-text token, and
        `self.looped` whether it was stuck repeating itself (it is stopped early, `LoopStop`)."""
        from ..training import distributed as dd
        from ..processors.base import to_device
        from ..processors.deepseekOcr import EOS_ID

        inner = dd.unwrap(model)
        device = dd.model_device(model)
        amp_dtype, _ = dd.resolve_precision(self.precision, device)
        was_training = model.training
        model.eval()
        answers: list[str] = []
        self.cut_off: list[bool] = []
        self.looped: list[bool] = []
        try:
            bar = Progress(total=len(items), desc="generating", unit="example", disable=not dd.is_main())
            for start in range(0, len(items), self.batch_size):
                kwargs, width, needed = self._inputs(items[start:start + self.batch_size])
                kwargs = to_device(kwargs, device)
                with dd.autocast(device, amp_dtype):
                    out = inner.base.generate(**kwargs, max_new_tokens=budget or needed, do_sample=False, use_cache=True,
                                              eos_token_id=EOS_ID, pad_token_id=self.transform._pad_token_id(),
                                              stopping_criteria=StoppingCriteriaList(
                                                  [LoopStop(self.transform.tokenizer, width)]))
                for row in out[:, width:].tolist():
                    finished = EOS_ID in row
                    self.cut_off.append(not finished)
                    row = row[:row.index(EOS_ID)] if finished else row         # up to the end-of-text token
                    answers.append(self.transform.tokenizer.decode(row, skip_special_tokens=True))
                    self.looped.append(not finished and repeats(answers[-1]))
                bar.update(len(answers) - bar.n)
            bar.close()
        finally:
            model.train(was_training)
        return answers

    # -- the whole check -------------------------------------------------------------------------
    def run(self, model, step: int = 0, logger=None) -> dict[str, Any]:
        import torch.distributed as torch_dist
        from ..training import distributed as dd

        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                      # give the training run's cached blocks back for the KV cache
        share = self.items[dd.rank()::dd.world_size()]
        answers = self.generate(model, share) if share else []
        rows = []
        for item, answer, cut, loop in zip(share, answers, self.cut_off, self.looped):
            rows.append({"id": item["id"], "task": item["task"], "reference": item["label"], "prediction": answer, "cut_off": cut,
                         "looped": loop, "source": source_of(item["id"]),
                         "prompt": item["prompt"], "images": item.get("image_paths", []),
                         "rotation": rotation_correct(answer, item["label"]),
                         **{k: v for k, v in score_example(answer, item["label"]).items() if k != "_answer"}})
        if dd.is_dist():
            gathered: list[Any] = [None] * dd.world_size()
            torch_dist.all_gather_object(gathered, rows)
            rows = [row for part in gathered for row in part]
        summary = summarise(rows)
        summary["cut_off"] = round(sum(bool(r.get("cut_off")) for r in rows) / max(1, len(rows)), 4)     # no end-of-text token
        summary["looped"] = round(sum(bool(r.get("looped")) for r in rows) / max(1, len(rows)), 4)       # repeating itself
        summary["per_source"] = {name: {"n": len(part), "score": sub["score"], "json_valid": sub["json_valid"]}
                                 for name, part in sorted(by_source_rows(rows).items()) for sub in [summarise(part)]}
        if dd.is_main():
            if self.out_dir is not None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                path = self.out_dir / f"generations_step_{step:07d}.jsonl"
                path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
                (self.out_dir / f"summary_step_{step:07d}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            scalars = {"gen/score": summary["score"] or 0.0, "gen/json_valid": summary["json_valid"] or 0.0}
            if "rotation_accuracy" in summary:
                scalars["gen/rotation_accuracy"] = summary["rotation_accuracy"]
            scalars.update({f"gen/{task}": info["score"] for task, info in summary["per_task"].items()})
            if logger is not None:
                logger.scalars(step, scalars)
            log.info("generation check at step %d: score %.3f, json valid %s, %d examples, %.0f s", step,
                     summary["score"] or 0.0, summary["json_valid"], summary["examples"],
                     time.perf_counter() - started)
            for task, info in summary["per_task"].items():
                log.info("  %-18s n=%d score=%.3f%s", task, info["n"], info["score"] or 0.0,
                         "" if info["json_valid"] is None else f" json_valid={info['json_valid']:.2f}")
        return summary


# ---- the command: score a saved checkpoint --------------------------------------------------------------

def rescore(path: str | Path) -> dict[str, Any]:
    """Scores the answers of a saved `generations_step_N.jsonl` again with the current scorer (no model needed)."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return summarise([{"task": row["task"], "rotation": rotation_correct(row["prediction"], row["reference"]),
                       **score_example(row["prediction"], row["reference"])} for row in rows])


def main(argv: list[str] | None = None) -> None:
    from corpus.logs import configure

    from ..training import distributed as dd
    from ..training.model import DeepSeekOCR, parse_targets
    from ..processors import batch_adapter_for
    from ..train import build_transform, parse_args

    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--checkpoint", help="a .pt checkpoint or hf://user/repo/last/training_state.pt")
    own.add_argument("--rescore", help="a saved generations_step_N.jsonl: score its answers again and exit")
    own.add_argument("--no-adapter", action="store_true", help="score the base model without the adapter")
    own.add_argument("--samples-per-task", type=int, default=3)
    own.add_argument("--max-new-tokens", type=int, default=2048)
    own.add_argument("--gen-batch-size", type=int, default=4)
    own.add_argument("--split", default="val")
    own.add_argument("--by-source", action="store_true",
                     help="samples-per-task examples for every (task, source), so SO-Bench and every other dataset is in the report")
    own.add_argument("--degrade", choices=["clean", "phone", "scan", "fax", "messaging", "screen", "turned"],
                     help="put every page through one scenario (train/augment/degrade.py) and score rotation too")
    known, rest = own.parse_known_args(argv)
    if known.rescore:
        print(json.dumps(rescore(known.rescore), indent=2))
        return
    if any(flag in (rest or []) for flag in ("-h", "--help")):
        print(__doc__)
        print("options of this command: --checkpoint FILE | --no-adapter | --rescore FILE, --samples-per-task N, --max-new-tokens N, "
              "--gen-batch-size N, --split NAME, --degrade SCENARIO; every other option is the one of `python -m train.train` "
              "(use the same --config as the run)\n")
    args = parse_args(rest)
    configure(args)
    if not known.checkpoint and not known.no_adapter:
        raise SystemExit("give --checkpoint <file>, or --no-adapter to score the base model")

    device = dd.init_distributed()
    dtype, _ = dd.resolve_precision(args.precision, device)
    transform = build_transform(args)
    # nothing trains here, so the weights load in the compute dtype (6.8 GB), not the fp32 a `train_vision` config asks for
    # for training (13.6 GB: it does not leave room to generate on a 16 GB card)
    log.info("loading %s (%s)", args.model_id, str(dtype).removeprefix("torch."))
    model = DeepSeekOCR.from_pretrained(args.model_id, lang_trained=False, vision_trained=False,
                                        dtype=dtype, device_map={"": str(device)})
    step = 0
    if not known.no_adapter:
        # the config's LoRA shape is only for old checkpoints that do not record their own
        meta = model.load_adapter(known.checkpoint, token=args.hub_token, r=args.lora_r, alpha=args.lora_alpha,
                                  target_modules=None if args.lora_targets is None else parse_targets(args.lora_targets))
        step = int(meta.get("step") or 0)
        log.info("loaded the checkpoint from step %d", step)
    evaluator = GenerationEvaluator(
        args.root, transform, batch_adapter_for(args.model_id), split=known.split,
        samples_per_task=known.samples_per_task, max_new_tokens=known.max_new_tokens,
        batch_size=known.gen_batch_size, preset=args.preset, max_documents=args.val_max_documents, precision=args.precision,
        exclude_languages=args.exclude_languages,
        degrade=known.degrade, by_source=known.by_source, clean=args.clean_data,
        out_dir=Path(args.out_dir) / (("generations_base" if known.no_adapter else "generations")
                                      + (f"_{known.degrade}" if known.degrade else "")))
    summary = evaluator.run(model, step)
    print(json.dumps(summary, indent=2))
    dd.cleanup()


if __name__ == "__main__":
    main()
