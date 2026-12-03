"""Audit the Sudoku loss mask and run one isolated SFT optimizer step."""

import argparse
import json
import math
import re
import time
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template, has_generation_markers


MODEL = "Qwen/Qwen3-1.7B"
DATASET = "openenv/sudoku-tool-calls-sft"
MAX_LENGTH = 16384
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def encode(tokenizer, template, row):
    tools = row["tools"]
    if isinstance(tools, str):
        tools = json.loads(tools)
    kwargs = {"tools": tools, "chat_template": template}
    encoded = tokenizer.apply_chat_template(
        row["messages"], return_assistant_tokens_mask=True, **kwargs
    )
    return encoded, kwargs


def audit_example(tokenizer, template, row, index):
    encoded, kwargs = encode(tokenizer, template, row)
    rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, **kwargs)
    mask = encoded["assistant_masks"]
    offsets = encoded.encodings[0].offsets
    cursor = 0
    counts = dict.fromkeys(("prompt", "reasoning", "tool call", "tool observation", "final answer"), 0)

    def check_span(start, end, category, supervised):
        bits = [
            bit
            for (left, right), bit in zip(offsets, mask, strict=True)
            if left < end and right > start and rendered[max(left, start) : min(right, end)].strip()
        ]
        if not bits or any(bit != supervised for bit in bits):
            raise ValueError(f"Example {index}: incorrect masking for {category}.")
        counts[category] += 1
        return end

    def check_text(value, category, supervised):
        value = value.strip()
        start = rendered.index(value, cursor)
        return check_span(start, start + len(value), category, supervised)

    for message in row["messages"]:
        if message["role"] == "user":
            cursor = check_text(message["content"], "prompt", False)
        elif message["role"] == "tool":
            cursor = check_text(message["content"], "tool observation", False)
        elif message["role"] == "assistant":
            cursor = check_text(message["reasoning_content"], "reasoning", True)
            for call in message.get("tool_calls") or []:
                match = TOOL_CALL.search(rendered, cursor)
                expected = call["function"]
                arguments = expected["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                expected_call = {"name": expected["name"], "arguments": arguments}
                if not match or json.loads(match[1]) != expected_call:
                    raise ValueError(f"Example {index}: rendered tool call differs from the demonstration.")
                cursor = check_span(*match.span(), "tool call", True)
            if message["content"]:
                cursor = check_text(
                    message["content"] + "<|im_end|>", "final answer", True
                )
    if not all(counts.values()):
        raise ValueError(f"Example {index}: expected all five categories, got {counts}.")
    print(f"Mask audit for row {index}: {counts}", flush=True)
    return encoded


class OptimizerCheck(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
        if not all(group["lr"] > 0 for group in optimizer.param_groups):
            raise RuntimeError("Smoke test requires a nonzero learning rate on its only update.")

    def on_optimizer_step(self, args, state, control, optimizer, **kwargs):
        adam = getattr(optimizer, "optimizer", optimizer)
        if not isinstance(adam, torch.optim.AdamW) or not any(
            "exp_avg_sq" in state for state in adam.state.values()
        ):
            raise RuntimeError("AdamW did not allocate its moment buffers.")


def run_update(tokenizer, dataset, encoded):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this process. Run from a GPU-enabled WSL shell.")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("The smoke test requires one visible CUDA device with BF16 support.")

    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with TemporaryDirectory(prefix="sudoku-sft-smoke-") as output_dir:
            trainer = SFTTrainer(
                model=MODEL,
                processing_class=tokenizer,
                train_dataset=dataset,
                callbacks=[OptimizerCheck()],
                args=SFTConfig(
                    output_dir=output_dir,
                    assistant_only_loss=True,
                    max_length=MAX_LENGTH,
                    packing=False,
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=1,
                    max_steps=1,
                    learning_rate=1e-5,
                    lr_scheduler_type="cosine",
                    # With three warmup steps, the only update would use a zero LR.
                    warmup_steps=0,
                    model_init_kwargs={"dtype": "float32", "attn_implementation": "sdpa"},
                    bf16=True,
                    activation_checkpointing=True,
                    logging_steps=1,
                    logging_nan_inf_filter=False,
                    save_strategy="no",
                    report_to="none",
                    push_to_hub=False,
                ),
            )
            trainable_dtypes = {p.dtype for p in trainer.model.parameters() if p.requires_grad}
            if trainable_dtypes != {torch.float32}:
                raise RuntimeError(f"Unexpected trainable dtypes: {trainable_dtypes}")
            batch = trainer.data_collator([trainer.train_dataset[0]])
            ids = encoded["input_ids"]
            labels = [
                token if supervised else -100
                for token, supervised in zip(ids, encoded["assistant_masks"], strict=True)
            ]
            if batch["input_ids"][0].tolist() != ids or batch["labels"][0].tolist() != labels:
                raise RuntimeError("TRL's actual batch differs from the audited token IDs or labels.")

            torch.cuda.synchronize()
            update_started = time.perf_counter()
            result = trainer.train()
            torch.cuda.synchronize()
            if result.global_step != 1 or not math.isfinite(result.training_loss):
                raise RuntimeError(f"Expected one completed update with finite loss, got {result}.")
            print(f"Update wall time: {time.perf_counter() - update_started:.2f} s")
            print(f"Training loss: {result.training_loss:.6f}")
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"CUDA OOM: {exc}") from None
    finally:
        print(f"Elapsed including trainer setup: {time.perf_counter() - started:.2f} s")
        print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Check the real tokenizer and dataset without CUDA.")
    parser.add_argument("--dataset-arrow", help="Read the cached training Arrow file directly.")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    dataset = (
        Dataset.from_file(args.dataset_arrow)
        if args.dataset_arrow
        else load_dataset(DATASET, split="train")
    )
    template = None if has_generation_markers(tokenizer.chat_template) else get_training_chat_template(tokenizer)
    lengths = [len(encode(tokenizer, template, row)[0]["input_ids"]) for row in dataset]
    ordered = sorted(range(len(lengths)), key=lengths.__getitem__)
    longest = ordered[-1]
    print(
        f"{len(lengths)} examples, {min(lengths):,}–{max(lengths):,} tokens, "
        f"longest row (zero-based): {longest}; over {MAX_LENGTH:,}: {sum(n > MAX_LENGTH for n in lengths)}",
        flush=True,
    )
    if lengths[longest] > MAX_LENGTH:
        raise ValueError("The longest example would be truncated.")

    for index in dict.fromkeys((ordered[0], ordered[len(ordered) // 2], longest)):
        encoded = audit_example(tokenizer, template, dataset[index], index)
    if not args.audit_only:
        run_update(tokenizer, Dataset.from_list([dataset[longest]]), encoded)


if __name__ == "__main__":
    main()
