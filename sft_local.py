"""Local Sudoku SFT adapted from OpenEnv's examples/sudoku/sft.py.

Copyright (c) 2026, Hugging Face, Inc.
Upstream snapshot: 29c4287a7c555d3683243cb6734fbf546f0720c9.
See LICENSE.openenv for the upstream BSD 3-Clause license.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import (
    get_training_chat_template,
    has_generation_markers,
    is_chat_template_stop_token_trained,
)


def check_conversations(dataset, tokenizer, max_length):
    """Verify complete conversations and assistant targets before loading weights."""
    template = (
        None
        if has_generation_markers(tokenizer.chat_template)
        else get_training_chat_template(tokenizer)
    )
    if not is_chat_template_stop_token_trained(tokenizer, chat_template=template):
        raise ValueError("The training template leaves the assistant stop token out of the loss.")

    lengths = []
    over_limit = 0
    for index, example in enumerate(dataset):
        tools = example["tools"]
        encoded = tokenizer.apply_chat_template(
            example["messages"],
            tools=json.loads(tools) if isinstance(tools, str) else tools,
            chat_template=template,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            truncation=False,
        )
        length = len(encoded["input_ids"])
        mask = encoded.get("assistant_masks", [])
        if len(mask) != length or not any(mask) or all(mask):
            raise ValueError(f"Game {index} has an invalid assistant-token mask.")
        lengths.append(length)
        over_limit += length > max_length

    print(
        f"Checked {len(lengths)} games. Length range: {min(lengths):,}–{max(lengths):,} tokens. "
        f"Over the {max_length:,}-token limit: {over_limit}.",
        flush=True,
    )
    if over_limit:
        raise ValueError("Some games would be truncated. Review the context limit before training.")


def check_hub_visibility(repo_id):
    try:
        info = HfApi().model_info(repo_id, token=True)
    except RepositoryNotFoundError:
        return  # Trainer creates a new private repository.
    if info.private is not True:
        raise ValueError(f"Existing Hub repository {repo_id} must be private.")


def create_run_directory(output_dir):
    runs_root = Path(__file__).resolve().parent / "runs"
    if runs_root.is_symlink() or output_dir.parent.resolve() != runs_root:
        raise ValueError("Choose a new output directory directly under the project's runs/ directory.")

    run_dir = runs_root / output_dir.name
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError(
            f"Output path already exists: {run_dir}. Choose a new --output-dir, including when resuming."
        ) from None
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model-revision")
    parser.add_argument("--dataset", default="openenv/sudoku-tool-calls-sft")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--hub-model-id")
    parser.add_argument("--output-dir", type=Path, help="New directory directly under runs/.")
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--run-name", default="sft")
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Read a checkpoint from an earlier run and write to a new --output-dir.",
    )
    parser.add_argument("--preflight", action="store_true", help="Check tokenization without training or uploads.")
    args = parser.parse_args()

    if not args.preflight:
        if not args.hub_model_id:
            parser.error("Training requires --hub-model-id for the private model repository.")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("Training requires a CUDA GPU with BF16 support.")
        if os.getenv("TRACKIO_SPACE_ID"):
            parser.error("Unset TRACKIO_SPACE_ID to keep this run's metrics local.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    dataset = load_dataset(args.dataset, split="train", revision=args.dataset_revision)
    check_conversations(dataset, tokenizer, args.max_length)
    if args.preflight:
        return

    check_hub_visibility(args.hub_model_id)
    output_dir = args.output_dir or Path("runs") / args.hub_model_id.rsplit("/", 1)[-1]
    try:
        output_dir = create_run_directory(output_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    trainer = SFTTrainer(
        model=args.model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(output_dir),
            assistant_only_loss=True,
            max_length=args.max_length,
            packing=False,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=1e-5,
            lr_scheduler_type="cosine",
            warmup_steps=3,
            model_init_kwargs={
                "dtype": "float32",
                "attn_implementation": "sdpa",
                "revision": args.model_revision,
            },
            bf16=True,
            activation_checkpointing=True,
            logging_steps=1,
            report_to="trackio",
            trackio_static_space_id=False,
            project="openenv-sudoku",
            run_name=args.run_name,
            save_strategy="steps",
            save_steps=10,
            save_only_model=False,
            push_to_hub=True,
            hub_model_id=args.hub_model_id,
            hub_private_repo=True,
            hub_strategy="end",
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.model.to(torch.bfloat16)
    trainer.push_to_hub(dataset_name=args.dataset)


if __name__ == "__main__":
    main()
