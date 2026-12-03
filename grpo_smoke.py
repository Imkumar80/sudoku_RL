"""Run one two-rollout TRL/vLLM generation-and-scoring smoke test."""

import json
import math
import os
import sys
import time
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from grpo_smoke_env import ROOT, SudokuToolBridge, start_worker


# Prompt and rewards adapted from OpenEnv examples/sudoku/grpo.py.
# Copyright (c) 2026, Hugging Face, Inc. See LICENSE.openenv.
PROMPT = """You are playing Sudoku. Fill every empty cell (shown as '.') of the 9x9 grid with a digit from 1 to 9 so that \
each row, each column and each 3x3 box contains every digit exactly once.

Use the tool `place` to fill one cell at a time. Rows and columns are numbered from 1 to 9. A digit that is not the \
solution of that cell is a mistake. Two mistakes in a row end the game.

"""
MODEL = ROOT / "runs" / "Qwen3-1.7B-Sudoku-SFT"


def reward_solved(environments, **kwargs) -> list[float]:
    return [1.0 if env.solved else 0.0 for env in environments]


def reward_progress(environments, **kwargs) -> list[float]:
    return [env.filled / env.empty for env in environments]


def report_rollouts(trainer, batch, torch):
    if len(trainer.environments) != 2:
        raise RuntimeError("Expected two rollout environments.")
    first, second = trainer.environments
    if first is second or first.board == second.board:
        raise RuntimeError("The smoke test did not receive two independent boards.")
    rewards = {name: list(trainer._logs["rewards"][name]) for name in ("reward_solved", "reward_progress")}
    advantages = batch["advantages"]
    ratios = batch["importance_sampling_ratio"]
    if any(len(values) != 2 or not all(map(math.isfinite, values)) for values in rewards.values()):
        raise RuntimeError(f"Expected two finite rewards per function, got {rewards}.")
    if advantages.numel() != 2 or not torch.isfinite(advantages).all() or not torch.isfinite(ratios).all():
        raise RuntimeError("Expected two finite advantages and finite importance-sampling ratios.")
    if trainer.state.global_step != 0 or any(param.grad is not None for param in trainer.model.parameters()):
        raise RuntimeError("Generation and scoring must leave the optimizer step and gradients untouched.")

    metrics = trainer._metrics["train"]
    parsed_calls = round(2 * metrics["tools/call_frequency"][-1])
    rollouts = [
        {"initial_board": env.board, "empty": env.empty, "filled": env.filled, "solved": env.solved,
         "tool_calls": env.calls, "completion": completion}
        for env, completion in zip(trainer.environments, trainer._logs["completion"], strict=True)
    ]
    report = {
        "independent_boards": len(rollouts),
        "parsed_tool_calls": parsed_calls,
        "dispatched_moves": sum(len(env.calls) for env in trainer.environments),
        "rewards": rewards,
        "advantages": advantages.tolist(),
        "importance_sampling_ratio_range": [ratios.min().item(), ratios.max().item()],
        "unmasked_completion_lengths": batch["completion_mask"].sum(dim=1).tolist(),
        "truncated_rollout_fraction": metrics["completions/clipped_ratio"][-1],
        "optimizer_steps": trainer.state.global_step,
        "rollouts": rollouts,
    }
    if not report["dispatched_moves"]:
        report["tool_dispatch"] = "unverified: no tool call reached TextArena"
    print(json.dumps(report, indent=2), flush=True)


def run(output_dir):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this session; trainer and vLLM initialization were not attempted.")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The smoke test requires one visible CUDA GPU with BF16 support.")

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    trainer = None
    gpu_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    try:
        with start_worker() as worker, torch.no_grad():
            game_ids = count()
            dataset = Dataset.from_list([
                {"prompt": [{"role": "user", "content": PROMPT}]},
            ])
            args = GRPOConfig(
                output_dir=str(output_dir),
                seed=42,
                bf16=True,
                activation_checkpointing=True,
                model_init_kwargs={"local_files_only": True},
                num_generations=2,
                generation_batch_size=2,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=2,
                temperature=1.0,
                chat_template_kwargs={"enable_thinking": True},
                max_completion_length=512,
                max_tool_calling_iterations=2,
                mask_truncated_completions=True,
                use_vllm=True,
                vllm_mode="colocate",
                vllm_tensor_parallel_size=1,
                vllm_gpu_memory_utilization=0.35,
                vllm_max_model_length=4096,
                vllm_enable_sleep_mode=False,
                vllm_importance_sampling_mode="token_truncate",
                eval_strategy="no",
                report_to="none",
                save_strategy="no",
                push_to_hub=False,
            )
            print("Initializing GRPOTrainer with colocated vLLM.", flush=True)
            trainer = GRPOTrainer(
                model=str(MODEL),
                args=args,
                train_dataset=dataset,
                environment_factory=lambda: SudokuToolBridge(worker, next(game_ids)),
                reward_funcs=[reward_solved, reward_progress],
            )
            generation = trainer.vllm_generation
            print(f"Trainer initialized. vLLM engine: {type(generation.llm.llm_engine).__name__}", flush=True)
            print("Trainable parameter dtypes:", sorted({
                str(param.dtype) for param in trainer.model.parameters() if param.requires_grad
            }), flush=True)

            # The mode flag selects TRL's training rollout path. Autograd is disabled above.
            trainer.model.train(True)
            initial_sync = generation.sync_weights

            def sync_and_report():
                initial_sync()
                print("Initial SFT weight synchronization completed.", flush=True)

            with patch.object(generation, "sync_weights", side_effect=sync_and_report) as sync:
                batch = trainer._generate_and_score_completions([deepcopy(dataset[0]) for _ in range(2)])
            if sync.call_count != 1 or trainer._last_loaded_step != 0:
                raise RuntimeError("Expected exactly one initial trainer-to-vLLM sync.")
            torch.cuda.synchronize()
            report_rollouts(trainer, batch, torch)
    finally:
        print(f"GPU phase elapsed: {time.perf_counter() - gpu_started:.2f} s", flush=True)
        print(f"Peak PyTorch allocated VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        print(f"Peak PyTorch reserved VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        try:
            if trainer is not None:
                trainer.vllm_generation.llm.llm_engine.engine_core.shutdown()
        finally:
            cleanup_dist_env_and_memory()


def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv-grpo").resolve():
        raise SystemExit("Run this script using .venv-grpo/bin/python.")
    started = time.perf_counter()
    with TemporaryDirectory(prefix="sudoku-grpo-smoke-") as temp:
        temp = Path(temp)
        os.environ.update(
            VLLM_WSL2_ENABLE_PIN_MEMORY="1",
            VLLM_USE_FLASHINFER_SAMPLER="0",
            VLLM_NO_USAGE_STATS="1",
            HF_HUB_OFFLINE="1",
            VLLM_CACHE_ROOT=str(temp / "vllm-cache"),
            TRITON_CACHE_DIR=str(temp / "triton-cache"),
            TORCHINDUCTOR_CACHE_DIR=str(temp / "inductor-cache"),
        )
        try:
            run(temp / "trainer")
        finally:
            print(f"Smoke-test elapsed: {time.perf_counter() - started:.2f} s", flush=True)


if __name__ == "__main__":
    main()
