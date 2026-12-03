"""One GRPO optimizer update with a checked TextArena trace and post-update sync.

An assistant turn with a trailing unexecuted tool call remains in the transcript
and completion IDs for diagnostics. We mask that entire generated turn in
TRL's tool mask before scoring, so its tokens receive neither importance
correction nor policy loss. If earlier tool calls cannot be matched to real
worker receipts, abort the batch. Rewards still use the actual game state.
TRL can omit the last tool response after dispatch if it exceeds a token
budget. Accept that case only if the final action has an exact worker receipt
and TRL's own tokenization reproduces the budget overflow.

Two size-one forwards use TRL's DAPO batch-token denominator. Both loss graphs
remain live until a single backward on their sum. This tests the optimizer
and weight sync without running the full Trainer training loop.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from grpo_smoke import MODEL, PROMPT, reward_progress, reward_solved
from grpo_smoke_env import ROOT, SudokuToolBridge, start_worker


class Inconclusive(RuntimeError):
    """The rollout batch cannot safely be used for the optimizer test."""


ARGUMENT_NAMES = ("row", "col", "number")


def normalize_call(call):
    function = call.get("function", {})
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError as exc:
            raise Inconclusive("TRL returned invalid JSON tool arguments.") from exc
    if call.get("type") != "function" or function.get("name") != "place" or (
        not isinstance(arguments, dict) or set(arguments) != set(ARGUMENT_NAMES)
    ):
        raise Inconclusive("Cannot match a parsed tool call to a Sudoku action.")
    values = tuple(arguments[key] for key in ARGUMENT_NAMES)
    if not all(type(value) is int or (
        isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value)
    ) for value in values):
        raise Inconclusive("Sudoku arguments must be integers or integer strings.")
    return tuple(int(value) for value in values)


def mask_unexecuted_turn(
    mask, ids, messages, env, tokenizer, *, prompt_length, max_completion_length,
    max_model_length, tool_suffix_ids, trace,
):
    """Reconcile ordered tool actions, then mask any genuinely unexecuted tail."""
    trace["worker_error"] = env.worker_error
    trace["trl_calls"] = [
        {"message_index": i, "call": call}
        for i, message in enumerate(messages)
        for call in message.get("tool_calls") or []
    ]
    trace["worker_receipts"] = [dict(receipt) for receipt in env.calls]
    trace["trl_tool_responses"] = [
        {"message_index": i, "name": message.get("name"), "feedback": message.get("content")}
        for i, message in enumerate(messages) if message["role"] == "tool"
    ]
    trace["unexecuted_trailing_calls"] = []
    trace["masked_tokens"] = 0
    if env.worker_error:
        raise Inconclusive(f"TextArena worker failed: {env.worker_error}")
    if len(mask) != len(ids) or not messages:
        raise Inconclusive("TRL returned an incomplete tool trace.")

    for order, row in enumerate(trace["trl_calls"], start=1):
        row.update(order=order, arguments=dict(zip(ARGUMENT_NAMES, normalize_call(row["call"]), strict=True)))
    for order, receipt in enumerate(trace["worker_receipts"], start=1):
        match = re.fullmatch(r"\[(-?[0-9]+) (-?[0-9]+) (-?[0-9]+)\]", receipt["move"])
        if not match:
            raise Inconclusive("Worker receipt does not contain a valid move representation.")
        receipt.update(order=order, arguments=dict(zip(ARGUMENT_NAMES, map(int, match.groups()), strict=True)))

    calls = trace["trl_calls"]
    receipts = trace["worker_receipts"]
    responses = trace["trl_tool_responses"]
    for i, response in enumerate(responses):
        if i >= len(calls) or i >= len(receipts):
            raise Inconclusive("TRL recorded a tool response without a call or worker receipt.")
        call, receipt = calls[i], receipts[i]
        next_turn = next(
            (j for j in range(call["message_index"] + 1, len(messages)) if messages[j]["role"] == "assistant"),
            len(messages),
        )
        if not call["message_index"] < response["message_index"] < next_turn:
            raise Inconclusive(f"Tool response {i + 1} is out of order.")
        if call["arguments"] != receipt["arguments"]:
            raise Inconclusive(f"Executed action {i + 1} differs from the parsed call.")
        if response["name"] != "place" or response["feedback"] != receipt["feedback"]:
            raise Inconclusive(f"Tool response {i + 1} differs from the worker's feedback.")
        response["order"] = i + 1

    pending = calls[len(responses):]
    extra_receipts = receipts[len(responses):]
    final_assistant = messages[-1]["role"] == "assistant"
    if pending and (not final_assistant or any(row["message_index"] != len(messages) - 1 for row in pending)):
        raise Inconclusive("A non-final assistant turn has an unresolved tool call.")

    # The pre-audit mask alternates assistant tokens (1) and tool output (0).
    # Account for unparsed tool markers as well as the structured calls.
    spans = [(match.start(), match.end()) for match in re.finditer(r"1+", "".join(map(str, mask)))]
    assistants = [message for message in messages if message["role"] == "assistant"]
    if len(spans) != len(assistants):
        raise Inconclusive("Cannot align assistant transcript turns to completion tokens.")
    for i, ((left, right), message) in enumerate(zip(spans, assistants, strict=True)):
        if final_assistant and i == len(assistants) - 1 and not extra_receipts:
            continue  # The final unexecuted call, including malformed calls, is masked below.
        text = tokenizer.decode(ids[left:right], skip_special_tokens=False)
        total = len(message.get("tool_calls") or [])
        if text.count("<tool_call") != total or text.count("</tool_call") != total:
            raise Inconclusive(f"Assistant turn {i + 1} has tool markup without a matching parsed call.")

    if extra_receipts:
        if [row["arguments"] for row in pending] != [row["arguments"] for row in extra_receipts]:
            raise Inconclusive("Unmatched worker receipts differ from the final assistant's calls.")
        suffix = tool_suffix_ids([
            {"role": "tool", "name": "place", "content": row["feedback"]} for row in extra_receipts
        ])
        with_feedback = len(ids) + len(suffix)
        trace["feedback_budget"] = {
            "completion_with_feedback": with_feedback,
            "context_with_feedback": prompt_length + with_feedback,
            "completion_limit": max_completion_length,
            "context_limit": max_model_length,
        }
        if with_feedback <= max_completion_length and prompt_length + with_feedback < max_model_length:
            raise Inconclusive("A dispatched tool response is missing even though it fits TRL's token budgets.")
        trace["executed_feedback_omitted_by_budget"] = [row["order"] for row in extra_receipts]
        return 0

    if not final_assistant:
        return 0

    # TRL appends each tool response as a zero span, then the next assistant
    # generation as a one span. The last contiguous one span is the final turn.
    start, end = spans[-1]
    text = tokenizer.decode(ids[start:end], skip_special_tokens=False)
    has_call = pending or "<tool_call" in text or "</tool_call" in text
    if not has_call:
        return 0
    if end != len(mask):
        raise Inconclusive("Could not isolate the final unexecuted assistant turn.")
    masked = len(mask) - start
    mask[start:] = [0] * masked
    trace["unexecuted_trailing_calls"] = pending
    trace["unexecuted_trailing_text"] = text
    trace["masked_tokens"] = masked
    return masked


def check_scored_batch(trainer, batch, worker, torch):
    games = trainer.environments
    if worker.poll() is not None or len(games) != 2 or games[0].board == games[1].board:
        raise Inconclusive("Two independent healthy TextArena rollouts are required.")
    for reward in (reward_solved, reward_progress):
        expected = reward(games)
        logged = list(trainer._logs["rewards"][reward.__name__])
        if len(logged) != 2 or any(
            not math.isfinite(actual) or not math.isclose(actual, target, abs_tol=1e-7)
            for actual, target in zip(logged, expected, strict=True)
        ):
            raise Inconclusive(f"Invalid {reward.__name__} scores: {logged}.")
        print(f"{reward.__name__}: {logged}", flush=True)
    if any(game.worker_error for game in games):
        raise Inconclusive("A TextArena worker or protocol error was recorded.")

    active = (batch["completion_mask"] * batch["tool_mask"]).bool()
    advantages, ratios = batch["advantages"], batch["importance_sampling_ratio"]
    if advantages.shape != (2,) or ratios.shape != active.shape:
        raise Inconclusive("Unexpected advantage or importance-sampling shape.")
    if not torch.isfinite(advantages).all() or not torch.isfinite(ratios).all():
        raise Inconclusive("Nonfinite advantages or importance-sampling ratios.")
    if not (active & advantages.ne(0).unsqueeze(1)).any():
        raise Inconclusive("No active token has a nonzero advantage.")
    if active.sum().item() != batch["num_items_in_batch"].item():
        raise Inconclusive("The DAPO denominator does not match the audited active-token mask.")
    print(f"Advantages: {advantages.tolist()}; active tokens: {active.sum(1).tolist()}", flush=True)
    print(f"Active importance-sampling ratio range: {ratios[active].min().item():.6f}"
          f" to {ratios[active].max().item():.6f}", flush=True)


def require_finite(tensors, label, torch):
    # Bound temporary memory even when checking the model's large embeddings.
    finite = {}
    for tensor in tensors:
        if tensor.device not in finite:
            finite[tensor.device] = torch.ones((), device=tensor.device, dtype=torch.bool)
        for chunk in tensor.detach().reshape(-1).split(1 << 20):
            finite[tensor.device].logical_and_(torch.isfinite(chunk).all())
    if not all(flag.item() for flag in finite.values()):
        raise RuntimeError(f"Nonfinite {label} after optimizer update.")


def sync_witnesses(trainer, torch):
    engine_model = trainer.vllm_generation.llm.llm_engine.model_executor.driver_worker.model_runner.model
    inference = dict(engine_model.named_parameters())
    names = (
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.14.self_attn.o_proj.weight",
        "model.layers.27.self_attn.o_proj.weight",
    )
    training = dict(trainer.model.named_parameters())
    witnesses = []
    for name in names:
        source, target = training[name], inference[name]
        if not torch.equal(source.to(target), target):
            raise RuntimeError(f"Initial synchronization does not match {name} at inference dtype.")
        witnesses.append((name, source, target, source.detach().to("cpu", copy=True)))
    return witnesses


def update_once(trainer, batch, counts, torch):
    from trl.trainer.utils import split_tensor_dict

    trainable = [param for param in trainer.model.parameters() if param.requires_grad]
    if {param.dtype for param in trainable} != {torch.float32}:
        raise RuntimeError("Expected FP32 trainable parameters.")
    with torch.no_grad():
        witnesses = sync_witnesses(trainer, torch)

    trainer.create_optimizer_and_scheduler(num_training_steps=1)
    optimizer = trainer.optimizer
    if not isinstance(optimizer, torch.optim.AdamW) or not optimizer.defaults.get("fused"):
        raise RuntimeError("Expected fused AdamW.")
    trainer.current_gradient_accumulation_steps = 2
    if trainer.loss_type != "dapo" or trainer.args.steps_per_generation != 2:
        raise RuntimeError("Expected DAPO with two size-one microbatches.")
    trainer.model.activation_checkpointing_enable()
    microbatches = split_tensor_dict(batch, 2)
    if any(microbatch["prompt_ids"].shape[0] != 1 for microbatch in microbatches):
        raise RuntimeError("Expected batch size one for each forward pass.")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = sum(trainer.compute_loss(trainer.model, microbatch) for microbatch in microbatches)
    if not torch.isfinite(loss):
        raise Inconclusive("Policy loss is nonfinite before backward.")
    loss.backward()
    counts["backward_passes"] += 1
    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable, trainer.args.max_grad_norm, error_if_nonfinite=True
    )
    if grad_norm.item() == 0:
        raise Inconclusive("Gradient norm is zero; no optimizer update made.")
    optimizer.step()
    counts["optimizer_steps"] += 1
    trainer.lr_scheduler.step()
    print(f"Loss: {loss.item():.8g}; pre-clip gradient norm: {grad_norm.item():.8g}", flush=True)

    with torch.no_grad():
        optimizer.zero_grad(set_to_none=True)
        states = list(optimizer.state.values())
        if not states or any(
            "exp_avg" not in state or "exp_avg_sq" not in state or state["step"].item() != 1
            for state in states
        ):
            raise RuntimeError("Expected AdamW moment buffers at step 1.")
        require_finite(trainer.model.parameters(), "model parameters", torch)
        require_finite(
            (value for state in states for value in state.values() if isinstance(value, torch.Tensor)),
            "optimizer state",
            torch,
        )
        print(f"AdamW state allocated for {len(states)} parameter tensors; all values finite.", flush=True)

        changed = []
        for name, source, target, before in witnesses:
            if not torch.equal(source.cpu(), before):
                expected = source.to(target)
                if not torch.equal(expected, target):
                    changed.append((name, target, expected))
        trainer.vllm_generation.sync_weights()
        if not changed:
            raise Inconclusive("One update completed, but no monitored tensor changed at inference dtype.")
        name, target, expected = changed[0]
        if not torch.equal(target, expected):
            raise RuntimeError(f"Post-update weight sync mismatch for {name}.")
        print(json.dumps({
            "sync_parameter": name,
            "inference_dtype": str(target.dtype),
            "comparison": "whole tensor; exact equality after casting trainer parameter to inference dtype",
            "absolute_tolerance": 0,
            "relative_tolerance": 0,
            "max_abs_difference": 0,
        }), flush=True)


def run(output_dir, counts, *, trace_only):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise Inconclusive("One BF16-capable CUDA GPU must be visible to this process.")

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    class AuditedTrainer(GRPOTrainer):
        def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
            result = super()._tool_call_loop(
                prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields
            )
            masks, messages, ids = result[:3]
            max_model_length = self.vllm_generation.llm.llm_engine.model_config.max_model_len
            errors = []
            for i, (mask, tokens, completion, env, prompt) in enumerate(
                zip(masks, ids, messages, self.environments, prompt_ids, strict=True), start=1
            ):
                trace = {"rollout": i}
                try:
                    mask_unexecuted_turn(
                        mask, tokens, completion, env, self._tokenizer, prompt_length=len(prompt),
                        max_completion_length=self.max_completion_length, max_model_length=max_model_length,
                        tool_suffix_ids=self._get_tool_suffix_ids, trace=trace,
                    )
                except Inconclusive as exc:
                    trace["error"] = str(exc)
                    errors.append(f"rollout {i}: {exc}")
                print(json.dumps(trace, ensure_ascii=False), flush=True)
            if errors:
                raise Inconclusive("; ".join(errors))
            return result

    trainer = None
    torch.cuda.reset_peak_memory_stats()
    try:
        with start_worker() as worker:
            dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": PROMPT}]}])
            game_ids = count()
            with torch.no_grad():
                config = GRPOConfig(
                    output_dir=str(output_dir),
                    seed=42,
                    bf16=True,
                    activation_checkpointing=True,
                    model_init_kwargs={"dtype": "float32", "local_files_only": True},
                    max_steps=1,
                    num_iterations=1,
                    optim="adamw_torch_fused",
                    learning_rate=1e-6,
                    lr_scheduler_type="constant",
                    warmup_steps=0,
                    weight_decay=0.0,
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
                trainer = AuditedTrainer(
                    model=str(MODEL),
                    args=config,
                    train_dataset=dataset,
                    environment_factory=lambda: SudokuToolBridge(worker, next(game_ids)),
                    reward_funcs=[reward_solved, reward_progress],
                )
                trainer.model.train(True)
                batch = trainer._generate_and_score_completions([deepcopy(dataset[0]) for _ in range(2)])
                check_scored_batch(trainer, batch, worker, torch)
            if not trace_only:
                update_once(trainer, batch, counts, torch)
            torch.cuda.synchronize()
    finally:
        print(f"Peak PyTorch allocated VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        print(f"Peak PyTorch reserved VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        try:
            if trainer is not None:
                trainer.vllm_generation.llm.llm_engine.engine_core.shutdown()
        finally:
            cleanup_dist_env_and_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-only", action="store_true", help="Generate and audit without backward or an update.")
    options = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / ".venv-grpo").resolve():
        raise SystemExit("Run this script using .venv-grpo/bin/python.")
    import torch

    counts = {"backward_passes": 0, "optimizer_steps": 0}
    started = time.perf_counter()
    with TemporaryDirectory(prefix="sudoku-grpo-update-smoke-") as temp:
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
            run(temp / "trainer", counts, trace_only=options.trace_only)
        except Inconclusive as exc:
            raise SystemExit(f"Inconclusive: {exc}") from None
        except torch.cuda.OutOfMemoryError as exc:
            raise SystemExit(f"CUDA OOM: {exc}") from None
        finally:
            print(json.dumps({**counts, "elapsed_seconds": round(time.perf_counter() - started, 3)}), flush=True)


if __name__ == "__main__":
    main()
