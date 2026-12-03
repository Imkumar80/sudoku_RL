"""Run the checkpointed two-update Sudoku GRPO pilot described in docs/grpo-memory-pilot.md."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from importlib import metadata
from itertools import count
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from grpo_smoke import MODEL, PROMPT, reward_progress, reward_solved
from grpo_smoke_env import ROOT, SudokuToolBridge, start_worker
from grpo_update_smoke import Inconclusive, mask_unexecuted_turn

UPDATES = 2
GENERATIONS = 16
ACCUMULATION = 64
GROUPS_PER_UPDATE = ACCUMULATION // GENERATIONS
COMPLETION_LIMIT = 16384
CONTEXT_LIMIT = 18432
SEED = 42


def pilot_settings(sleep):
    return dict(
        max_steps=UPDATES, num_generations=GENERATIONS, generation_batch_size=GENERATIONS,
        per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION, num_iterations=1,
        optim="adamw_torch_fused", learning_rate=1e-6, lr_scheduler_type="constant",
        warmup_steps=0, weight_decay=0.0, bf16=True, activation_checkpointing=True,
        model_init_kwargs={"dtype": "float32", "local_files_only": True},
        temperature=1.0, chat_template_kwargs={"enable_thinking": True},
        max_completion_length=COMPLETION_LIMIT, max_tool_calling_iterations=40,
        mask_truncated_completions=True, use_vllm=True, vllm_mode="colocate",
        vllm_tensor_parallel_size=1, vllm_gpu_memory_utilization=0.25,
        vllm_max_model_length=CONTEXT_LIMIT, vllm_enable_sleep_mode=sleep,
        vllm_importance_sampling_mode="token_truncate", loss_type="dapo", beta=0.0,
        seed=SEED, data_seed=SEED, eval_strategy="no", report_to="none",
        remove_unused_columns=False,
        logging_steps=1, logging_nan_inf_filter=False, save_strategy="steps",
        save_steps=1, save_total_limit=2, save_only_model=False, push_to_hub=False,
    )


class PilotSudoku(SudokuToolBridge):
    def reset(self, **kwargs) -> str:
        self.group = kwargs["pilot_group"]
        self.board_seed = SEED + self.group * GENERATIONS + self._game_id
        return super().reset(board_seed=self.board_seed)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def checkpoint_boundary(step, groups):
    consumed = step * GROUPS_PER_UPDATE
    if len(groups) != consumed or len(set(groups)) != consumed:
        raise RuntimeError(f"Update {step} has an invalid rollout history: {groups}.")
    return {
        "global_step": step, "trl_microstep": step * ACCUMULATION,
        "consumed_prompt_groups": groups,
        "board_seeding": "42 + 16 * dataset_prompt_group + rollout_slot",
    }


def validate_resume(path, settings):
    if path is None:
        return None
    path = path.resolve()
    if path.parent.parent != ROOT / "runs" or not path.parent.name.startswith("grpo-pilot-"):
        raise ValueError("Resume requires a checkpoint in a local GRPO pilot run.")
    if path.name != "checkpoint-1":
        raise ValueError("Only checkpoint-1 can resume this two-update pilot.")
    files = (
        "model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
        "trainer_state.json", "training_args.bin", "pilot_checkpoint.json",
    )
    if not all((path / name).is_file() and not (path / name).is_symlink() for name in files):
        raise ValueError("Checkpoint is missing required local resume files.")
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if manifest["settings"] != settings or manifest["sft_model"] != str(MODEL):
        raise ValueError("The checkpoint must match this pilot condition and SFT source.")
    boundary = json.loads((path / "pilot_checkpoint.json").read_text())
    state = json.loads((path / "trainer_state.json").read_text())
    groups = boundary["consumed_prompt_groups"]
    if boundary != checkpoint_boundary(1, groups) or state["global_step"] != 1:
        raise ValueError("The checkpoint is not at the completed first-update boundary.")
    if any(type(group) is not int or not 0 <= group < UPDATES * GROUPS_PER_UPDATE for group in groups):
        raise ValueError("The checkpoint has invalid dataset prompt group IDs.")
    return boundary


def nvidia_smi_gpu_id(cuda_uuid):
    value = str(cuda_uuid).strip()
    if value[:4].lower() == "gpu-":
        value = value[4:]
    try:
        return f"GPU-{UUID(value)}"
    except ValueError as exc:
        raise ValueError(f"Cannot identify the visible CUDA GPU by UUID: {cuda_uuid!r}") from exc


def nvidia_smi_memory_command(device):
    return ["nvidia-smi", "--id", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


def query_gpu_memory(device):
    try:
        result = subprocess.run(
            nvidia_smi_memory_command(device),
            check=True, capture_output=True, text=True, timeout=10,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "no diagnostic output").strip()
        raise RuntimeError(f"NVIDIA-SMI query for {device} exited with status {exc.returncode}: {detail}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"NVIDIA-SMI query for {device} failed: {exc}") from exc
    value = result.stdout.strip()
    if not value.isdecimal():
        raise RuntimeError(f"NVIDIA-SMI did not report numeric memory for {device}: {value!r}")
    return int(value)


class Memory:
    """Exclusive PyTorch phase peaks and sampled device-wide NVIDIA-SMI peaks."""

    def __init__(self, torch, journal, device):
        self.torch, self.journal, self.device = torch, journal, device
        self.current = "setup"
        self.peaks = {}
        self.lock = threading.Lock()
        self._sampler = None
        self._sample_ready = threading.Event()
        self._sample_error = None

    @contextmanager
    def watch(self):
        command = [*nvidia_smi_memory_command(self.device), "--loop-ms=100"]
        self.torch.cuda.reset_peak_memory_stats()
        try:
            smi = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            raise RuntimeError(f"Cannot start NVIDIA-SMI memory sampling for {self.device}: {exc}") from exc
        with smi:
            self._sampler = smi
            reader = threading.Thread(target=self._sample, args=(smi.stdout,), daemon=True)
            reader.start()
            try:
                if not self._sample_ready.wait(timeout=10):
                    raise RuntimeError(f"NVIDIA-SMI produced no memory sample for {self.device} within 10 s.")
                self._check_sampler()
                yield
                self._check_sampler()
            finally:
                if smi.poll() is None:
                    smi.terminate()
                    try:
                        smi.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        smi.kill()
                        smi.wait()
                reader.join(timeout=5)
                self._sampler = None
                self.switch("finished", synchronize=False)

    def _sample(self, stream):
        try:
            for line in stream:
                value = line.strip()
                if not value:
                    continue
                if not value.isdecimal():
                    self._sample_error = f"unexpected output: {value}"
                    return
                with self.lock:
                    info = self.peaks.setdefault(self.current, {})
                    info["nvidia_smi_mib"] = max(info.get("nvidia_smi_mib", 0), int(value))
                self._sample_ready.set()
        except (OSError, UnicodeError) as exc:
            self._sample_error = str(exc)
        finally:
            if self._sample_error is None:
                self._sample_error = "memory sample stream stopped"
            self._sample_ready.set()

    def _check_sampler(self):
        status = self._sampler.poll()
        if self._sample_error is not None or status is not None:
            detail = self._sample_error or "memory sample stream stopped"
            exit_status = f" (exit status {status})" if status is not None else ""
            raise RuntimeError(f"NVIDIA-SMI sampler failed for {self.device}{exit_status}: {detail}")

    def switch(self, new, *, synchronize=True):
        cuda = self.torch.cuda
        if synchronize:
            cuda.synchronize()
            if self._sampler is not None:
                self._check_sampler()
        with self.lock:
            info = self.peaks.setdefault(self.current, {})
            for key, value in (
                ("allocated_bytes", cuda.max_memory_allocated()),
                ("reserved_bytes", cuda.max_memory_reserved()),
            ):
                info[key] = max(info.get(key, 0), value)
            self.current = new
        cuda.reset_peak_memory_stats()

    @contextmanager
    def phase(self, name):
        previous = self.current
        self.switch(name)
        try:
            yield
        except BaseException:
            self.switch(previous, synchronize=False)
            raise
        else:
            self.switch(previous)

    def event(self, name, **fields):
        self.journal.write(json.dumps({"event": name, **fields}, allow_nan=False) + "\n")
        self.journal.flush()


def pilot_trainer_class():
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class OptimizerAudit(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            self.trainer.check_boundary(state.global_step + 1)
            gradients = [p.grad for p in self.trainer.model.parameters() if p.grad is not None]
            if not gradients:
                raise Inconclusive("No gradients reached the optimizer boundary.")
            torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
            self.trainer.memory.switch(f"optimizer.{state.global_step + 1}")

        def on_optimizer_step(self, args, state, control, **kwargs):
            trainer = self.trainer
            trainer.memory.switch("other")
            if trainer.accelerator.optimizer_step_was_skipped:
                raise RuntimeError("Accelerate skipped the optimizer step.")
            trainer.memory.event("optimizer_step", update=state.global_step + 1)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                measurements = {key: logs[key] for key in ("loss", "grad_norm", "learning_rate") if key in logs}
                if measurements:
                    self.trainer.memory.event("trainer_log", update=state.global_step, **measurements)

    class PilotTrainer(GRPOTrainer):
        def __init__(self, *, worker, memory, resume, **kwargs):
            self.worker, self.memory = worker, memory
            self.groups = list(resume["consumed_prompt_groups"]) if resume else []
            self.peak_prompt = 0
            self.generation_tokens = 0
            self.generation_seconds = 0.0
            self.latest_traces = None
            super().__init__(**kwargs)
            if resume:
                self._step = resume["trl_microstep"]
            if self._buffered_inputs is not None or self._last_loaded_step != -1:
                raise RuntimeError("Unexpected initialized TRL rollout state.")
            callback = OptimizerAudit()
            callback.trainer = self
            self.add_callback(callback)

        def check_boundary(self, step):
            state = checkpoint_boundary(step, self.groups)
            if self._step != state["trl_microstep"]:
                raise RuntimeError(f"Unexpected TRL microstep {self._step} at update {step}.")
            return state

        def _save_checkpoint(self, model, trial):
            state = self.check_boundary(self.state.global_step)
            with self.memory.phase(f"checkpoint.{self.state.global_step}"):
                super()._save_checkpoint(model, trial)
                path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
                write_json(path / "pilot_checkpoint.json", state)

        def _generate_single_turn(self, *args, **kwargs):
            start = time.perf_counter()
            with self.memory.phase(f"generation.{self.state.global_step + 1}"):
                ids, logprobs = super()._generate_single_turn(*args, **kwargs)
            seconds = time.perf_counter() - start
            tokens = sum(map(len, ids))
            self.generation_tokens += tokens
            self.generation_seconds += seconds
            self.memory.event("generation_turn", update=self.state.global_step + 1,
                              tokens=tokens, seconds=seconds, tokens_per_second=tokens / seconds)
            return ids, logprobs

        def _tokenize_prompts(self, prompts):
            result = super()._tokenize_prompts(prompts)
            longest = max(map(len, result[0]))
            self.peak_prompt = max(self.peak_prompt, longest)
            if longest + COMPLETION_LIMIT > CONTEXT_LIMIT:
                raise Inconclusive(f"Prompt {longest} plus completion budget exceeds vLLM context.")
            return result

        def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
            result = super()._tool_call_loop(
                prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields
            )
            masks, messages, ids = result[:3]
            traces, errors = [], []
            for i, (mask, tokens, completion, env, prompt) in enumerate(
                zip(masks, ids, messages, self.environments, prompt_ids, strict=True)
            ):
                trace = {
                    "group": env.group, "rollout": i, "board_seed": env.board_seed,
                    "prompt_tokens": len(prompt), "completion_tokens_with_feedback": len(tokens),
                    "assistant_tokens": sum(mask), "empty": env.empty, "filled": env.filled, "solved": env.solved,
                }
                try:
                    mask_unexecuted_turn(
                        mask, tokens, completion, env, self._tokenizer, prompt_length=len(prompt),
                        max_completion_length=self.max_completion_length,
                        max_model_length=self.vllm_generation.llm.llm_engine.model_config.max_model_len,
                        tool_suffix_ids=self._get_tool_suffix_ids, trace=trace,
                    )
                except Inconclusive as exc:
                    trace["error"] = str(exc)
                    errors.append(str(exc))
                traces.append(trace)
                self.memory.event("rollout", update=self.state.global_step + 1, **trace)
            if errors:
                raise Inconclusive("; ".join(errors))
            self.latest_traces = traces
            return result

        def _generate_and_score_completions(self, inputs):
            group = inputs[0]["pilot_group"]
            if len(inputs) != GENERATIONS or any(row["pilot_group"] != group for row in inputs):
                raise RuntimeError("Expected exactly one complete group of 16.")
            if group in self.groups or len(self.groups) // GROUPS_PER_UPDATE != self.state.global_step:
                raise RuntimeError(f"Unexpected rollout group {group} at update {self.state.global_step + 1}.")
            self.latest_traces = None
            batch = super()._generate_and_score_completions(inputs)
            if (
                self.worker.poll() is not None or self.latest_traces is None
                or len(self.environments) != GENERATIONS
                or len({env.board for env in self.environments}) != GENERATIONS
                or any(env.worker_error for env in self.environments)
            ):
                raise Inconclusive("Invalid or incomplete independent TextArena rollout group.")
            for reward in (reward_solved, reward_progress):
                actual = list(self._logs["rewards"][reward.__name__])[-GENERATIONS:]
                expected = reward(self.environments)
                if len(actual) != GENERATIONS or any(
                    not math.isfinite(a) or not math.isclose(a, e, abs_tol=1e-7)
                    for a, e in zip(actual, expected, strict=True)
                ):
                    raise Inconclusive(f"Invalid {reward.__name__} scores.")
            mask = (batch["completion_mask"] * batch["tool_mask"]).bool()
            advantages = batch["advantages"]
            ratios = batch["importance_sampling_ratio"]
            if not torch.isfinite(advantages).all() or not torch.isfinite(ratios).all():
                raise Inconclusive("Nonfinite advantages or importance-sampling ratios.")
            if not (mask & advantages.ne(0).unsqueeze(1)).any():
                raise Inconclusive("Generation group has no active token with nonzero advantage.")
            if mask.sum().item() != batch["num_items_in_batch"].item():
                raise Inconclusive("Audited token count does not match native DAPO denominator.")
            self.groups.append(group)
            self.memory.event("generation_batch", update=self.state.global_step + 1,
                              group=group, rollouts=GENERATIONS, active_tokens=mask.sum(1).tolist(),
                              advantages=advantages.tolist(), solved=reward_solved(self.environments),
                              progress=reward_progress(self.environments))
            return batch

        def compute_loss(self, *args, **kwargs):
            loss = super().compute_loss(*args, **kwargs)
            if not torch.isfinite(loss):
                raise Inconclusive("Nonfinite GRPO loss before backward.")
            return loss

    return PilotTrainer


def run_pilot(output, settings, resume_path, resume, torch, gpu_id):
    from datasets import Dataset
    from trl import GRPOConfig
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    config = GRPOConfig(output_dir=str(output), **settings)
    if config.steps_per_generation != GENERATIONS or config.world_size != 1:
        raise RuntimeError("Expected one rank and 16 accumulation slices per generation batch.")
    data = Dataset.from_list([
        {"pilot_group": group, "prompt": [{"role": "user", "content": PROMPT}]}
        for group in range(UPDATES * GROUPS_PER_UPDATE)
    ])
    trainer = None
    status = "failed"
    started = time.perf_counter()
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as journal:
        memory = Memory(torch, journal, gpu_id)
        try:
            with memory.watch(), start_worker() as worker:
                game_ids = count()
                with memory.phase("initialization"):
                    trainer = pilot_trainer_class()(
                        model=str(MODEL), args=config, train_dataset=data,
                        reward_funcs=[reward_solved, reward_progress],
                        environment_factory=lambda: PilotSudoku(worker, next(game_ids)),
                        worker=worker, memory=memory, resume=resume,
                    )
                if {p.dtype for p in trainer.model.parameters() if p.requires_grad} != {torch.float32}:
                    raise RuntimeError("Expected FP32 trainable parameters.")
                generation = trainer.vllm_generation
                cache = generation.llm.llm_engine.vllm_config.cache_config
                memory.event("kv_cache", tokens=cache.kv_cache_size_tokens, blocks=cache.num_gpu_blocks,
                             block_size=cache.block_size, max_concurrency=cache.kv_cache_max_concurrency)
                if not cache.kv_cache_size_tokens:
                    raise RuntimeError("vLLM did not report a usable KV cache capacity.")
                if generation.llm.llm_engine.model_config.max_model_len != CONTEXT_LIMIT:
                    raise RuntimeError("vLLM did not configure the requested context length.")
                backward, synchronize_weights = trainer.accelerator.backward, generation.sync_weights

                def measured_backward(*args, **kwargs):
                    with memory.phase(f"backward.{trainer.state.global_step + 1}"):
                        return backward(*args, **kwargs)

                def measured_sync():
                    with memory.phase(f"sync.{trainer.state.global_step + 1}"):
                        synchronize_weights()

                with patch.object(trainer.accelerator, "backward", side_effect=measured_backward), patch.object(
                    generation, "sync_weights", side_effect=measured_sync
                ):
                    trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
                if trainer.state.global_step != UPDATES:
                    raise RuntimeError("Trainer did not reach the two-update target.")
                trainer.check_boundary(UPDATES)
                with memory.phase("final_sync"), torch.no_grad():
                    synchronize_weights()
            if not any("nvidia_smi_mib" in values for values in memory.peaks.values()):
                raise RuntimeError("NVIDIA-SMI produced no memory samples.")
            status = "complete"
        except BaseException as exc:
            memory.event("failure", type=type(exc).__name__, detail=str(exc),
                         cuda_oom=isinstance(exc, torch.cuda.OutOfMemoryError))
            raise
        finally:
            try:
                try:
                    if trainer is not None:
                        trainer.vllm_generation.llm.llm_engine.engine_core.shutdown()
                finally:
                    cleanup_dist_env_and_memory()
            except Exception as exc:
                memory.event("cleanup_failure", type=type(exc).__name__, detail=str(exc))
                if status == "complete":
                    status = "failed"
                    raise
            finally:
                arrays = list(memory.peaks.values())
                totals = {key: max((row.get(key, 0) for row in arrays), default=0) or None
                          for key in ("allocated_bytes", "reserved_bytes", "nvidia_smi_mib")}
                write_json(output / "summary.json", {
                    "status": status, "elapsed_seconds": time.perf_counter() - started,
                    "global_step": trainer.state.global_step if trainer is not None else None,
                    "prompt_groups": trainer.groups if trainer is not None else [],
                    "max_prompt_tokens": trainer.peak_prompt if trainer is not None else None,
                    "generation_tokens_per_second": (
                        trainer.generation_tokens / trainer.generation_seconds
                        if trainer is not None and trainer.generation_seconds else None
                    ),
                    "peaks": totals, "phase_peaks": memory.peaks,
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--sleep-mode", required=True, choices=("off", "on"))
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / ".venv-grpo").resolve():
        parser.error("Use .venv-grpo/bin/python.")
    if not re.fullmatch(r"grpo-pilot-[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("Choose a fresh grpo-pilot-NAME directory under runs/.")
    if (ROOT / "runs").is_symlink():
        parser.error("runs/ must be a project directory.")
    settings = pilot_settings(args.sleep_mode == "on")
    resume = validate_resume(args.resume_from, settings)
    output = ROOT / "runs" / args.run_name
    if output.exists() or output.is_symlink():
        parser.error(f"Output path already exists: {output}")

    os.environ.update(
        VLLM_WSL2_ENABLE_PIN_MEMORY="1", VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1",
        VLLM_CACHE_ROOT=str(output / "vllm-cache"), TRITON_CACHE_DIR=str(output / "triton-cache"),
        TORCHINDUCTOR_CACHE_DIR=str(output / "inductor-cache"),
    )
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("One visible BF16-capable CUDA GPU is required.")
    try:
        gpu_id = nvidia_smi_gpu_id(torch.cuda.get_device_properties(0).uuid)
        query_gpu_memory(gpu_id)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "sft_model": str(MODEL), "settings": settings, "gpu": torch.cuda.get_device_name(),
        "gpu_uuid": gpu_id, "resume_from": str(args.resume_from.resolve()) if resume else None,
        "versions": {n: metadata.version(n) for n in ("torch", "transformers", "trl", "vllm", "flashinfer-python")},
        "source_sha256": {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in (
            "grpo_memory_pilot.py", "grpo_update_smoke.py", "grpo_smoke.py", "grpo_smoke_env.py", "evaluate_local.py"
        )},
    })
    print(f"Pilot artifacts: {output}", flush=True)
    run_pilot(output, settings, args.resume_from.resolve() if resume else None, resume, torch, gpu_id)


if __name__ == "__main__":
    main()
