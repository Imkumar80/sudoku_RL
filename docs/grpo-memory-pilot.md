# Two-update Sudoku GRPO memory pilot

The pilot starts from the final local Qwen3-1.7B SFT export. The trainer and
vLLM run in the existing GRPO environment. TextArena 0.7.4 runs on the CPU
in the existing evaluation environment. The upstream reference is OpenEnv
commit 29c4287a7c555d3683243cb6734fbf546f0720c9.

## Configuration

| Setting | Pilot |
|---|---|
| Updates | 2 total, 4 groups of 16 rollouts per update |
| Training batch | Microbatch 1, accumulation 64, one iteration per rollout |
| Environment | Fresh 55-clue-setting boards, upstream instruction and solve and progress rewards |
| Optimizer | Fused AdamW, constant LR 1e-6, zero warmup and weight decay |
| Training | FP32 weights, BF16 compute, activation checkpointing, DAPO, beta 0 |
| Generation | Thinking enabled, temperature 1.0, 16,384 completion tokens, 40 tool execution rounds, truncated completions masked |
| vLLM | Colocated, TP 1, 0.25 memory fraction, 18,432-token context, token_truncate correction |
| Outputs | Full local checkpoint after each update, both retained. Evaluation, external logging, and uploads disabled |

The vLLM context leaves 2,048 tokens for the rendered prompt and tool schema.
The pilot checks that budget on each batch. It sets the WSL2 pinned-memory
workaround and disables the FlashInfer sampler as in the one-update smoke test.

Installed TRL computes steps_per_generation as generation_batch_size divided
by the global microbatch size. Here that is 16 divided by 1. RepeatSampler
supplies a complete group of 16, and the rollout buffer serves one slice per
microstep. A new group is generated every 16 microsteps. Trainer updates
after 64 microsteps. Runtime assertions check group IDs, rollout count, and
TRL counters at each optimizer and checkpoint boundary.

Upstream generates all 64 rollouts at once and divides their total DAPO
token loss by the active-token count over the full batch. In this pilot,
installed TRL gives a group with N active tokens a denominator of
N × (64 / 16) = 4N. The resulting update weights the four group token means
equally. Upstream weights each group according to its share of active tokens.
The objectives agree when the four groups have equal active-token counts.
The pilot keeps all 64 games and the original within-group reward normalization.

## Sleep mode and telemetry

Sleep off retains the colocated vLLM allocation during backward and optimizer
updates. Sleep on calls vLLM level-2 sleep after each generation call. That
mode discards inference weights and KV cache. The next call reloads trainer
weights and wakes the KV cache, including on post-tool rounds within the same
optimizer step. These reloads affect wall time. The sleep allocator, reloads,
and shutdown remain unverified on this WSL2 stack.

The event log records actual KV-cache capacity, prompt lengths, completion
lengths with tool feedback, assistant token counts, active token counts, both
rewards, and advantages. Generation throughput counts emitted tokens before
the cumulative rollout clips them and includes sync and sleep overhead within
the timed generation call. Sync has a separate memory phase. Each phase records
absolute PyTorch allocated and reserved peaks plus device-wide NVIDIA-SMI
memory sampled every 100 ms. A short phase can have no NVIDIA-SMI sample, and
a sampled peak can miss a short spike. CUDA synchronization at phase boundaries
adds timing overhead. Failure and CUDA OOM events are logged without retry.

The rollout audit matches ordered actions and retained feedback to worker
receipts. It masks trailing unexecuted assistant turns and verifies omitted
tool feedback against TRL's token budget. A receipt mismatch, worker failure,
nonfinite reward, advantage, sampling ratio or loss, or a group without an
active token with nonzero advantage stops the pilot. Completion requires both
optimizer updates and a final weight sync.

## Checkpoints and resume

Trainer saves FP32 model weights, optimizer moments, scheduler, global step,
RNG state, and training arguments. The pilot adds a boundary file that records
consumed dataset group IDs and the TRL microstep. The run manifest gives the
configuration, dependency versions, and source hashes. Checkpoints are written
at optimizer boundaries. Only a checkpoint with the boundary file can resume.

Resume checkpoint-1 into a fresh run directory with the same sleep condition.
Trainer restores its state and skips consumed dataloader batches. The pilot
restores the TRL microstep and consumed group IDs. Board seeds are deterministic
by dataset group and rollout slot, so a restarted CPU worker recreates the
same boards. TRL starts a fresh vLLM engine and syncs the restored trainer
weights before its first resumed generation. The engine's old sampling RNG and
KV cache are not restored, so resumed generation need not be bitwise identical.
In-progress games are not checkpointed. An interruption mid-update means
regenerating that update from the last completed boundary.

Budget approximately 19.2 GiB per checkpoint for 1.72B FP32 weights and two
FP32 AdamW moment buffers. Allow about 40 GiB per condition or 80 GiB for
both, plus compile caches and logs. A resumed second update adds another
checkpoint in its own run directory.

## Launch after approval

Run from the project root in a GPU-enabled WSL shell. The script sets the
required WSL2 environment flags. Run the two conditions separately.

    .venv-grpo/bin/python -B grpo_memory_pilot.py --sleep-mode off --run-name grpo-pilot-awake
    .venv-grpo/bin/python -B grpo_memory_pilot.py --sleep-mode on --run-name grpo-pilot-sleep

To resume an interrupted awake run from its first completed update:

    .venv-grpo/bin/python -B grpo_memory_pilot.py --sleep-mode off --run-name grpo-pilot-awake-resume --resume-from runs/grpo-pilot-awake/checkpoint-1

The CPU checks exercise the installed sampler, rollout buffer and resume skip,
native checkpoint save and restore with a tiny model and synthetic AdamW
state, and board seeding across worker restarts. They do not initialize vLLM
or run backward or optimizer updates. Each GPU condition needs to complete
both updates before drawing a memory feasibility conclusion.
