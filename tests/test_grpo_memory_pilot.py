"""CPU checks for the native TRL schedule and Trainer checkpoint format."""

import inspect
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainerState, TrainingArguments
from trl import GRPOConfig, GRPOTrainer

import grpo_memory_pilot as pilot
from grpo_smoke_env import start_worker


class PilotTests(unittest.TestCase):
    def test_installed_sampler_and_rollout_buffer_schedule(self):
        def run(first_microstep):
            config = GRPOConfig(
                output_dir=output, **{**pilot.pilot_settings(False), "use_cpu": True, "bf16": False}
            )
            rows = [{"pilot_group": i} for i in range(8)]
            seen = []

            def generate(inputs):
                self.assertEqual(len(inputs), 16)
                self.assertEqual(len({row["pilot_group"] for row in inputs}), 1)
                seen.append(inputs[0]["pilot_group"])
                return {"prompt_ids": torch.ones((16, 2), dtype=torch.long)}

            harness = SimpleNamespace(
                args=config, model=SimpleNamespace(training=True), num_generations=16,
                shuffle_dataset=True, num_iterations=1, _step=first_microstep, _buffered_inputs=None,
                _generate_and_score_completions=generate, train_dataset=rows,
            )
            self.assertEqual(config.steps_per_generation, 16)
            loader = DataLoader(rows, batch_size=16, sampler=GRPOTrainer._get_train_sampler(harness),
                                collate_fn=list)
            self.assertEqual(len(loader), 128)
            if first_microstep:
                loader = Trainer.get_resumed_dataloader(harness, loader, first_microstep)
            prepare = inspect.unwrap(GRPOTrainer._prepare_inputs)
            for batch in loader:
                self.assertEqual(prepare(harness, batch)["prompt_ids"].shape, (1, 2))
                harness._step += 1
                if harness._step % 64 == 0:
                    self.assertEqual(len(seen), (harness._step - first_microstep) // 16)
            return seen

        with TemporaryDirectory() as output:
            uninterrupted = run(0)
            self.assertEqual(sorted(uninterrupted), list(range(8)))
            self.assertEqual(run(64), uninterrupted[4:])

    def test_native_checkpoint_round_trip_without_training(self):
        def make_trainer(output):
            config = GPT2Config(n_embd=8, n_layer=1, n_head=1, vocab_size=16, n_positions=16,
                                bos_token_id=0, eos_token_id=1, tie_word_embeddings=False)
            args = TrainingArguments(
                output_dir=str(output), use_cpu=True, report_to="none", max_steps=2,
                optim="adamw_torch", lr_scheduler_type="constant", save_strategy="steps",
                save_steps=1, push_to_hub=False, save_only_model=False,
            )
            return Trainer(model=GPT2LMHeadModel(config), args=args)

        with TemporaryDirectory() as tmp, patch.object(pilot, "ROOT", Path(tmp)):
            run = Path(tmp) / "runs" / "grpo-pilot-test"
            run.mkdir(parents=True)
            settings = pilot.pilot_settings(False)
            pilot.write_json(run / "manifest.json", {"settings": settings, "sft_model": str(pilot.MODEL)})
            original = make_trainer(run)
            original.create_optimizer_and_scheduler(num_training_steps=2)
            original.state.global_step = 1
            original.current_flos = 0
            param = next(original.model.parameters())
            original.optimizer.state[param] = {
                "step": torch.tensor(1.), "exp_avg": torch.full_like(param, 0.125),
                "exp_avg_sq": torch.full_like(param, 0.5),
            }
            scheduler = original.lr_scheduler.state_dict()
            original.lr_scheduler.load_state_dict({**scheduler, "last_epoch": 1})
            original._save_checkpoint(original.model, trial=None)
            checkpoint = run / "checkpoint-1"
            boundary = pilot.checkpoint_boundary(1, [2, 0, 3, 1])
            pilot.write_json(checkpoint / "pilot_checkpoint.json", boundary)
            target_rng = random.random(), torch.rand(3)

            resumed = make_trainer(run.parent / "grpo-pilot-new")
            resumed.create_optimizer_and_scheduler(num_training_steps=2)
            resumed._load_from_checkpoint(str(checkpoint))
            resumed._load_optimizer_and_scheduler(str(checkpoint))
            resumed._load_rng_state(str(checkpoint))
            resumed.state = TrainerState.load_from_json(str(checkpoint / "trainer_state.json"))
            restored_param = next(resumed.model.parameters())
            for actual, expected in zip(resumed.model.parameters(), original.model.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            state = resumed.optimizer.state[restored_param]
            torch.testing.assert_close(state["exp_avg"], original.optimizer.state[param]["exp_avg"], rtol=0, atol=0)
            torch.testing.assert_close(state["exp_avg_sq"], original.optimizer.state[param]["exp_avg_sq"], rtol=0, atol=0)
            self.assertEqual(state["step"].item(), 1)
            self.assertEqual(resumed.lr_scheduler.last_epoch, 1)
            self.assertEqual(resumed.state.global_step, 1)
            self.assertEqual(random.random(), target_rng[0])
            torch.testing.assert_close(torch.rand(3), target_rng[1], rtol=0, atol=0)
            self.assertEqual(pilot.validate_resume(checkpoint, settings), boundary)
            with self.assertRaisesRegex(ValueError, "match this pilot condition"):
                pilot.validate_resume(checkpoint, pilot.pilot_settings(True))

    def test_textarena_seed_survives_worker_restart(self):
        with start_worker() as worker:
            game = pilot.PilotSudoku(worker, 1)
            expected = game.reset(pilot_group=4)
            self.assertNotEqual(game.reset(pilot_group=5), expected)
            self.assertEqual(game.reset(pilot_group=4), expected)
        with start_worker() as worker:
            self.assertEqual(pilot.PilotSudoku(worker, 1).reset(pilot_group=4), expected)
