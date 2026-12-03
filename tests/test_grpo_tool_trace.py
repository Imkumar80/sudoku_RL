"""CPU tests for the isolated GRPO smoke test's tool trace audit."""

import json
import re
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from transformers import AutoTokenizer
from trl.chat_template_utils import get_training_chat_template, is_chat_template_prefix_preserving
from trl.trainer.grpo_trainer import GRPOTrainer

from grpo_smoke_env import SudokuToolBridge, start_worker
from grpo_update_smoke import Inconclusive, MODEL, mask_unexecuted_turn


def assistant_call(row, col, number):
    return {"role": "assistant", "tool_calls": [{
        "type": "function",
        "function": {"name": "place", "arguments": {"row": row, "col": col, "number": number}},
    }]}


class ToolTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        cls.chat_template = (
            None if is_chat_template_prefix_preserving(cls.tokenizer)
            else get_training_chat_template(cls.tokenizer)
        )

    def harness(self, game):
        harness = SimpleNamespace(
            _is_vlm=False,
            _tokenizer=self.tokenizer,
            processing_class=self.tokenizer,
            chat_template=self.chat_template,
            chat_template_kwargs={"enable_thinking": True},
            use_vllm=False,
            model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)),
            max_tool_calling_iterations=2,
            max_completion_length=512,
            _sync_tool_dicts=[{"place": getattr(game, "place", None)}],
            _async_tool_dicts=[{}],
            environment_factories=None,
            tools=[],
        )
        harness._get_tool_suffix_ids = MethodType(GRPOTrainer._get_tool_suffix_ids, harness)
        return harness

    def call_tokens(self, message):
        function = message["tool_calls"][0]["function"]
        return self.tokenizer.encode(
            f"<tool_call>{json.dumps(function)}</tool_call>", add_special_tokens=False
        )

    def audit(self, mask, ids, messages, game, harness, limit=512):
        trace = {}
        masked = mask_unexecuted_turn(
            mask, ids, messages, game, self.tokenizer, prompt_length=100,
            max_completion_length=limit, max_model_length=4096,
            tool_suffix_ids=harness._get_tool_suffix_ids, trace=trace,
        )
        return masked, trace

    def test_native_trl_discards_oversized_feedback_after_dispatch(self):
        with start_worker() as worker:
            game = SudokuToolBridge(worker, 0)
            board = [
                [int(cell) if cell != "." else 0 for cell in re.findall(r"[1-9.]", line[2:])]
                for line in game.reset().splitlines() if line.startswith("R")
            ]
            self.assertEqual((len(board), len(board[0])), (9, 9))
            singles = []
            for r, row in enumerate(board):
                for c, cell in enumerate(row):
                    used = set(row) | {line[c] for line in board} | {
                        board[i][j] for i in range(r // 3 * 3, r // 3 * 3 + 3)
                        for j in range(c // 3 * 3, c // 3 * 3 + 3)
                    }
                    candidates = set(range(1, 10)) - used
                    if cell == 0 and len(candidates) == 1:
                        singles.append((r + 1, c + 1, candidates.pop()))
            self.assertGreaterEqual(len(singles), 2)
            first = assistant_call(*singles[0])
            second = assistant_call(*singles[1])
            harness = self.harness(game)
            # The first grid fits, then the second real grid exceeds the budget.
            generated = iter([([self.call_tokens(second)], None)])
            harness._generate_single_turn = lambda *args, **kwargs: next(generated)
            p = [self.tokenizer.eos_token_id] * 100
            starter = self.call_tokens(first)
            with patch("trl.trainer.grpo_trainer.parse_response", return_value=second):
                masks, messages, ids, _, attempted, failures, _ = GRPOTrainer._tool_call_loop(
                    harness, [[{"role": "user", "content": "Sudoku"}]], [p], [starter], [[first]],
                    logprobs=None, images=None, multimodal_fields={},
                )
            self.assertEqual((attempted, failures, game.filled), (2, 0, 2))
            self.assertEqual([message["role"] for message in messages[0]], ["assistant", "tool", "assistant"])
            self.assertEqual(messages[0][-1], second)
            masked, trace = self.audit(masks[0], ids[0], messages[0], game, harness)
            self.assertEqual(masked, 0)
            self.assertEqual(trace["executed_feedback_omitted_by_budget"], [2])
            self.assertGreater(trace["feedback_budget"]["completion_with_feedback"], 512)
            with self.assertRaisesRegex(Inconclusive, "missing even though it fits"):
                self.audit(masks[0], ids[0], messages[0], game, harness, limit=2048)

    def test_native_trl_final_call_beyond_execution_limit_is_masked(self):
        with start_worker() as worker:
            game = SudokuToolBridge(worker, 0)
            game.reset()
            harness = self.harness(game)
            first = assistant_call(0, 1, 1)
            second = assistant_call(0, 1, 2)
            extra = assistant_call(1, 1, 10)
            tail = self.call_tokens(extra)
            generated = iter([([self.call_tokens(second)], None), ([tail], None)])
            harness._generate_single_turn = lambda *args, **kwargs: next(generated)
            p = [self.tokenizer.eos_token_id] * 100
            with patch("trl.trainer.grpo_trainer.parse_response", side_effect=[second, extra]):
                masks, messages, ids, _, attempted, failures, _ = GRPOTrainer._tool_call_loop(
                    harness, [[{"role": "user", "content": "Sudoku"}]], [p], [self.call_tokens(first)],
                    [[first]], logprobs=None, images=None, multimodal_fields={},
                )
            self.assertEqual((attempted, failures, game.filled), (2, 0, 0))
            self.assertTrue(all(call["rejected"] for call in game.calls))
            self.assertTrue(game.done)
            self.assertEqual(messages[0][-1], extra)
            masked, trace = self.audit(masks[0], ids[0], messages[0], game, harness)
            self.assertEqual(masked, len(tail))
            self.assertEqual(masks[0][-len(tail):], [0] * len(tail))
            self.assertEqual(trace["unexecuted_trailing_calls"][0]["arguments"]["number"], 10)
            self.assertEqual([row["order"] for row in trace["worker_receipts"]], [1, 2])

    def test_argument_normalization_and_strict_feedback(self):
        call = assistant_call("01", 2, 3)
        call["tool_calls"][0]["function"]["arguments"] = '{"number":3,"col":2,"row":"01"}'
        response = {"role": "tool", "name": "place", "content": "updated grid"}
        game = SimpleNamespace(worker_error=None, calls=[{"move": "[01 2 3]", "feedback": "updated grid"}])
        tokens = self.call_tokens(call)
        args = [1] * len(tokens) + [0], tokens + [1], [call, response], game, self.harness(game)
        self.assertEqual(self.audit(*args)[1]["trl_calls"][0]["arguments"], {"row": 1, "col": 2, "number": 3})
        response["content"] = "different grid"
        with self.assertRaisesRegex(Inconclusive, "differs from the worker"):
            self.audit(*args)
        response["content"] = "updated grid"
        game.calls[0]["move"] = "[01 2 4]"
        with self.assertRaisesRegex(Inconclusive, "differs from the parsed call"):
            self.audit(*args)
