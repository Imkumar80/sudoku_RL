# Adapted from OpenEnv examples/sudoku/evaluate.py at
# 29c4287a7c555d3683243cb6734fbf546f0720c9.
# Copyright (c) 2026, Hugging Face, Inc. See LICENSE.openenv.
"""
Play Sudoku with a model on a fixed set of puzzles (from `make_puzzles.py`) and save every game.

The environment runs in-process with the puzzle set by us, so every model plays the same boards. `--hints` appends the
cells that have a single candidate to every board, like `--difficulty easy` in the TRL `grpo_sudoku` example.

```sh
uv run evaluate.py --model Qwen/Qwen3-1.7B --puzzles puzzles_c65.json --out base_c65.jsonl
```
"""

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.utils import get_json_schema


ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = "29c4287a7c555d3683243cb6734fbf546f0720c9"
ADAPTER_REVISION = "21fbb0ecb2a3e74110b59cf38a1b195decc75c88"
TEXTARENA_VERSION = "0.7.4"
BASE_MODEL = "Qwen/Qwen3-1.7B"
BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SFT_MODEL = "kumar2235/Qwen3-1.7B-Sudoku-SFT"
SFT_EXPORT = "runs/Qwen3-1.7B-Sudoku-SFT"
SEED = 42
FIXTURE_HASHES = {
    55: "454582bd70f33a3b1c0a07e13621dc6b726f2bb7b42b9e3071539137a7cd21cf",
    65: "7ddb288a5555ec4b4c6e286f04a55cd61f569a504eab05679bdfec5544f291c7",
}


PROMPT = """You are playing Sudoku. Fill every empty cell (shown as '.') of the 9x9 grid with a digit from 1 to 9 so that \
each row, each column and each 3x3 box contains every digit exactly once.

Use the tool `place` to fill one cell at a time. Rows and columns are numbered from 1 to 9. A digit that is not the \
solution of that cell is a mistake. Two mistakes in a row end the game.

"""


def place(row: int, col: int, number: int) -> str:
    """
    Place a number in an empty cell of the Sudoku grid.

    Args:
        row: Row number (1-9).
        col: Column number (1-9).
        number: Number to place (1-9).

    Returns:
        The updated grid, or the reason the move was rejected.
    """


TOOLS = [get_json_schema(place)]
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
THINK = re.compile(r"<think>(.*?)</think>", re.S)


def single_candidates(board):
    """Empty cells that only one digit can fill, as `[row col number]`."""
    hints = []
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                box = [
                    board[i][j]
                    for i in range(r - r % 3, r - r % 3 + 3)
                    for j in range(c - c % 3, c - c % 3 + 3)
                ]
                used = set(board[r]) | {board[i][c] for i in range(9)} | set(box)
                candidates = set(range(1, 10)) - used
                if len(candidates) == 1:
                    hints.append(f"[{r + 1} {c + 1} {candidates.pop()}]")
    return hints


class LocalSudoku:
    """TextArena Sudoku with the same cumulative feedback as the OpenEnv adapter."""

    def __init__(self):
        import textarena

        self.env = textarena.make("Sudoku-v0")
        self.layers = [self.env]
        self.game = self.env
        while hasattr(self.game, "env"):
            self.game = self.game.env
            self.layers.append(self.game)
        self.env.reset(num_players=1)

    def reset(self, puzzle, solution):
        for layer in self.layers:
            if hasattr(layer, "full_observations"):
                layer.full_observations = {}
        self.env.reset(num_players=1)
        self.full = self.observation()
        self.game.full_grid, self.game.game_board = solution, copy.deepcopy(puzzle)
        self.game.state.game_state["board"] = copy.deepcopy(puzzle)
        return self.render()

    def observation(self):
        player_id, messages = self.env.get_observation()
        if not isinstance(messages, str) or not messages:
            raise RuntimeError("Sudoku-v0 must return a nonempty cumulative text observation.")
        state = self.env.state
        reason = state.game_info.get(player_id, {}).get("reason") if state.done else None
        if reason:
            messages += f"\n[GAME] {reason}"
        return messages

    def step(self, move):
        done, _ = self.env.step(move)
        full = self.observation()
        feedback, self.full = full[len(self.full) :], full
        state = self.env.state
        rewards = getattr(state, "rewards", None)
        reward = 0.0
        if isinstance(rewards, dict):
            player_id = getattr(state, "current_player_id", 0)
            reward = float(rewards.get(player_id, rewards.get(0, 0.0)))
        return feedback, reward, done

    def board(self):
        return self.game.state.game_state["board"]

    def render(self):
        return self.game._get_grid_string_with_indices()


def play(model, tokenizer, env, puzzle, solution, args):
    def with_hints(text):
        hints = single_candidates(env.board()) if args.hints else []
        return text + (
            f"\n\nCells with a single candidate: {', '.join(hints[:5])}"
            if hints
            else ""
        )

    messages = [
        {"role": "user", "content": PROMPT + with_hints(env.reset(puzzle, solution))}
    ]
    empty = sum(row.count(0) for row in puzzle)
    moves, reward, done, last_reply = [], 0.0, False, None
    stop_reason = "move_limit"
    # The same budget as GRPO (max_tool_calling_iterations=40). A game ends on two mistakes in a row, not on the total.
    while not done and len(moves) < 40:
        text = tokenizer.apply_chat_template(
            messages,
            tools=TOOLS,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=args.thinking,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        sampling = (
            {"do_sample": True, "temperature": args.temperature}
            if args.temperature > 0
            else {"do_sample": False}
        )
        output = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, **sampling
        )
        reply = tokenizer.decode(
            output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        call = TOOL_CALL.search(reply)
        if call is None:
            last_reply = reply  # the model answered without calling the tool
            stop_reason = "malformed_call" if "<tool_call>" in reply else "no_call"
            break
        try:
            arguments = json.loads(call.group(1)).get("arguments", {})
            row, col, number = (int(arguments[k]) for k in ("row", "col", "number"))
        except (ValueError, KeyError, TypeError, AttributeError):
            last_reply = reply  # malformed tool call
            stop_reason = "malformed_call"
            break
        feedback, reward, done = env.step(f"[{row} {col} {number}]")
        valid = "invalid" not in feedback.lower()
        tool_result = (
            with_hints(env.render()) if valid else feedback.split("[GAME]")[-1].strip()
        )
        thinking = THINK.search(reply)
        reasoning = thinking.group(1).strip() if thinking else ""
        moves.append(
            {
                "row": row,
                "col": col,
                "number": number,
                "valid": valid,
                "reasoning": reasoning,
            }
        )
        messages += [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": reasoning,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "place",
                            "arguments": {"row": row, "col": col, "number": number},
                        },
                    }
                ],
            },
            {"role": "tool", "name": "place", "content": tool_result},
        ]
    board = env.board()
    filled = sum(
        board[r][c] == solution[r][c]
        for r in range(9)
        for c in range(9)
        if puzzle[r][c] == 0
    )
    if filled == empty:
        outcome, stop_reason = "solved", "solved"
    elif done:
        outcome = "failed"
        stop_reason = (
            "two_rejections"
            if len(moves) >= 2 and not moves[-1]["valid"] and not moves[-2]["valid"]
            else "environment_terminal"
        )
    else:
        outcome = "incomplete"
    return {
        "puzzle": puzzle,
        "moves": moves,
        "reward": reward,
        "solved": filled == empty,
        "filled": filled,
        "empty": empty,
        "mistakes": sum(not m["valid"] for m in moves),
        "last_reply": last_reply,
        "outcome": outcome,
        "stop_reason": stop_reason,
    }


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_fixtures():
    fixtures = {}
    for clues, expected in FIXTURE_HASHES.items():
        path = ROOT / "fixtures" / f"puzzles_c{clues}.json"
        if sha256(path) != expected:
            raise ValueError(f"Unexpected fixture checksum for {path.name}")
        rows = json.loads(path.read_text())
        if len(rows) != 30 or len({json.dumps(row["puzzle"]) for row in rows}) != 30:
            raise ValueError(f"{path.name} must contain 30 distinct puzzles.")
        fixtures[clues] = rows
    return fixtures


def check_environment(fixtures):
    try:
        textarena_version = metadata.version("textarena")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Missing evaluation dependency {exc.name}. See requirements-eval.txt.") from None
    if textarena_version != TEXTARENA_VERSION:
        raise RuntimeError(f"The evaluation requires TextArena {TEXTARENA_VERSION}.")

    def expect(condition, description):
        if not condition:
            raise RuntimeError(f"Environment preflight failed: {description}")

    env = LocalSudoku()
    for clues, rows in fixtures.items():
        puzzle, solution = rows[0]["puzzle"], rows[0]["solution"]
        blanks = [(r, c) for r in range(9) for c in range(9) if puzzle[r][c] == 0]
        r, c = blanks[0]
        given_r, given_c = next((i, j) for i in range(9) for j in range(9) if puzzle[i][j])
        correct = f"[{r + 1} {c + 1} {solution[r][c]}]"
        wrong = f"[{r + 1} {c + 1} {solution[r][c] % 9 + 1}]"
        given = f"[{given_r + 1} {given_c + 1} {puzzle[given_r][given_c]}]"

        env.reset(puzzle, solution)
        expect(env.board() == puzzle, "reset must install the fixed board")
        feedback, _, done = env.step(wrong)
        expect("invalid" in feedback.lower() and not done and env.board() == puzzle,
               "a wrong digit must leave the board unchanged")
        feedback, _, done = env.step(correct)
        expect("invalid" not in feedback.lower() and not done and env.board()[r][c] == solution[r][c],
               "a correct move must update the board")
        feedback, _, done = env.step(given)
        expect("invalid" in feedback.lower() and not done, "a correct move must reset the rejection streak")
        feedback, _, done = env.step(given)
        expect("invalid" in feedback.lower() and done, "two consecutive rejections must terminate the game")

        env.reset(puzzle, solution)
        expect(env.board() == puzzle, "reset after failure must restore the original board")
        for index, (r, c) in enumerate(blanks, start=1):
            feedback, reward, done = env.step(f"[{r + 1} {c + 1} {solution[r][c]}]")
            expect("invalid" not in feedback.lower() and done == (index == len(blanks)),
                   "known solution must be accepted and only the final move may terminate")
        expect(env.board() == solution and reward >= 1.0, "a solved board must receive the win reward")
        print(f"{clues}-clue environment preflight passed.", flush=True)


def summarize(games):
    count = len(games)
    solved = sum(game["solved"] for game in games)
    return {
        "puzzles": count,
        "solved": solved,
        "solve_rate": solved / count,
        "failed": sum(game["outcome"] == "failed" for game in games),
        "incomplete": sum(game["outcome"] == "incomplete" for game in games),
        "rejected_tool_calls": sum(game["mistakes"] for game in games),
        "malformed_tool_calls": sum(game["stop_reason"] == "malformed_call" for game in games),
        "average_tool_calls_per_puzzle": sum(len(game["moves"]) for game in games) / count,
        "average_accepted_moves": sum(len(game["moves"]) - game["mistakes"] for game in games) / count,
        "average_seconds_per_puzzle": sum(game["seconds"] for game in games) / count,
        "cells_filled_rate": sum(game["filled"] for game in games) / sum(game["empty"] for game in games),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_evaluation(fixtures):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Evaluation requires a visible BF16 CUDA GPU. Use the GPU-enabled WSL shell.")

    export = ROOT / SFT_EXPORT
    config = json.loads((export / "config.json").read_text())
    if config.get("model_type") != "qwen3" or config.get("dtype", config.get("torch_dtype")) != "bfloat16":
        raise ValueError("The local export must be a BF16 Qwen3 model.")
    export_hashes = {
        name: sha256(export / name)
        for name in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
                     "tokenizer_config.json", "chat_template.jinja")
    }
    profiles = {
        "base": {"id": BASE_MODEL, "path": BASE_MODEL, "revision": BASE_REVISION,
                 "thinking": False, "max_new_tokens": 256},
        "sft": {"id": SFT_MODEL, "path": SFT_EXPORT, "revision": None,
                "thinking": True, "max_new_tokens": 384, "file_sha256": export_hashes},
    }
    now = datetime.now(timezone.utc)
    run_root = ROOT / "runs"
    evaluation_root = run_root / "evaluation"
    if run_root.is_symlink() or evaluation_root.is_symlink():
        raise ValueError("Evaluation output must stay inside the project runs/evaluation directory.")
    output = evaluation_root / now.strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "incomplete",
        "started_at_utc": now.isoformat(),
        "seed": SEED,
        "fixture_seeds": list(range(42, 72)),
        "fixture_sha256": FIXTURE_HASHES,
        "upstream_revision": UPSTREAM_REVISION,
        "environment": {"backend": "direct_textarena", "reference_adapter_revision": ADAPTER_REVISION},
        "evaluator_sha256": sha256(Path(__file__)),
        "training_dataset": {"id": "openenv/sudoku-tool-calls-sft",
                             "cached_revision": "3ce21618b86f4edeb0b38373ecb9e80dfc62c54e"},
        "models": profiles,
        "generation": {"do_sample": False, "temperature": 0.0, "hints": False,
                       "move_limit": 40, "dtype": "bfloat16"},
        "python": sys.version.split()[0],
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "dependencies": dict(sorted(
            (dist.metadata["Name"], dist.version) for dist in metadata.distributions()
        )),
    }
    write_json(output / "manifest.json", manifest)
    print(f"Evaluation output: {output}", flush=True)

    summary = {}
    env = LocalSudoku()
    for label, profile in profiles.items():
        model_path = BASE_MODEL if label == "base" else str(export)
        load_args = {"revision": profile["revision"], "local_files_only": True}
        tokenizer = AutoTokenizer.from_pretrained(model_path, **load_args)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, **load_args).to("cuda")
        args = SimpleNamespace(thinking=profile["thinking"], max_new_tokens=profile["max_new_tokens"],
                               hints=False, temperature=0.0)
        for clues, rows in fixtures.items():
            set_seed(SEED)
            name = f"{label}_c{clues}"
            games = []
            with (output / f"{name}.jsonl").open("x", encoding="utf-8") as handle:
                for index, row in enumerate(rows, start=1):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    game = play(model, tokenizer, env, row["puzzle"], row["solution"], args)
                    torch.cuda.synchronize()
                    game.update(model=profile["id"], puzzle_index=index, clues=clues,
                                seconds=time.perf_counter() - started)
                    games.append(game)
                    handle.write(json.dumps(game) + "\n")
                    handle.flush()
                    print(f"{name} {index:02}/30: {game['outcome']} ({game['stop_reason']}) "
                          f"{game['filled']}/{game['empty']} cells, {game['seconds']:.1f}s", flush=True)
            summary[name] = summarize(games)
            write_json(output / "summary.json", summary)
        del model, tokenizer
        torch.cuda.empty_cache()
    manifest.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "manifest.json", manifest)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Run environment checks without loading models.")
    args = parser.parse_args()
    fixtures = load_fixtures()
    try:
        check_environment(fixtures)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    if not args.preflight:
        run_evaluation(fixtures)


if __name__ == "__main__":
    main()
