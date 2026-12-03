"""CPU TextArena worker and tool bridge for the isolated GRPO smoke test."""

import json
import os
import random
import select
import subprocess
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESPONSE_TIMEOUT_SECONDS = 30


def _read_response(stream):
    deadline = time.monotonic() + RESPONSE_TIMEOUT_SECONDS
    data = bytearray()
    fd = stream.fileno()
    while not data.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError("Timed out waiting for TextArena worker's response.")
        chunk = os.read(fd, 4096)
        if not chunk:
            raise RuntimeError("TextArena worker closed its response stream.")
        data.extend(chunk)
        if len(data) > 65536 or data.count(b"\n") > 1:
            raise RuntimeError("Invalid TextArena response framing.")
    return json.loads(data)


def serve():
    # Keep package and game diagnostics off the JSON protocol stream.
    with redirect_stdout(sys.stderr):
        from evaluate_local import LocalSudoku

    games = {}
    random.seed(42)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            game_id, operation = request["game"], request["op"]
            with redirect_stdout(sys.stderr):
                if operation == "reset":
                    if game_id not in games:
                        games[game_id] = LocalSudoku()
                    game = games[game_id]
                    game.game.clues = 55
                    for layer in game.layers:
                        if hasattr(layer, "full_observations"):
                            layer.full_observations = {}
                    if "seed" in request:
                        random.seed(request["seed"])
                    game.env.reset(num_players=1)
                    game.full = game.observation()
                    board = game.full.split("Game Board:\n")[-1]
                    if "Game Board:\n" not in game.full or not board.count("."):
                        raise RuntimeError("Unexpected Sudoku reset observation.")
                    result = {"board": board}
                elif operation == "step":
                    feedback, reward, done = games[game_id].step(request["move"])
                    result = {"feedback": feedback, "reward": reward, "done": done}
                else:
                    raise ValueError(f"Unknown worker operation: {operation}")
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
            return 1
        print(json.dumps(result), flush=True)
    return 0


@contextmanager
def start_worker():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), "-B", "-u", str(Path(__file__).resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as process:
        try:
            yield process
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class SudokuToolBridge:
    """One independent Sudoku episode in the CPU worker."""

    def __init__(self, process, game_id):
        self._process = process
        self._game_id = game_id
        self.worker_error = None

    def _request(self, operation, **kwargs):
        try:
            if self._process.poll() is not None:
                raise RuntimeError("TextArena worker is no longer running.")
            request = {"op": operation, "game": self._game_id, **kwargs}
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            result = _read_response(self._process.stdout)
            if not isinstance(result, dict) or "error" in result:
                raise RuntimeError(f"Invalid TextArena response: {result!r}")
            if operation == "reset":
                if not isinstance(result.get("board"), str) or not result["board"].count("."):
                    raise RuntimeError("Invalid TextArena reset response.")
            elif (
                not isinstance(result.get("feedback"), str)
                or type(result.get("done")) is not bool
                or type(result.get("reward")) not in (float, int)
            ):
                raise RuntimeError("Invalid TextArena step response.")
            return result
        except (OSError, RuntimeError, ValueError) as exc:
            self.worker_error = f"{type(exc).__name__}: {exc}"
            # Kill immediately so a late response cannot be read by another game.
            if self._process.poll() is None:
                self._process.kill()
            raise RuntimeError(self.worker_error) from exc

    def reset(self, **kwargs) -> str:
        seed = {"seed": kwargs["board_seed"]} if "board_seed" in kwargs else {}
        self.board = self._request("reset", **seed)["board"]
        self.empty = self.board.count(".")
        self.filled = 0
        self.solved = self.done = False
        self.calls = []
        return self.board

    def place(self, row: int, col: int, number: int) -> str:
        """Place a number in an empty cell of the Sudoku grid.

        Args:
            row: Row number (1-9).
            col: Column number (1-9).
            number: Number to place (1-9).

        Returns:
            The updated grid, or the reason the move was rejected.
        """
        if self.done:
            raise ValueError("Game over.")
        move = f"[{row} {col} {number}]"
        result = self._request("step", move=move)
        feedback = result["feedback"]
        self.done = result["done"]
        rejected = "invalid" in feedback.lower()
        if rejected:
            response = feedback.split("[GAME]")[-1].strip()
        else:
            self.filled += 1
            self.solved = self.done and result["reward"] >= 1.0
            response = feedback.split("Board state: \n")[-1]
        self.calls.append({"move": move, "rejected": rejected, "feedback": response})
        return response


if __name__ == "__main__":
    raise SystemExit(serve())
