"""Compare the evaluation wrapper with pinned OpenEnv source using real TextArena."""

import random
import subprocess
import sys
import unittest
from functools import partial
from types import ModuleType
from unittest.mock import patch

import evaluate_local as evaluation


def openenv_source(revision, path):
    return subprocess.check_output(
        ["git", "-C", str(evaluation.ROOT / "upstream"), "show", f"{revision}:{path}"],
        text=True,
    )


def load_module(name, revision, path):
    module = ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(openenv_source(revision, path), f"{revision}:{path}", "exec"), module.__dict__)
    return module


def load_reference():
    # Load the original game-path modules and their real core types. Package
    # initializers are skipped so the test does not need HTTP or UI dependencies.
    for name in ("openenv", "openenv.core", "openenv.core.env_server", "textarena_env", "textarena_env.server"):
        package = ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package

    revision = evaluation.ADAPTER_REVISION
    for name in ("types", "interfaces"):
        load_module(f"openenv.core.env_server.{name}", revision, f"src/openenv/core/env_server/{name}.py")
    models = load_module("textarena_env.models", revision, "envs/textarena_env/models.py")
    sys.modules["textarena_env"].TextArenaAction = models.TextArenaAction
    load_module("textarena_env.rewards", revision, "envs/textarena_env/rewards.py")
    load_module("textarena_env.server.environment", revision, "envs/textarena_env/server/environment.py")
    reference = load_module(
        "_reference_sudoku_evaluator", evaluation.UPSTREAM_REVISION, "examples/sudoku/evaluate.py"
    )
    # The adapter bootstraps Wordle corpora by default, which Sudoku never reads.
    reference.TextArenaEnvironment = partial(reference.TextArenaEnvironment, download_nltk=False)
    return reference.LocalSudoku


class EvaluationParityTest(unittest.TestCase):
    def test_reference_trace(self):
        with patch.dict(sys.modules):
            reference = load_reference()()
            direct = evaluation.LocalSudoku()
            cases = 0
            transitions = 0
            for clues, rows in evaluation.load_fixtures().items():
                for index, row in enumerate(rows):
                    with self.subTest(clues=clues, row=index):
                        puzzle, solution = row["puzzle"], row["solution"]
                        blanks = [(r, c) for r in range(9) for c in range(9) if puzzle[r][c] == 0]
                        r, c = blanks[0]
                        correct = f"[{r + 1} {c + 1} {solution[r][c]}]"
                        wrong = f"[{r + 1} {c + 1} {solution[r][c] % 9 + 1}]"
                        r, c = next((r, c) for r in range(9) for c in range(9) if puzzle[r][c])
                        given = f"[{r + 1} {c + 1} {puzzle[r][c]}]"
                        solve = [f"[{r + 1} {c + 1} {solution[r][c]}]" for r, c in blanks]
                        for actions in ([wrong, correct, given, "[0 0 1]"], solve):
                            seed = 42 + index
                            random.seed(seed)
                            expected_grid = reference.reset(puzzle, solution)
                            random.seed(seed)
                            actual_grid = direct.reset(puzzle, solution)
                            self.assertEqual(actual_grid, expected_grid)
                            self.assertEqual(direct.full, reference.full)
                            self.assertEqual(direct.board(), reference.board())
                            for move in actions:
                                expected = reference.step(move)
                                actual = direct.step(move)
                                self.assertEqual(actual, expected, move)
                                self.assertEqual(direct.full, reference.full, move)
                                self.assertEqual(direct.board(), reference.board(), move)
                                self.assertEqual(direct.render(), reference.render(), move)
                                transitions += 1
                            self.assertTrue(actual[2])
                            cases += 1
            print(f"Compared {cases} resets and {transitions} moves against the original adapter.")
