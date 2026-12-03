"""Test NVIDIA-SMI discovery and monitoring without CUDA or a GPU pilot."""

import io
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import grpo_memory_pilot as pilot


UUID_BODY = "277b391f-1032-e23d-799e-b645cf6f6672"
GPU_ID = f"GPU-{UUID_BODY}"
QUERY = ["nvidia-smi", "--id", GPU_ID, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


class MemorySamplerTests(unittest.TestCase):
    def memory(self):
        cuda = SimpleNamespace(
            reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
            max_memory_allocated=lambda: 12, max_memory_reserved=lambda: 34,
        )
        return pilot.Memory(SimpleNamespace(cuda=cuda), io.StringIO(), GPU_ID)

    def launch_test_process(self, program):
        return subprocess.Popen(
            [sys.executable, "-B", "-u", "-c", program],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    def test_normalizes_cuda_uuid_and_preserves_nvidia_smi_prefix(self):
        for value in (UUID(UUID_BODY), UUID_BODY, f" {GPU_ID} ", GPU_ID.upper()):
            with self.subTest(value=value):
                self.assertEqual(pilot.nvidia_smi_gpu_id(value), GPU_ID)
        with self.assertRaisesRegex(ValueError, "CUDA GPU by UUID"):
            pilot.nvidia_smi_gpu_id("0")

        with patch.object(pilot.subprocess, "run", return_value=SimpleNamespace(stdout="1762\n")) as run:
            self.assertEqual(pilot.query_gpu_memory(pilot.nvidia_smi_gpu_id(UUID_BODY)), 1762)
            run.assert_called_once_with(QUERY, check=True, capture_output=True, text=True, timeout=10)

    def test_query_failure_reports_device_status_and_diagnostic(self):
        error = subprocess.CalledProcessError(6, QUERY, output="", stderr="Invalid device argument")
        with patch.object(pilot.subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, f"{GPU_ID}.*status 6.*Invalid device argument"):
                pilot.query_gpu_memory(GPU_ID)
        with patch.object(pilot.subprocess, "run", return_value=SimpleNamespace(stdout="N/A\n")):
            with self.assertRaisesRegex(RuntimeError, "did not report numeric memory"):
                pilot.query_gpu_memory(GPU_ID)

    def test_sampler_uses_same_uuid_and_collects_peaks(self):
        memory = self.memory()
        worker = self.launch_test_process("import time; print('1762'); time.sleep(60)")
        with patch.object(pilot.subprocess, "Popen", return_value=worker) as popen:
            with memory.watch():
                self.assertEqual(memory.peaks["setup"]["nvidia_smi_mib"], 1762)
            popen.assert_called_once_with(
                [*QUERY, "--loop-ms=100"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
        self.assertIsNotNone(worker.poll())
        self.assertEqual(memory.peaks["setup"]["reserved_bytes"], 34)

    def test_sampler_reaps_failed_query_before_entering_body(self):
        memory = self.memory()
        worker = self.launch_test_process("import sys; print('Invalid device argument'); sys.exit(6)")
        with patch.object(pilot.subprocess, "Popen", return_value=worker):
            with self.assertRaisesRegex(RuntimeError, f"{GPU_ID}.*Invalid device argument"):
                with memory.watch():
                    self.fail("Failed sampler allowed the pilot body to start.")
        # Cleanup may terminate the process just before its intended exit.
        self.assertIn(worker.returncode, (6, -15))

    def test_sampler_detects_exit_after_first_sample(self):
        memory = self.memory()
        worker = self.launch_test_process("import time; print('1762'); time.sleep(60)")
        with patch.object(pilot.subprocess, "Popen", return_value=worker):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA-SMI sampler failed"):
                with memory.watch():
                    worker.terminate()
                    worker.wait(timeout=5)
                    memory.switch("generation.1")
        self.assertIsNotNone(worker.poll())
