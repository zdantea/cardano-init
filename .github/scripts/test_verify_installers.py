#!/usr/bin/env python3
"""Offline tests for verify_installers.py's transient-failure retries.

No network, no real installs: `run` is replaced with scripted outcomes and
`missing_binaries` with a scripted sequence, so the classifier and the
retry loop are exercised exactly as the weekly gate runs them.

Run: python3 -m unittest discover -s .github/scripts -p "test_*.py"
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

_spec = importlib.util.spec_from_file_location(
    "verify_installers", Path(__file__).with_name("verify_installers.py")
)
vi = importlib.util.module_from_spec(_spec)
sys.modules["verify_installers"] = vi
_spec.loader.exec_module(vi)


def method(dep_id: str = "ghc", command: str | None = None) -> vi.Method:
    return vi.Method(
        dep_id=dep_id,
        installer="curl",
        command=command or "curl -sSfL https://example.invalid/install.sh | sh",
        binaries=("ghc",),
        target="https://example.invalid/install.sh",
        pin="",
        version_args=("--version",),
        npm_package="",
    )


class ScriptedRun:
    """Stand-in for vi.run: replays (returncode, transcript) outcomes."""

    def __init__(self, outcomes: list[tuple[int, str]]):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, _method, _command):
        self.calls += 1
        if len(self.outcomes) > 1:
            return self.outcomes.pop(0)
        return self.outcomes[0]


class ScriptedMissing:
    """Stand-in for vi.missing_binaries: replays missing-binary reports."""

    def __init__(self, reports: list[str]):
        self.reports = list(reports)

    def __call__(self, _method, _path):
        if len(self.reports) > 1:
            return self.reports.pop(0)
        return self.reports[0]


class ClassifierTests(unittest.TestCase):
    def test_transient_lines(self):
        lines = [
            # The 2026-11-30 aikup failure shape.
            "API rate limit exceeded for 203.0.113.7. (But here's the good news: "
            "Authenticated requests get a higher rate limit.)",
            "You have exceeded a secondary rate limit. Please wait a few minutes.",
            "curl: (28) Operation timed out after 30000 milliseconds with 0 bytes received",
            "curl: (6) Could not resolve host: downloads.example.org",
            "curl: (7) Failed to connect to example.org port 443: Connection refused",
            "curl: (35) SSL connect error: SSL_ERROR_SYSCALL",
            "curl: (56) Recv failure: Connection reset by peer",
            "curl: (18) transfer closed with 1234 bytes remaining to read",
            "curl: (52) Empty reply from server",
            "error: RPC failed; curl 56 Recv failure: Connection reset by peer",
            "read ECONNRESET",
            "TLS handshake failure",
            "HTTP/2 503",
            "curl: (22) The requested URL returned error: 429",
            "503 Service Unavailable",
            "gpg: keyserver receive failed: Server indicated a failure",
        ]
        for line in lines:
            with self.subTest(line=line):
                self.assertEqual(vi.classify_failure(1, line), "transient")

    def test_permanent_lines(self):
        lines = [
            "E: Unable to locate package ghc-9.6",
            'Error: No available formula with the name "ghc".',
            "curl: (22) The requested URL returned error: 404",
            "HTTP/2 404",
            # The 2026-12-07 weekly run: ghcup has no such download any more.
            '[ Error ] [GHCup-00010] Unable to find a download for Tool "ghc" '
            "version '9.6' on detected platform x86_64-linux-ubuntu-24.04",
        ]
        for line in lines:
            with self.subTest(line=line):
                self.assertEqual(vi.classify_failure(1, line), "permanent")

    def test_permanent_wins_over_network_words(self):
        # A moved script reported alongside connection noise is still a
        # moved script: retrying would only mask it.
        output = "connection reset by peer\ncurl: (22) The requested URL returned error: 404"
        self.assertEqual(vi.classify_failure(22, output), "permanent")

    def test_unknown_failures_are_not_transient(self):
        self.assertEqual(vi.classify_failure(1, "error: linking with `cc` failed"), "unknown")
        self.assertEqual(vi.classify_failure(1, ""), "unknown")

    def test_curl_exit_codes(self):
        for code in (6, 7, 18, 28, 35, 52, 56):
            with self.subTest(code=code):
                self.assertEqual(vi.classify_failure(code, ""), "transient")
        # 22 is "HTTP error page": without a status in the output it is not
        # evidence of a network failure.
        self.assertEqual(vi.classify_failure(22, ""), "unknown")


class RetryLoopTests(unittest.TestCase):
    def verify(self, run_outcomes, missing_reports, env=None, methods=None):
        scripted_run = ScriptedRun(run_outcomes)
        env = env or {}
        with (
            mock.patch.object(vi, "run", scripted_run),
            mock.patch.object(vi, "missing_binaries", ScriptedMissing(missing_reports)),
            mock.patch.object(vi, "lookup_path", return_value=""),
            mock.patch("time.sleep") as sleep,
            mock.patch.dict(os.environ, env, clear=False),
        ):
            ran: dict[str, vi.RunOutcome] = {}
            results = [vi.verify_one(m, ran, set()) for m in (methods or [method()])]
        return results, scripted_run, sleep

    def test_first_attempt_success(self):
        (result,), run, sleep = self.verify([(0, "installed ok")], [""])
        self.assertEqual(result.status, "installed")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.detail, "")
        self.assertEqual(run.calls, 1)
        sleep.assert_not_called()

    def test_success_after_transient(self):
        (result,), run, sleep = self.verify(
            [(28, "curl: (28) Operation timed out after 30000 milliseconds"), (0, "installed ok")],
            ["ghc", ""],
        )
        self.assertEqual(result.status, "installed")
        self.assertEqual(result.attempts, 2)
        self.assertIn("installed after retry", result.detail)
        self.assertEqual(run.calls, 2)
        sleep.assert_called_once_with(30)

    def test_pipeline_curl_failure_with_zero_exit_is_retried(self):
        # `curl ... | sh`: curl fails, sh exits 0 on empty input, and only
        # the transcript + the missing binary show what happened.
        (result,), run, _sleep = self.verify(
            [
                (0, "curl: (7) Failed to connect to example.org port 443: Connection refused"),
                (0, "installed ok"),
            ],
            ["ghc", ""],
        )
        self.assertEqual(result.status, "installed")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(run.calls, 2)

    def test_no_retry_on_missing_package(self):
        (result,), run, sleep = self.verify(
            [(100, "E: Unable to locate package ghc-9.6")], ["ghc"]
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.classification, "permanent")
        self.assertEqual(run.calls, 1)
        sleep.assert_not_called()

    def test_no_retry_on_404(self):
        (result,), run, sleep = self.verify(
            [(22, "curl: (22) The requested URL returned error: 404")], ["ghc"]
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.classification, "permanent")
        self.assertEqual(run.calls, 1)
        sleep.assert_not_called()

    def test_no_retry_on_missing_ghcup_download(self):
        # The 2026-12-07 weekly failure shape: a genuine recipe breakage
        # the gate must keep reporting, not retry away.
        (result,), run, _sleep = self.verify(
            [
                (
                    1,
                    '[ Error ] [GHCup-00010] Unable to find a download for Tool "ghc" '
                    "version '9.6' on detected platform x86_64-linux-ubuntu-24.04",
                )
            ],
            ["ghc"],
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.classification, "permanent")
        self.assertEqual(run.calls, 1)

    def test_exhaustion_reports_network_errors(self):
        (result,), run, sleep = self.verify(
            [(28, "curl: (28) Operation timed out after 30000 milliseconds")], ["ghc"]
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.attempts, 3)
        self.assertEqual(result.classification, "transient")
        self.assertIn("still failing on network errors after 3 attempts", result.detail)
        self.assertEqual(run.calls, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [30, 60])

    def test_attempts_env_override(self):
        (result,), run, _sleep = self.verify(
            [(28, "curl: (28) Operation timed out")],
            ["ghc"],
            env={"INSTALLER_CHECK_ATTEMPTS": "2", "INSTALLER_CHECK_BACKOFF": "5"},
        )
        self.assertEqual(result.attempts, 2)
        self.assertIn("after 2 attempts", result.detail)
        self.assertEqual(run.calls, 2)

    def test_shared_command_runs_once(self):
        command = "curl -sSfL https://sh.rustup.rs | sh"
        methods = [method("rust", command), method("rustup", command)]
        results, run, _sleep = self.verify(
            [(28, "curl: (28) Operation timed out"), (0, "installed ok")],
            ["ghc", ""],
            methods=methods,
        )
        # One shared command: retried once, then memoised for the second
        # recipe — which still reports the attempt count.
        self.assertEqual(run.calls, 2)
        self.assertEqual([r.status for r in results], ["installed", "installed"])
        self.assertEqual([r.attempts for r in results], [2, 2])
        self.assertIn("installed after retry", results[1].detail)


if __name__ == "__main__":
    unittest.main()
