#!/usr/bin/env python3
"""
Test suite for health_check.py retry behavior.

Includes a mock HTTP server that can simulate transient failures
(5xx errors, connection drops) and stable client errors (4xx).

Run:
    python3 test_retry.py
"""

import http.server
import json
import os
import socket
import sys
import threading
import time
import unittest
from io import StringIO
from unittest.mock import patch

# Ensure the tools directory is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import health_check


# ---------------------------------------------------------------------------
# MOCK HTTP SERVER
# ---------------------------------------------------------------------------

class _FailureCountingHandler(http.server.BaseHTTPRequestHandler):
    """
    A handler that fails N times before succeeding.

    URL patterns:
      /fail-then-succeed?n=2  → 503 for the first 2 requests, then 200
      /always-500             → always returns 500
      /always-404             → always returns 404 (should NOT be retried)
      /timeout                → delays response for 10s (triggers timeout)
      /healthy                → always returns 200
    """

    # Class-level counter (shared across handler instances in same process)
    _request_counts: dict = {}

    def log_message(self, format, *args):
        pass  # suppress server logs during tests

    def do_GET(self):
        path = self.path.split("?")[0]
        _FailureCountingHandler._request_counts.setdefault(path, 0)
        _FailureCountingHandler._request_counts[path] += 1
        count = _FailureCountingHandler._request_counts[path]

        if path == "/fail-then-succeed":
            # Extract n from query string
            n = 2
            if "?" in self.path:
                for param in self.path.split("?")[1].split("&"):
                    if param.startswith("n="):
                        n = int(param.split("=")[1])

            if count <= n:
                self.send_response(503)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"Service temporarily unavailable")
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        elif path == "/always-500":
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"Internal Server Error")

        elif path == "/always-404":
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"Not Found")

        elif path == "/timeout":
            time.sleep(10)
            self.send_response(200)
            self.end_headers()

        elif path == "/healthy":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"healthy"}')

        else:
            self.send_response(404)
            self.end_headers()

    @classmethod
    def reset_counts(cls):
        cls._request_counts.clear()


def _start_mock_server(port: int) -> http.server.HTTPServer:
    """Start a mock HTTP server on the given port in a background thread."""
    _FailureCountingHandler.reset_counts()
    server = http.server.HTTPServer(("127.0.0.1", port), _FailureCountingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


# ---------------------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------------------

MOCK_PORT = 18923  # use a high port unlikely to conflict


class TestRetryLogic(unittest.TestCase):
    """Unit tests for the retry_check function."""

    def test_no_retry_on_success(self):
        """First attempt succeeds → no retries, 1 attempt recorded."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            return ("OK", "HTTP 200", 200)

        result, attempts = health_check.retry_check(fn, retries=3, backoff_secs=0.01)
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(call_count[0], 1)

    def test_no_retry_on_4xx(self):
        """HTTP 4xx → no retry even with retries available."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            return ("WARNING", "HTTP 404: Not Found", 404)

        result, attempts = health_check.retry_check(fn, retries=3, backoff_secs=0.01)
        self.assertEqual(result[0], "WARNING")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(call_count[0], 1)
        self.assertEqual(attempts[0]["http_code"], 404)

    def test_retry_on_5xx_then_success(self):
        """HTTP 503 twice then 200 → 3 attempts, final status OK."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            if call_count[0] <= 2:
                return ("CRITICAL", "HTTP 503", 503)
            return ("OK", "HTTP 200", 200)

        result, attempts = health_check.retry_check(fn, retries=3, backoff_secs=0.01)
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 3)
        self.assertEqual(call_count[0], 3)
        self.assertEqual(attempts[-1]["status"], "OK")

    def test_retry_exhausted_on_persistent_5xx(self):
        """Always 500 with retries=2 → 3 attempts, final CRITICAL."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            return ("CRITICAL", "HTTP 500", 500)

        result, attempts = health_check.retry_check(fn, retries=2, backoff_secs=0.01)
        self.assertEqual(result[0], "CRITICAL")
        self.assertEqual(len(attempts), 3)  # 1 initial + 2 retries
        self.assertEqual(call_count[0], 3)

    def test_retry_on_connection_error(self):
        """ConnectionRefusedError retried, then succeeds."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            if call_count[0] == 1:
                raise ConnectionRefusedError("Connection refused")
            return ("OK", "Connected", 1.5)

        result, attempts = health_check.retry_check(fn, retries=2, backoff_secs=0.01)
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["reason"], "connection_refused")

    def test_no_retry_on_non_retryable_exception(self):
        """Non-network exceptions (e.g. ValueError) not retried."""
        call_count = [0]

        def fn():
            call_count[0] += 1
            raise ValueError("bad config")

        result, attempts = health_check.retry_check(fn, retries=3, backoff_secs=0.01)
        self.assertEqual(result[0], "CRITICAL")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(call_count[0], 1)

    def test_attempt_metadata(self):
        """Each attempt records attempt number, elapsed_ms, status, reason."""
        def fn():
            return ("OK", "HTTP 200", 200)

        result, attempts = health_check.retry_check(fn, retries=0)
        self.assertEqual(len(attempts), 1)
        a = attempts[0]
        self.assertEqual(a["attempt"], 1)
        self.assertIn("elapsed_ms", a)
        self.assertIsInstance(a["elapsed_ms"], float)
        self.assertEqual(a["status"], "OK")
        self.assertIsInstance(a["reason"], str)

    def test_backoff_doubles(self):
        """Backoff delay doubles after each retry attempt."""
        call_count = [0]
        timestamps = []

        def fn():
            call_count[0] += 1
            timestamps.append(time.monotonic())
            if call_count[0] <= 2:
                return ("CRITICAL", "HTTP 503", 503)
            return ("OK", "HTTP 200", 200)

        result, attempts = health_check.retry_check(
            fn, retries=3, backoff_secs=0.05
        )
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 3)

        # Verify gaps increase (backoff doubles)
        gap1 = timestamps[1] - timestamps[0]  # ~0.05s
        gap2 = timestamps[2] - timestamps[1]  # ~0.10s
        # Allow 50% tolerance for CI jitter
        self.assertGreater(gap2, gap1 * 1.3,
                           f"Expected exponential backoff: gap1={gap1:.3f}s gap2={gap2:.3f}s")


class TestMockServerIntegration(unittest.TestCase):
    """Integration tests using the mock HTTP server."""

    @classmethod
    def setUpClass(cls):
        cls.server = _start_mock_server(MOCK_PORT)
        time.sleep(0.2)  # let server start

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _FailureCountingHandler.reset_counts()

    def test_healthy_service_no_retries(self):
        """Healthy endpoint returns 200 with no retries."""
        result, attempts = health_check.retry_check(
            lambda: health_check.check_http_service(
                "127.0.0.1", MOCK_PORT, "/healthy", timeout=5
            ),
            retries=0,
        )
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 1)

    def test_fail_then_succeed_with_retries(self):
        """Server fails twice then succeeds → recovered after retries."""
        result, attempts = health_check.retry_check(
            lambda: health_check.check_http_service(
                "127.0.0.1", MOCK_PORT, "/fail-then-succeed?n=2", timeout=5
            ),
            retries=3,
            backoff_secs=0.05,
        )
        self.assertEqual(result[0], "OK")
        self.assertEqual(len(attempts), 3)
        # First two should be CRITICAL (503), last should be OK
        self.assertEqual(attempts[0]["status"], "CRITICAL")
        self.assertEqual(attempts[1]["status"], "CRITICAL")
        self.assertEqual(attempts[2]["status"], "OK")

    def test_always_500_exhausts_retries(self):
        """Server always returns 500 → retries exhausted, CRITICAL."""
        result, attempts = health_check.retry_check(
            lambda: health_check.check_http_service(
                "127.0.0.1", MOCK_PORT, "/always-500", timeout=5
            ),
            retries=2,
            backoff_secs=0.05,
        )
        self.assertEqual(result[0], "CRITICAL")
        self.assertEqual(len(attempts), 3)

    def test_404_not_retried(self):
        """Server returns 404 → no retry, single attempt."""
        result, attempts = health_check.retry_check(
            lambda: health_check.check_http_service(
                "127.0.0.1", MOCK_PORT, "/always-404", timeout=5
            ),
            retries=3,
            backoff_secs=0.05,
        )
        self.assertEqual(result[0], "WARNING")
        self.assertEqual(len(attempts), 1)

    def test_connection_refused_retried(self):
        """Connection to closed port → retried as network error."""
        # Use a port that's definitely not listening
        result, attempts = health_check.retry_check(
            lambda: health_check.check_http_service(
                "127.0.0.1", MOCK_PORT + 999, "/healthy", timeout=1
            ),
            retries=1,
            backoff_secs=0.05,
        )
        self.assertEqual(result[0], "CRITICAL")
        self.assertEqual(len(attempts), 2)  # 1 initial + 1 retry


class TestJsonOutput(unittest.TestCase):
    """Verify JSON output includes attempt details when retries > 0."""

    @classmethod
    def setUpClass(cls):
        cls.server = _start_mock_server(MOCK_PORT + 1)
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _FailureCountingHandler.reset_counts()
        # Patch SERVICES/INFRASTRUCTURE to only hit mock
        self._orig_services = health_check.SERVICES.copy()
        self._orig_infra = health_check.INFRASTRUCTURE.copy()
        health_check.SERVICES.clear()
        health_check.SERVICES["mock"] = {
            "host": "127.0.0.1", "port": MOCK_PORT + 1,
            "path": "/healthy", "timeout": 5,
        }
        health_check.INFRASTRUCTURE.clear()

    def tearDown(self):
        health_check.SERVICES.clear()
        health_check.SERVICES.update(self._orig_services)
        health_check.INFRASTRUCTURE.clear()
        health_check.INFRASTRUCTURE.update(self._orig_infra)

    def test_json_includes_attempts_with_retries(self):
        """When retries > 0 and json=True, output includes 'attempts' key."""
        results = health_check.run_health_checks(
            json_output=True, retries=1, backoff_secs=0.05
        )
        mock_entry = results["services"].get("mock", {})
        self.assertIn("attempts", mock_entry)
        self.assertIsInstance(mock_entry["attempts"], list)
        self.assertGreater(len(mock_entry["attempts"]), 0)

    def test_json_no_attempts_without_retries(self):
        """When retries == 0, output does NOT include 'attempts' key."""
        results = health_check.run_health_checks(
            json_output=True, retries=0
        )
        mock_entry = results["services"].get("mock", {})
        self.assertNotIn("attempts", mock_entry)


class TestPerAttemptStderr(unittest.TestCase):
    """Verify per-attempt summary is printed to stderr in text mode."""

    @classmethod
    def setUpClass(cls):
        cls.server = _start_mock_server(MOCK_PORT + 2)
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _FailureCountingHandler.reset_counts()
        self._orig_services = health_check.SERVICES.copy()
        self._orig_infra = health_check.INFRASTRUCTURE.copy()
        health_check.SERVICES.clear()
        health_check.SERVICES["mock"] = {
            "host": "127.0.0.1", "port": MOCK_PORT + 2,
            "path": "/healthy", "timeout": 5,
        }
        health_check.INFRASTRUCTURE.clear()

    def tearDown(self):
        health_check.SERVICES.clear()
        health_check.SERVICES.update(self._orig_services)
        health_check.INFRASTRUCTURE.clear()
        health_check.INFRASTRUCTURE.update(self._orig_infra)

    def test_stderr_has_attempt_lines(self):
        """Text mode with retries prints per-attempt lines to stderr."""
        captured = StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured
        try:
            health_check.run_health_checks(
                json_output=False, retries=1, backoff_secs=0.05
            )
        finally:
            sys.stderr = old_stderr

        output = captured.getvalue()
        self.assertIn("[attempt 1]", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
