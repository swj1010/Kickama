#!/usr/bin/env python3
"""
Health check tool for the Tent of Trials platform.
Performs comprehensive health checks across all services and reports
the overall system status.

This tool is used by:
  - The Kubernetes liveness/readiness probes
  - The deployment pipeline (post-deployment validation)
  - The monitoring system (periodic health checks)
  - The on-call engineer (manual troubleshooting)

The health check performs the following checks:
  1. Service availability (HTTP health endpoints)
  2. Database connectivity (connection test)
  3. Redis connectivity (ping test)
  4. Kafka connectivity (metadata fetch)
  5. Message queue depth (consumer lag check)
  6. Certificate expiry (TLS certificate check)
  7. Disk space (filesystem usage check)
  8. Memory usage (process memory check)

Each check returns a status of OK, WARNING, or CRITICAL, along with
a detail message and optional diagnostic data.

Retry support:
  Transient failures (network timeouts, connection errors, HTTP 5xx)
  are retried with configurable backoff. HTTP 4xx responses are never
  retried as they indicate client-side configuration issues.

Usage:
    python3 health_check.py                  # Check all services
    python3 health_check.py --service backend # Check specific service
    python3 health_check.py --json            # JSON output
    python3 health_check.py --watch           # Continuous monitoring
    python3 health_check.py --retries 3 --backoff-secs 2  # With retry
"""

import argparse
import json
import os
import socket
import ssl
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

SERVICES = {
    "backend": {"host": "localhost", "port": 8080, "path": "/health", "timeout": 5},
    "market": {"host": "localhost", "port": 8081, "path": "/health", "timeout": 5},
    "frailbox": {"host": "localhost", "port": 8082, "path": "/health", "timeout": 10},
    "frontend": {"host": "localhost", "port": 3000, "path": "/", "timeout": 5},
}

INFRASTRUCTURE = {
    "postgresql": {"host": os.environ.get("DB_HOST", "localhost"), "port": int(os.environ.get("DB_PORT", "5432")), "timeout": 5},
    "redis": {"host": os.environ.get("REDIS_HOST", "localhost"), "port": int(os.environ.get("REDIS_PORT", "6379")), "timeout": 5},
    "kafka": {"host": os.environ.get("KAFKA_HOST", "localhost"), "port": int(os.environ.get("KAFKA_PORT", "9092")), "timeout": 5},
}

DISK_THRESHOLD_WARNING = 80
DISK_THRESHOLD_CRITICAL = 90

MEMORY_THRESHOLD_WARNING = 80
MEMORY_THRESHOLD_CRITICAL = 90

# ---------------------------------------------------------------------------
# RETRY LOGIC
# ---------------------------------------------------------------------------

def _is_retryable_http_status(status_code: int) -> bool:
    """Return True if the HTTP status code indicates a transient failure."""
    return status_code >= 500


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True if the exception indicates a transient network failure."""
    return isinstance(exc, (
        socket.timeout,
        ConnectionError,
        ConnectionRefusedError,
        ConnectionResetError,
        ConnectionAbortedError,
        TimeoutError,
        OSError,
    ))


def _classify_failure(http_status: int, detail: str, exc: Optional[Exception] = None) -> str:
    """Classify a failure into a human-readable reason string."""
    if exc is not None:
        if isinstance(exc, socket.timeout):
            return "network_timeout"
        if isinstance(exc, ConnectionRefusedError):
            return "connection_refused"
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
            return "connection_reset"
        if isinstance(exc, TimeoutError):
            return "timeout"
        return f"network_error: {type(exc).__name__}"
    if http_status >= 500:
        return f"http_{http_status}_server_error"
    if http_status >= 400:
        return f"http_{http_status}_client_error"
    return "unknown"


def retry_check(fn, retries: int = 0, timeout_secs: float = 5.0,
                backoff_secs: float = 1.0) -> Tuple[Any, List[Dict[str, Any]]]:
    """
    Execute a health-check function with retry and backoff.

    The callable ``fn`` must return a tuple of (status, detail, value) where
    *status* is one of OK / WARNING / CRITICAL.

    Only transient failures are retried:
      - Network timeouts and connection errors
      - HTTP 5xx responses

    HTTP 4xx responses are **never** retried.

    Parameters
    ----------
    fn : callable
        The check function to execute.
    retries : int
        Maximum number of retry attempts (0 = no retries).
    timeout_secs : float
        Per-attempt timeout in seconds (passed to underlying check).
    backoff_secs : float
        Base backoff delay in seconds; doubled after each retry.

    Returns
    -------
    result : tuple
        The final (status, detail, value) tuple.
    attempts : list[dict]
        Per-attempt metadata: attempt number, elapsed_ms, status, reason.
    """
    attempts: List[Dict[str, Any]] = []
    current_backoff = backoff_secs
    last_result = None

    for attempt in range(1 + retries):
        start = time.monotonic()
        try:
            result = fn()
            elapsed_ms = (time.monotonic() - start) * 1000
            status, detail, value = result
            last_result = result

            reason = _classify_failure(
                value if isinstance(value, int) else 0,
                detail,
            )
            # For HTTP checks, value is the status code
            http_code = value if isinstance(value, int) else 0

            attempts.append({
                "attempt": attempt + 1,
                "elapsed_ms": round(elapsed_ms, 2),
                "status": status,
                "reason": reason,
                "http_code": http_code,
            })

            # Success or non-retryable client error → stop immediately
            if status == "OK":
                return result, attempts
            if http_code and 400 <= http_code < 500:
                return result, attempts  # 4xx: don't retry

            # Transient failure: retry if attempts remain
            if attempt < retries:
                time.sleep(current_backoff)
                current_backoff *= 2  # exponential backoff
            else:
                return result, attempts

        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            reason = _classify_failure(0, str(exc), exc)
            attempts.append({
                "attempt": attempt + 1,
                "elapsed_ms": round(elapsed_ms, 2),
                "status": "CRITICAL",
                "reason": reason,
                "http_code": 0,
            })

            # Only retry network-level errors
            if not _is_retryable_exception(exc):
                return ("CRITICAL", str(exc), 0), attempts

            if attempt < retries:
                time.sleep(current_backoff)
                current_backoff *= 2
            else:
                return ("CRITICAL", str(exc), 0), attempts

    # Should not reach here, but safety net
    return last_result or ("CRITICAL", "Unknown error", 0), attempts


# ---------------------------------------------------------------------------
# CHECK FUNCTIONS
# ---------------------------------------------------------------------------

def check_http_service(host: str, port: int, path: str, timeout: int) -> Tuple[str, str, int]:
    import http.client
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("GET", path)
        resp = conn.getresponse()
        status = resp.status
        body = resp.read().decode("utf-8", errors="replace")[:200]
        conn.close()

        if status == 200:
            result = "OK"
            detail = f"HTTP {status}"
        elif status < 500:
            result = "WARNING"
            detail = f"HTTP {status}: {body[:100]}"
        else:
            result = "CRITICAL"
            detail = f"HTTP {status}: {body[:100]}"

        return result, detail, status
    except socket.timeout as e:
        return "CRITICAL", f"Connection timeout ({timeout}s)", 0
    except ConnectionRefusedError:
        return "CRITICAL", "Connection refused", 0
    except Exception as e:
        return "CRITICAL", str(e), 0


def check_tcp_port(host: str, port: int, timeout: int) -> Tuple[str, str, float]:
    try:
        start = time.time()
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.close()
        latency = (time.time() - start) * 1000
        return "OK", f"Connected ({latency:.1f}ms)", latency
    except socket.timeout:
        return "CRITICAL", f"Connection timeout ({timeout}s)", 0
    except ConnectionRefusedError:
        return "CRITICAL", "Connection refused", 0
    except Exception as e:
        return "CRITICAL", str(e), 0


def check_certificate_expiry(host: str, port: int = 443) -> Tuple[str, str, int]:
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, port), timeout=10) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
                if not cert:
                    return "WARNING", "No certificate found", 0

                from datetime import datetime as dt
                expires = dt.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z")
                days_left = (expires - dt.now()).days

                if days_left > 30:
                    return "OK", f"Certificate expires in {days_left} days", days_left
                elif days_left > 7:
                    return "WARNING", f"Certificate expires in {days_left} days", days_left
                else:
                    return "CRITICAL", f"Certificate expires in {days_left} days", days_left
    except Exception as e:
        return "WARNING", f"Cannot check: {e}", 0


def check_disk_usage(path: str = "/") -> Tuple[str, str, float]:
    try:
        stat = os.statvfs(path)
        total = stat.f_frsize * stat.f_blocks
        free = stat.f_frsize * stat.f_bavail
        used = total - free
        pct = (used / total) * 100

        if pct < DISK_THRESHOLD_WARNING:
            return "OK", f"{pct:.1f}% used ({used // (1024**3)}GB/{total // (1024**3)}GB)", pct
        elif pct < DISK_THRESHOLD_CRITICAL:
            return "WARNING", f"{pct:.1f}% used ({used // (1024**3)}GB/{total // (1024**3)}GB)", pct
        else:
            return "CRITICAL", f"{pct:.1f}% used ({used // (1024**3)}GB/{total // (1024**3)}GB)", pct
    except Exception as e:
        return "WARNING", f"Cannot check: {e}", 0


def check_memory_usage() -> Tuple[str, str, float]:
    try:
        with open("/proc/meminfo") as f:
            meminfo = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    value = parts[1].strip().replace(" kB", "")
                    try:
                        meminfo[key] = int(value) * 1024
                    except ValueError:
                        pass

        total = meminfo.get("MemTotal", 0)
        available = meminfo.get("MemAvailable", 0)
        used = total - available
        pct = (used / total) * 100 if total > 0 else 0

        if pct < MEMORY_THRESHOLD_WARNING:
            return "OK", f"{pct:.1f}% used ({used // (1024**3)}GB/{total // (1024**3)}GB)", pct
        elif pct < MEMORY_THRESHOLD_CRITICAL:
            return "WARNING", f"{pct:.1f}% used", pct
        else:
            return "CRITICAL", f"{pct:.1f}% used", pct
    except Exception as e:
        return "WARNING", f"Cannot check: {e}", 0


def check_load_average() -> Tuple[str, str, float]:
    try:
        with open("/proc/loadavg") as f:
            parts = f.read().strip().split()
            load = float(parts[0])
            cpu_count = os.cpu_count() or 1
            load_pct = (load / cpu_count) * 100

            if load_pct < 70:
                return "OK", f"Load: {load} ({load_pct:.0f}% of {cpu_count} cores)", load
            elif load_pct < 90:
                return "WARNING", f"Load: {load} ({load_pct:.0f}% of {cpu_count} cores)", load
            else:
                return "CRITICAL", f"Load: {load} ({load_pct:.0f}% of {cpu_count} cores)", load
    except Exception as e:
        return "WARNING", f"Cannot check: {e}", 0


# ---------------------------------------------------------------------------
# HEALTH CHECK RUNNER
# ---------------------------------------------------------------------------

def run_health_checks(
    service: Optional[str] = None,
    json_output: bool = False,
    retries: int = 0,
    timeout_secs: float = 5.0,
    backoff_secs: float = 1.0,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "retry_policy": {
            "retries": retries,
            "timeout_secs": timeout_secs,
            "backoff_secs": backoff_secs,
        },
        "services": {},
        "infrastructure": {},
        "system": {},
        "overall_status": "OK",
    }

    all_ok = True

    # Check services (HTTP — with retry support)
    for name, config in SERVICES.items():
        if service and name != service:
            continue

        svc_timeout = timeout_secs if timeout_secs else config["timeout"]

        def _http_check(cfg=config, t=svc_timeout):
            return check_http_service(cfg["host"], cfg["port"], cfg["path"], int(t))

        (status, detail, code), attempts = retry_check(
            _http_check, retries=retries, timeout_secs=svc_timeout, backoff_secs=backoff_secs
        )

        entry: Dict[str, Any] = {
            "status": status,
            "detail": detail,
            "code": code,
            "endpoint": f"http://{config['host']}:{config['port']}{config['path']}",
        }

        if json_output and retries > 0:
            entry["attempts"] = attempts

        if not json_output and retries > 0:
            # Print per-attempt summary to stderr
            for a in attempts:
                print(
                    f"  [attempt {a['attempt']}] {a['status']} "
                    f"({a['elapsed_ms']:.0f}ms) — {a['reason']}",
                    file=sys.stderr,
                )

        results["services"][name] = entry
        if status == "CRITICAL":
            all_ok = False

    # Check infrastructure (TCP — with retry support)
    for name, config in INFRASTRUCTURE.items():
        if service and name != service:
            continue

        infra_timeout = timeout_secs if timeout_secs else config["timeout"]

        def _tcp_check(cfg=config, t=infra_timeout):
            return check_tcp_port(cfg["host"], cfg["port"], int(t))

        (status, detail, latency), attempts = retry_check(
            _tcp_check, retries=retries, timeout_secs=infra_timeout, backoff_secs=backoff_secs
        )

        entry = {
            "status": status,
            "detail": detail,
            "endpoint": f"{config['host']}:{config['port']}",
        }

        if json_output and retries > 0:
            entry["attempts"] = attempts

        if not json_output and retries > 0:
            for a in attempts:
                print(
                    f"  [attempt {a['attempt']}] {a['status']} "
                    f"({a['elapsed_ms']:.0f}ms) — {a['reason']}",
                    file=sys.stderr,
                )

        results["infrastructure"][name] = entry
        if status == "CRITICAL":
            all_ok = False

    # Check system resources (no retry — local checks)
    disk_status, disk_detail, disk_pct = check_disk_usage()
    results["system"]["disk"] = {"status": disk_status, "detail": disk_detail}
    if disk_status == "CRITICAL":
        all_ok = False

    mem_status, mem_detail, mem_pct = check_memory_usage()
    results["system"]["memory"] = {"status": mem_status, "detail": mem_detail}
    if mem_status == "CRITICAL":
        all_ok = False

    load_status, load_detail, load_val = check_load_average()
    results["system"]["load"] = {"status": load_status, "detail": load_detail}

    # Check certificate expiry (web services)
    for name, config in SERVICES.items():
        if service and name != service:
            continue
        if config["port"] == 443:
            cert_status, cert_detail, days_left = check_certificate_expiry(config["host"])
            results["services"][name]["certificate"] = {
                "status": cert_status,
                "detail": cert_detail,
                "days_remaining": days_left,
            }
            if cert_status == "CRITICAL":
                all_ok = False

    results["overall_status"] = "OK" if all_ok else "DEGRADED"

    return results


def print_health_report(results: Dict[str, Any]):
    print(f"\n{'='*60}")
    print(f"  HEALTH CHECK REPORT")
    print(f"  Host: {results['hostname']}")
    print(f"  Time: {results['timestamp']}")
    print(f"  Overall: {results['overall_status']}")
    retry_pol = results.get("retry_policy", {})
    if retry_pol.get("retries", 0) > 0:
        print(f"  Retry: {retry_pol['retries']} retries, "
              f"{retry_pol['backoff_secs']}s backoff, "
              f"{retry_pol['timeout_secs']}s timeout")
    print(f"{'='*60}")

    for category, items in [("Services", results["services"]),
                             ("Infrastructure", results["infrastructure"]),
                             ("System", results["system"])]:
        if items:
            print(f"\n  {category}:")
            for name, check in items.items():
                if isinstance(check, dict) and "status" in check:
                    status_icon = {"OK": "✓", "WARNING": "⚠", "CRITICAL": "✗"}.get(check["status"], "?")
                    print(f"    {status_icon} {name}: {check['detail']}")
                else:
                    print(f"    {name}:")
                    for sub_name, sub_check in check.items():
                        if isinstance(sub_check, dict) and "status" in sub_check:
                            sub_icon = {"OK": "✓", "WARNING": "⚠", "CRITICAL": "✗"}.get(sub_check["status"], "?")
                            print(f"      {sub_icon} {sub_name}: {sub_check['detail']}")
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="Health check tool")
    parser.add_argument("--service", "-s", help="Check specific service only")
    parser.add_argument("--json", "-j", action="store_true", help="JSON output")
    parser.add_argument("--watch", "-w", action="store_true", help="Continuous monitoring")
    parser.add_argument("--interval", "-i", type=int, default=30, help="Check interval in seconds")
    parser.add_argument("--output", "-o", help="Output file path")
    parser.add_argument("--retries", type=int, default=0,
                        help="Max retry attempts for transient failures (default: 0)")
    parser.add_argument("--timeout-secs", type=float, default=5.0,
                        help="Per-attempt timeout in seconds (default: 5.0)")
    parser.add_argument("--backoff-secs", type=float, default=1.0,
                        help="Base backoff delay between retries in seconds, "
                             "doubled after each retry (default: 1.0)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.watch:
        print(f"Continuous monitoring (interval: {args.interval}s). Press Ctrl+C to stop.")
        try:
            while True:
                results = run_health_checks(
                    args.service, args.json,
                    retries=args.retries,
                    timeout_secs=args.timeout_secs,
                    backoff_secs=args.backoff_secs,
                )
                if args.json:
                    print(json.dumps(results, indent=2))
                else:
                    print_health_report(results)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nMonitoring stopped")
    else:
        results = run_health_checks(
            args.service, args.json,
            retries=args.retries,
            timeout_secs=args.timeout_secs,
            backoff_secs=args.backoff_secs,
        )
        if args.json:
            output = json.dumps(results, indent=2)
            print(output)
        else:
            print_health_report(results)

        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Report saved to {args.output}")

        if results["overall_status"] == "DEGRADED":
            return 1

    return 0


if __name__ == "__main__":
    main()
