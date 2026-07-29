#!/usr/bin/env python3
"""Select a free policy-server port and probe its HTTP health contract."""

from __future__ import annotations

import argparse
import http.client
import socket


HEALTH_PATH = "/healthz"
HEALTH_BODY = b"OK\n"
MIN_UNPRIVILEGED_PORT = 1024
MAX_PORT = 65535


def select_free_port(requested_port: int | None = None) -> int:
    """Return an OS-selected port, or validate that a requested port is free.

    The socket is intentionally bound without ``SO_REUSEADDR`` so an existing
    listener or a port that cannot be acquired fails closed.
    """

    if requested_port is not None and not (
        MIN_UNPRIVILEGED_PORT <= requested_port <= MAX_PORT
    ):
        raise ValueError(
            f"requested port must be in "
            f"{MIN_UNPRIVILEGED_PORT}..{MAX_PORT} (got {requested_port})"
        )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        candidate.bind(("0.0.0.0", requested_port or 0))
        return int(candidate.getsockname()[1])


def policy_server_is_healthy(
    port: int,
    *,
    host: str = "127.0.0.1",
    timeout_seconds: float = 2.0,
) -> bool:
    """Return true only for the policy server's exact health response."""

    if not (1 <= port <= MAX_PORT):
        raise ValueError(f"port must be in 1..{MAX_PORT} (got {port})")
    connection = http.client.HTTPConnection(host, port, timeout=timeout_seconds)
    try:
        connection.request("GET", HEALTH_PATH)
        response = connection.getresponse()
        body = response.read()
        return response.status == 200 and body == HEALTH_BODY
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    select = commands.add_parser("select-port")
    select.add_argument("--requested-port", type=int)

    probe = commands.add_parser("probe")
    probe.add_argument("--port", type=int, required=True)
    probe.add_argument("--host", default="127.0.0.1")
    probe.add_argument("--timeout-seconds", type=float, default=2.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "select-port":
        print(select_free_port(args.requested_port))
        return 0
    if policy_server_is_healthy(
        args.port,
        host=args.host,
        timeout_seconds=args.timeout_seconds,
    ):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
