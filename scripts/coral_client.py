"""CRL1 binary-framed client for the persistent Pi 5 coral_worker."""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Self

FRAME_MAGIC = b"CRL1"
PREFIX_FMT = "<4sIQ"
PREFIX_SIZE = struct.calcsize(PREFIX_FMT)


class CoralRpcError(RuntimeError):
    """Error returned by coral_worker or framing failure."""

    def __init__(self, message: str, response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.response = response or {}


def _read_exact(read_fn, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = read_fn(n - len(chunks))
        if not part:
            raise CoralRpcError(
                f"unexpected EOF while reading {n} bytes (got {len(chunks)})"
            )
        chunks.extend(part)
    return bytes(chunks)


class CoralClient:
    """Synchronous client speaking CRL1 over persistent SSH stdio or TCP."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[bytes] | None = None,
        sock: socket.socket | None = None,
    ) -> None:
        if (proc is None) == (sock is None):
            raise ValueError("provide exactly one of proc or sock")
        self._proc = proc
        self._sock = sock
        self._next_id = 1

    @classmethod
    def ssh(
        cls,
        pi_host: str | None = None,
        *,
        reset_on_switch: bool = False,
        reinit_on_switch: bool = False,
        bridge_path: Path | None = None,
    ) -> CoralClient:
        bridge = bridge_path or Path(__file__).resolve().with_name("pi_bridge.sh")
        env = os.environ.copy()
        if pi_host:
            env["PI_HOST"] = pi_host
        cmd = [str(bridge), "serve"]
        if reset_on_switch:
            cmd.append("--reset-on-switch")
        if reinit_on_switch:
            cmd.append("--reinit-on-switch")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
        )
        return cls(proc=proc)

    @classmethod
    def tcp(cls, host: str, port: int = 8787, timeout: float = 30.0) -> CoralClient:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout)
        return cls(sock=sock)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                self._proc.kill()
            finally:
                self._proc = None
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _write_all(self, data: bytes) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        elif self._sock is not None:
            self._sock.sendall(data)
        else:
            raise CoralRpcError("client is closed")

    def _read_fn(self):
        if self._proc is not None:
            assert self._proc.stdout is not None
            return self._proc.stdout.read
        if self._sock is not None:
            return self._sock.recv
        raise CoralRpcError("client is closed")

    def call(
        self, op: str, payload: bytes = b"", **fields: Any
    ) -> tuple[dict[str, Any], bytes]:
        req_id = self._next_id
        self._next_id += 1
        header = {"id": req_id, "op": op, **fields}
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        prefix = struct.pack(PREFIX_FMT, FRAME_MAGIC, len(header_bytes), len(payload))
        self._write_all(prefix + header_bytes + payload)

        read_fn = self._read_fn()
        resp_prefix = _read_exact(read_fn, PREFIX_SIZE)
        magic, hdr_len, pay_len = struct.unpack(PREFIX_FMT, resp_prefix)
        if magic != FRAME_MAGIC:
            raise CoralRpcError(f"invalid response magic: {magic!r}")
        resp_hdr = json.loads(_read_exact(read_fn, hdr_len).decode("utf-8"))
        resp_pay = _read_exact(read_fn, pay_len) if pay_len else b""
        if not resp_hdr.get("ok", False):
            raise CoralRpcError(
                f"coral_worker error ({resp_hdr.get('code')}): {resp_hdr.get('message')}",
                resp_hdr,
            )
        return resp_hdr, resp_pay

    def ping(self) -> dict[str, Any]:
        hdr, _ = self.call("ping")
        return hdr

    def status(self) -> dict[str, Any]:
        hdr, _ = self.call("status")
        return hdr

    def models(self) -> list[dict[str, Any]]:
        hdr, _ = self.call("models")
        return hdr.get("models", [])

    def select(self, model: str) -> dict[str, Any]:
        hdr, _ = self.call("select", model=model)
        return hdr

    def load_dense_weights(
        self,
        name: str,
        weights_u8: bytes,
        *,
        template: str = "dense_2688",
        rows: int = 2688,
        cols: int = 2688,
        dtype: str = "u8",
    ) -> dict[str, Any]:
        hdr, _ = self.call(
            "load",
            payload=weights_u8,
            model=name,
            template=template,
            dense={"dtype": dtype, "rows": rows, "cols": cols},
            replace=True,
        )
        return hdr

    def invoke(
        self, model: str, inputs: bytes, count: int = 1
    ) -> tuple[dict[str, Any], bytes]:
        return self.call("invoke", payload=inputs, model=model, count=count)

    def reset(self) -> dict[str, Any]:
        hdr, _ = self.call("reset")
        return hdr

    def shutdown(self) -> dict[str, Any]:
        hdr, _ = self.call("shutdown")
        return hdr


def _connect_from_args(args: argparse.Namespace) -> CoralClient:
    if args.tcp:
        host, _, port_s = args.tcp.partition(":")
        port = int(port_s) if port_s else 8787
        return CoralClient.tcp(host, port)
    return CoralClient.ssh(args.pi_host, reset_on_switch=args.reset_on_switch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument(
        "--tcp", help="Connect to TCP coral-worker HOST:PORT instead of SSH stdio"
    )
    parser.add_argument("--reset-on-switch", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("models")
    p_bench = sub.add_parser("bench", help="Benchmark persistent resident inference")
    p_bench.add_argument("--model", default="dense_2688")
    p_bench.add_argument("--rows", type=int, default=32)
    args = parser.parse_args()

    with _connect_from_args(args) as client:
        if args.cmd == "status":
            print(json.dumps(client.status(), indent=2))
        elif args.cmd == "models":
            print(json.dumps(client.models(), indent=2))
        elif args.cmd == "bench":
            models = {m["name"]: m for m in client.models()}
            info = models[args.model]
            row = bytes(i % 251 for i in range(info["input_bytes"]))
            sel = client.select(args.model)
            t0 = time.monotonic()
            hdr, out = client.invoke(args.model, row * args.rows, count=args.rows)
            wall_ms = (time.monotonic() - t0) * 1000.0
            tpu_ms = hdr["elapsed_us"] / 1000.0
            print(
                json.dumps(
                    {
                        "model": args.model,
                        "rows": args.rows,
                        "select_ms": sel["elapsed_us"] / 1000.0,
                        "tpu_total_ms": round(tpu_ms, 3),
                        "tpu_ms_per_row": round(tpu_ms / args.rows, 3),
                        "wall_ms": round(wall_ms, 3),
                        "output_bytes": len(out),
                        "fnv1a64": hdr["fnv1a64"],
                        "recoveries": hdr["recoveries"],
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    try:
        main()
    except CoralRpcError as err:
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)
