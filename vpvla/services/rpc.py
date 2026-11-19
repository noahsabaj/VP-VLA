"""Shared WebSocket + msgpack-numpy RPC transport for all model services.

Wire-compatible with `deployment/model_server/server_policy.py` (VP-VLA's upstream policy server)
so every service — VP-VLA policy, SAM 3.1, VLM, and mimic-video — shares one transport,
one idle watchdog, one retry-connect loop, and automatic ModelMeter round-trip timing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter


def pack_array(obj: Any) -> Any:
    """Serialize NumPy arrays/scalars for msgpack (compatible with deployment/msgpack_numpy.py)."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": np.ascontiguousarray(obj).tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj: dict[Any, Any]) -> Any:
    """Deserialize NumPy arrays/scalars from msgpack."""
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=pack_array)


def unpackb(data: bytes) -> Any:
    import msgpack

    return msgpack.unpackb(data, object_hook=unpack_array)


class RpcServer:
    """Single-dispatch async WebSocket RPC server with greeting metadata and idle watchdog."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        host: str = "127.0.0.1",
        port: int = 10094,
        metadata: dict[str, Any] | None = None,
        idle_timeout: int = -1,
    ) -> None:
        self._handler_fn = handler
        self._host = host
        self._port = port
        self._metadata = dict(metadata or {})
        self._idle_timeout = idle_timeout
        self._last_active = time.monotonic()

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        import websockets.asyncio.server

        async with websockets.asyncio.server.serve(
            self._serve_connection,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            ping_interval=None,
        ) as server:
            logging.info(
                "RPC server (%s) listening on %s:%d", self._metadata.get("service", "rpc"), self._host, self._port
            )
            if self._idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await server.serve_forever()

    async def _idle_watchdog(self, server: Any) -> None:
        while True:
            await asyncio.sleep(5)
            if time.monotonic() - self._last_active > self._idle_timeout:
                logging.info("Idle timeout (%ds) reached; shutting down server.", self._idle_timeout)
                server.close()
                await server.wait_closed()
                return

    async def _serve_connection(self, websocket: Any) -> None:
        import websockets.exceptions
        import websockets.frames

        await websocket.send(packb(self._metadata))
        while True:
            try:
                raw = await websocket.recv()
                self._last_active = time.monotonic()
                req = unpackb(raw)
                try:
                    result = self._handler_fn(req)
                    await websocket.send(packb(result))
                except Exception as exc:
                    logging.exception("RPC handler error: %s", exc)
                    await websocket.send(
                        packb({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                    )
            except websockets.exceptions.ConnectionClosed:
                return
            except Exception:
                logging.exception("Unexpected RPC connection error")
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="Internal server error")
                return


class RpcClient:
    """Synchronous WebSocket RPC client with retry-on-connect, metadata handshake, and ModelMeter timing."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10094,
        *,
        meter_kind: str | None = None,
        meter: ModelMeter = METER,
        connect_timeout: float = 120.0,
        retry_interval: float = 1.0,
        _ws: Any = None,
        _metadata: dict[str, Any] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.uri = f"ws://{host}:{port}"
        self.meter_kind = meter_kind
        self.meter = meter
        if _ws is not None:
            self._ws = _ws
            self.server_metadata = dict(_metadata or {})
        else:
            self._ws, self.server_metadata = self._connect(connect_timeout, retry_interval)

    def _connect(self, timeout: float, retry_interval: float) -> tuple[Any, dict[str, Any]]:
        import websockets.sync.client

        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(k, None)

        deadline = time.monotonic() + timeout
        last_err: Exception | None = None
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self.uri,
                    compression=None,
                    max_size=None,
                    open_timeout=150,
                    ping_interval=None,
                    ping_timeout=None,
                )
                raw_meta = conn.recv()
                meta = unpackb(raw_meta)
                return conn, meta if isinstance(meta, dict) else {}
            except (ConnectionRefusedError, OSError) as exc:
                last_err = exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not connect to RPC server at {self.uri}: {last_err}") from last_err
                time.sleep(retry_interval)

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one msgpack payload and return the unpacked dict reply, timing the round trip."""
        encoded = packb(payload)
        t0 = time.perf_counter()
        self._ws.send(encoded)
        raw = self._ws.recv()
        elapsed = time.perf_counter() - t0
        if self.meter_kind is not None:
            self.meter.record_call(self.meter_kind, elapsed)
        if isinstance(raw, str):
            raise RuntimeError(f"RPC server {self.uri} returned text error:\n{raw}")
        reply = unpackb(raw)
        if isinstance(reply, dict) and reply.get("error") and not reply.get("ok", True):
            raise RuntimeError(f"RPC server {self.uri} error: {reply['error']}")
        if isinstance(reply, dict) and "error" in reply and "ok" not in reply:
            raise RuntimeError(f"RPC server {self.uri} error: {reply['error']}")
        return reply

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None
