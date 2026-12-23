"""Shared WebSocket + msgpack-numpy RPC transport with dynamic micro-batching and optional SHM/Unix IPC.

Every model service — QwenOFT policy, SAM 3.1, VLM, Depth Anything V2, and mimic-video — shares one
transport with dynamic micro-batching (zero artificial wait when one client is connected) and optional
localhost Unix domain sockets + POSIX shared memory for large NumPy arrays (>= 32 KB).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import logging
import math
import mmap
import os
import sys
import threading
import time
import traceback
import uuid
import weakref
from collections.abc import Callable
from contextlib import suppress
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter

SHM_THRESHOLD_BYTES = 32_768
# A POSIX shared-memory name: macOS permits 31 characters with the leading slash (PSHMNAMLEN), Linux 255.
SHM_NAME_MAX = 30
_SHM_RANDOM_CHARS = 12
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", ""})
_WS_OPTS: dict[str, Any] = {"compression": None, "max_size": None, "ping_interval": None}
# A client sends "0" when it cannot read shared memory, so that the server replies inline.
_SHM_HEADER = "X-VPVLA-SHM"


def is_local_host(host: str) -> bool:
    return host in _LOCAL_HOSTS


def _encode_inline(arr: np.ndarray) -> dict[bytes, Any]:
    return {b"__ndarray__": True, b"data": arr.tobytes(), b"dtype": arr.dtype.str, b"shape": arr.shape}


class ShmSendPool:
    """Reusable per-sender shared-memory slot pool for zero-alloc large NumPy transfers."""

    def __init__(self, threshold_bytes: int = SHM_THRESHOLD_BYTES, prefix: str = "vpvla") -> None:
        self.threshold_bytes = int(threshold_bytes)
        pid = f"{os.getpid():x}"
        tag = prefix[: SHM_NAME_MAX - len(pid) - _SHM_RANDOM_CHARS - 2]
        self._prefix = f"{tag}_{pid}"
        self._slots: list[shared_memory.SharedMemory] = []
        self._slot_idx = 0
        self._closed = False
        self._lock = threading.Lock()
        # Frees the slots when the pool is dropped or the interpreter exits. It must not refer to `self`.
        self._finalizer = weakref.finalize(self, self._destroy_slots, self._slots)

    def begin_message(self) -> None:
        self._slot_idx = 0

    def encode_array(self, arr: np.ndarray) -> dict[bytes, Any]:
        if arr.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {arr.dtype}")
        contig = np.asarray(arr, order="C")
        nbytes = int(contig.nbytes)
        if self._closed or nbytes < self.threshold_bytes:
            return _encode_inline(contig)
        with self._lock:
            idx = self._slot_idx
            self._slot_idx += 1
            shm = self._acquire_slot(idx, nbytes)
            dst = np.frombuffer(shm.buf, dtype=contig.dtype, count=contig.size).reshape(contig.shape)
            np.copyto(dst, contig)
            return {
                b"__shm_ndarray__": True,
                b"name": shm.name,
                b"dtype": contig.dtype.str,
                b"shape": contig.shape,
                b"nbytes": nbytes,
            }

    def _acquire_slot(self, idx: int, nbytes: int) -> shared_memory.SharedMemory:
        while len(self._slots) <= idx:
            self._slots.append(self._create_shm(max(nbytes, 64 * 1024)))
        shm = self._slots[idx]
        if shm.size < nbytes:
            self._destroy_shm(shm)
            shm = self._create_shm(((nbytes + 65535) // 65536) * 65536)
            self._slots[idx] = shm
        return shm

    def _create_shm(self, size: int) -> shared_memory.SharedMemory:
        return shared_memory.SharedMemory(
            name=f"{self._prefix}_{uuid.uuid4().hex[:_SHM_RANDOM_CHARS]}", create=True, size=size
        )

    @staticmethod
    def _destroy_shm(shm: shared_memory.SharedMemory) -> None:
        with suppress(Exception):
            shm.close()
        with suppress(Exception):
            shm.unlink()

    @staticmethod
    def _destroy_slots(slots: list[shared_memory.SharedMemory]) -> None:
        for shm in slots:
            ShmSendPool._destroy_shm(shm)
        slots.clear()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._finalizer()


def _attach_reader(name: str) -> shared_memory.SharedMemory | mmap.mmap:
    """Leave unlinking to the sender, even when a standalone receiver exits early."""
    if not name or "/" in name or "\x00" in name:
        raise ValueError("Invalid POSIX shared memory name")
    if os.name != "posix":
        return shared_memory.SharedMemory(name=name, create=False)
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, create=False, track=False)

    # Earlier CPython registers every SharedMemory attachment for cleanup. Unregistering
    # manually could instead unregister a sender in the same process or process family.
    import _posixshmem

    fd = _posixshmem.shm_open("/" + name, os.O_RDONLY, mode=0o600)
    try:
        return mmap.mmap(fd, os.fstat(fd).st_size, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)


class ShmRecvCache:
    """Bounded per-connection handle cache for reading sender-owned shared memory blocks."""

    def __init__(self, max_handles: int = 32) -> None:
        self._max_handles = max(1, int(max_handles))
        self._handles: collections.OrderedDict[str, shared_memory.SharedMemory | mmap.mmap] = collections.OrderedDict()

    def decode_descriptor(self, obj: dict[Any, Any]) -> np.ndarray:
        raw_name = obj[b"name"]
        name = raw_name.decode("utf-8") if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)
        shm = self._handles.get(name)
        if shm is None:
            shm = _attach_reader(name)
            self._handles[name] = shm
            while len(self._handles) > self._max_handles:
                _, old = self._handles.popitem(last=False)
                with suppress(Exception):
                    old.close()
        else:
            self._handles.move_to_end(name)
        dtype = np.dtype(obj[b"dtype"])
        shape = tuple(int(s) for s in obj[b"shape"])
        buffer = shm if isinstance(shm, mmap.mmap) else shm.buf
        count = math.prod(shape)
        size = count * dtype.itemsize
        if (
            dtype.kind in ("V", "O", "c")
            or any(dim < 0 for dim in shape)
            or size > len(buffer)
            or size != obj[b"nbytes"]
        ):
            raise ValueError("Invalid shared array shape, dtype or size")
        return np.frombuffer(buffer, dtype=dtype, count=count).reshape(shape).copy()

    def close(self) -> None:
        for shm in self._handles.values():
            with suppress(Exception):
                shm.close()
        self._handles.clear()

    def __del__(self) -> None:
        self.close()


def pack_array(obj: Any, *, shm_pool: ShmSendPool | None = None) -> Any:
    """Serialize NumPy arrays/scalars for msgpack (wire-compatible with msgpack-numpy)."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        if shm_pool is not None:
            return shm_pool.encode_array(obj)
        return _encode_inline(obj)
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj: dict[Any, Any], *, shm_cache: ShmRecvCache | None = None) -> Any:
    """Deserialize NumPy arrays/scalars (inline or SHM descriptor) from msgpack."""
    if b"__shm_ndarray__" in obj:
        if shm_cache is not None:
            return shm_cache.decode_descriptor(obj)
        tmp = ShmRecvCache(max_handles=1)
        try:
            return tmp.decode_descriptor(obj)
        finally:
            tmp.close()
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any, *, shm_pool: ShmSendPool | None = None) -> bytes:
    import msgpack

    if shm_pool is None:
        return msgpack.packb(obj, default=pack_array)
    shm_pool.begin_message()
    return msgpack.packb(obj, default=lambda x: pack_array(x, shm_pool=shm_pool))


def unpackb(data: bytes, *, shm_cache: ShmRecvCache | None = None) -> Any:
    import msgpack

    if shm_cache is None:
        return msgpack.unpackb(data, object_hook=unpack_array)
    return msgpack.unpackb(data, object_hook=lambda x: unpack_array(x, shm_cache=shm_cache))


class RpcServer:
    """Async WebSocket RPC server with optional dynamic micro-batching, Unix sockets, and SHM IPC."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        host: str = "127.0.0.1",
        port: int = 10094,
        metadata: dict[str, Any] | None = None,
        idle_timeout: int = -1,
        *,
        batch_handler: Callable[[list[dict[str, Any]]], list[dict[str, Any] | Exception]] | None = None,
        max_batch_size: int = 1,
        batch_wait_ms: float = 5.0,
        unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
    ) -> None:
        if handler is None and batch_handler is None:
            raise ValueError("RpcServer requires either `handler` or `batch_handler`")
        self._handler_fn = handler
        self._batch_handler = batch_handler
        self._max_batch_size = max(1, int(max_batch_size))
        self._batch_wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        self._host = host
        self._port = int(port)
        self._unix_socket = Path(unix_socket) if unix_socket is not None else None
        self._use_shm = (
            (os.name == "posix" and (self._unix_socket is not None or is_local_host(self._host)))
            if use_shm is None
            else bool(use_shm)
        )
        self._metadata = dict(metadata or {})
        self._metadata.setdefault("shm", self._use_shm)
        self._metadata.setdefault("max_batch_size", self._max_batch_size if self._batch_handler is not None else 1)
        self._idle_timeout = idle_timeout
        self._last_active = time.monotonic()
        self._active_connections = 0
        self._batch_queue: asyncio.Queue[tuple[dict[str, Any], asyncio.Future[dict[str, Any]]] | None] | None = None

    @property
    def batching_enabled(self) -> bool:
        return self._batch_handler is not None and self._max_batch_size > 1

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    def _dispatch_single(self, req: dict[str, Any]) -> dict[str, Any]:
        if self._handler_fn is not None:
            return self._handler_fn(req)
        assert self._batch_handler is not None
        out = self._batch_handler([req])
        if len(out) != 1:
            raise RuntimeError(f"batch_handler returned {len(out)} results for 1 request")
        return out[0]

    def _dispatch_batch(self, reqs: list[dict[str, Any]]) -> list[tuple[bool, Any]]:
        """Run `batch_handler`, falling back to per-item dispatch if the batch raises.

        The fallback runs every request again. A stateful handler must therefore not raise, but return the
        exception as the result of the request that failed.
        """
        assert self._batch_handler is not None
        if len(reqs) == 1 and self._handler_fn is not None:
            try:
                return [(True, self._handler_fn(reqs[0]))]
            except Exception as exc:
                return [(False, (exc, traceback.format_exc()))]
        try:
            results = self._batch_handler(reqs)
            if len(results) != len(reqs):
                raise RuntimeError(f"batch_handler returned {len(results)} results for {len(reqs)} requests")
            return [
                (False, (r, "".join(traceback.format_exception(type(r), r, r.__traceback__))))
                if isinstance(r, BaseException)
                else (True, r)
                for r in results
            ]
        except Exception as batch_exc:
            logging.warning("Batch RPC call failed (%s); falling back to per-item dispatch", batch_exc)
            out: list[tuple[bool, Any]] = []
            for req in reqs:
                try:
                    out.append((True, self._dispatch_single(req)))
                except Exception as exc:
                    out.append((False, (exc, traceback.format_exc())))
            return out

    async def _batch_loop(self) -> None:
        assert self._batch_queue is not None
        q = self._batch_queue
        while (first := await q.get()) is not None:
            items = [first]
            while len(items) < self._max_batch_size:
                try:
                    nxt = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is None:
                    q.put_nowait(None)
                    break
                items.append(nxt)

            # Wait up to `batch_wait_s` ONLY when more concurrent connections exist than items collected
            target = min(self._max_batch_size, max(1, self._active_connections))
            if self._batch_wait_s > 0.0 and len(items) < target:
                deadline = time.monotonic() + self._batch_wait_s
                while len(items) < target and (remaining := deadline - time.monotonic()) > 0.0:
                    try:
                        nxt = await asyncio.wait_for(q.get(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                    if nxt is None:
                        q.put_nowait(None)
                        break
                    items.append(nxt)
                    target = min(self._max_batch_size, max(1, self._active_connections))

            outcomes = await asyncio.to_thread(self._dispatch_batch, [req for req, _ in items])
            for (_, fut), (ok, payload) in zip(items, outcomes, strict=True):
                if not ok:
                    logging.error("RPC handler error: %s\n%s", *payload)
                if not fut.cancelled():
                    fut.set_result(
                        payload
                        if ok
                        else {"error": f"{type(payload[0]).__name__}: {payload[0]}", "traceback": payload[1]}
                    )

    async def run(self) -> None:
        import websockets.asyncio.server as ws_server

        batch_task: asyncio.Task[None] | None = None
        if self.batching_enabled:
            self._batch_queue = asyncio.Queue()
            batch_task = asyncio.create_task(self._batch_loop())

        if self._unix_socket is not None:
            self._unix_socket.parent.mkdir(parents=True, exist_ok=True)
            self._unix_socket.unlink(missing_ok=True)
            cm = ws_server.unix_serve(self._serve_connection, path=str(self._unix_socket), **_WS_OPTS)
            endpoint_label = f"unix://{self._unix_socket}"
        else:
            cm = ws_server.serve(self._serve_connection, self._host, self._port, **_WS_OPTS)
            endpoint_label = f"{self._host}:{self._port}"

        try:
            async with cm as server:
                logging.info(
                    "RPC server (%s) listening on %s (batch<=%d, shm=%s)",
                    self._metadata.get("service", "rpc"),
                    endpoint_label,
                    self._max_batch_size if self.batching_enabled else 1,
                    self._use_shm,
                )
                if self._idle_timeout > 0:
                    await self._idle_watchdog(server)
                else:
                    await server.serve_forever()
        finally:
            if batch_task is not None and self._batch_queue is not None:
                await self._batch_queue.put(None)
                await batch_task
            if self._unix_socket is not None:
                with suppress(OSError):
                    self._unix_socket.unlink(missing_ok=True)

    async def _idle_watchdog(self, server: Any) -> None:
        """Stop a server that has had no client for `idle_timeout`. A client that crashes closes its connection."""
        while True:
            await asyncio.sleep(min(5.0, max(0.05, self._idle_timeout / 2)))
            if self._active_connections == 0 and time.monotonic() - self._last_active > self._idle_timeout:
                logging.info("Idle timeout (%ds) reached; shutting down server.", self._idle_timeout)
                server.close()
                await server.wait_closed()
                return

    async def _serve_connection(self, websocket: Any) -> None:
        import websockets.exceptions
        import websockets.frames

        self._active_connections += 1
        use_shm = self._use_shm and websocket.request.headers.get(_SHM_HEADER) != "0"
        shm_recv = ShmRecvCache() if use_shm else None
        shm_send = ShmSendPool(prefix="vpvla_srv") if use_shm else None
        loop = asyncio.get_running_loop()
        try:
            await websocket.send(packb(self._metadata))
            while True:
                try:
                    raw = await websocket.recv()
                    req = unpackb(raw, shm_cache=shm_recv)
                    try:
                        if self.batching_enabled and self._batch_queue is not None:
                            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
                            await self._batch_queue.put((req, fut))
                            result = await fut
                        else:
                            result = self._dispatch_single(req)
                        await websocket.send(packb(result, shm_pool=shm_send))
                    except websockets.exceptions.ConnectionClosed:
                        raise
                    except Exception as exc:
                        logging.exception("RPC handler error: %s", exc)
                        await websocket.send(
                            packb({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                        )
                except websockets.exceptions.ConnectionClosed:
                    return
                except Exception:
                    logging.exception("Unexpected RPC connection error")
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="Internal server error"
                    )
                    return
        finally:
            self._active_connections -= 1
            self._last_active = time.monotonic()
            if shm_recv is not None:
                shm_recv.close()
            if shm_send is not None:
                shm_send.close()


class RpcClient:
    """Synchronous WebSocket RPC client with TCP/Unix socket support, optional SHM, and ModelMeter timing."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10094,
        *,
        unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
        meter_kind: str | None = None,
        meter: ModelMeter = METER,
        connect_timeout: float = 120.0,
        retry_interval: float = 1.0,
        _ws: Any = None,
        _metadata: dict[str, Any] | None = None,
    ) -> None:
        self.host, self.port = host, int(port)
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self.uri = f"unix://{self.unix_socket}" if self.unix_socket is not None else f"ws://{host}:{port}"
        self.meter_kind, self.meter = meter_kind, meter
        local = self.unix_socket is not None or is_local_host(self.host)
        want_shm = (os.name == "posix" and local) if use_shm is None else bool(use_shm)
        if _ws is not None:
            self._ws, self.server_metadata = _ws, dict(_metadata or {})
        else:
            self._ws, self.server_metadata = self._connect(connect_timeout, retry_interval, want_shm)
        self.shm_enabled = bool(want_shm and self.server_metadata.get("shm", False))
        self._shm_send = ShmSendPool(prefix="vpvla_cli") if self.shm_enabled else None
        self._shm_recv = ShmRecvCache() if self.shm_enabled else None

    def _connect(self, timeout: float, retry_interval: float, want_shm: bool) -> tuple[Any, dict[str, Any]]:
        import websockets.sync.client as ws_client

        opts = {**_WS_OPTS, "open_timeout": 150, "ping_timeout": None, "proxy": None}
        if not want_shm:
            opts["additional_headers"] = {_SHM_HEADER: "0"}
        deadline = time.monotonic() + timeout
        while True:
            try:
                conn = (
                    ws_client.unix_connect(str(self.unix_socket), uri="ws://localhost/", **opts)
                    if self.unix_socket is not None
                    else ws_client.connect(self.uri, **opts)
                )
                meta = unpackb(conn.recv())
                return conn, meta if isinstance(meta, dict) else {}
            except (ConnectionRefusedError, FileNotFoundError, OSError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not connect to RPC server at {self.uri}: {exc}") from exc
                time.sleep(retry_interval)

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one msgpack payload and return the unpacked dict reply, timing the round trip."""
        encoded = packb(payload, shm_pool=self._shm_send)
        t0 = time.perf_counter()
        self._ws.send(encoded)
        raw = self._ws.recv()
        if self.meter_kind is not None:
            self.meter.record_call(self.meter_kind, time.perf_counter() - t0)
        if isinstance(raw, str):
            raise RuntimeError(f"RPC server {self.uri} returned text error:\n{raw}")
        reply = unpackb(raw, shm_cache=self._shm_recv)
        if isinstance(reply, dict) and reply.get("error") and (not reply.get("ok", True) or "ok" not in reply):
            trace = f"\nServer traceback:\n{reply['traceback']}" if reply.get("traceback") else ""
            raise RuntimeError(f"RPC server {self.uri} error: {reply['error']}{trace}")
        return reply

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None
        if self._shm_send is not None:
            self._shm_send.close()
        if self._shm_recv is not None:
            self._shm_recv.close()


class ServiceClient:
    """Base thin RPC client shared by SAM 3.1, VLM, Depth, and mimic-video services."""

    _DEFAULT_PORT: int = 10094
    _METER_KIND: str | None = None

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
        *,
        unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(
            host,
            self._DEFAULT_PORT if port is None else port,
            unix_socket=unix_socket,
            use_shm=use_shm,
            meter_kind=self._METER_KIND,
            meter=meter,
        )
        self.server_metadata = self._rpc.server_metadata

    def close(self) -> None:
        self._rpc.close()


def add_rpc_args(
    parser: argparse.ArgumentParser,
    *,
    default_port: int | None = None,
    batch: bool = True,
    batch_wait_ms: float = 6.0,
    idle_timeout: int = -1,
) -> argparse.ArgumentParser:
    """Register standard RPC transport CLI flags on a model server parser."""
    parser.add_argument("--host", type=str, default="127.0.0.1")
    if default_port is None:
        parser.add_argument("--port", type=int, required=True)
    else:
        parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--unix-socket", type=str, default=None)
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--no-shm", action="store_true")
    if batch:
        parser.add_argument("--max-batch-size", type=int, default=1)
        parser.add_argument("--batch-wait-ms", type=float, default=batch_wait_ms)
    parser.add_argument("--idle-timeout", type=int, default=idle_timeout)
    return parser


def enable_tf32(enabled: bool) -> None:
    if enabled:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def serve_rpc(
    args: argparse.Namespace,
    *,
    handler: Callable[[dict[str, Any]], dict[str, Any]],
    metadata: dict[str, Any],
    batch_handler: Callable[[list[dict[str, Any]]], list[dict[str, Any] | Exception]] | None = None,
) -> None:
    RpcServer(
        handler=handler,
        batch_handler=batch_handler,
        max_batch_size=getattr(args, "max_batch_size", 1),
        batch_wait_ms=getattr(args, "batch_wait_ms", 5.0),
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        use_shm=False if args.no_shm else None,
        metadata=metadata,
        idle_timeout=args.idle_timeout,
    ).serve_forever()
