"""Shared WebSocket + msgpack-numpy RPC transport with dynamic micro-batching and optional SHM/Unix IPC.

Every model service — QwenOFT policy, SAM 3.1, VLM, and mimic-video — shares one transport:
- Wire-compatible with upstream `deployment/model_server/server_policy.py` over TCP WebSockets.
- Optional dynamic micro-batching (`batch_handler`, `max_batch_size`, `batch_wait_ms`) with zero
  artificial wait when only one client is active (e.g. `workers=1` solo energy measurements).
- Optional localhost Unix domain socket + POSIX shared-memory (`multiprocessing.shared_memory`)
  fast path for large NumPy arrays (>= 32 KB), negotiated automatically via server greeting metadata
  with leak-free `atexit`/close cleanup.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import logging
import os
import threading
import time
import traceback
import uuid
from collections.abc import Callable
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


def is_local_host(host: str) -> bool:
    return host in _LOCAL_HOSTS


class ShmSendPool:
    """Reusable per-sender shared-memory slot pool for zero-alloc large NumPy transfers."""

    def __init__(self, threshold_bytes: int = SHM_THRESHOLD_BYTES, prefix: str = "vpvla") -> None:
        self.threshold_bytes = int(threshold_bytes)
        # A slot's name is TAG_PID_RANDOM. The tag is cut so that the whole name fits in SHM_NAME_MAX.
        pid = f"{os.getpid():x}"
        tag = prefix[: SHM_NAME_MAX - len(pid) - _SHM_RANDOM_CHARS - 2]
        self._prefix = f"{tag}_{pid}"
        self._slots: list[shared_memory.SharedMemory] = []
        self._slot_idx = 0
        self._closed = False
        self._lock = threading.Lock()
        atexit.register(self.close)

    def begin_message(self) -> None:
        self._slot_idx = 0

    def encode_array(self, arr: np.ndarray) -> dict[bytes, Any]:
        if arr.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {arr.dtype}")
        contig = np.ascontiguousarray(arr)
        nbytes = int(contig.nbytes)
        if self._closed or nbytes < self.threshold_bytes:
            return {
                b"__ndarray__": True,
                b"data": contig.tobytes(),
                b"dtype": contig.dtype.str,
                b"shape": contig.shape,
            }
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
            # Round up to next 64 KiB boundary to avoid frequent resizes
            alloc = ((nbytes + 65535) // 65536) * 65536
            shm = self._create_shm(alloc)
            self._slots[idx] = shm
        return shm

    def _create_shm(self, size: int) -> shared_memory.SharedMemory:
        name = f"{self._prefix}_{uuid.uuid4().hex[:_SHM_RANDOM_CHARS]}"
        return shared_memory.SharedMemory(name=name, create=True, size=size)

    @staticmethod
    def _destroy_shm(shm: shared_memory.SharedMemory) -> None:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for shm in self._slots:
                self._destroy_shm(shm)
            self._slots.clear()

    def __del__(self) -> None:
        self.close()


class ShmRecvCache:
    """Bounded per-connection handle cache for reading sender-owned shared memory blocks."""

    def __init__(self, max_handles: int = 32) -> None:
        self._max_handles = max(1, int(max_handles))
        self._handles: collections.OrderedDict[str, shared_memory.SharedMemory] = collections.OrderedDict()

    def decode_descriptor(self, obj: dict[Any, Any]) -> np.ndarray:
        raw_name = obj[b"name"]
        name = raw_name.decode("utf-8") if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)
        shm = self._handles.get(name)
        if shm is None:
            shm = shared_memory.SharedMemory(name=name, create=False)
            self._handles[name] = shm
            while len(self._handles) > self._max_handles:
                _, old = self._handles.popitem(last=False)
                try:
                    old.close()
                except Exception:
                    pass
        else:
            self._handles.move_to_end(name)
        dtype = np.dtype(obj[b"dtype"])
        shape = tuple(int(s) for s in obj[b"shape"])
        count = int(np.prod(shape)) if shape else 1
        # Copy into process-owned memory so sender can safely reuse its SHM slot on the next RPC call
        return np.frombuffer(shm.buf, dtype=dtype, count=count).reshape(shape).copy()

    def close(self) -> None:
        for shm in self._handles.values():
            try:
                shm.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self) -> None:
        self.close()


def pack_array(obj: Any, *, shm_pool: ShmSendPool | None = None) -> Any:
    """Serialize NumPy arrays/scalars for msgpack (compatible with deployment/msgpack_numpy.py)."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        if shm_pool is not None:
            return shm_pool.encode_array(obj)
        return {
            b"__ndarray__": True,
            b"data": np.ascontiguousarray(obj).tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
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
        batch_handler: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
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
        if use_shm is None:
            self._use_shm = os.name == "posix" and (self._unix_socket is not None or is_local_host(self._host))
        else:
            self._use_shm = bool(use_shm)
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
        """Run `batch_handler`, falling back to per-item dispatch if the batch raises."""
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
            out: list[tuple[bool, Any]] = []
            for r in results:
                if isinstance(r, BaseException):
                    out.append((False, (r, "".join(traceback.format_exception(type(r), r, r.__traceback__)))))
                else:
                    out.append((True, r))
            return out
        except Exception as batch_exc:
            logging.warning("Batch RPC call failed (%s); falling back to per-item dispatch", batch_exc)
            out = []
            for req in reqs:
                try:
                    out.append((True, self._dispatch_single(req)))
                except Exception as exc:
                    out.append((False, (exc, traceback.format_exc())))
            return out

    async def _batch_loop(self) -> None:
        assert self._batch_queue is not None
        q = self._batch_queue
        while True:
            first = await q.get()
            if first is None:
                return
            items = [first]
            # Drain any immediately ready items without waiting
            while len(items) < self._max_batch_size:
                try:
                    nxt = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is None:
                    # Put sentinel back after processing collected items
                    q.put_nowait(None)
                    break
                items.append(nxt)

            # Wait up to `batch_wait_s` ONLY when more concurrent connections exist than items collected
            target = min(self._max_batch_size, max(1, self._active_connections))
            if self._batch_wait_s > 0.0 and len(items) < target:
                deadline = time.monotonic() + self._batch_wait_s
                while len(items) < target:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    try:
                        nxt = await asyncio.wait_for(q.get(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                    if nxt is None:
                        q.put_nowait(None)
                        break
                    items.append(nxt)
                    target = min(self._max_batch_size, max(1, self._active_connections))

            reqs = [req for req, _ in items]
            outcomes = await asyncio.to_thread(self._dispatch_batch, reqs)
            for (_, fut), (ok, payload) in zip(items, outcomes, strict=True):
                if fut.cancelled():
                    continue
                if ok:
                    fut.set_result(payload)
                else:
                    exc, tb = payload
                    fut.set_result({"error": f"{type(exc).__name__}: {exc}", "traceback": tb})

    async def run(self) -> None:
        import websockets.asyncio.server

        batch_task: asyncio.Task[None] | None = None
        if self.batching_enabled:
            self._batch_queue = asyncio.Queue()
            batch_task = asyncio.create_task(self._batch_loop())

        if self._unix_socket is not None:
            self._unix_socket.parent.mkdir(parents=True, exist_ok=True)
            if self._unix_socket.exists():
                self._unix_socket.unlink()
            cm = websockets.asyncio.server.unix_serve(
                self._serve_connection,
                path=str(self._unix_socket),
                compression=None,
                max_size=None,
                ping_interval=None,
            )
            endpoint_label = f"unix://{self._unix_socket}"
        else:
            cm = websockets.asyncio.server.serve(
                self._serve_connection,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                ping_interval=None,
            )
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
            if self._unix_socket is not None and self._unix_socket.exists():
                try:
                    self._unix_socket.unlink()
                except OSError:
                    pass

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

        self._active_connections += 1
        shm_recv = ShmRecvCache() if self._use_shm else None
        shm_send = ShmSendPool(prefix="vpvla_srv") if self._use_shm else None
        loop = asyncio.get_running_loop()
        try:
            await websocket.send(packb(self._metadata))
            while True:
                try:
                    raw = await websocket.recv()
                    self._last_active = time.monotonic()
                    req = unpackb(raw, shm_cache=shm_recv)
                    try:
                        if self.batching_enabled and self._batch_queue is not None:
                            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
                            await self._batch_queue.put((req, fut))
                            result = await fut
                        else:
                            result = self._dispatch_single(req)
                        await websocket.send(packb(result, shm_pool=shm_send))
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
            self._active_connections = max(0, self._active_connections - 1)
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
        self.host = host
        self.port = int(port)
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self.uri = f"unix://{self.unix_socket}" if self.unix_socket is not None else f"ws://{host}:{port}"
        self.meter_kind = meter_kind
        self.meter = meter
        if _ws is not None:
            self._ws = _ws
            self.server_metadata = dict(_metadata or {})
        else:
            self._ws, self.server_metadata = self._connect(connect_timeout, retry_interval)

        local = self.unix_socket is not None or is_local_host(self.host)
        want_shm = (os.name == "posix" and local) if use_shm is None else bool(use_shm)
        server_shm = bool(self.server_metadata.get("shm", False))
        self.shm_enabled = bool(want_shm and server_shm)
        self._shm_send = ShmSendPool(prefix="vpvla_cli") if self.shm_enabled else None
        self._shm_recv = ShmRecvCache() if self.shm_enabled else None

    def _connect(self, timeout: float, retry_interval: float) -> tuple[Any, dict[str, Any]]:
        import websockets.sync.client

        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(k, None)

        deadline = time.monotonic() + timeout
        last_err: Exception | None = None
        while True:
            try:
                if self.unix_socket is not None:
                    conn = websockets.sync.client.unix_connect(
                        str(self.unix_socket),
                        uri="ws://localhost/",
                        compression=None,
                        max_size=None,
                        open_timeout=150,
                        ping_interval=None,
                        ping_timeout=None,
                    )
                else:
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
            except (ConnectionRefusedError, FileNotFoundError, OSError) as exc:
                last_err = exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not connect to RPC server at {self.uri}: {last_err}") from last_err
                time.sleep(retry_interval)

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one msgpack payload and return the unpacked dict reply, timing the round trip."""
        encoded = packb(payload, shm_pool=self._shm_send)
        t0 = time.perf_counter()
        self._ws.send(encoded)
        raw = self._ws.recv()
        elapsed = time.perf_counter() - t0
        if self.meter_kind is not None:
            self.meter.record_call(self.meter_kind, elapsed)
        if isinstance(raw, str):
            raise RuntimeError(f"RPC server {self.uri} returned text error:\n{raw}")
        reply = unpackb(raw, shm_cache=self._shm_recv)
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
        if self._shm_send is not None:
            self._shm_send.close()
        if self._shm_recv is not None:
            self._shm_recv.close()
