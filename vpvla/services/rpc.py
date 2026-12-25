"""Requests from the workers of one run to its model servers: msgpack over WebSockets on a Unix socket.

NumPy arrays of 32 KB and more go through POSIX shared memory. A server can answer waiting requests of several workers
in one batch, and it does not wait for others when only one worker is connected.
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

from vpvla.codec import load
from vpvla.sim.timing import METER
from vpvla.spec import Manifest

SHM_THRESHOLD_BYTES = 32_768
# A POSIX shared-memory name: macOS permits 31 characters with the leading slash (PSHMNAMLEN), Linux 255.
SHM_NAME_MAX = 30
_SHM_RANDOM_CHARS = 12
_WS_OPTS: dict[str, Any] = {"compression": None, "max_size": None, "ping_interval": None}
# How long a request waits for those of other workers.
BATCH_WAIT_SECONDS = 0.006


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
    """Answers requests on a Unix socket. The socket file exists only while the server accepts connections."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        unix_socket: Path,
        *,
        batch_handler: Callable[[list[dict[str, Any]]], list[dict[str, Any] | Exception]] | None = None,
        max_batch_size: int = 1,
    ) -> None:
        self._handler_fn = handler
        self._batch_handler = batch_handler
        self._max_batch_size = max_batch_size
        self._unix_socket = unix_socket
        self._active_connections = 0
        self._batch_queue: asyncio.Queue[tuple[dict[str, Any], asyncio.Future[dict[str, Any]]] | None] | None = None

    @property
    def batching_enabled(self) -> bool:
        return self._batch_handler is not None and self._max_batch_size > 1

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    def _dispatch_batch(self, reqs: list[dict[str, Any]]) -> list[tuple[bool, Any]]:
        """Run `batch_handler`, falling back to per-item dispatch if the batch raises.

        The fallback runs every request again, which is safe because no handler keeps state between requests.
        """
        assert self._batch_handler is not None
        if len(reqs) == 1:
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
                    out.append((True, self._handler_fn(req)))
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

            # Wait ONLY when more concurrent connections exist than items collected
            target = min(self._max_batch_size, max(1, self._active_connections))
            if len(items) < target:
                deadline = time.monotonic() + BATCH_WAIT_SECONDS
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

        # Listen first and name the socket afterwards, so that its file means that the server accepts connections.
        unnamed = self._unix_socket.with_suffix(".new")
        try:
            async with ws_server.unix_serve(self._serve_connection, path=str(unnamed), **_WS_OPTS) as server:
                os.rename(unnamed, self._unix_socket)
                await server.serve_forever()
        finally:
            if batch_task is not None and self._batch_queue is not None:
                await self._batch_queue.put(None)
                await batch_task
            self._unix_socket.unlink(missing_ok=True)

    async def _serve_connection(self, websocket: Any) -> None:
        import websockets.exceptions
        import websockets.frames

        self._active_connections += 1
        shm_recv, shm_send = ShmRecvCache(), ShmSendPool(prefix="vpvla_srv")
        loop = asyncio.get_running_loop()
        try:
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
                            result = self._handler_fn(req)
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
            shm_recv.close()
            shm_send.close()


class RpcClient:
    """Sends one request at a time to a server that already listens, and records how long the replies take."""

    def __init__(self, socket: Path, kind: str, *, _ws: Any = None) -> None:
        import websockets.sync.client as ws_client

        self.uri, self.kind = f"unix://{socket}", kind
        self._ws = _ws or ws_client.unix_connect(str(socket), ping_timeout=None, open_timeout=150, **_WS_OPTS)
        self._shm_send, self._shm_recv = ShmSendPool(prefix="vpvla_cli"), ShmRecvCache()

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one msgpack payload and return the unpacked dict reply, timing the round trip."""
        encoded = packb(payload, shm_pool=self._shm_send)
        t0 = time.perf_counter()
        self._ws.send(encoded)
        raw = self._ws.recv()
        METER.record_call(self.kind, time.perf_counter() - t0)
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
        self._shm_send.close()
        self._shm_recv.close()


class ServiceClient:
    """Base of the clients of the policy, SAM 3.1, VLM, depth and mimic-video servers."""

    KIND: str  # under which METER counts its requests

    def __init__(self, socket: Path) -> None:
        self._rpc = RpcClient(socket, self.KIND)


def service_args() -> tuple[Manifest, Path]:
    """What every model server is told: the resolved run, and where to listen."""
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="run.json of this launch")
    parser.add_argument("--socket", type=Path, required=True, help="Where to listen")
    args = parser.parse_args()
    return load(Manifest, args.run), args.socket


def enable_tf32() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def serve(socket: Path, handler: Any, batch_handler: Any = None, max_batch: int = 1) -> None:
    RpcServer(handler, socket, batch_handler=batch_handler, max_batch_size=max_batch).serve_forever()
