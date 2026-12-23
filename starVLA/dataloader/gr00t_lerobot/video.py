# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import av
import numpy as np

VIDEO_BACKENDS = ("decord", "pyav")


def check_video_backend(name: str) -> None:
    if name not in VIDEO_BACKENDS:
        raise ValueError(f"Unsupported video backend {name!r}; supported: {VIDEO_BACKENDS}")


def _closest_frame(container: av.container.InputContainer, stream, timestamp: float) -> np.ndarray:
    time_base = float(stream.time_base)
    container.seek(int(timestamp / time_base), stream=stream, backward=True, any_frame=False)
    best, best_diff = None, float("inf")
    for frame in container.decode(video=0):
        current = float(frame.pts * time_base)
        diff = abs(current - timestamp)
        if diff < best_diff:
            best, best_diff = frame.to_ndarray(format="rgb24"), diff
        if (current > timestamp and diff > best_diff) or current > timestamp + 1.0:
            break
    if best is None:
        raise ValueError(f"Unable to find frame at timestamp {timestamp}")
    return best


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict | None = None,
) -> np.ndarray:
    """Return the RGB frames closest to `timestamps` (seconds)."""
    check_video_backend(video_backend)
    if video_backend == "decord":
        import decord

        reader = decord.VideoReader(video_path, **(video_backend_kwargs or {}))
        starts = reader.get_frame_timestamp(range(len(reader)))[:, :1]
        return reader.get_batch(np.abs(starts - timestamps).argmin(axis=0)).asnumpy()
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "NONE"
        stream.codec_context.thread_count = 1
        return np.array([_closest_frame(container, stream, ts) for ts in timestamps])
