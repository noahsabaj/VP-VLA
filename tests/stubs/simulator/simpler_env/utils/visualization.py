from pathlib import Path

from fakeworld import trace


def write_video(path, frames, fps=5):
    Path(path).write_text(f"{len(frames)} frames\n")
    trace.record("video", name="/".join(Path(path).parts[-2:]), frames=len(frames), fps=fps)
