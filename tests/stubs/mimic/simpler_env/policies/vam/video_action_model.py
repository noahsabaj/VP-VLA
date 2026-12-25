"""mimic-video's inference class: picture and state histories, action chunks, and target tracking for one episode."""

import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from fakeworld import trace
from fakeworld.pose import from_rotvec, inverse, matrix, multiply, to_rotvec
from fakeworld.skill import DONE_M, moves, predict
from fakeworld.view import HEIGHT, MODELS, TABLE_Z, WIDTH, find_color, middle, model_named_in, pixel_to_plane
from PIL import Image

CHUNK = 16
PROMPT_LENGTH = 256  # every prompt has an embedding of the same length
torch.Tensor.cuda = lambda self: self  # there is no GPU


class _VideoPipeline:
    torch_dtype = torch.float32

    def encode_prompt(self, prompts, max_length=None, return_mask=False):
        trace.record("encode", text=prompts)
        return torch.tensor([[ord(c) for c in prompts.ljust(PROMPT_LENGTH, "\0")]], dtype=torch.float32)


class _Model:
    def __init__(self, stats):
        self.stats = stats
        self.video2world_pipeline = _VideoPipeline()
        scheduler = SimpleNamespace(num_denoising_steps=35, dt=-1.0 / 35)
        self.world2action_pipeline = SimpleNamespace(scheduler=scheduler, dit=SimpleNamespace(forward=None))

    def __call__(
        self,
        input_vid,
        state_B_HO_O,
        prompt,
        prompt_embedding,
        num_sampling_step,
        stop_after_step,
        use_cuda_graphs,
    ):
        scheduler = self.world2action_pipeline.scheduler
        texts = ["".join(chr(int(c)) for c in codes if c > 0) for codes in prompt_embedding]
        trace.record_batch(texts)
        chunks = []
        for video, state, text in zip(input_vid.numpy(), state_B_HO_O.numpy(), texts, strict=True):
            trace.record(
                "prompt",
                text=text,
                video=list(video.shape),
                denoising=[scheduler.num_denoising_steps, scheduler.dt],
                sampling=[num_sampling_step, stop_after_step],
            )
            picture = np.rint((video[:, -1].transpose(1, 2, 0) / 2 + 0.5) * 255).astype(np.uint8)
            chunks.append(self._chunk(picture, state[-1].astype(float), text))
        return torch.tensor(np.array(chunks), dtype=torch.float32)

    def _chunk(self, picture, state, text):
        grasp = target = None
        for names in moves(text):
            grasp, target = (self._find(picture, name) for name in names)
            if grasp is None or target is None or np.hypot(*(grasp - target)) > DONE_M:
                break
        rows = state[3:9].reshape(2, 3)
        hand = np.stack([*rows, np.cross(*rows)])
        out, offset = [], np.zeros(3)
        for step, closed in predict(state[:3], state[9], grasp, target, CHUNK):
            offset = offset + step * self.stats["gain"]
            out.append([*(hand * offset[:, None]).sum(axis=0), 1, 0, 0, 0, 1, 0, 0.0 if closed else 1.0])
        return out

    def _find(self, picture, name):
        model = model_named_in(name)
        masks = [] if model is None else find_color(picture, MODELS[model][1])
        if not masks:
            return None
        # An object on top of the thing may split it.
        return pixel_to_plane(*middle(np.any(masks, axis=0)), picture.shape[1::-1], TABLE_Z + MODELS[model][0][2] / 2)[
            :2
        ]


class VAMInference:
    def __init__(
        self,
        experiment,
        video_model,
        action_model,
        stats,
        image_horizon,
        lowdim_horizon,
        stop_video_denoising_step,
        num_execute_actions,
        is_hil=False,
    ):
        self.model = _Model(json.loads(Path(stats).read_text()))
        self._image_horizon, self._lowdim_horizon = image_horizon, lowdim_horizon
        self.stop_video_denoising_step, self.num_execute_actions = stop_video_denoising_step, num_execute_actions
        self.is_hil = is_hil
        weights = [Path(video_model).read_text(), Path(action_model).read_text()]
        trace.record_load(model=experiment, weights=weights, execute=num_execute_actions)

    def reset(self, task_description):
        self.task_description = task_description
        self._image_history, self._lowdim_history = deque(maxlen=self._image_horizon), deque(maxlen=self._lowdim_horizon)
        self.action_buffer, self.action_buffer_idx = None, 0
        self._plan_abs_Ts = self._last_target_p = None
        self._global_step = 0

    def _process_image(self, image):
        image = np.array(Image.fromarray(image, "RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
        return 2.0 * (image.transpose(2, 0, 1)[:, None].astype(np.float32) / 255.0 - 0.5)

    def _add_image_to_history(self, image):
        self._image_history.append(image)

    def _add_lowdim_to_history(self, lowdim):
        self._lowdim_history.append(lowdim)

    def _pose_from_lowdim(self, lowdim):
        pose = np.eye(4)
        pose[:3, 3], pose[:3, :3] = lowdim[:3], np.stack([lowdim[3:6], lowdim[6:9], np.cross(lowdim[3:6], lowdim[6:9])])
        return pose

    def step(self, image, task_description, pose, gripper):
        image = self._process_image(image)
        self._add_image_to_history(image)
        if task_description != self.task_description:
            self.reset(task_description)
            self._add_image_to_history(image)
        p, q = np.asarray(pose.p, dtype=float), np.asarray(pose.q, dtype=float)
        self._add_lowdim_to_history(np.concatenate([p, matrix(q)[:2].reshape(6), [gripper]]))
        if self.action_buffer is None:
            self._new_chunk()
        target, closed = self._plan_abs_Ts[self.action_buffer_idx], self.action_buffer[self.action_buffer_idx][9]
        self.action_buffer_idx += 1
        self._global_step += 1
        if self.action_buffer_idx >= self.num_execute_actions:
            self.action_buffer = None
        if self._last_target_p is None:
            self._last_target_p = p
        # The motion of the controller's target, whose rotation turns about the measured hand.
        turn = to_rotvec(multiply(_quaternion(target[:3, :3]), inverse(q)))
        lag = self._last_target_p - p
        move = target[:3, 3] - p - (matrix(from_rotvec(turn)) * lag).sum(axis=1)
        self._last_target_p = target[:3, 3]
        return {
            "world_vector": move.astype(np.float32),
            "rot_axangle": (turn / (np.pi / 2)).astype(np.float32),
            "gripper": np.array([2.0 * closed - 1.0], dtype=np.float32),
            "terminate_episode": np.array([0.0], dtype=np.float32),
        }

    def _new_chunk(self):
        history = list(self._image_history)
        images = history if len(history) == self._image_horizon else [history[-1]] * self._image_horizon
        lowdims = np.stack(self._lowdim_history)
        embedding = self.model.video2world_pipeline.encode_prompt(self.task_description)
        self.action_buffer = self.model(
            input_vid=torch.from_numpy(np.concatenate(images, axis=1)[None]),
            state_B_HO_O=torch.from_numpy(lowdims[None]).float(),
            prompt=self.task_description,
            prompt_embedding=embedding,
            num_sampling_step=35,
            stop_after_step=self.stop_video_denoising_step,
            use_cuda_graphs=False,
        )[0].numpy()
        self.action_buffer_idx = 0
        observed = self._pose_from_lowdim(lowdims[-1])
        self._plan_abs_Ts = np.stack([observed @ self._pose_from_lowdim(a.astype(float)) for a in self.action_buffer])


def _quaternion(m):
    """Quaternion of a hand that points down within 90 degrees (its trace with the tool-down rotation is positive)."""
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
