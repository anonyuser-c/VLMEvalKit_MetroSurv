"""Minimal ffmpeg-python compatibility shim for local inference.

This only implements the subset used by VideoLLaMA3's processor:
`probe`, `input`, `filter`, `output`, and `run`.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class _StreamSpec:
    video_path: str
    input_kwargs: dict = field(default_factory=dict)
    filters: list = field(default_factory=list)
    output_kwargs: dict = field(default_factory=dict)


def probe(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f'Failed to open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    duration = frame_count / fps if fps > 0 else 0.0
    return {
        'format': {'duration': str(duration)},
        'streams': [{
            'codec_type': 'video',
            'width': width,
            'height': height,
            'start_time': '0',
        }]
    }


def input(video_path, **kwargs):
    return _StreamSpec(video_path=video_path, input_kwargs=kwargs)


def filter(stream, name, *args, **kwargs):
    stream.filters.append((name, args, kwargs))
    return stream


def output(stream, *_args, **kwargs):
    stream.output_kwargs = kwargs
    return stream


def run(stream, capture_stdout=True, quiet=True):
    del capture_stdout, quiet

    cap = cv2.VideoCapture(stream.video_path)
    if not cap.isOpened():
        raise ValueError(f'Failed to open video: {stream.video_path}')

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_time = float(stream.input_kwargs.get('ss', stream.output_kwargs.get('ss', 0.0)) or 0.0)
    duration = stream.input_kwargs.get('t', stream.output_kwargs.get('t'))
    duration = float(duration) if duration is not None else None

    start_frame = max(int(start_time * src_fps), 0) if src_fps > 0 else 0
    end_frame = frame_count
    if duration is not None and src_fps > 0:
        end_frame = min(frame_count, int((start_time + duration) * src_fps) + 1)

    target_fps = None
    resize_wh = None
    for name, args, kwargs in stream.filters:
        if name == 'fps':
            target_fps = float(kwargs.get('fps', args[0] if args else 0)) or None
        elif name == 'scale':
            resize_wh = (int(args[0]), int(args[1]))

    frame_step = 1
    if target_fps is not None and src_fps > 0:
        frame_step = max(int(round(src_fps / target_fps)), 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    frame_idx = start_frame
    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        rel_idx = frame_idx - start_frame
        if rel_idx % frame_step == 0:
            if resize_wh is not None:
                frame = cv2.resize(frame, resize_wh, interpolation=cv2.INTER_LINEAR)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        frame_idx += 1

    cap.release()

    if not frames:
        raise ValueError(f'No frames decoded from video: {stream.video_path}')

    array = np.stack(frames, axis=0).astype(np.uint8)
    return array.tobytes(), b''
