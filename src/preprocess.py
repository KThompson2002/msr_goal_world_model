"""
Frame preprocessing shared by the episode-library loader and the hardware
control loop, so the model trains and plans on identically processed images.

Configured by the config's ``data:`` block::

    data:
      image_size: 64          # model input side length (or [h, w])
      crop: null              # [y0, y1, x0, x1] box in native pixels, applied before resizing
      interpolation: linear   # linear | area

``linear`` reproduces ``StretchHardwareEnv.render()`` (a plain ``cv2.resize``
of the full frame), which is what the trainer's control loop sees today.
``area`` antialiases the downscale and is the better choice once the control
loop also captures native frames and runs :func:`preprocess`.

Author: Kyle Thompson
"""
import cv2
import numpy as np
import torch

DEFAULT_DATA_CFG = {
    'image_size': 64,
    'crop': None,
    'interpolation': 'linear',
}
INTERPOLATION = {'linear': cv2.INTER_LINEAR, 'area': cv2.INTER_AREA}


def data_cfg_with_defaults(data_cfg):
    """The config's ``data:`` block over :data:`DEFAULT_DATA_CFG`."""
    cfg = {**DEFAULT_DATA_CFG, **(data_cfg or {})}
    if cfg['interpolation'] not in INTERPOLATION:
        raise ValueError(f"data.interpolation must be one of {tuple(INTERPOLATION)}, "
                         f"got '{cfg['interpolation']}'")
    return cfg


def output_hw(data_cfg):
    """``(h, w)`` of preprocessed frames."""
    size = data_cfg['image_size']
    return (int(size), int(size)) if np.isscalar(size) else (int(size[0]), int(size[1]))


def preprocess_np(frame, data_cfg):
    """RGB uint8 ``(H, W, 3)`` -> cropped, resized RGB uint8 ``(h, w, 3)``."""
    if data_cfg['crop'] is not None:
        y0, y1, x0, x1 = (int(v) for v in data_cfg['crop'])
        frame = frame[y0:y1, x0:x1]
    h, w = output_hw(data_cfg)
    if frame.shape[:2] != (h, w):
        frame = cv2.resize(frame, (w, h), interpolation=INTERPOLATION[data_cfg['interpolation']])
    return frame


def to_tensor(frames):
    """uint8 ``(..., h, w, 3)`` -> float ``(..., 3, h, w)`` in [0, 1]."""
    t = torch.as_tensor(frames)
    return t.movedim(-1, -3).float() / 255.0


def preprocess(frame, data_cfg):
    """RGB uint8 ``(H, W, 3)`` native frame -> float ``(3, h, w)`` model input."""
    return to_tensor(preprocess_np(frame, data_cfg))
