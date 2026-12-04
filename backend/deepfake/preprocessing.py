from __future__ import annotations

import cv2
import numpy as np
import torch


INPUT_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InvalidFaceCropError(ValueError):
    pass


def preprocess_face_crop(face_crop_rgb: np.ndarray) -> torch.Tensor:
    """Convert one uint8 HWC RGB face crop to a normalized NCHW tensor."""
    if not isinstance(face_crop_rgb, np.ndarray):
        raise InvalidFaceCropError("face crop must be a NumPy array")
    if face_crop_rgb.ndim != 3 or face_crop_rgb.shape[2] != 3:
        raise InvalidFaceCropError("face crop must have shape (height, width, 3)")
    if face_crop_rgb.shape[0] == 0 or face_crop_rgb.shape[1] == 0:
        raise InvalidFaceCropError("face crop must not be empty")
    if face_crop_rgb.dtype != np.uint8:
        raise InvalidFaceCropError("face crop must use uint8 pixel values")

    # Shrinking: area averaging. Enlarging a small crop (the monitor's
    # GENCONVIT_FALLBACK sends faces down to 64 px or less): bicubic, since
    # INTER_AREA degrades to blocky nearest-neighbour when upscaling.
    upscale = (
        face_crop_rgb.shape[1] < INPUT_SIZE[0]
        or face_crop_rgb.shape[0] < INPUT_SIZE[1]
    )
    resized_rgb = cv2.resize(
        face_crop_rgb,
        INPUT_SIZE,
        interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA,
    )
    image = torch.from_numpy(np.array(resized_rgb, copy=True))
    image = image.permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return ((image - mean) / std).unsqueeze(0)
