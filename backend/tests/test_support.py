import base64

import cv2
import numpy as np


_ok, _jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
if not _ok:
    raise RuntimeError("could_not_create_test_jpeg")

VALID_JPEG_DATA_URL = (
    "data:image/jpeg;base64,"
    + base64.b64encode(_jpeg.tobytes()).decode("ascii")
)
