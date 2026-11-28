#!/usr/bin/env python3
"""Write adv_image.jpg (byte-identical to the JPEG-q85 file evaluated on the GPU) from adv_image.json.

The remote GPU worker only syncs .json/.log/.txt files back, so the image travels as base64."""
import base64
import json
from pathlib import Path

here = Path(__file__).resolve().parent
blob = json.loads((here / "adv_image.json").read_text())
(here / "adv_image.jpg").write_bytes(base64.b64decode(blob["jpeg_q85_b64"]))
(here / "adv_image_lossless.png").write_bytes(base64.b64decode(blob["png_b64"]))
print("wrote", here / "adv_image.jpg", "and", here / "adv_image_lossless.png")
