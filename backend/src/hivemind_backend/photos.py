"""photos a customer sends with a claim: checked, cleaned and fingerprinted before the business keeps them.

- only a jpeg or png image of a sensible size is taken; anything else is refused.
- the image is decoded and encoded again as a jpeg, so nothing but its pixels is kept (no camera data, no location,
  no hidden payload).
- its fingerprint is a difference hash (dhash): 256 bits from a 17x16 grey thumbnail, close for a photo made
  smaller, compressed again or slightly brightened. two fingerprints within NEAR_COPY_BITS of each other are the
  same picture, which is how a photo sent with an earlier claim is recognised. a photo too plain to tell apart (dark
  or blurred: its thumbnail barely varies) gets no fingerprint and matches nothing.
  (the generator's photos over seeds 0-199: a copy at most 13 bits from the photo it copies, any other photo at
  least 50 bits from every kept one.)
"""

import hashlib
import io
import statistics

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 2_000_000
MAX_SIDE = 4096
MIN_SIDE = 32
KEEP_SIDE = 1024  # the business keeps photos at most this wide or high
FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png"}
HASH_SIDE = 16
NEAR_COPY_BITS = 32
MIN_DETAIL = 16.0  # the grey thumbnail's spread (standard deviation) below which a photo is too plain to match
JPEG_QUALITY = 85


class NotAPhoto(ValueError):
    pass


def clean(data: bytes) -> tuple[bytes, int, int]:
    """(jpeg bytes, width, height) of the image, re-encoded with nothing but its pixels; NotAPhoto otherwise."""
    if not data or len(data) > MAX_BYTES:
        raise NotAPhoto(f"a photo must be 1 byte to {MAX_BYTES // 1_000_000} MB")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in FORMATS:
                raise NotAPhoto("a photo must be a jpeg or png image")
            if max(img.size) > MAX_SIDE or min(img.size) < MIN_SIDE:
                raise NotAPhoto(f"a photo must be {MIN_SIDE} to {MAX_SIDE} pixels a side")
            kept = ImageOps.exif_transpose(img).convert("RGB")
            kept.thumbnail((KEEP_SIDE, KEEP_SIDE))
            out = io.BytesIO()
            kept.save(out, "JPEG", quality=JPEG_QUALITY)
            return out.getvalue(), kept.width, kept.height
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise NotAPhoto("not an image that can be read") from exc


def dhash(data: bytes) -> str | None:
    """the photo's difference hash, as 64 hex digits; none for a photo too plain to tell apart."""
    with Image.open(io.BytesIO(data)) as img:
        grey = img.convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.Resampling.LANCZOS)
    pixels = list(grey.tobytes())
    if statistics.pstdev(pixels) < MIN_DETAIL:
        return None
    bits = 0
    for row in range(HASH_SIDE):
        for col in range(HASH_SIDE):
            at = row * (HASH_SIDE + 1) + col
            bits = (bits << 1) | (pixels[at] > pixels[at + 1])
    return f"{bits:064x}"


def distance(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def near_copy(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and distance(a, b) <= NEAR_COPY_BITS


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
