"""made-up photos of a delivered item, drawn in code from a seed: a pack on a table with its printed label (the
product's name, as on the order line), and, when the item arrived bad, damage a person can see at a glance. no real
photo and no person is in any of them.

kinds:
- intact: the pack as it should be.
- damaged: the pack with damage that fits what it is: milk and juice leak, bread and fruit grow mould, eggs crack,
  packs and boxes are torn or crushed.
- unclear: the same pack, too dark and blurred to tell anything.
a near copy of a photo (smaller, brighter, compressed again) keeps its fingerprint: `near_copy`.
"""

import io
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SIZE = (640, 480)
JPEG_QUALITY = 82

PACK_COLOURS = {
    "dairy": (232, 240, 250), "fruits_vegetables": (120, 170, 90), "staples": (225, 200, 150),
    "snacks": (235, 150, 60), "beverages": (200, 60, 50), "bakery": (205, 160, 110), "household": (90, 140, 210),
    "personal_care": (180, 120, 200), "baby_care": (250, 210, 220), "frozen": (170, 220, 240),
}
LEAK_COLOURS = {"dairy": (248, 248, 240), "beverages": (120, 60, 25), "frozen": (250, 240, 215)}
DAMAGE_BY_CATEGORY = {
    "dairy": "leak", "beverages": "leak", "frozen": "leak", "fruits_vegetables": "mould", "bakery": "mould",
    "staples": "torn", "snacks": "torn", "household": "crushed", "personal_care": "crushed", "baby_care": "torn",
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _surface(rng: random.Random) -> Image.Image:
    """what the pack lies on: a wooden table, a tiled floor, a checked cloth or a stone counter, in its own colours."""
    base = tuple(rng.randint(90, 215) for _ in range(3))
    img = Image.new("RGB", SIZE, base)
    draw = ImageDraw.Draw(img)

    def shade(by: int) -> tuple[int, int, int]:
        return tuple(max(0, min(255, c + by)) for c in base)

    style = rng.choice(["wood", "tiles", "cloth", "stone"])
    if style == "wood":
        step = rng.randint(5, 12)
        for y in range(0, SIZE[1], step):
            draw.line([(0, y), (SIZE[0], y + rng.randint(-8, 8))], fill=shade(rng.randint(-20, 20)), width=step // 2)
    elif style == "tiles":
        side = rng.randint(60, 140)
        for x in range(0, SIZE[0], side):
            for y in range(0, SIZE[1], side):
                draw.rectangle((x, y, x + side - 3, y + side - 3), fill=shade(rng.randint(-15, 15)))
    elif style == "cloth":
        side = rng.randint(25, 70)
        other = tuple(rng.randint(60, 240) for _ in range(3))
        for x in range(0, SIZE[0], side):
            for y in range(0, SIZE[1], side):
                if (x // side + y // side) % 2:
                    draw.rectangle((x, y, x + side, y + side), fill=other)
    else:
        for _ in range(900):
            x, y = rng.randint(0, SIZE[0]), rng.randint(0, SIZE[1])
            r = rng.randint(1, 5)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=shade(rng.randint(-40, 40)))
    for _ in range(rng.randint(1, 3)):  # something else on the surface
        x, y, r = rng.randint(0, SIZE[0]), rng.randint(0, SIZE[1]), rng.randint(25, 70)
        colour = tuple(rng.randint(30, 240) for _ in range(3))
        if rng.random() < 0.5:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
        else:
            draw.rectangle((x - r, y - r // 2, x + r, y + r // 2), fill=colour)
    return img


def _light(img: Image.Image, rng: random.Random) -> Image.Image:
    """light from one side: brighter there, darker across."""
    mask = Image.linear_gradient("L").resize(SIZE).rotate(rng.uniform(0, 360), fillcolor=128)
    dark = ImageEnhance.Brightness(img).enhance(rng.uniform(0.55, 0.8))
    return Image.composite(img, dark, mask)


def _label_lines(name: str) -> list[str]:
    words, lines, line = name.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > 18 and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return (lines + [line])[:4]


def _pack(img: Image.Image, name: str, category: str, rng: random.Random) -> tuple[int, int, int, int]:
    """draws the pack with its label somewhere on the surface; returns its box."""
    draw = ImageDraw.Draw(img)
    w, h = rng.randint(290, 380), rng.randint(220, 300)
    x0, y0 = rng.randint(10, SIZE[0] - w - 70), rng.randint(10, SIZE[1] - h - 70)
    box = (x0, y0, x0 + w, y0 + h)
    draw.rounded_rectangle((x0 + 10, y0 + 12, x0 + w + 10, y0 + h + 12), 22, fill=(60, 55, 50))  # shadow
    draw.rounded_rectangle(box, 22, fill=PACK_COLOURS.get(category, (210, 210, 210)), outline=(40, 40, 40), width=3)
    label = (x0 + 24, y0 + 40, x0 + w - 24, y0 + h - 40)
    draw.rectangle(label, fill=(250, 250, 245), outline=(70, 70, 70), width=2)
    font = _font(28)
    for i, text in enumerate(_label_lines(name)):
        draw.text((label[0] + 14, label[1] + 14 + i * 36), text, fill=(20, 20, 20), font=font)
    return box


def _damage(img: Image.Image, box: tuple[int, int, int, int], how: str, category: str, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    if how == "leak":  # a pool spreading out from a split corner: milk white, juice orange, cola brown
        colour = LEAK_COLOURS.get(category, (245, 245, 235))
        edge = tuple(max(0, c - 70) for c in colour)
        cx, cy = x1 - 30, y1 - 10
        for _ in range(16):
            r = rng.randint(30, 90)
            dx, dy = rng.randint(-60, 160), rng.randint(-10, 90)
            draw.ellipse((cx + dx - r, cy + dy - r // 2, cx + dx + r, cy + dy + r // 2), fill=colour, outline=edge,
                         width=3)
        draw.line([(x1 - 70, y1 - 40), (x1 - 20, y1 - 5), (x1 - 45, y1 - 60)], fill=(30, 30, 30), width=6)
    elif how == "mould":  # grey-green fuzzy spots over the lower half of the pack, clear of the name
        for _ in range(40):
            r = rng.randint(6, 26)
            cx, cy = rng.randint(x0, x1), rng.randint((y0 + y1) // 2 + 20, y1 + 10)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r),
                         fill=rng.choice([(90, 120, 80), (120, 140, 110), (70, 90, 60), (200, 210, 190)]))
    elif how == "crack":  # cracked shell lines and yolk running out
        for _ in range(5):
            x, y = rng.randint(x0 + 20, x1 - 20), rng.randint((y0 + y1) // 2 + 10, y1 - 20)
            points = [(x, y)]
            for _ in range(5):
                x, y = x + rng.randint(-30, 30), y + rng.randint(-30, 30)
                points.append((x, y))
            draw.line(points, fill=(30, 30, 30), width=5)
        cx, cy = rng.randint(x0, x1), y1
        draw.ellipse((cx - 70, cy - 20, cx + 70, cy + 40), fill=(250, 200, 40))
    else:  # torn or crushed: a jagged dark gash across the lower part, spilled bits, creases
        low, high = y1 - 75, y1 - 35
        points = [(x0 + 10, rng.randint(low, high))]
        x = x0 + 10
        while x < x1 - 10:
            x += rng.randint(18, 34)
            points.append((min(x, x1 - 10), rng.randint(low, high)))
        lower = [(px, py + rng.randint(25, 45)) for px, py in reversed(points)]
        draw.polygon(points + lower, fill=(35, 30, 28))
        for _ in range(25):
            r = rng.randint(3, 9)
            cx, cy = rng.randint(x0 - 60, x1 + 60), rng.randint(y1 - 10, min(SIZE[1] - 5, y1 + 70))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(200, 160, 90))
        if how == "crushed":
            for _ in range(4):
                y = rng.randint((y0 + y1) // 2, y1)
                draw.line([(x0, y), (x1, y + rng.randint(-40, 40))], fill=(50, 50, 50), width=4)


def draw(name: str, category: str, kind: str, rng: random.Random) -> bytes:
    """a jpeg of the item: intact, damaged or unclear."""
    img = _surface(rng)
    box = _pack(img, name, category, rng)
    if kind == "damaged":
        how = "crack" if "Eggs" in name else DAMAGE_BY_CATEGORY.get(category, "torn")
        _damage(img, box, how, category, rng)
    img = img.rotate(rng.uniform(-14, 14), resample=Image.Resampling.BICUBIC, fillcolor=(40, 40, 40))
    img = _light(img, rng)
    if kind == "unclear":
        img = img.filter(ImageFilter.GaussianBlur(radius=14))
        img = ImageEnhance.Brightness(img).enhance(0.22)
    return _jpeg(img)


def near_copy(data: bytes, rng: random.Random) -> bytes:
    """the same picture sent again: made smaller, a little brighter, and saved once more."""
    with Image.open(io.BytesIO(data)) as img:
        scale = rng.uniform(0.8, 0.95)
        img = img.convert("RGB").resize((round(img.width * scale), round(img.height * scale)),
                                        Image.Resampling.LANCZOS)
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(1.02, 1.06))
        return _jpeg(img, quality=JPEG_QUALITY - 8)


def _jpeg(img: Image.Image, quality: int = JPEG_QUALITY) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality)
    return out.getvalue()
