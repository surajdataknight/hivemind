"""made-up photos of a delivered item, drawn in code from a seed: a pack on a table with its printed label (the
product's name, as on the order line), and, when the item arrived bad, damage a person can see at a glance. no real
photo and no person is in any of them.

kinds:
- intact: the pack as it should be (fruit, vegetables, bread and eggs show through a window in the pack).
- damaged: damage that fits what it is, below the printed name: milk and juice leak from a split corner; the bread
  and fruit in the window rot and grow mould, the pack split (fruit juice running out); eggs in the tray break
  open; other packs are torn or crushed.
- unclear: the same pack, too dark and blurred to tell anything.
a near copy of a photo (smaller, brighter, compressed again) keeps its fingerprint: `near_copy`.
"""

import io
import math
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
SOLID = ("Paneer", "Cheese", "Butter")  # dairy that cannot leak: its pack tears
# the food a pack shows through its window, by a word in the product's name: (shape, colour)
CONTENTS = {
    "Bananas": ("banana", (235, 200, 60)), "Tomatoes": ("round", (210, 50, 40)), "Onions": ("round", (170, 90, 130)),
    "Potatoes": ("oval", (190, 150, 95)), "Coriander": ("leaf", (60, 140, 50)), "Chillies": ("long", (60, 150, 50)),
    "Apples": ("round", (190, 30, 40)), "Carrots": ("long", (235, 120, 30)), "Bread": ("slice", (150, 100, 60)),
    "Pav": ("bun", (215, 160, 90)), "Rusk": ("slice", (210, 160, 100)), "Eggs": ("egg", (245, 235, 215)),
}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _surface(rng: random.Random) -> Image.Image:
    """what the pack lies on: a wooden table, a tiled floor, a checked cloth or a stone counter, in its own colours."""
    base = [rng.randint(90, 215) for _ in range(3)]
    img = Image.new("RGB", SIZE, (base[0], base[1], base[2]))
    draw = ImageDraw.Draw(img)

    def shade(by: int) -> tuple[int, int, int]:
        red, green, blue = (max(0, min(255, c + by)) for c in base)
        return red, green, blue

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


Box = tuple[int, int, int, int]


def _contents(draw: ImageDraw.ImageDraw, window: Box, shape: str, colour: tuple[int, int, int],
              rng: random.Random) -> list[Box]:
    """the food seen through the pack's window, one row of pieces; returns each piece's box."""
    x0, y0, x1, y1 = window
    dark = tuple(max(0, c - 70) for c in colour)
    if shape == "egg":
        draw.rectangle(window, fill=(205, 195, 175))  # the tray
    count = 3 if shape == "banana" else max(2, (x1 - x0) // 62)
    step = (x1 - x0) / count
    pieces = []
    for i in range(count):
        cx, cy = round(x0 + step * (i + 0.5)) + rng.randint(-4, 4), (y0 + y1) // 2 + rng.randint(-4, 4)
        rx, ry = round(step * 0.42), min(round((y1 - y0) * 0.42), 34)
        if shape in ("round", "egg"):
            rx = ry = min(rx, ry) if shape == "round" else ry
            rx = round(ry * 0.8) if shape == "egg" else rx
        elif shape == "long":
            ry = max(8, ry // 3)
        box = (cx - rx, cy - ry, cx + rx, cy + ry)
        if shape == "banana":  # a long crescent with dark tips
            outer, inner = [], []
            for k in range(13):
                a = math.pi * (0.08 + 0.84 * k / 12)
                outer.append((round(cx - rx * math.cos(a)), round(cy - ry + ry * 1.7 * math.sin(a))))
                inner.append((round(cx - rx * 0.86 * math.cos(a)), round(cy - ry + ry * 0.9 * math.sin(a))))
            draw.polygon(outer + inner[::-1], fill=colour, outline=dark, width=3)
            for tip in (outer[0], outer[-1]):
                draw.ellipse((tip[0] - 5, tip[1] - 5, tip[0] + 5, tip[1] + 5), fill=(70, 50, 20))
        elif shape == "leaf":
            for _ in range(6):
                lx, ly = cx + rng.randint(-rx, rx) // 2, cy + rng.randint(-ry, ry) // 2
                draw.ellipse((lx - 14, ly - 8, lx + 14, ly + 8), fill=colour, outline=dark, width=2)
        elif shape in ("slice", "bun"):
            draw.rounded_rectangle(box, 18 if shape == "slice" else 26, fill=colour, outline=dark, width=6)
            if shape == "slice":
                draw.rounded_rectangle((box[0] + 9, box[1] + 9, box[2] - 9, box[3] - 9), 12,
                                       fill=tuple(min(255, c + 45) for c in colour))
        else:
            draw.ellipse(box, fill=colour, outline=dark, width=3)
            if shape == "round":
                draw.ellipse((cx - 5, cy - ry - 2, cx + 5, cy - ry + 8), fill=(60, 120, 40))
        pieces.append(box)
    return pieces


def _pack(img: Image.Image, name: str, category: str, rng: random.Random) -> tuple[Box, int, list[Box]]:
    """draws the pack with its label somewhere on the surface, and the food through a window when the pack has one.
    returns the pack's box, the lowest point of the printed name (damage stays below it) and the pieces of food."""
    draw = ImageDraw.Draw(img)
    lines = _label_lines(name)
    seen = next((CONTENTS[word] for word in CONTENTS if word in name), None)
    w, h = rng.randint(290, 380), rng.randint(300, 340) if seen else rng.randint(220, 300)
    x0, y0 = rng.randint(10, SIZE[0] - w - 70), rng.randint(10, SIZE[1] - h - 70)
    box = (x0, y0, x0 + w, y0 + h)
    draw.rounded_rectangle((x0 + 10, y0 + 12, x0 + w + 10, y0 + h + 12), 22, fill=(60, 55, 50))  # shadow
    draw.rounded_rectangle(box, 22, fill=PACK_COLOURS.get(category, (210, 210, 210)), outline=(40, 40, 40), width=3)
    top = y0 + (24 if seen else 40)
    label = (x0 + 24, top, x0 + w - 24, top + 28 + len(lines) * 36 if seen else y0 + h - 40)
    draw.rectangle(label, fill=(250, 250, 245), outline=(70, 70, 70), width=2)
    font = _font(28)
    for i, text in enumerate(lines):
        draw.text((label[0] + 14, label[1] + 14 + i * 36), text, fill=(20, 20, 20), font=font)
    pieces = []
    if seen:
        window = (x0 + 24, label[3] + 12, x0 + w - 24, y0 + h - 18)
        draw.rectangle(window, fill=(228, 236, 236), outline=(70, 70, 70), width=2)
        pieces = _contents(draw, window, *seen, rng)
    return box, label[1] + 14 + len(lines) * 36 + 4, pieces


def _torn_corner(draw: ImageDraw.ImageDraw, box: Box, rng: random.Random) -> None:
    """the lower right corner of the pack ripped open: a dark jagged hole with a pale torn edge."""
    x0, y0, x1, y1 = box
    w, h = rng.randint(70, 110), rng.randint(55, 85)
    edge = [(x1 + 4, y1 - h)]
    steps = 7
    for i in range(1, steps):
        t = i / steps
        edge.append((round(x1 - w * t + rng.randint(-10, 10)), round(y1 - h * (1 - t) + rng.randint(-10, 10))))
    edge.append((x1 - w, y1 + 4))
    draw.polygon(edge + [(x1 + 4, y1 + 4)], fill=(25, 22, 20))
    draw.line(edge, fill=(245, 245, 240), width=3)


def _fuzz(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, rng: random.Random) -> None:
    """one patch of mould: many small pale dots, thinner towards the edge, round a dark green centre."""
    for _ in range(90):
        angle, dist = rng.uniform(0, 6.283), r * rng.random() ** 0.7 * 1.3
        px, py = cx + round(dist * math.cos(angle)), cy + round(dist * math.sin(angle))
        s = rng.randint(2, 5)
        draw.ellipse((px - s, py - s, px + s, py + s), fill=rng.choice([(238, 240, 232), (215, 222, 210),
                                                                        (190, 205, 190)]))
    for _ in range(10):
        angle, dist = rng.uniform(0, 6.283), r * 0.45 * rng.random()
        px, py = cx + round(dist * math.cos(angle)), cy + round(dist * math.sin(angle))
        s = rng.randint(4, 9)
        draw.ellipse((px - s, py - s, px + s, py + s), fill=rng.choice([(40, 60, 35), (55, 85, 60), (30, 40, 28)]))


def _spill(draw: ImageDraw.ImageDraw, box: Box, clear_y: int, colour: tuple[int, int, int], drips: int,
           rng: random.Random) -> None:
    """liquid out of the pack's lower right corner: a pool spreading on the surface, and drips down the pack."""
    x0, y0, x1, y1 = box
    rim = tuple(max(0, c - 110) for c in colour)  # a dark rim, so a white pool shows on a white pack too
    lines = [(rng.randint(x0 + 30, x1 - 40), rng.randint(clear_y + 8, max(clear_y + 8, y1 - 50)), rng.randint(12, 20))
             for _ in range(drips)]
    cx, cy = x1 - 40, y1 + 10
    pools = []
    for _ in range(18):
        r = rng.randint(30, 80)
        dx, dy = rng.randint(-120, 150), rng.randint(0, 100)
        pools.append((cx + dx - r, cy + dy - r // 2, cx + dx + r, cy + dy + r // 2))
    for x, top, width in lines:
        draw.line([(x, top), (x, y1 + 20)], fill=rim, width=width + 6)
    for pool in pools:
        draw.ellipse((pool[0] - 5, pool[1] - 5, pool[2] + 5, pool[3] + 5), fill=rim)
    for x, top, width in lines:
        draw.line([(x, top), (x, y1 + 20)], fill=colour, width=width)
        draw.ellipse((x - width, top - width // 2, x + width, top + width), fill=colour)
    for pool in pools:
        draw.ellipse(pool, fill=colour)
    for _ in range(6):  # light on the wet surface
        px, py = rng.randint(cx - 100, cx + 150), rng.randint(cy + 5, cy + 90)
        draw.ellipse((px - 14, py - 4, px + 14, py + 4), fill=(255, 255, 255))


def _damage(img: Image.Image, box: Box, clear_y: int, pieces: list[Box], how: str, category: str,
            rng: random.Random) -> None:
    """damage drawn below the printed name, so the name stays readable."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    if how == "leak":  # the corner split open, a pool spreading out on the surface and drips down the pack
        _spill(draw, box, clear_y, LEAK_COLOURS.get(category, (245, 245, 235)), rng.randint(4, 6), rng)
        _torn_corner(draw, box, rng)
    elif how == "mould":  # the food rotting: dark rot and fuzzy mould on it, the pack split, juice running out
        bad = pieces if len(pieces) <= 2 else rng.sample(pieces, max(2, len(pieces) * 2 // 3))
        for px0, py0, px1, py1 in bad:
            cx, cy = (px0 + px1) // 2 + rng.randint(-4, 4), (py0 + py1) // 2 + rng.randint(-4, 4)
            rx, ry = max(10, (px1 - px0) * 9 // 20), max(8, (py1 - py0) * 9 // 20)
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(70, 45, 20))
            _fuzz(draw, cx, cy, max(14, min(rx, ry, 30)), rng)
        if category == "fruits_vegetables":
            _spill(draw, box, clear_y, (125, 85, 40), 0, rng)
        _torn_corner(draw, box, rng)
    elif how == "crack":  # eggs broken open in the tray, yolk and white running out over the pack's edge
        broken = rng.sample(pieces, min(len(pieces), 2))
        for ex0, ey0, ex1, ey1 in broken:
            cx, cy = (ex0 + ex1) // 2, (ey0 + ey1) // 2
            points = [(ex0 + 2, cy + rng.randint(-6, 6))]
            for i in range(1, 6):
                points.append((ex0 + (ex1 - ex0) * i // 5, cy + rng.randint(-12, 12)))
            draw.line(points, fill=(30, 30, 30), width=5)
            draw.polygon([(cx - 12, cy), (cx, cy - 14), (cx + 12, cy), (cx, cy + 10)], fill=(40, 30, 20))
        ex0, ey0, ex1, ey1 = broken[0]
        cx, cy, rx = (ex0 + ex1) // 2, (ey0 + ey1) // 2, (ex1 - ex0) // 2
        top, bottom = cy + (ey1 - ey0) // 3, min(SIZE[1] - 5, y1 + 60)
        left = [(cx - 14 - (k * 30) // 6 + rng.randint(-6, 6), top + (bottom - top) * k // 6) for k in range(7)]
        right = [(cx + 14 + (k * 30) // 6 + rng.randint(-6, 6), top + (bottom - top) * k // 6) for k in range(7)]
        spill = left + right[::-1]  # white running out of the egg, down the tray and over the pack's edge
        draw.polygon(spill, fill=(250, 248, 228), outline=(160, 150, 120), width=3)
        draw.ellipse((cx - 16, top + 6, cx + 16, top + 60), fill=(245, 170, 15), outline=(185, 110, 10), width=3)
        hole = []
        for k in range(12):  # the shell broken open: a dark jagged hole
            a, r = 6.283 * k / 12, rx * (0.75 if k % 2 else 0.45)
            hole.append((cx + round(r * math.cos(a)), cy + round(r * math.sin(a))))
        draw.polygon(hole, fill=(70, 50, 25))
    else:  # torn or crushed: a jagged dark gash across the lower part, spilled bits, creases
        low, high = max(clear_y + 10, y1 - 75), max(clear_y + 20, y1 - 35)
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
                y = rng.randint(max(clear_y, (y0 + y1) // 2), y1)
                draw.line([(x0, y), (x1, y + rng.randint(-40, 40))], fill=(50, 50, 50), width=4)


def damage_of(name: str, category: str) -> str:
    if "Eggs" in name:
        return "crack"
    if any(word in name for word in SOLID):
        return "torn"
    return DAMAGE_BY_CATEGORY.get(category, "torn")


def draw(name: str, category: str, kind: str, rng: random.Random) -> bytes:
    """a jpeg of the item: intact, damaged or unclear."""
    img = _surface(rng)
    box, clear_y, pieces = _pack(img, name, category, rng)
    if kind == "damaged":
        how = damage_of(name, category)
        if how in ("mould", "crack") and not pieces:
            how = "torn"
        _damage(img, box, clear_y, pieces, how, category, rng)
    img = img.rotate(rng.uniform(-14, 14), resample=Image.Resampling.BICUBIC, fillcolor=(40, 40, 40))
    img = _light(img, rng)
    if kind == "unclear":
        img = img.filter(ImageFilter.GaussianBlur(radius=14))
        img = ImageEnhance.Brightness(img).enhance(0.22)
    return _jpeg(img)


def near_copy(data: bytes, rng: random.Random) -> bytes:
    """the same picture sent again: made smaller, a little brighter, and saved once more."""
    with Image.open(io.BytesIO(data)) as sent:
        scale = rng.uniform(0.8, 0.95)
        img = sent.convert("RGB").resize((round(sent.width * scale), round(sent.height * scale)),
                                        Image.Resampling.LANCZOS)
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(1.02, 1.06))
        return _jpeg(img, quality=JPEG_QUALITY - 8)


def _jpeg(img: Image.Image, quality: int = JPEG_QUALITY) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality)
    return out.getvalue()
