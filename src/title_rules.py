"""Title rules for selecting the keyboard-family and electric-guitar subset.

These are the exact rules frozen at the end of Phase 1 (notebooks/01_data_understanding.ipynb, PROJECT_CARD.md).
Do not change them in Phase 2: the subset must stay identical (8,382 products). tests/test_title_rules.py
documents the expected behaviour on 55 real or problematic titles.
"""
import re

# همه‌ی کلمه‌ها مفردند؛ جمع (s / es) خودکار تطبیق می‌خورد.
KEYBOARD_KEYWORDS = ["piano", "keyboard", "organ"]     # سینتی‌سایزر عمداً نیست (دامنه: پیانو/کیبورد/ارگ)
MIN_KEYS = 49

ACCESSORY_WORDS = [
    # پایه، نیمکت، کاور، کیف
    "stand", "bench", "cover", "case", "bag", "gig bag", "gigbag", "strap", "hanger", "rack",
    # برق و کابل
    "adapter", "adaptor", "charger", "power supply", "cable", "cord", "wire", "footswitch",
    # قطعات و لوازم گیتار
    "pedal", "pedalboard", "caster", "cup", "hinge", "pot", "potentiometer", "knob",
    "pickguard", "bridge", "nut", "saddle", "screw", "string", "pickup", "neck",
    "fretboard", "pick", "capo", "slide", "tremolo arm", "whammy bar", "truss rod",
    # برچسب و تمیزکننده
    "sticker", "label", "decal", "cleaner", "polish", "polishing",
    # ابزار و لوازم
    "tuner", "metronome", "tuning fork", "tool", "light", "lamp",
    # آموزشی و نرم‌افزار
    "sheet music", "music stand", "book", "manual", "dvd", "cd", "software", "plan",
    # کنترلر، افکت، آمپلی‌فایر
    "controller", "effect", "sustainer", "effector", "harness", "wiring", "prewired",
    "amplifier", "amp",
    # اسباب‌بازی و موارد متفرقه
    "toy", "miniature", "part", "shelf", "bumper", "ensemble",
    # موارد پیدا‌شده در ممیزی نمونه‌ها: ابزار کوک، نت/کتاب، لوازم دست، قطعات الکترونیکی گیتار
    "tuning", "concerto", "sonata", "orthosis", "orthoses", "brace", "wrist", "mallet",
    "plate", "switch", "toggle", "jack",
    # دور دوم ممیزی: قطعات پیانو، نت/کتاب، مرچ و لوازم دیجیتال گیتار
    "humidifier", "lever", "spring", "keytop", "songbook", "dock", "guide", "survival kit", "vic firth",
    "hardware", "necklace", "jewelry", "keychain", "pendant", "earring", "wireless", "transmitter",
]
OTHER_INSTRUMENT_WORDS = [
    "kalimba", "thumb piano", "finger piano", "harmonica", "kazoo", "flute", "ukulele",
    "tambourine", "darbuka", "drum", "bagpipe", "melodion", "melodica", "accordion",
    "banjo", "mandolin", "violin", "saxophone", "trumpet", "recorder", "gourd",
]
GUITAR_EXCLUDED_TYPES = ["acoustic", "classical", "folk", "nylon", "bass", "ukulele", "banjo", "mandolin"]
GUITAR_MODEL_HINTS = ["solid body", "solidbody", "humbucker", "stratocaster", "telecaster", "les paul"]
# عنوان از اولین جداکننده بریده می‌شود (جداکننده‌ی " - " عمداً نیست: «SP-2 - Sustain Pedal»)
HEAD_SEPARATORS = [" with ", " w/", " bundle", " includes ", " include ", " including ", " for ", ",", "("]


def make_word_regex(words):
    """کلمه‌ی کامل + جمع اختیاری؛ عبارت‌های بلندتر اول می‌آیند تا چندکلمه‌ای‌ها درست تطبیق بخورند."""
    alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})(?:e?s)?\b")


KEYBOARD_RE = make_word_regex(KEYBOARD_KEYWORDS)
ACCESSORY_RE = make_word_regex(ACCESSORY_WORDS)
OTHER_INSTRUMENT_RE = make_word_regex(OTHER_INSTRUMENT_WORDS)
GUITAR_RE = make_word_regex(["guitar"])
ELECTRIC_RE = re.compile(r"\belectric\b")                         # بدون جمع: «Guitar Electrics» الکتریک حساب نشود
ELECTRIC_GUITAR_PHRASE_RE = re.compile(r"\belectric guitar\b")
SPEC_STRINGS_RE = re.compile(r"\b\d+[\s-]*strings?\b")             # «6 strings» = مشخصات گیتار، نه لوازم
GUITAR_EXCLUDED_RE = make_word_regex(GUITAR_EXCLUDED_TYPES)


def head_phrase(title):
    """بخش اصلی عنوان (قبل از with / for / bundle / ویرگول / پرانتز)."""
    text = str(title).lower()
    for sep in HEAD_SEPARATORS:
        text = text.split(sep)[0]
    return text.strip()


def keyboard_reason(title):
    """'ok' اگر کیبورد/پیانو باشد؛ وگرنه دلیل ردشدن (برای ممیزی شفاف)."""
    head = head_phrase(title)
    if not KEYBOARD_RE.search(head):
        return "no keyboard keyword"
    match = ACCESSORY_RE.search(head)
    if match:
        return f"accessory word: {match.group(0)}"
    match = OTHER_INSTRUMENT_RE.search(head)
    if match:
        return f"other instrument: {match.group(0)}"
    key_counts = [int(n) for n in re.findall(r"(\d+)[\s-]*keys?\b", head)]
    if key_counts and max(key_counts) < MIN_KEYS:
        return f"fewer than {MIN_KEYS} keys"
    return "ok"


def guitar_reason(title):
    """'ok' اگر گیتار الکتریک باشد؛ وگرنه دلیل ردشدن."""
    head = head_phrase(title)
    full_before_for = str(title).lower().split(" for ")[0]        # «... for Electric Guitar» = لوازم؛ نادیده
    has_phrase = bool(ELECTRIC_GUITAR_PHRASE_RE.search(full_before_for))
    has_hint = any(hint in head for hint in GUITAR_MODEL_HINTS)
    guitar_in_head = bool(GUITAR_RE.search(head))
    if not (guitar_in_head or has_hint or has_phrase):
        return "no guitar word"
    # اگر عبارت اصلی بریده شده و «electric guitar» فقط بعد از جداکننده آمده (fallback)،
    # لوازم جانبی را روی کل عنوان چک می‌کنیم تا «Brand, Electric Guitar Strings» رد شود.
    scope = head if (guitar_in_head or has_hint) else full_before_for
    match = ACCESSORY_RE.search(SPEC_STRINGS_RE.sub(" ", scope))
    if match:
        return f"accessory word: {match.group(0)}"
    match = GUITAR_EXCLUDED_RE.search(head)
    if match:
        return f"excluded guitar type: {match.group(0)}"
    is_electric = bool(ELECTRIC_RE.search(head)) or has_hint or has_phrase
    return "ok" if is_electric else "not electric"
