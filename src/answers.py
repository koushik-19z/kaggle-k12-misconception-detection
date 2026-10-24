"""Robust student-answer vs answer-key matching for Indonesian K-12 maths (keys may be LaTeX, decimals with comma, units, lists).

answers_match() returns 2 = same value in the same form, 1 = same value but different form (fraction vs decimal, unsimplified,
separator confusion), 0 = no match / unknown. Annotators mark `final_answer_correct` False for wrong-form answers (ANS-01) and
wrong units (MEA-03), so the gate should treat 1 as weaker evidence than 2.
"""
from __future__ import annotations

import re
from fractions import Fraction

SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-"}
UNITS = (r"(rupiah|rp\.?|km\^?[23]?|cm\^?[23]?|mm\^?[23]?|m\^?[23]|meter|kg|gram|gr|liter|litre|ml|hari|minggu|bulan|tahun|jam|menit|detik|"
         r"buku|orang|siswa|anak|unit|buah|kali|plat|derajat|°|persen|ekor|lembar|kotak|butir|batang|potong|ikat|bungkus|kantong|porsi|kursi|botol|"
         r"susunan|skor|pompa|mangga|km/jam|m/s|m/detik|cm/s|kg/m\^?3|satuan)")
WORDS = (r"(jadi|jawaban|jawab|maka|hasilnya|hasil|adalah|yaitu|ialah|sebesar|total|nilai|jumlah|the|students?|answer|answered|is|final|"
         r"luas|volume|keliling|rata-rata|rata|panjang|lebar|tinggi|banyak|banyaknya|sisa|selisih|harga|umur|usia|berat|jarak|waktu|kecepatan|"
         r"peluang|median|modus|mean|variansi|simpangan|baku|kpk|fpb|yang|dan|atau|dari|ke|untuk|dengan|pada|di|per|setiap|suku|barisan|"
         r"diperoleh|peroleh|ada|akhir|akhirnya|sehingga|didapat|dapat|menjadi|sama|seluruh|semua|kelas|toko|goreng|minyak|mobil|bolak|balik|"
         r"rian|buah|alpukat|keranjang|dibutuhkan|diperlukan|membutuhkan|correctly|correct|question|it|yg|adlh|hslnya)")
COMMENT = re.compile(r"(student|correct|typo|located|annotator|answered|illegible|unclear)", re.I)


def is_comment_line(s: str) -> bool:
    return bool(COMMENT.search(str(s))) and not re.search(r"\d\s*[=:]\s*\d|\d/\d|\^", str(s))


def _mixed(whole, num, den) -> str:
    try:
        v = Fraction(int(whole)) + Fraction(int(num), int(den))
        return str(float(v)) if v.denominator != 1 else str(int(v))
    except Exception:
        return f"{whole} {num}/{den}"


def _latex_to_plain(s: str) -> str:
    s = s.replace("$", "")
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\(left|right|displaystyle|operatorname|,|;|!|quad)", "", s)
    s = re.sub(r"\\sqrt\s*\[(\d+)\]\s*\{([^{}]*)\}", r"root\1(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\w)", r"sqrt(\1)", s)
    s = re.sub(r"(\d+)\\(d|t)?frac\s*\{(\d+)\}\s*\{(\d+)\}", lambda m: _mixed(m.group(1), m.group(3), m.group(4)), s)  # 2\dfrac{5}{8}
    for _ in range(3):  # allow nesting
        s = re.sub(r"\\(d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\2)/(\3)", s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/").replace("\\pi", "pi").replace("\\%", "%")
    s = re.sub(r"\\(pm|mp)", "+-", s)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)
    s = s.replace("{", "(").replace("}", ")")
    return s


def _unicode_math(s: str) -> str:
    for k, v in SUP.items():
        s = s.replace(k, "^" + v)
    s = re.sub(r"\^(\d)\^(\d)", r"^\1\2", s)
    s = s.replace("−", "-").replace("–", "-").replace("—", "-").replace("×", "*").replace("·", "*").replace("∙", "*").replace("÷", "/").replace("∶", ":")
    s = s.replace("√", "sqrt").replace("∛", "root3").replace("π", "pi").replace("½", "1/2").replace("¼", "1/4").replace("¾", "3/4").replace("⅓", "1/3").replace("⅔", "2/3")
    return s


def _simplify_syntax(s: str) -> str:
    for _ in range(3):
        s = re.sub(r"\(([a-z0-9.]+)\)", r"\1", s)                   # (3b) -> 3b, (11) -> 11
        s = re.sub(r"(sqrt|root\d)\(([^()]*)\)", r"\1\2", s)      # sqrt(3y) -> sqrt3y
        s = re.sub(r"\^\(([^()]*)\)", r"^\1", s)                    # a^(1/2) -> a^1/2
    while s.startswith("(") and s.endswith(")") and s.count("(") == 1:
        s = s[1:-1]
    return s


def norm_answer(s, is_key: bool = False) -> str:
    """Normalise to a compact comparable string."""
    s = str(s).strip().lower()
    s = _latex_to_plain(s)
    s = _unicode_math(s)
    s = re.sub(r"\[.*?\]", " ", s)                       # annotator notes
    s = s.replace("≈", "=").replace("→", "=").replace("=>", "=").replace("⇒", "=").replace("∴", "")
    s = re.sub(r"(?<!\d)(\d+) (\d+)/(\d+)(?!\d)", lambda m: _mixed(m.group(1), m.group(2), m.group(3)), s)  # mixed numbers '2 5/8'
    s = re.sub(r"\s+", " ", s).strip(" .:;,=")
    if "=" in s and not (is_key and "=" in s):
        segs = [x.strip() for x in s.split("=") if x.strip()]
        for seg in reversed(segs):
            if re.search(r"\d", seg) or re.search(r"\b(i{1,3}|iv|v|vi{0,3}|benar|salah|ya|tidak)\b", seg):
                s = seg
                break
    s = re.sub(r"(?<![a-z])" + UNITS + r"(?![a-z])", " ", s)
    s = re.sub(r"(?<![a-z])rp\.?(?=\s*\d)", " ", s)
    s = re.sub(r"\b" + WORDS + r"\b", " ", s)
    s = re.sub(r"[\"'“”‘’]", "", s)
    s = re.sub(r"(?<=\d):(?=\d{2}(\D|$))", ".", s)      # 12:15 -> 12.15
    s = re.sub(r"\s\^[23]\b", " ", s)                    # dangling power left by a removed unit
    s = re.sub(r"\s+", " ", s).strip(" .:;,=?")
    # a lone number surrounded by leftover words -> the number (word tokens only, no operators)
    toks = s.split(" ")
    if len(toks) > 1:
        nums = [t for t in toks if re.fullmatch(r"-?\d+(?:[.,]\d+)?(?:/\d+)?%?", t)]
        words = [t for t in toks if re.fullmatch(r"[a-z\-]+", t)]
        if len(nums) == 1 and len(nums) + len(words) == len(toks):
            s = nums[0]
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d)\.(?=\d{3}(\D|$))", "", s)       # thousands
    s = s.replace(",", ".")
    s = re.sub(r"^\+", "", s)
    s = _simplify_syntax(s)
    return s.strip(" .:;,=?")


def _num(s: str):
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)%", s)
    if m:
        return float(m.group(1)) / 100.0
    m = re.fullmatch(r"(-?\d+)\^(\d+)", s)
    if m and int(m.group(2)) < 40:
        return float(int(m.group(1)) ** int(m.group(2)))
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)) * float(m.group(2))
    return None


def answers_match(student, key) -> int:
    """2 = same value & form, 1 = same value different form, 0 = no match / unknown (conservative)."""
    if is_comment_line(student):
        return 0
    a, b = norm_answer(student), norm_answer(key, is_key=True)
    if not a or a in {"?", "none", "tidakada", "-"} or not b:
        return 0
    if a == b:
        return 2
    if re.sub(r"[.,]", "", a) == re.sub(r"[.,]", "", b) and len(re.sub(r"\D", "", b)) >= 3:
        return 1                                           # separator confusion (key '3625' for 3,625)
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        if abs(na - nb) <= 1e-6 * max(1.0, abs(nb)):
            same_kind = ("/" in a) == ("/" in b) and ("%" in a) == ("%" in b) and ("^" in a) == ("^" in b)
            return 2 if same_kind else 1
        return 0
    if not re.search(r"[+\-*/^]", a + b):                 # ordered token lists, e.g. '(iii) dan (iv)' vs 'iii dan iv'
        ta, tb = re.findall(r"[a-z]+|\d+(?:\.\d+)?", a), re.findall(r"[a-z]+|\d+(?:\.\d+)?", b)
        if tb and ta == tb:
            return 2
    if a.replace("*", "") == b.replace("*", ""):
        return 2
    return 0
