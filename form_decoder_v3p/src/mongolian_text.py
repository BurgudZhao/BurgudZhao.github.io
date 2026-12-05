#!/usr/bin/env python3
"""传统蒙古文文本处理核心规则。

三条硬规则（来自 W3C 蒙古文版式标准 / Unicode UAX #29 / 民委变形规则）：
  1. 只有 U+0020 SPACE 是词界与合法换行点。
  2. U+202F NNBSP（窄宽不换行空格）用于分写格/词缀，不是词界，
     禁止在其前后断词或换行；词干与后缀必须作为一个整体。
  3. U+180E MVS（元音分隔符）用于控制分写词尾，同样禁止断行。
  U+180B..180D FVS 是自由变体选择符，必须与前导字母绑定。

格变形提示：NNBSP 之后的内容通常是格附加成分，随元音和谐与格类别变化。
本模块只做保留式处理，绝不改写、删除、归一化这些字符——改写会制造
不存在的词形，直接污染识别模型的标注。
"""
import re
import unicodedata

# 码点常量
SP = " "            # U+0020 普通空格，唯一词界
NNBSP = "\u202f"    # 窄宽不换行空格（蒙古文空格，分写格/词缀）
MVS = "\u180e"      # 蒙古文元音分隔符
FVS1, FVS2, FVS3 = "\u180b", "\u180c", "\u180d"
NIRUGU = "\u180a"

# 蒙古文字母（名义字符 + 扩展）
_LETTER_RANGES = [(0x1820, 0x1878), (0x1880, 0x18A8), (0x18AA, 0x18AA),
                  (0x11660, 0x1166C)]
# 蒙古文标点／符号／控制符
_PUNCT_RANGES = [(0x1800, 0x180A), (0x180B, 0x180F), (0x18A9, 0x18A9)]
_INTERNAL = {ord(NNBSP), ord(MVS), ord(FVS1), ord(FVS2), ord(FVS3)}


def _in_ranges(cp, ranges):
    return any(a <= cp <= b for a, b in ranges)


def is_mongolian_letter(ch):
    return bool(ch) and _in_ranges(ord(ch), _LETTER_RANGES)


def is_mongolian_punct(ch):
    return bool(ch) and _in_ranges(ord(ch), _PUNCT_RANGES)


def is_word_internal(ch):
    """词内成分：NNBSP / MVS / FVS，均不可作为断行点。"""
    return bool(ch) and ord(ch) in _INTERNAL


def is_token_char(ch):
    """构成一个蒙古文"书写词"的所有字符（含词内控制符与蒙古文标点）。"""
    return is_mongolian_letter(ch) or is_mongolian_punct(ch) or is_word_internal(ch)


def contains_letter(token):
    return any(is_mongolian_letter(c) for c in token)


def split_words(text):
    """严格按 U+0020 切词。

    注意：不能用 str.split()（默认会把 U+202F 也当空白）；
    这里只认 U+0020，NNBSP / MVS 留在词内部。
    """
    return [w for w in text.split(SP) if w]


def split_into_stem_and_suffixes(word):
    """把词按 NNBSP 切成 [词干, 格/词缀...]，供格变形覆盖度分析。

    不修改原文，仅返回切片列表；NNBSP 本身不出现在结果里。
    """
    return [part for part in word.split(NNBSP) if part]


def find_break_positions(text):
    """返回所有合法换行点（字符下标）：仅 U+0020 所在位置。

    渲染器必须且只能在这些位置断行；断在 NNBSP/MVS 会把词拆开。
    """
    return [i for i, ch in enumerate(text) if ch == SP]


def wrap_by_words(text, max_chars, max_lines=None):
    """按词换行，绝不拆词；返回行列表。

    max_chars 按码点计（蒙古文一个码点通常对应一个字位）。
    超长单词无法拆——这是数据质量信号，调用方应记录并剔除。
    """
    words = split_words(text)
    lines, cur = [], []
    cur_len = 0
    for w in words:
        wlen = len(w)
        if cur and cur_len + 1 + wlen > max_chars:
            lines.append(SP.join(cur))
            cur, cur_len = [w], wlen
        else:
            cur.append(w)
            cur_len += (1 if cur_len else 0) + wlen
    if cur:
        lines.append(SP.join(cur))
    overlong = [w for w in words if len(w) > max_chars]
    if max_lines:
        lines = lines[:max_lines]
    return lines, overlong


# 连续蒙古文片段：字母/标点/词内控制符 + U+0020 词间空格
_SPAN_RE = re.compile(
    "[" + "".join(
        chr(c) for a, b in (_LETTER_RANGES + _PUNCT_RANGES) for c in range(a, b + 1)
    ) + "\u202f\u180b\u180c\u180d\u180e" + " 　" + "]+"
)


def extract_mongolian_spans(text, min_words=2):
    """从蒙汉混排文本中抽出连续蒙古文片段。

    词典条目形如 "ᠠ a /1 ɑː аа 〔感〕ᠠ᠂ ᠴᠢᠩᠭᠢ ᠴᠢᠩᠭᠢ! 啊，行行！"，
    整段不能当标注。这里只保留连续蒙古文书写词序列。
    """
    spans = []
    for m in _SPAN_RE.finditer(text):
        raw = m.group(0).strip()
        words = split_words(raw)
        words = [w for w in words if contains_letter(w)]
        if len(words) >= min_words:
            spans.append(SP.join(words))
    return spans


def normalize_label(text, strip_punct=False):
    """标注规范化：只做无损清理，保留 NNBSP/MVS/FVS 与格变形原貌。"""
    out = []
    for ch in text:
        if ch in ("\u200b", "\ufeff", "\u00ad"):
            continue
        if strip_punct and is_mongolian_punct(ch):
            continue
        out.append(ch)
    # 折叠连续普通空格，不动 NNBSP
    return re.sub(" +", SP, "".join(out)).strip()


def describe(text):
    """返回一段文本的结构化画像，用于数据质量报告。"""
    words = split_words(text)
    return {
        "chars": len(text),
        "mongolian_letters": sum(is_mongolian_letter(c) for c in text),
        "words": len(words),
        "nnbsp": text.count(NNBSP),
        "mvs": text.count(MVS),
        "fvs": sum(text.count(c) for c in (FVS1, FVS2, FVS3)),
        "max_word_len": max((len(w) for w in words), default=0),
        "suffix_groups": sum(len(split_into_stem_and_suffixes(w)) - 1 for w in words),
    }


if __name__ == "__main__":
    demo = "ᠡᠨᠡ\u202fᠬᠠᠷᠢᠨ ᠪᠣᠯᠤᠨ\u180eᠠ ᠴᠢᠩᠭᠢ"
    print("words:", split_words(demo))
    print("stem/suffix:", [split_into_stem_and_suffixes(w) for w in split_words(demo)])
    print("wrap:", wrap_by_words(demo, 12)[0])
    print("describe:", describe(demo))
