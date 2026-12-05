#!/usr/bin/env python3
"""传统蒙古文形态标注：从 Unicode 序列推导每个字母的连写形态。

Unicode 存的是名义字符（音位字母），字形形态由字体按上下文 GSUB 变形。
本模块复现该上下文判定，输出每个字母的四种连写点位：

  isol  独立形：前不连、后不连
  init  词首形：前不连、后连
  medi  词中形：前连、后连
  fina  词尾形：前连、后不连

连接被以下内容打断：U+0020 空格、U+202F NNBSP、U+180E MVS、蒙古文标点、
非蒙古文字符。FVS(U+180B..180D, U+180F) 与 NIRUGU(U+180A) 是 mark，
按规范检测上下文时应忽略，不打断连接。

特殊变形（民委方案 / cheonhyeong 变形规则）：
  - NNBSP 之后的字母：形态为 init，但使用「词缀首」字形
    （如 ᠳ᠊ -> ᠳ᠋᠊）。标记 suffix_init=True。
  - MVS 之前的字母：形态为 fina，但使用「分写前」字形
    （如 ᠨ 词尾 -> 带点 ᠨ᠋）。标记 pre_mvs=True。
  - 不存在某形态的字母（如 ᠩ 无 init、ᡃ 无 isol/init）按规范回退到 medi。

输出示例：
  ᠪᠣᠯᠤᠨ᠎ᠠ
  -> [('ᠪ','init'), ('ᠣ','medi'), ('ᠯ','medi'), ('ᠤ','medi'),
      ('ᠨ','fina',pre_mvs=True), ('᠎','MVS'), ('ᠠ','isol')]
"""
from dataclasses import dataclass, field
from typing import List, Optional

from mongolian_text import (
    NNBSP, MVS, SP, FVS1, FVS2, FVS3,
    is_mongolian_letter, is_mongolian_punct,
)

FVS4 = "\u180f"
NIRUGU = "\u180a"
MARKS = {FVS1, FVS2, FVS3, FVS4, NIRUGU}

# 不存在某些形态的字母，按规范回退
# ᠩ U+1829 无 init；ᡃ U+1843 只有 medi/fina；ᠳ᠋ 系特殊形式等
NO_INIT = {chr(0x1829)}                     # ᠩ
NO_FINA = set()
ISOL_MEDI_ONLY = {chr(0x1807)}             # ᠇ 别名

FORM_INIT = "init"
FORM_MEDI = "medi"
FORM_FINA = "fina"
FORM_ISOL = "isol"


@dataclass
class FormToken:
    char: str
    form: str                      # init/medi/fina/isol 或控制符类型
    codepoint: str = ""
    fvs: List[str] = field(default_factory=list)
    suffix_init: bool = False      # NNBSP 后词缀首特殊字形
    pre_mvs: bool = False          # MVS 前分写特殊字形
    is_control: bool = False       # NNBSP/MVS/空格/标点

    def label(self):
        """形态标签：字母用 字母码点.形态，控制符用类型名。"""
        if self.is_control:
            return self.form
        base = f"U+{ord(self.char):04X}.{self.form}"
        if self.suffix_init:
            base += ".suffix"
        if self.pre_mvs:
            base += ".premvs"
        return base


def _codepoint(ch):
    return f"U+{ord(ch):04X}"


def classify_char(ch):
    """把字符归类为 letter / control / mark / other。"""
    if ch in MARKS:
        return "mark"
    if ch == NNBSP:
        return "NNBSP"
    if ch == MVS:
        return "MVS"
    if ch == SP:
        return "SPACE"
    if is_mongolian_punct(ch):
        return "PUNCT"
    if is_mongolian_letter(ch):
        return "letter"
    return "other"


def _prev_letter_index(chars, i):
    """向左找最近的实义字母（跳过 mark），遇到控制符/非字母返回 None。"""
    j = i - 1
    while j >= 0:
        k = classify_char(chars[j])
        if k == "mark":
            j -= 1
            continue
        if k == "letter":
            return j
        return None
    return None


def _next_letter_index(chars, i):
    """向右找最近的实义字母（跳过 mark），遇到控制符/非字母返回 None。"""
    j = i + 1
    n = len(chars)
    while j < n:
        k = classify_char(chars[j])
        if k == "mark":
            j += 1
            continue
        if k == "letter":
            return j
        return None
    return None


def annotate_forms(text):
    """输入 Unicode 蒙古文文本，输出 FormToken 列表。"""
    chars = list(text)
    result = []
    pending_fvs = []

    for i, ch in enumerate(chars):
        kind = classify_char(ch)

        if kind == "mark":
            pending_fvs.append(ch)
            continue

        if kind in ("NNBSP", "MVS", "SPACE", "PUNCT", "other"):
            # 控制符/标点不携带形态，但 NNBSP/MVS 影响相邻字母
            result.append(FormToken(
                char=ch, form=kind if kind != "other" else "OTHER",
                codepoint=_codepoint(ch), is_control=True,
            ))
            pending_fvs = []
            continue

        # 字母：由前后是否有相连字母决定形态
        prev_i = _prev_letter_index(chars, i)
        next_i = _next_letter_index(chars, i)
        has_prev = prev_i is not None
        has_next = next_i is not None

        if has_prev and has_next:
            form = FORM_MEDI
        elif has_prev and not has_next:
            form = FORM_FINA
        elif not has_prev and has_next:
            form = FORM_INIT
        else:
            form = FORM_ISOL

        # 回退规则
        if form == FORM_INIT and ch in NO_INIT:
            form = FORM_MEDI

        # 词缀首：前面最近的控制符是 NNBSP
        suffix_init = False
        if form == FORM_INIT:
            j = i - 1
            while j >= 0 and classify_char(chars[j]) == "mark":
                j -= 1
            if j >= 0 and classify_char(chars[j]) == "NNBSP":
                suffix_init = True

        # 分写前：后面最近的控制符是 MVS
        pre_mvs = False
        j = i + 1
        while j < len(chars) and classify_char(chars[j]) == "mark":
            j += 1
        if j < len(chars) and classify_char(chars[j]) == "MVS":
            pre_mvs = True

        result.append(FormToken(
            char=ch, form=form, codepoint=_codepoint(ch),
            fvs=list(pending_fvs), suffix_init=suffix_init, pre_mvs=pre_mvs,
        ))
        pending_fvs = []

    return result


def form_sequence(text):
    """返回形态标签序列（跳过控制符），供模型训练使用。"""
    return [t.label() for t in annotate_forms(text) if not t.is_control]


def full_token_sequence(text):
    """完整 token 序列（含控制符），作为 CTC 训练标签。

    控制符必须进标签：NNBSP/MVS 决定格变形和分写，丢掉就丢了语义。
    每个 token 是一个离散类别：
      字母 -> U+182A.init / U+1823.medi / ...
      控制 -> <NNBSP> / <MVS> / <SPACE> / <PUNCT>
    """
    out = []
    # 逐字符扫描原文，保证 FVS 位置与顺序完全保留（FVS 是语义内容，
    # 改变字形；ᠶᠣ᠋ 丢掉 FVS 就成了 ᠶᠣ）。annotate_forms 只用来取字母形态。
    # 重新按字符顺序生成，形态从 annotate 的字母序列按序取
    letter_tokens = [t for t in annotate_forms(text) if not t.is_control]
    li = 0
    for ch in text:
        k = classify_char(ch)
        if k == "mark":
            out.append(f"<FVS:{ord(ch):04X}>")
        elif k == "PUNCT":
            # 标点带码点，保证还原不丢（如 ᠂ U+1802 逗号）
            out.append(f"<PUNCT:{ord(ch):04X}>")
        elif k in ("NNBSP", "MVS", "SPACE", "other"):
            out.append(f"<{k}>")
        elif k == "letter":
            if li < len(letter_tokens):
                out.append(letter_tokens[li].label())
                li += 1
            else:
                out.append(f"U+{ord(ch):04X}.isol")
    return out


def tokens_to_text(tokens):
    """把形态 token 序列还原成 Unicode 文字（丢弃形态信息，保留字符）。"""
    chars = []
    for tok in tokens:
        if tok == "<NNBSP>":
            chars.append(NNBSP)
        elif tok == "<MVS>":
            chars.append(MVS)
        elif tok == "<SPACE>":
            chars.append(SP)
        elif tok.startswith("<FVS:") or tok.startswith("<PUNCT:"):
            # <FVS:180B> / <PUNCT:1802> -> 原字符
            chars.append(chr(int(tok.split(":")[1][:-1], 16)))
        elif tok.startswith("<") and tok.endswith(">"):
            continue
        else:
            # U+182A.init -> ᠪ
            cp = tok.split(".")[0].replace("U+", "")
            try:
                chars.append(chr(int(cp, 16)))
            except ValueError:
                continue
    return "".join(chars)


def visual_description(text):
    """人类可读的形态串，便于核对。例：ᠪ[首]ᠣ[中]..."""
    out = []
    for t in annotate_forms(text):
        if t.is_control:
            name = {NNBSP: "窄空格", MVS: "元音分隔符", SP: "空格"}.get(t.char, t.form)
            out.append(f"〈{name}〉")
        else:
            zh = {FORM_INIT: "首", FORM_MEDI: "中", FORM_FINA: "尾", FORM_ISOL: "独"}[t.form]
            mark = ("·词缀" if t.suffix_init else "") + ("·分写前" if t.pre_mvs else "")
            out.append(f"{t.char}[{zh}{mark}]")
    return "".join(out)


if __name__ == "__main__":
    demo = "ᠪᠣᠯᠤᠨ᠎ᠠ"
    print("输入:", demo)
    print("形态:", visual_description(demo))
    print("标签:", form_sequence(demo))
    print()
    for t in annotate_forms(demo):
        print(f"  {t.char!r} {t.form:5s} {t.codepoint} suffix={t.suffix_init} premvs={t.pre_mvs}")


# ---------------------------------------------------------------- 格界修复
def build_case_suffixes(ann_paths, min_count=40, max_len=4):
    """从训练标签统计 `<NNBSP>` 之后的格后缀 token 序列。

    只保留高频、纯字母的序列：格后缀是封闭集合，低频的通常是误标或
    派生后缀（-tai/-ban 等），不参与修复，避免把真实词界粘起来。
    """
    import json as _json
    from collections import Counter as _Counter
    cnt = _Counter()
    for p in ann_paths:
        for line in open(p, encoding="utf-8"):
            toks = _json.loads(line)["tokens"]
            for i, t in enumerate(toks):
                if t != "<NNBSP>":
                    continue
                seq = []
                for u in toks[i + 1:i + 1 + max_len]:
                    if u.startswith("<"):
                        break
                    seq.append(u)
                if seq:
                    cnt[tuple(seq)] += 1
    return {s for s, c in cnt.items() if c >= min_count}


def restore_case_suffixes(tokens, suffixes, max_len=4):
    """把误输出成 `<SPACE>` 的格界改回 `<NNBSP>`，并把后缀首字母改成 .init.suffix。

    为什么只改这一种情况：模型在真实页面上会把 `ᠡᠳᠦᠷ ᠦᠨ` 读成 `ᠡᠳᠦᠷ ᠤᠨ`
    （普通空格），这一拆就把词界和格都破坏了；而词内其它位置的空格
    没有把握，不能乱动。
    """
    if not tokens or not suffixes:
        return tokens, 0
    out, fixed, i = [], 0, 0
    while i < len(tokens):
        t = tokens[i]
        if t == "<SPACE>":
            match = None
            for L in range(max_len, 0, -1):
                seq = tuple(tokens[i + 1:i + 1 + L])
                if len(seq) == L and seq in suffixes:
                    match = seq
                    break
            prev = out[-1] if out else None
            ok_prev = bool(prev) and (prev.endswith(".fina") or prev.endswith(".fina.premvs")
                                      or prev.endswith(".isol"))
            if match and ok_prev:
                out.append("<NNBSP>")
                first = match[0]
                if first.endswith(".init"):
                    first = first[:-5] + ".init.suffix"
                out.append(first)
                out.extend(match[1:])
                i += 1 + len(match)
                fixed += 1
                continue
        out.append(t)
        i += 1
    return out, fixed
