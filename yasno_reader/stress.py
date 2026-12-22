# -*- coding: utf-8 -*-
"""俄语重音标注。

三个来源，按可信度排序：
    1. ruaccent（可选依赖，需 torch + transformers）—— 神经网络，带上下文消歧，质量最好；
    2. 内置词形表（data/stress_forms.tsv）—— 重音移动的常用词形，人工校对；
    3. 内置词条表（data/dict_core.tsv 的 accented 列）+ 词干迁移 —— 词尾变化时重音留在词干上。

拿不准就不标：返回 source="unknown"（界面显示「重音待确认」），宁缺毋滥。
ё 自带重音，不需要再加符号（source="yo"）。

标注后的字符串用组合锐音符 U+0301 放在重读元音之后：кни́га。
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional, Tuple

from .dictionary import (
    DATA_DIR,
    DICT_FILE,
    DICT_COLUMNS,
    FORM_COLUMNS,
    FORMS_FILE,
    LEMMAS_FILE,
    LEMMA_COLUMNS,
    fold,
    read_tsv,
)

ACUTE = "\u0301"
VOWELS = "аеёиоуыэюя"
WORD_RE = re.compile(r"[А-Яа-яЁё][А-Яа-яЁё\-']*")

# 去掉组合符号后，词里的重读元音在「无重音字符串」中的下标
_STRIP_RE = re.compile(r"[\u0300-\u036f]")


def strip_accents(text: str) -> str:
    return _STRIP_RE.sub("", text or "")


def accent_index(accented: str) -> int:
    """重音在无重音字符串里的下标（重读元音的位置）；没有重音返回 -1。"""
    plain_idx = -1
    for ch in accented:
        if ch == ACUTE:
            return plain_idx
        if not ("\u0300" <= ch <= "\u036f"):
            plain_idx += 1
    return -1


def add_accent_at(word: str, idx: int) -> str:
    """在 word[idx] 之后插入组合锐音符。"""
    if idx < 0 or idx >= len(word):
        return word
    return word[: idx + 1] + ACUTE + word[idx + 1:]


def _accent_str(plain: str, idx: int) -> str:
    return add_accent_at(plain, idx)


def accent_from_plus(text: str) -> str:
    """ruaccent 的输出用 '+' 标在重读元音**前面**（б+ыл → был），转成组合锐音符。

    实测 ruaccent 2.x 的 process_all 把 '+' 放在重读元音之前：
        'библиотеке' → 'библиот+еке'，'Пушкин' → 'П+ушкин'
    所以锐音符要加在 '+' 后面那个字母之后；若那个字母是 ё，则不加符号（ё 自带重音）。
    若 '+' 出现在末尾（异常情况），退回到加在前一个字母之后。
    """
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "+":
            out.append(ch)
            i += 1
            continue
        if i + 1 < n:
            nxt = text[i + 1]
            out.append(nxt)
            if nxt.lower() != "ё":
                out.append(ACUTE)
            i += 2
            continue
        if out:
            out[-1] = out[-1] + ACUTE
        i += 1
    return "".join(out)


class StressEngine:
    def __init__(self, backend: str = "auto", data_dir: Optional[str] = None):
        """backend: auto（有 ruaccent 就用，否则 lexicon）/ ruaccent / lexicon / none"""
        self.data_dir = data_dir or DATA_DIR
        self.requested = backend
        self._forms: Optional[Dict[str, str]] = None
        self._lemmas: Optional[Dict[str, str]] = None
        self._lexicon: Optional[Dict[str, str]] = None
        self._ruaccent = None
        self._ruaccent_failed = False
        self._resolved: Optional[str] = None
        self.last_error: str = ""

    # ------------------------------------------------------------ 资源加载
    def _load_tables(self) -> None:
        if self._forms is not None:
            return
        self._forms = {}
        self._lexicon = {}
        forms_path = os.path.join(self.data_dir, FORMS_FILE)
        if os.path.exists(forms_path):
            for row in read_tsv(forms_path, FORM_COLUMNS):
                self._forms[fold(row["word"])] = row["accented"]
        dict_path = os.path.join(self.data_dir, DICT_FILE)
        if os.path.exists(dict_path):
            for row in read_tsv(dict_path, DICT_COLUMNS):
                if row["accented"]:
                    self._lexicon[fold(row["lemma"])] = row["accented"]
        # 专名/地名重音（справочник 里没有中文释义，只补重音，方便迁移到各格形式）
        lemmas_path = os.path.join(self.data_dir, LEMMAS_FILE)
        if os.path.exists(lemmas_path):
            for row in read_tsv(lemmas_path, LEMMA_COLUMNS):
                key = fold(row["lemma"])
                if row["accented"] and key not in self._lexicon:
                    self._lexicon[key] = row["accented"]
        self._lemmas = self._lexicon

    def _get_ruaccent(self):
        if self._ruaccent is not None or self._ruaccent_failed:
            return self._ruaccent
        try:
            from ruaccent import RUAccent  # type: ignore

            engine = RUAccent()
            engine.load(omograph_model_size="turbo", use_dictionary=True, device="CPU")
            self._ruaccent = engine
        except Exception as exc:  # noqa: BLE001 - 任何失败都退回到词典
            self._ruaccent_failed = True
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            self._ruaccent = None
        return self._ruaccent

    def resolve_backend(self) -> str:
        """确定实际使用的主后端（'ruaccent' 或 'lexicon' 或 'none'）。"""
        if self._resolved:
            return self._resolved
        req = self.requested
        if req == "none":
            self._resolved = "none"
        elif req == "ruaccent":
            self._resolved = "ruaccent" if self._get_ruaccent() else "lexicon"
        elif req == "lexicon":
            self._resolved = "lexicon"
        else:  # auto
            self._load_tables()
            self._resolved = "auto"
        return self._resolved

    @property
    def backend(self) -> str:
        """对外展示用的名字：auto 模式下真正生效的是 ruaccent 还是 lexicon。"""
        self.resolve_backend()
        if self._resolved == "auto":
            return "ruaccent" if self._get_ruaccent() else "lexicon"
        if self._resolved == "ruaccent" and self._ruaccent_failed:
            return "lexicon"
        return self._resolved or "lexicon"

    def backend_hint(self) -> str:
        """不加载神经网络模型的轻量判断：用来在健康检查里展示预期后端。"""
        if self._resolved in ("lexicon", "ruaccent", "none"):
            if self._resolved == "ruaccent" and self._ruaccent_failed:
                return "lexicon"
            return self._resolved
        if self.requested == "lexicon":
            return "lexicon"
        if self.requested == "ruaccent":
            return "lexicon" if self._ruaccent_failed else "ruaccent"
        import importlib.util

        if self._ruaccent_failed:
            return "lexicon"
        if importlib.util.find_spec("ruaccent") and importlib.util.find_spec("torch"):
            return "ruaccent"
        return "lexicon"

    # ------------------------------------------------------------ 单词
    def _from_forms(self, word: str) -> Optional[str]:
        self._load_tables()
        assert self._forms is not None
        hit = self._forms.get(fold(word))
        if hit:
            return hit
        return None

    def _from_lexicon(self, word: str, lemma: Optional[str]) -> Optional[Tuple[str, str]]:
        """返回 (accented, source)。"""
        self._load_tables()
        assert self._lexicon is not None
        for cand in filter(None, [lemma, word]):
            hit = self._lexicon.get(fold(cand))
            if hit:
                if fold(cand) == fold(word):
                    # 词形本身就等于词典原形
                    return _restore_case(word, hit), "lexicon"
                transferred = _transfer(hit, word)
                if transferred:
                    return transferred, "transfer"
        return None

    def _ruaccent_text(self, text: str) -> Optional[str]:
        engine = self._get_ruaccent()
        if engine is None:
            return None
        try:
            res = engine.process_all(text)
        except Exception as exc:  # noqa: BLE001
            self._ruaccent_failed = True
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            self._ruaccent = None
            return None
        if not res:
            return None
        return accent_from_plus(res)

    def accent_word(self, word: str, lemma: Optional[str] = None) -> Dict[str, str]:
        """标注单个词。返回 {'word', 'accented', 'source'}。

        source 取值：forms / lexicon / transfer / ruaccent / yo / single-vowel / unknown
        """
        if not word:
            return {"word": word, "accented": word, "source": "unknown"}
        if ACUTE in word:
            return {"word": word, "accented": word, "source": "forms"}
        # 全大写缩写（США、МГУ、ООН）：不标重音，避免标成 "США́" 这种怪东西
        letters = [ch for ch in strip_accents(word) if ch.isalpha()]
        if len(letters) >= 2 and all(ch.isupper() for ch in letters):
            return {"word": word, "accented": word, "source": "unknown"}

        hit = self._from_forms(word)
        if hit:
            return {"word": word, "accented": _restore_case(word, hit), "source": "forms"}

        lex = self._from_lexicon(word, lemma)
        if lex:
            return {"word": word, "accented": lex[0], "source": lex[1]}

        if self.requested != "none" and self.backend == "ruaccent":
            res = self._ruaccent_text(word)
            if res and ACUTE in res:
                return {"word": word, "accented": res, "source": "ruaccent"}

        plain = strip_accents(word)
        if "ё" in plain.lower():
            return {"word": word, "accented": word, "source": "yo"}
        vowel_idx = [i for i, ch in enumerate(plain) if ch.lower() in VOWELS]
        if len(vowel_idx) == 1:
            return {"word": word, "accented": add_accent_at(word, vowel_idx[0]), "source": "single-vowel"}
        return {"word": word, "accented": word, "source": "unknown"}

    # ------------------------------------------------------------ 整句
    def accent_text(self, text: str) -> str:
        """给整段文本加注重音：优先 ruaccent（带上下文），否则逐词查词典。"""
        if not text:
            return text
        if self.requested != "none" and self.backend == "ruaccent":
            res = self._ruaccent_text(text)
            if res:
                return res

        def repl(m: re.Match) -> str:
            w = m.group(0)
            # 整句模式下没有形态分析器，只用词典/词形表/ё/单元音
            return self.accent_word(w)["accented"]

        return WORD_RE.sub(repl, text)


def _restore_case(surface: str, accented_lower: str) -> str:
    """把词典里小写带重音的词形，套回原词的大小写（只在首字母大写时处理）。"""
    plain = strip_accents(accented_lower)
    if len(plain) != len(surface):
        return accented_lower
    # 逐字符比较无重音形式：只有大小写不同才恢复
    if plain.casefold() != surface.casefold():
        return accented_lower
    out = []
    for ch in accented_lower:
        if ch == ACUTE:
            out.append(ch)
        else:
            out.append(ch)
    result = "".join(out)
    # 把第一个字母的大小写按 surface 恢复
    if surface[:1].isupper() and result[:1].islower():
        result = result[:1].upper() + result[1:]
    # 全大写的情况（如标题）：直接把无重音部分大写
    if surface.isupper() and len(surface) > 1:
        result = strip_accents(result).upper()
        idx = accent_index(accented_lower)
        result = add_accent_at(result, idx)
    return result


def _transfer(lemma_accented: str, word: str) -> Optional[str]:
    """把原形的重音迁移到变形词上：重音落在公共词干内才迁移，否则放弃。"""
    plain = strip_accents(lemma_accented).lower()
    idx = accent_index(lemma_accented)
    if idx < 0:
        return None
    w = word.lower()
    k = 0
    while k < min(len(plain), len(w)) and plain[k] == w[k]:
        k += 1
    # idx == k 允许：重音正好落在词干与词尾交界处（москва́ -> москве́）
    if idx <= k and idx < len(w) and w[idx] in VOWELS:
        return add_accent_at(word, idx)
    return None
