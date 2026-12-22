# -*- coding: utf-8 -*-
"""词形分析：pymorphy3 的薄封装 + 语法标签的中文映射。

核心能力：
    * 变格还原：любящими -> любить / красивого -> красивый
    * 语法信息：词性、性、数、格、体、时、式、人称、有生性
    * 专名识别：姓名 / 姓氏 / 父称 / 地名 / 组织 / 缩写

pymorphy3 是可选运行时依赖（pip install pymorphy3 pymorphy3-dicts-ru）；
没装时 Morph 构造成功，但调用解析会抛 RuntimeError 并给出安装提示。
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

#: 只把西里尔字母开头的词送进形态分析器（数字、拉丁词、标点直接跳过）
CYRILLIC_WORD_RE = re.compile(r"^[А-Яа-яЁё][А-Яа-яЁё\-']*$")
#: 把一段文本切成「俄语词 / 其他」
TOKEN_RE = re.compile(r"([А-Яа-яЁё][А-Яа-яЁё\-']*)|([^А-Яа-яЁё]+)")

# ---------------------------------------------------------------- 中文映射

POS_ZH: Dict[str, str] = {
    "NOUN": "名词",
    "ADJF": "形容词",
    "ADJS": "形容词(短尾)",
    "COMP": "比较级",
    "VERB": "动词",
    "INFN": "动词不定式",
    "PRTF": "形动词",
    "PRTS": "形动词(短尾)",
    "GRND": "副动词",
    "NUMR": "数词",
    "ADVB": "副词",
    "NPRO": "代词",
    "PRED": "述谓词",
    "PREP": "前置词",
    "CONJ": "连词",
    "PRCL": "语气词",
    "INTJ": "感叹词",
    "UNKN": "未知",
}

CASE_ZH = {
    "nomn": "主格",
    "gent": "属格",
    "datv": "与格",
    "accs": "宾格",
    "ablt": "工具格",
    "loct": "前置格",
    "voct": "呼格",
    "gen1": "属格(部分)",
    "gen2": "第二属格",
    "acc2": "第二宾格",
    "loc1": "前置格(部分)",
    "loc2": "第二前置格",
}
GENDER_ZH = {"masc": "阳性", "femn": "阴性", "neut": "中性", "ms-f": "通性"}
NUMBER_ZH = {"sing": "单数", "plur": "复数"}
ANIMACY_ZH = {"anim": "有生命", "inan": "无生命"}
TENSE_ZH = {"past": "过去时", "pres": "现在时", "futr": "将来时"}
PERSON_ZH = {"1per": "第一人称", "2per": "第二人称", "3per": "第三人称"}
ASPECT_ZH = {"perf": "完成体", "impf": "未完成体"}
MOOD_ZH = {"indc": "陈述式", "imp": "命令式", "impr": "命令式"}
VOICE_ZH = {"actv": "主动", "pssv": "被动"}
TRANS_ZH = {"tran": "及物", "intr": "不及物"}

#: 专名类别（pymorphy 的 Name/Surn/Patr/Geox/Orgn/Trad/Subx/Abbr 标签）
NAME_GRAMMEMES = {
    "Name": "名字",
    "Surn": "姓氏",
    "Patr": "父称",
    "Geox": "地名",
    "Orgn": "组织",
    "Trad": "商标",
    "Subx": "其他专名",
    "Abbr": "缩写",
}

#: 展示顺序：词性单独展示，其余按这个顺序拼
_GRAMMAR_ORDER = (
    ANIMACY_ZH,
    GENDER_ZH,
    NUMBER_ZH,
    CASE_ZH,
    ASPECT_ZH,
    TRANS_ZH,
    VOICE_ZH,
    MOOD_ZH,
    TENSE_ZH,
    PERSON_ZH,
    NAME_GRAMMEMES,
)


def is_russian_token(word: str) -> bool:
    """是不是一个值得做形态分析的俄语词（而不是标点/数字/拉丁词）。"""
    return bool(word) and bool(CYRILLIC_WORD_RE.match(word))


def tokenize(text: str) -> List[str]:
    """把文本切成 token 列表：俄语词原样保留，其余按连续非词字符成块。"""
    out: List[str] = []
    for m in TOKEN_RE.finditer(text or ""):
        out.append(m.group(0))
    return out


def zh_grammar(grammemes: Iterable[str]) -> List[str]:
    """把 pymorphy 的 grammemes 集合翻成有序的中文语法标签列表。"""
    grams = set(grammemes)
    out: List[str] = []
    for mapping in _GRAMMAR_ORDER:
        for key, label in mapping.items():
            if key in grams:
                out.append(label)
                break
    return out


def _pick(grams: set, mapping: Dict[str, str]) -> str:
    for key, label in mapping.items():
        if key in grams:
            return label
    return ""


def format_parse(parse: Dict[str, object]) -> str:
    """'名词 · 阳性 · 单数 · 主格' 这种一行摘要。"""
    parts = [str(parse.get("pos_zh") or "未知")]
    parts.extend(parse.get("grammar_zh") or [])  # type: ignore[arg-type]
    return " · ".join(parts)


class Morph:
    """pymorphy3 的惰性封装。实例可复用，解析结果带缓存。"""

    def __init__(self, cache_size: int = 8192):
        self._analyzer = None
        self._cache: Dict[str, List[Dict[str, object]]] = {}
        self._cache_size = cache_size

    @property
    def analyzer(self):
        if self._analyzer is None:
            try:
                import pymorphy3
            except ImportError as exc:  # pragma: no cover - 取决于运行环境
                raise RuntimeError(
                    "缺少形态分析器 pymorphy3，请先安装：\n"
                    "    pip install pymorphy3 pymorphy3-dicts-ru"
                ) from exc
            self._analyzer = pymorphy3.MorphAnalyzer(lang="ru")
        return self._analyzer

    @property
    def available(self) -> bool:
        try:
            _ = self.analyzer
            return True
        except RuntimeError:
            return False

    def parses(self, word: str, limit: int = 4) -> List[Dict[str, object]]:
        """返回一个词形的前 limit 个解析（按 score 降序，pymorphy 已排好）。"""
        if not is_russian_token(word):
            return []
        key = word.casefold()
        cached = self._cache.get(key)
        if cached is None:
            out: List[Dict[str, object]] = []
            for p in self.analyzer.parse(word):
                tag = p.tag
                grams = set(tag.grammemes)
                raw_pos = tag.POS
                pos = str(raw_pos) if raw_pos else "UNKN"
                name_kind = ""
                for g, label in NAME_GRAMMEMES.items():
                    if g in grams:
                        name_kind = label
                        break
                # pymorphy3 给 весь/этот 之类也贴了 Name/Subx 标签，只认名词类专名
                if name_kind and pos not in ("NOUN", "UNKN"):
                    name_kind = ""
                indeclinable = "Fixd" in grams
                case_zh = _pick(grams, CASE_ZH)
                grammar_zh = zh_grammar(grams)
                if not name_kind:
                    name_labels = set(NAME_GRAMMEMES.values())
                    grammar_zh = [g for g in grammar_zh if g not in name_labels]
                if indeclinable:
                    # 不变格词（кофе/метро）没有格变化，pymorphy 给的格是任选一个，别当真
                    case_zh = ""
                    case_labels = set(CASE_ZH.values())
                    grammar_zh = [g for g in grammar_zh if g not in case_labels]
                out.append(
                    {
                        "lemma": p.normal_form,
                        "pos": pos,
                        "pos_zh": POS_ZH.get(pos, "未知"),
                        "score": round(float(p.score), 3),
                        "case": case_zh,
                        "gender": _pick(grams, GENDER_ZH),
                        "number": _pick(grams, NUMBER_ZH),
                        "tense": _pick(grams, TENSE_ZH),
                        "aspect": _pick(grams, ASPECT_ZH),
                        "grammar_zh": grammar_zh,
                        "grammemes": sorted(grams),
                        "is_name": bool(name_kind),
                        "name_kind": name_kind,
                        "indeclinable": indeclinable,
                    }
                )
            if len(self._cache) >= self._cache_size:
                self._cache.clear()
            self._cache[key] = out
            cached = out
        # 返回副本，避免调用方改坏缓存
        return [dict(p) for p in cached[:limit]]

    def best(self, word: str) -> Optional[Dict[str, object]]:
        parses = self.parses(word, limit=1)
        return parses[0] if parses else None

    def lemma(self, word: str) -> Optional[str]:
        best = self.best(word)
        return str(best["lemma"]) if best else None
