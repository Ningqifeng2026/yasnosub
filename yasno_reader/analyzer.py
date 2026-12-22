# -*- coding: utf-8 -*-
"""分析器：把一个俄语词变成一张「释义卡」。

    Analyzer().analyze_word("красивыми") -> {
        "surface": "красивыми",
        "lemma": "красивый",
        "lemma_accented": "краси́вый",
        "accented": "краси́выми",
        "stress_source": "forms",
        "pos": "ADJF", "pos_zh": "形容词",
        "grammar_zh": ["阳性", "复数", "工具格"],
        "tag_zh": "形容词 · 阳性 · 复数 · 工具格",
        "zh": "漂亮的",
        "examples": [...],
        "is_name": False,
        "parses": [ ... 前 3 个候选解析 ... ]
    }

重音、释义、专名的来源都可追溯（stress_source / gloss_source），查不到就留空。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .dictionary import Dictionary, corpus_name_lookup, get_dictionary
from .morph import Morph, format_parse, is_russian_token, tokenize
from .stress import StressEngine, strip_accents


class Analyzer:
    def __init__(
        self,
        morph: Optional[Morph] = None,
        stress: Optional[StressEngine] = None,
        dictionary: Optional[Dictionary] = None,
        backend: str = "auto",
    ):
        self.morph = morph or Morph()
        self.stress = stress or StressEngine(backend=backend)
        self.dictionary = dictionary or get_dictionary()

    # ------------------------------------------------------------ 单词
    def analyze_word(
        self,
        word: str,
        parses: Optional[List[Dict[str, object]]] = None,
    ) -> Dict[str, object]:
        """分析单个词形。parses 可传入外部选好的解析（上下文消歧时用）。"""
        word = (word or "").strip()
        empty: Dict[str, object] = {
            "surface": word,
            "is_russian": False,
            "lemma": "",
            "lemma_accented": "",
            "accented": word,
            "stress_source": "unknown",
            "pos": "",
            "pos_zh": "",
            "grammar_zh": [],
            "tag_zh": "",
            "zh": "",
            "zh_alt": "",
            "note": "",
            "examples": [],
            "gloss_source": "",
            "dictionary_pos": "",
            "is_name": False,
            "name_kind": "",
            "is_indeclinable": False,
            "parses": [],
        }
        if not is_russian_token(word):
            return empty
        if parses is None:
            # 单词调用（如网页点词）没有上下文，但 «всё»/«это» 仍走同样的解析偏好
            parses = self._context_parses(word, [word], 0) or self.morph.parses(word, limit=3)
        if not parses:
            return empty
        best = parses[0]
        lemma = str(best["lemma"])
        # 专名还原时保留首字母大写：Пу́шкина -> Пу́шкин，而不是小写 пу́шкин
        # （pymorphy 给 весь/этот 之类也贴了 Name 标签，所以排除这些词类）
        if best["is_name"] and best["pos"] not in ("ADJF", "PRCL", "NPRO"):
            if word.isupper() and len(word) > 1:
                lemma = lemma.upper()          # США -> США，不是 Сша
            elif word[:1].isupper() and lemma[:1].islower():
                lemma = lemma[:1].upper() + lemma[1:]
        lemma_key = lemma.casefold()
        item = dict(empty)
        item.update(
            {
                "is_russian": True,
                "lemma": lemma,
                "pos": best["pos"],
                "pos_zh": best["pos_zh"],
                "grammar_zh": list(best["grammar_zh"]),  # type: ignore[arg-type]
                "tag_zh": format_parse(best),
                "is_name": bool(best["is_name"]),
                "name_kind": best["name_kind"],
                "is_indeclinable": bool(best.get("indeclinable")),
                "parses": [
                    {
                        "lemma": p["lemma"],
                        "pos_zh": p["pos_zh"],
                        "tag_zh": format_parse(p),
                        "score": p["score"],
                        "is_name": p["is_name"],
                    }
                    for p in parses
                ],
            }
        )

        # 重音：词形本身
        st = self.stress.accent_word(word, lemma=lemma)
        item["accented"] = st["accented"]
        item["stress_source"] = st["source"]

        # 词典（俄中释义）
        entry = self.dictionary.lookup(lemma_key)
        gloss_source = ""
        if entry:
            item["zh"] = entry["zh"]
            item["dictionary_pos"] = entry["pos"]
            self._fill_examples(item, entry)
            gloss_source = "core-dict"
        elif self.stress.requested != "none":
            # 不变词（副词/前置词/语气词…）的 pymorphy 原形就是词本身，上面已覆盖；
            # 这里再兜一次：直接拿词形查词典
            entry = self.dictionary.lookup(word)
            if entry:
                item["zh"] = entry["zh"]
                item["dictionary_pos"] = entry["pos"]
                self._fill_examples(item, entry)
                gloss_source = "core-dict"

        # 专名：用 corpus 的 names.tsv 查规范译名
        if best["is_name"]:
            name_row = corpus_name_lookup(lemma_key)
            if name_row:
                zh = name_row["zh"]
                if gloss_source:
                    item["zh_alt"] = zh
                else:
                    item["zh"] = zh
                    gloss_source = "corpus-names"
                item["note"] = name_row.get("note", "")
                if name_row.get("alt"):
                    item["zh_alt"] = name_row["alt"]
        item["gloss_source"] = gloss_source

        # 原形重音（卡片上展示原形用）
        if entry and entry.get("accented"):
            item["lemma_accented"] = entry["accented"]
        else:
            lsa = self.stress.accent_word(lemma, lemma=lemma)
            item["lemma_accented"] = lsa["accented"] if lsa["source"] != "unknown" else lemma
        return item

    @staticmethod
    def _fill_examples(item: Dict[str, object], entry: Dict[str, str]) -> None:
        if entry.get("example_ru"):
            item["examples"] = [
                {"ru": entry["example_ru"], "zh": entry.get("example_zh", "")}
            ]

    # ------------------------------------------------------------ 文本
    @staticmethod
    def _neighbor(parts: List[str], i: int, step: int) -> Optional[str]:
        j = i + step
        while 0 <= j < len(parts):
            if parts[j].strip():
                return parts[j]
            j += step
        return None

    def _context_parses(
        self, tok: str, parts: List[str], i: int
    ) -> Optional[List[Dict[str, object]]]:
        """轻量上下文消歧：只处理 pymorphy 的几个高频坑，规则写在注释里。

        1) 不带 ё 的 "все"：既可能是 всё（一切），也可能是 весь 的复数（所有/大家）。
           pymorphy 默认给 всё —— "Все студенты" 的原形会错成 "всё"。
           启发：下一词若是复数（名词/形容词/动词过去时复数……），改用 "весь" 复数解析。
        2) "это"：pymorphy 给 PRCL 和 NPRO 同分且排在前面。统一取 NPRO（代词「这」）。
        3) 动词过去时复数 vs 命令式单数同分（пришли́：他们来了 / 请寄来）：
           前一词是复数（все/они/мы/вы/студенты…）时取过去时复数。
        不追求完美，只求常见句读对；拿不准就维持 pymorphy 原判。
        """
        folded = tok.casefold()
        nxt_word = self._neighbor(parts, i, +1)
        prev_word = self._neighbor(parts, i, -1)

        if "ё" not in folded and folded.replace("ё", "е") == "все":
            if not nxt_word or not is_russian_token(nxt_word):
                return None
            # 下一词任一高频解析为复数即算复数（пришли 的首选解析是命令式单数，
            # 但第二个解析 прийти 过去时复数才是 "все пришли" 的读法）
            nxt = self.morph.parses(nxt_word, limit=6)
            if not any(p.get("number") == "复数" for p in nxt):
                return None
            # 必须解析 "все" 本身才能拿到 весь 的复数形式（"весь" 只有单数解析）
            parses = self.morph.parses(tok, limit=12)
            plur = [
                p for p in parses
                if p.get("lemma") == "весь" and p.get("number") == "复数"
            ]
            if not plur:
                return None
            nominative = [p for p in plur if p.get("case") == "主格"]
            return (nominative or plur)[:3]

        if folded == "всё":
            # "Всё хорошо"：pymorphy 首选把 всё 当语气词；有 весь 的形容词解析时取之
            parses = self.morph.parses(tok, limit=6)
            adj = [p for p in parses if p.get("pos") == "ADJF"]
            if adj:
                return adj[:3]
            return None

        if folded == "это":
            parses = self.morph.parses(tok, limit=6)
            npro = [p for p in parses if p.get("pos") == "NPRO"]
            if npro:
                nominative = [p for p in npro if p.get("case") == "主格"]
                return (nominative or npro)[:3]
            return None

        if prev_word and is_russian_token(prev_word) and folded.endswith("ли"):
            prev = self.morph.parses(prev_word, limit=6)
            if any(p.get("number") == "复数" for p in prev):
                parses = self.morph.parses(tok, limit=6)
                past_plur = [
                    p for p in parses
                    if p.get("pos") == "VERB"
                    and p.get("tense") == "过去时"
                    and p.get("number") == "复数"
                ]
                if past_plur:
                    rest = [p for p in parses if p not in past_plur]
                    return (past_plur + rest)[:3]
        return None

    def analyze_tokens(self, text: str) -> List[Dict[str, object]]:
        """把文本切成 token 并对俄语词出释义；非俄语片段原样返回。"""
        tokens: List[Dict[str, object]] = []
        parts = tokenize(text)
        for i, tok in enumerate(parts):
            if is_russian_token(tok):
                parses = self._context_parses(tok, parts, i)
                item = self.analyze_word(tok, parses=parses)
                item["is_word"] = True
                tokens.append(item)
            else:
                tokens.append({"surface": tok, "is_word": False, "is_russian": False})
        return tokens

    def analyze_text(self, text: str) -> List[Dict[str, object]]:
        """只返回俄语词的分析结果。"""
        return [t for t in self.analyze_tokens(text) if t.get("is_word")]

    def info(self) -> Dict[str, object]:
        """给 /api/health 用的自检信息。"""
        return {
            "morph": "pymorphy3" if self.morph.available else "unavailable",
            "stress_backend": self.stress.backend if self.morph.available else self.stress.backend,
            "dict_size": len(self.dictionary),
            "stress_forms": None,  # 由 server 补充
            "ruaccent_error": self.stress.last_error,
        }


def analyze_text(
    text: str,
    morph: Optional[Morph] = None,
    stress: Optional[StressEngine] = None,
    dictionary: Optional[Dictionary] = None,
    backend: str = "auto",
) -> List[Dict[str, object]]:
    """便捷函数：分析一段文本，返回每个俄语词的释义卡。"""
    return Analyzer(morph=morph, stress=stress, dictionary=dictionary, backend=backend).analyze_text(text)
