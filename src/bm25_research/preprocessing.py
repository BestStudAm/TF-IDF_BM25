import re
import unicodedata
from functools import lru_cache


WORDS = re.compile(r"[^\W_]+", re.UNICODE)
RUSSIAN = re.compile(r"[а-яё]+")
STOP_WORDS = frozenset("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще о из ему там когда уже для или ни об при это их".split())
PROFILES = ("basic", "stem", "lemma")


class Preprocessor:
    def __init__(self, profile="basic", fold_yo=True, stop_words=False, cache_size=65536):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        self.profile, self.fold_yo, self.stop_words = profile, fold_yo, stop_words
        if profile == "stem":
            import snowballstemmer

            stemmer = snowballstemmer.stemmer("russian")
            self.normalize_word = lru_cache(maxsize=cache_size)(stemmer.stemWord)
        elif profile == "lemma":
            import pymorphy3

            morph = pymorphy3.MorphAnalyzer(lang="ru")
            self.normalize_word = lru_cache(maxsize=cache_size)(lambda t: morph.parse(t)[0].normal_form)

    def __call__(self, text):
        text = unicodedata.normalize("NFKC", text).lower()
        words = WORDS.findall(text)
        result = []
        for word in words:
            if self.fold_yo:
                word = word.replace("ё", "е")
            if self.stop_words and word in STOP_WORDS:
                continue
            if self.profile != "basic" and RUSSIAN.fullmatch(word):
                word = self.normalize_word(word)
                if self.fold_yo:
                    word = word.replace("ё", "е")
            result.append(word)
        return result
