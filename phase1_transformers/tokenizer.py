"""Word-level tokenizer written from scratch (no library tokenizer).

Text is lower-cased and split into words, numbers and single punctuation marks.
The vocabulary is built from the TRAINING split only:
- words seen at least `min_freq` times, capped at `max_size`, are kept;
- anything else becomes <unk>.
"""
import json
import re
from collections import Counter

PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS]          # ids 0..4, fixed
TOKEN_RE = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")


def split_words(text):
    return TOKEN_RE.findall(text.lower())


class WordTokenizer:
    def __init__(self, itos):
        self.itos = list(itos)                         # id -> token
        self.stoi = {t: i for i, t in enumerate(self.itos)}   # token -> id
        self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.cls_id = range(5)

    @classmethod
    def build(cls, texts, min_freq=2, max_size=8000):
        counts = Counter(w for t in texts for w in split_words(t))
        words = [w for w, c in counts.most_common() if c >= min_freq][: max_size - len(SPECIALS)]
        return cls(SPECIALS + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False, add_cls=False, max_len=None):
        ids = [self.stoi.get(w, self.unk_id) for w in split_words(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_cls:
            ids = [self.cls_id] + ids
        if max_len is not None:
            ids = ids[: max_len - (1 if add_eos else 0)]
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id, self.cls_id):
                continue
            words.append(self.itos[i])
        text = " ".join(words)
        return re.sub(r" ([.,;:!?)\]])", r"\1", text).replace("( ", "(").replace("[ ", "[")

    def save(self, path):
        json.dump({"itos": self.itos}, open(path, "w", encoding="utf-8"))

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path, encoding="utf-8"))["itos"])
