import random

from tinylm.tokenizer import EOT, PATTERN, Tokenizer
import regex as re

TEXT = ["The cat sat on the mat. The dog sat on the log. " * 30, "Once upon a time, Lily had a red ball. " * 30,
        "हिन्दी भाषा बहुत सुंदर है। " * 20, "def f(x):\n    return x + 1\n" * 20]


def test_training_is_deterministic(tmp_path):
    a, b = Tokenizer.train(TEXT, 400), Tokenizer.train(TEXT, 400)
    assert a.merges == b.merges
    a.save(tmp_path / "t.json")
    assert Tokenizer.load(tmp_path / "t.json").merges == a.merges


def test_vocab_size_and_eot_id():
    t = Tokenizer.train(TEXT, 400)
    assert t.vocab_size <= 400 and t.eot_id == t.vocab_size - 1


def test_round_trip_random_unicode():
    t = Tokenizer.train(TEXT, 400)
    rng = random.Random(0)
    pool = "abc XYZ 123 .,!? \n\t" + "हिन्दीभाषा" + "日本語" + "😀🎉" + "éü"
    for _ in range(300):
        s = "".join(rng.choice(pool) for _ in range(rng.randint(0, 60)))
        assert t.decode(t.encode(s)) == s
    assert t.encode("") == []


def test_merges_compress():
    t = Tokenizer.train(TEXT, 400)
    s = "The cat sat on the mat."
    assert len(t.encode(s)) < len(s.encode())


def test_hindi_words_stay_one_chunk():
    assert re.findall(PATTERN, "हिन्दी") == ["हिन्दी"]


def test_eot_only_when_allowed():
    t = Tokenizer.train(TEXT, 400)
    s = f"hello {EOT} world"
    assert t.eot_id not in t.encode(s)
    assert t.encode(s, allow_eot=True).count(t.eot_id) == 1
    assert t.decode(t.encode(s)) == s


def test_byte_lengths():
    t = Tokenizer.train(TEXT, 400)
    lens = t.byte_lengths()
    s = "The cat sat on the mat."
    assert sum(lens[i] for i in t.encode(s)) == len(s.encode())
    assert lens[t.eot_id] == 0


def test_meta_with_windows_paths_loads_anywhere(tmp_path):
    import json
    from tinylm.data import load_meta
    (tmp_path / "meta.json").write_text(json.dumps({"tokenizer": "data\\tokenizer-4096.json"}))
    assert load_meta(tmp_path)["tokenizer"] == "data/tokenizer-4096.json"
