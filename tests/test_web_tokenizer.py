"""The browser tokenizer (web/tokenizer.js) must give exactly the same token ids as the Python one."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from tinylm.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ["Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. " * 40,
          "Tom's dog didn't want to run. They're happy! 123 apples, 4.5 kg; x=y+1\n\n  indented\ttab " * 30,
          "हिन्दी भाषा बहुत सुंदर है। नमस्ते दुनिया " * 20]

NODE_SCRIPT = """
const { Tokenizer } = require(process.argv[2]);
const fs = require("fs");
const tok = new Tokenizer(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
fs.writeFileSync(process.argv[5], JSON.stringify(cases.map((s) => ({ ids: tok.encode(s), text: tok.decode(tok.encode(s)) }))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_js_tokenizer_matches_python(tmp_path):
    tok = Tokenizer.train(CORPUS, 600)
    tok.save(tmp_path / "tok.json")
    rng = random.Random(0)
    pool = list("abcXYZ019 .,!?'\"\n\t-") + list("हिन्दी") + ["日", "😀", "é", "\u00a0", "\r"]
    cases = ["".join(rng.choice(pool) for _ in range(rng.randint(0, 60))) for _ in range(300)]
    cases += ["", " ", "don't they're", "a  b   c", "e\u0301", "<|endoftext|>"] + CORPUS
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (tmp_path / "run.js").write_text(NODE_SCRIPT, encoding="utf-8")
    subprocess.run(["node", str(tmp_path / "run.js"), str(ROOT / "web" / "tokenizer.js"), str(tmp_path / "tok.json"),
                    str(tmp_path / "cases.json"), str(tmp_path / "out.json")], check=True)
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    for case, js in zip(cases, out):
        assert js["ids"] == tok.encode(case), repr(case)
        assert js["text"] == case
