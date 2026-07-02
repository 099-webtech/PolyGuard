#!/usr/bin/env python3
"""
Build labeled training corpus for PolyGuard ML (binary + multi-label).

Output: data/raw/polycode_corpus.json
Each sample: { "code", "language", "labels", "source" }
  - empty labels  = clean / safe
  - non-empty     = vulnerable / needs fix
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "polycode_corpus.json"


def _sample(code: str, language: str, labels: list[str], source: str) -> dict:
    return {"code": code.strip(), "language": language, "labels": labels, "source": source}


def security_samples() -> list[dict]:
    rows = [
        (
            'query = "SELECT * FROM users WHERE id = " + user_id\ncursor.execute(query)',
            "python",
            ["sql_injection"],
        ),
        (
            'db.execute(f"SELECT * FROM t WHERE id = {user_id}")',
            "python",
            ["sql_injection"],
        ),
        ("document.innerHTML = userInput;", "javascript", ["xss"]),
        ("element.outerHTML = req.body.comment;", "javascript", ["xss"]),
        (
            'char buf[64];\nstrcpy(buf, argv[1]);',
            "cpp",
            ["buffer_overflow"],
        ),
        (
            'API_KEY = "sk-abc123supersecret"\npassword = "hunter2"',
            "python",
            ["hardcoded_secret"],
        ),
        (
            "import hashlib\nh = hashlib.md5(data).hexdigest()",
            "python",
            ["weak_crypto"],
        ),
        (
            "def login(user, pwd):\n    if pwd == stored_password:\n        return True",
            "python",
            ["broken_auth"],
        ),
        (
            "cursor.execute('SELECT * FROM products WHERE name = %s', (name,))",
            "python",
            [],
        ),
        (
            "const safe = document.createTextNode(userInput);\ndiv.appendChild(safe);",
            "javascript",
            [],
        ),
    ]
    out = []
    for code, lang, labels in rows:
        for _ in range(25):
            out.append(_sample(code, lang, labels, "security"))
    return out


def lesson_bug_samples() -> list[dict]:
    """Common PolyCode lesson mistakes — labeled vulnerable for binary ML."""
    bugs = [
        (
            """import pandas as pd
df = pf.DataFrame({"val": [1, 2]}, index=["x", "y"])
print(df.loc["y", "val"])""",
            ["broken_auth"],
        ),
        (
            """import pandas as pd-plan pd
df = pd.DataFrame({"a": [1, 2]})
print(db.loc["a"])""",
            ["broken_auth"],
        ),
        (
            """import pandas as pd
df = pf.DataFrame({"val": [1, 2]}, index=["x", "y"])
print(db.loc["y", "val"])""",
            ["broken_auth"],
        ),
        (
            """import numpy as np
arr = nf.array([1, 2, 3])
print(arr.mean())""",
            ["broken_auth"],
        ),
        (
            """import pandas as pd
s = pd.Series([1, 2, 3])
print(ds.mean())""",
            ["broken_auth"],
        ),
        (
            """print(pd.shape)""",
            ["broken_auth"],
        ),
    ]
    clean = [
        """import pandas as pd
df = pd.DataFrame({"val": [1, 2]}, index=["x", "y"])
print(df.loc["y", "val"])""",
        """import numpy as np
arr = np.array([1, 2, 3])
print(arr.mean())""",
        """import pandas as pd
s = pd.Series([1, 2, 3])
print(s.mean())""",
        """import pandas as pd
df = pd.DataFrame({"a": [1, 2, 3]})
print(df.shape)""",
    ]
    out = []
    for code, labels in bugs:
        for _ in range(40):
            out.append(_sample(code, "python", labels, "lesson_bug"))
    for code in clean:
        for _ in range(30):
            out.append(_sample(code, "python", [], "lesson_clean"))
    return out


def main() -> None:
    samples = security_samples() + lesson_bug_samples()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    vuln = sum(1 for s in samples if s["labels"])
    clean = len(samples) - vuln
    print(f"Wrote {len(samples)} samples to {OUT} ({vuln} vulnerable, {clean} clean)")
    print("Next: python -m src.data_pipeline.dataset_builder")
    print("Then:  python scripts/finetune_polyguard.py")


if __name__ == "__main__":
    main()
