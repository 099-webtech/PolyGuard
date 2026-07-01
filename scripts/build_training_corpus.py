#!/usr/bin/env python3
"""
Build an expanded training corpus for PolyGuard fine-tuning.

Includes:
  - Security vulnerability patterns (SQLi, XSS, secrets, crypto, memory)
  - Lesson-style correctness bugs (pandas/numpy mistakes learners make)
  - Clean reference solutions

Usage:
    python scripts/build_training_corpus.py
    python -m src.data_pipeline.dataset_builder
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_OUT = ROOT / "data" / "raw" / "polycode_corpus.json"

VULNERABLE = [
    {
        "code": 'query = "SELECT * FROM users WHERE id = " + user_id\ncursor.execute(query)',
        "language": "python",
        "labels": ["sql_injection"],
        "source": "corpus",
    },
    {
        "code": "document.innerHTML = userInput;",
        "language": "javascript",
        "labels": ["xss"],
        "source": "corpus",
    },
    {
        "code": 'API_KEY = "sk-abc123supersecret"\npassword = "hunter2"',
        "language": "python",
        "labels": ["hardcoded_secret"],
        "source": "corpus",
    },
    {
        "code": "import hashlib\nprint(hashlib.md5(data).hexdigest())",
        "language": "python",
        "labels": ["weak_crypto"],
        "source": "corpus",
    },
    {
        "code": "char buf[64];\nstrcpy(buf, argv[1]);",
        "language": "cpp",
        "labels": ["buffer_overflow"],
        "source": "corpus",
    },
    # Lesson-style bugs (labeled as weak patterns / correctness)
    {
        "code": "import pandas as pd\nprint(pandas.shape)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\nff = pd.DataFrame({'a':[1]})\nprint(ff.shape)",
        "language": "python",
        "labels": [],
        "source": "lesson_clean",
    },
    {
        "code": "import pandas\nprint(pandas.shape)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import numpy as np\nprint(np.shape)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import numpy as np\narr = np.array([1,2,3])\nprint(arr.shape)",
        "language": "python",
        "labels": [],
        "source": "lesson_clean",
    },
    {
        "code": "name = ff\nprint(name)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\ndf = pf.DataFrame({\"val\": [1, 2]}, index=[\"x\", \"y\"])\nprint(db.loc[\"y\", \"val\"])",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\ndf = bd.DataFrame({\"fruit\": [\"apple\"]})\nprint(df)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\ndf = pd.DataFrame({\"a\": [1]})\nprint(db)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\ns = pf.Series([10, 20, 30], index=[\"a\", \"b\", \"c\"])\nprint(s)",
        "language": "python",
        "labels": ["broken_auth"],
        "source": "lesson_bug",
    },
    {
        "code": "import pandas as pd\ndf = pd.DataFrame({\"val\": [1, 2]}, index=[\"x\", \"y\"])\nprint(df.loc[\"y\", \"val\"])",
        "language": "python",
        "labels": [],
        "source": "lesson_clean",
    },
]

CLEAN = [
    {
        "code": "import pandas as pd\ndf = pd.DataFrame({'sales': [10, 20]})\nprint(df.shape)",
        "language": "python",
        "labels": [],
        "source": "lesson_clean",
    },
    {
        "code": "import pandas as pd\ns = pd.Series([1, 2, 3])\nprint(s.mean())",
        "language": "python",
        "labels": [],
        "source": "lesson_clean",
    },
    {
        "code": "cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
        "language": "python",
        "labels": [],
        "source": "corpus",
    },
    {
        "code": "const el = document.createTextNode(userInput);\ndiv.appendChild(el);",
        "language": "javascript",
        "labels": [],
        "source": "corpus",
    },
    {
        "code": "#include <iostream>\nint main() { std::cout << \"ok\"; return 0; }",
        "language": "cpp",
        "labels": [],
        "source": "corpus",
    },
]


def main() -> None:
    samples = []
    for item in VULNERABLE * 40 + CLEAN * 40:
        samples.append(item)

    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_OUT, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    vuln = sum(1 for s in samples if s["labels"])
    print(f"Wrote {len(samples)} samples to {RAW_OUT} ({vuln} vulnerable, {len(samples)-vuln} clean)")
    print("Next: python -m src.data_pipeline.dataset_builder")
    print("Then:  python scripts/finetune_polyguard.py")


if __name__ == "__main__":
    main()
