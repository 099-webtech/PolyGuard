"""
PolyGuard HuggingFace / local API
Hybrid analysis: rules engine + optional ML model signal.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="PolyGuard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SEVERITY_PENALTY = {"Critical": 3, "critical": 3, "High": 2, "high": 2, "Medium": 1, "medium": 1, "Low": 0.5, "low": 0.5}

_model = None
_tokenizer = None


class CodeRequest(BaseModel):
    code: str
    language: str = "python"


def _load_ml_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        return None, None

    local_path = Path(__file__).parent / "models_saved" / "polyguard-model-finetuned"
    if not local_path.exists():
        local_path = Path(__file__).parent / "models_saved" / "polyguard-model"
    model_name = os.getenv("POLYGUARD_MODEL_NAME", "")
    if not model_name and local_path.exists():
        model_name = str(local_path)

    if not model_name:
        return None, None

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForSequenceClassification.from_pretrained(model_name)
        _model.eval()
        return _model, _tokenizer
    except Exception:
        return None, None


def _run_rules(code: str, language: str) -> List[Dict[str, Any]]:
    try:
        from src.rules_engine.rules_engine import run_rules

        findings = []
        for f in run_rules(code, language):
            findings.append(
                {
                    "category": "Security",
                    "severity": f.severity.lower(),
                    "line": f.line,
                    "title": f.vuln_type.replace("_", " ").title(),
                    "detail": f.message,
                    "recommendation": f.suggested_fix or f.message,
                    "cwe": f.cwe,
                    "confidence": f.confidence,
                }
            )
        return findings
    except Exception:
        return []


def _ml_signal(code: str) -> Optional[Dict[str, float]]:
    model, tokenizer = _load_ml_model()
    if not model or not tokenizer:
        return None

    import torch

    inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=256, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    clean = float(probs[0][0].item())
    vuln = float(probs[0][1].item())
    return {"clean": clean, "vuln": vuln, "ml_score": round(clean * 10, 1)}


def _grade(score: float) -> str:
    if score >= 9:
        return "A"
    if score >= 8:
        return "B"
    if score >= 7:
        return "C"
    if score >= 5:
        return "D"
    return "F"


def _compute_score(findings: List[Dict[str, Any]], ml_score: Optional[float] = None) -> float:
    score = 10.0
    for f in findings:
        score -= SEVERITY_PENALTY.get(f.get("severity", "low"), 0.5)
    if ml_score is not None:
        score = min(score, ml_score)
    return max(0.0, round(score, 1))


@app.get("/")
def home():
    return {"status": "PolyGuard API is running", "analyzer": "hybrid"}


@app.post("/analyze")
def analyze(request: CodeRequest):
    code = request.code.strip()
    language = request.language.lower()
    lines = [ln for ln in code.splitlines() if ln.strip()]

    findings = _run_rules(code, language)
    ml = _ml_signal(code)

    score = _compute_score(findings, ml["ml_score"] if ml else None)
    vuln_conf = ml["vuln"] * 100 if ml else min(99, len(findings) * 18)
    clean_conf = 100 - vuln_conf

    if score < 5 or any(f.get("severity") in ("critical", "high") for f in findings):
        risk = "high" if score < 5 else "medium"
        verdict = "NEEDS WORK"
    elif findings:
        risk = "low"
        verdict = "REVIEW"
    else:
        risk = "safe"
        verdict = "EXCELLENT" if score >= 8 else "ACCEPTABLE"

    tips = [f["recommendation"] for f in findings[:6]]
    if not tips and score >= 8:
        tips = ["No issues detected for this snippet."]

    return {
        "score": score,
        "grade": _grade(score),
        "risk": risk,
        "verdict": verdict,
        "clean_confidence": round(clean_conf, 1),
        "vuln_confidence": round(vuln_conf, 1),
        "findings": [f["detail"] for f in findings],
        "structured_findings": findings,
        "tips": tips,
        "language": language,
        "lines_analyzed": len(lines),
        "analyzer": "polyguard-hybrid",
    }
