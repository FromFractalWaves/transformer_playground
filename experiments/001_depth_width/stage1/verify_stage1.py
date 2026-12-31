"""Keep the original Stage 1 verification command available."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    verifier = run_path(str(Path(__file__).resolve().parents[1] / "verify_production.py"))
    verifier["main"]("stage1")
