"""Places on disk, found from this file, so that they do not depend on the current directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, RESULTS, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
