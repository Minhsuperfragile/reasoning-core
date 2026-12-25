"""Where the original code lives: the Cale_Experimentation repo, next to this one unless CALE_REPO says otherwise."""
import os
from pathlib import Path

CALE = Path(os.environ.get("CALE_REPO", Path(__file__).resolve().parents[2] / "Cale_Experimentation"))
DECOMP = CALE / "research/qwen4_35b_lab/decomposition"
