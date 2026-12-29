"""Project-wide filesystem locations.

Every default path in the training, eval and helper scripts is resolved from here, so the scripts behave the
same no matter which directory they are launched from. Set MINIMIND_ROOT to point data/, out/ and checkpoints/
somewhere else (for example a larger disk).
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# src/minimind/paths.py -> repository root (valid for the editable install that `uv sync` creates)
PROJECT_ROOT = Path(os.environ.get("MINIMIND_ROOT", PACKAGE_DIR.parent.parent)).resolve()

# Tokenizers ship inside the package, next to the model code
TOKENIZER_DIR = PACKAGE_DIR / "model"                # English tokenizer (default)
TOKENIZER_ZH_DIR = TOKENIZER_DIR / "tokenizer_zh"    # original Chinese tokenizer

# Generated artifacts live at the repository root and are git-ignored
DATA_DIR = PROJECT_ROOT / "data"                     # *.jsonl training data
OUT_DIR = PROJECT_ROOT / "out"                       # final .pth weights
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"        # resumable training state
