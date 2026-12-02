"""Run scripts/play_wm.py unchanged, but able to load fix-2 checkpoints as well.

  python improve_blocks/play_any.py --predictor model:<path to model.pt> [--camera]
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_fix3 import register   # reads fix-2 and fix-3 checkpoints

register()
sys.argv[0] = str(ROOT / "scripts" / "play_wm.py")
runpy.run_path(str(ROOT / "scripts" / "play_wm.py"), run_name="__main__")
