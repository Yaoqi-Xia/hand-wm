"""Run scripts/eval_wm.py unchanged, but name each model predictor after its folder
(eval_wm names every Transformer the same, so two models would be pooled together).

  python improve_blocks/eval_compare.py --predictors model:A/model.pt,model:B/model.pt --out ...
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_wm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_fix3 import register
register()
from handwm import predictors

_orig = predictors.make_predictor


def make_named(spec):
    p = _orig(spec)
    if spec.startswith("model:"):
        p.name = Path(spec[len("model:"):]).parent.name
    return p


eval_wm.make_predictor = make_named
if __name__ == "__main__":
    eval_wm.main()
