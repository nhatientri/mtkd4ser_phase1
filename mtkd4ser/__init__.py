"""MTKD4SER – multi-teacher knowledge distillation for speech emotion recognition (library code).

Entry points stay at the repo root: main.py, summarize_results.py and the data-prep scripts.
"""

# datasets 3.x (we pin <4 for audio decoding) imports torchvision.io.VideoReader in its numpy formatter
# whenever torchvision is loaded, and newer torchvision (e.g. Kaggle's image) no longer has it. We never
# decode video, so switch that path off for every DataLoader batch.
try:
    from datasets import config as _datasets_config
    _datasets_config.TORCHVISION_AVAILABLE = False
except ImportError:
    pass
