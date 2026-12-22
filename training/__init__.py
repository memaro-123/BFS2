"""Stage 1 Dual-Stream MERT training package.

Trains ``m-a-p/MERT-v1-95M`` on rendered BIAS FX 2 clips to predict rig IDs
(amp / drive / mod / delay / reverb) and the 24-slot knob vector ``p0``, with
a supervised contrastive head for rift-invariance across DI riffs.

Designed for a 6 GB VRAM laptop: fp16, gradient checkpointing, small batch +
accumulation, bottom ~70% of the backbone frozen.
"""

__version__ = "0.1.0"
