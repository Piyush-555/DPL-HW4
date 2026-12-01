"""Tournament (optional, see README): your model for the tournament track. Anything goes here: any architecture,
loss and decoding, and pretrained models are allowed. Only this interface is fixed.

The grader imports ONLY this file and does (per clip):
    model = MyModel(); model.load_state_dict(torch.load("weights_tournament.pth")); model.to(device).eval()
    with torch.no_grad():
        text = model.transcribe(waveform)      # waveform: 1-D float32 tensor in [-1, 1], 8 kHz, on `device`

FIXED INTERFACE (keep the names and the arguments):
    MyModel()                       must work without arguments and WITHOUT internet: no downloads in __init__
                                    (build the architecture here; all weights, pretrained ones included, are loaded
                                    from weights_tournament.pth by the grader)
    MyModel.transcribe(waveform)    returns a str (characters of ALPHABET; compared in upper case)
This file must be self-contained (no other files of yours) and may import only what the grader has: Python 3.13
(standard library), PyTorch 2.8.0, numpy, scipy, PyYAML, tqdm, soundfile, torchaudio, and for the tournament transformers, safetensors, sentencepiece, timm, einops, librosa (versions: see README).
"""
import torch
import torch.nn as nn

SAMPLE_RATE = 8000  # Hz, all clips
# Every character that can appear in a label. The space separates words.
ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/=+-"


# FIXED: the class name; MyModel() must work without arguments and without internet.
class MyModel(nn.Module):
    """Audio -> text model for the tournament track."""

    def __init__(self):
        super().__init__()
        ### TODO T.1 ###
        # Your architecture (from scratch, or the architecture of a pretrained model: its weights come from
        # weights_tournament.pth, do not download them here).

    def forward(self, *args, **kwargs):
        ### TODO T.2 ###
        # Whatever your training needs (the grader does not call it directly).
        raise NotImplementedError

    # FIXED: name and arguments; returns a str. The grader calls only this.
    @torch.no_grad()
    def transcribe(self, waveform):
        """1-D float32 waveform tensor [num_samples] (8 kHz, on the device of the model) -> transcribed text (str)."""
        ### TODO T.3 ###
        raise NotImplementedError
