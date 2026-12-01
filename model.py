"""Everything the grader needs at test time: the character set, the text <-> id conversion, your input features
and your model with its `transcribe` method.

The grader imports ONLY this file and does (per clip, see README):
    model = MyModel(); model.load_state_dict(torch.load("weights.pth")); model.to(device).eval()
    with torch.no_grad():
        text = model.transcribe(waveform)      # waveform: 1-D float32 tensor in [-1, 1], 8 kHz, on `device`
so `transcribe` must do the whole job: features -> network -> decoding -> string. It also tests some of your
functions on their own (marked GRADED below, see README).

This is the homework (normal track): follow the template, train from scratch (the optional tournament has its own,
minimal template: model_tournament.py). The template leads you to a model that works for this task: a transformer
encoder with sin-cos positions whose output token k predicts the k-th character of the text (see `sequence_loss`).

FIXED INTERFACE (used by the grader and by evaluate.py; keep the names and the arguments, marked "FIXED" below):
    SAMPLE_RATE, ALPHABET, END, NUM_CLASSES        values unchanged
    text_to_ids(text)    ids_to_text(ids)    get_features(waveform)    sinusoidal_positions(T, d_model)
    attention(q, k, v, key_padding_mask=None)
    MultiHeadSelfAttention(d_model, num_heads, dropout=0.1) with forward(x, key_padding_mask)
    TransformerBlock(d_model, num_heads, dropout=0.1) with forward(x, key_padding_mask)
    MyModel()                                       must work without arguments
    MyModel.forward(features, lengths)              returns (log_probs, out_lengths)
    MyModel.transcribe(waveform)                    returns a str
GIVEN (do not change): sequence_loss, greedy_decode.
You may add any classes, functions or constants you need. This file must be self-contained (no other files of yours)
and may import only what the grader has: Python 3.13 (standard library), PyTorch 2.8.0 and numpy, scipy, PyYAML,
tqdm, soundfile, torchaudio, torchvision (versions: see README).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# FIXED: the data and the grader use these values.
SAMPLE_RATE = 8000  # Hz, all clips
# Every character that can appear in a label. The space separates words.
ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/=+-"
END = 0                           # "end of text" (also pads the labels in a batch); characters are 1..len(ALPHABET)
NUM_CLASSES = len(ALPHABET) + 1   # outputs of the network per token: END + one per character


# FIXED: name and arguments.
def text_to_ids(text):
    """Label string -> list of ints. Character ALPHABET[k] gets the id k + 1; the id 0 is END."""
    ### TODO 2.1 ###
    raise NotImplementedError


# FIXED: name and arguments.
def ids_to_text(ids):
    """List of ints (ids as in `text_to_ids`) -> string. Ids that are not characters (0, or above len(ALPHABET)) are
    skipped."""
    ### TODO 2.2 ###
    raise NotImplementedError


# FIXED: name and arguments; returns [num_channels, num_frames].
def get_features(waveform):
    """Input representation of one clip: 1-D float32 waveform tensor [num_samples] (8 kHz, values in [-1, 1])
    -> float32 tensor [num_channels, num_frames] (num_frames grows with the clip length, num_channels is fixed).

    A spectrogram works well: `torch.stft` (with a window, e.g. `torch.hann_window`) gives [frequencies, frames];
    use the magnitude on a log scale and normalize it per clip. Look at eda.ipynb: which frequencies does the signal
    occupy, and how short is the shortest beep? Keeping only the useful frequency rows makes the model smaller and
    faster. The hop (samples between frames) sets the time resolution: a few ms per frame resolves every beep.

    Used both in training (train.py) and by the grader (inside `transcribe`), so it must be deterministic and work
    on the device of the waveform (CPU or GPU). Augmentation does not belong here (see MorseDataset in train.py).
    """
    ### TODO 3.1 ###
    raise NotImplementedError


# ------------------------------------------------------------------ GIVEN: the loss and the decoding
def sequence_loss(log_probs, out_lengths, targets, target_lengths):
    """GIVEN. The loss of the model: cross-entropy per output token, averaged over the trained tokens.

    The model outputs one class distribution per token (log_probs [batch, tokens, NUM_CLASSES]). The label is laid
    over the tokens from the start: token 0 must predict the first character, token 1 the second, ..., token L-1
    the last one (L = len(label)) and token L must predict END. The tokens after END are not trained (their
    output is never read, see `greedy_decode`), nor the padded tokens of shorter clips. So the network has to learn
    to find the k-th character somewhere in the audio and write it at token k: attention over the whole clip makes
    this possible, and the positions (sin-cos) tell each token which k it is. The clip needs more tokens than
    characters (+1): a 15 s clip has 375 tokens of 40 ms, a label at most 45 characters.

    log_probs: [batch, tokens, NUM_CLASSES] (log_softmax over the classes), out_lengths: [batch] valid tokens per
    clip, targets: [batch, max label length] ids padded with END (0), target_lengths: [batch]. Returns a scalar.
    """
    B, T, C = log_probs.shape
    device = log_probs.device
    tl, ol = target_lengths.to(device)[:, None], out_lengths.to(device)[:, None]
    pos = torch.arange(T, device=device)[None]
    labels = torch.full((B, T), END, dtype=torch.long, device=device)
    n = min(targets.shape[1], T)
    labels[:, :n] = targets[:, :n].to(device)
    labels[(pos > tl) | (pos >= ol)] = -100                      # not trained: after END, and padding
    labels[(pos == tl) & (pos < ol)] = END
    return F.nll_loss(log_probs.float().reshape(-1, C), labels.reshape(-1), ignore_index=-100)


def greedy_decode(log_probs):
    """GIVEN. Log-probabilities of ONE clip [tokens, NUM_CLASSES] (valid tokens only) -> list of character ids:
    the most likely class per token, read from token 0 up to the first END (see sequence_loss)."""
    ids = []
    for i in log_probs.argmax(dim=-1).tolist():
        if i == END:
            break
        ids.append(i)
    return ids


# ------------------------------------------------------------------ the transformer encoder
# FIXED: name and arguments.
def sinusoidal_positions(T, d_model):
    """Sin-cos position encoding (as in "Attention Is All You Need"): [T, d_model] float32 with
        PE[t, 2i] = sin(t / 10000^(2i / d_model)),   PE[t, 2i + 1] = cos(t / 10000^(2i / d_model)).
    MyModel adds it to the tokens, so that every token knows its position t."""
    ### TODO 4.4 ###
    raise NotImplementedError


# FIXED: name and arguments. GRADED (1 point, see README).
def attention(q, k, v, key_padding_mask=None):
    """Scaled dot-product attention.

    q, k, v: [batch, heads, T, head_dim]; key_padding_mask: [batch, T] bool, True = padding (that key must get
    attention weight 0), or None (no padding). Returns [batch, heads, T, head_dim]: for every query, the average of
    the values weighted by softmax over the keys of (q . k) / sqrt(head_dim).

    Write it with basic tensor operations (matmul, masked_fill, softmax). The built-in attention of PyTorch
    (F.scaled_dot_product_attention, nn.MultiheadAttention, nn.Transformer*) is not allowed here.
    Memory note: the weights are [batch, heads, T, T]; fewer tokens (TODO 4.5) make this much cheaper.
    """
    ### TODO 4.1 ###
    raise NotImplementedError


# FIXED: name and arguments. GRADED (1 point, see README).
class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention: [batch, T, d_model] -> [batch, T, d_model]."""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        ### TODO 4.2 ###
        # Linear projections for the queries, keys and values (one Linear(d_model, 3 * d_model) or three), the output
        # projection Linear(d_model, d_model) and a dropout.

    def forward(self, x, key_padding_mask):
        """x: [batch, T, d_model]; key_padding_mask: [batch, T] bool, True = padding."""
        ### TODO 4.2 ###
        # 1. q, k, v = projections of x, each split into heads: [batch, heads, T, head_dim]
        # 2. attention(q, k, v, key_padding_mask)  (your function above)
        # 3. merge the heads back to [batch, T, d_model], then the output projection (and dropout)
        raise NotImplementedError


# FIXED: name and arguments.
class TransformerBlock(nn.Module):
    """One pre-norm transformer encoder block: [batch, T, d_model] -> [batch, T, d_model]."""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        ### TODO 4.3 ###
        # Two LayerNorms, a MultiHeadSelfAttention, a feed-forward network (Linear(d_model, 4 * d_model), GELU,
        # Linear(4 * d_model, d_model)) and dropout.

    def forward(self, x, key_padding_mask):
        ### TODO 4.3 ###
        # Pre-norm residual block:  x = x + attention(norm1(x));  x = x + feed_forward(norm2(x))
        raise NotImplementedError


# FIXED: the class name; MyModel() must work without arguments.
class MyModel(nn.Module):
    """Audio -> text: features -> front-end -> + positions -> transformer blocks -> one character per token.

    The constructor takes no arguments (the grader calls `MyModel()`): put your hyperparameters here as defaults.
    """

    def __init__(self):
        super().__init__()
        ### TODO 4.5 ###
        # 1. Front-end: turns the features [batch, num_channels, frames] into tokens [batch, d_model, T']: e.g.
        #    Conv1d(num_channels, d_model, kernel_size=2 * stride + 1, stride=stride, padding=stride), a GELU and one
        #    more Conv1d(d_model, d_model, 3, padding=1); a LayerNorm on its output (over d_model) helps the training.
        #    Tokens of about 40 ms work best (e.g. stride 8 on frames of 5 ms): far fewer tokens than frames, but
        #    still shorter than the shortest beep.
        # 2. A stack of TransformerBlocks (nn.ModuleList).
        # 3. A final LayerNorm and Linear(d_model, NUM_CLASSES).
        # A configuration that works: d_model 256, 4 heads, 6 blocks (~5M parameters).

    # FIXED: name and arguments; returns (log_probs, out_lengths).
    def forward(self, features, lengths):
        """features: [batch, num_channels, max_frames] (padded), lengths: [batch] number of valid frames per clip.

        Returns: (log_probs [batch, T', NUM_CLASSES] (log_softmax over the classes), out_lengths [batch] valid tokens
        per clip). A clip's output must not depend on the padding of the batch (mask the padded tokens).
        """
        ### TODO 4.6 ###
        # 1. front-end; out_lengths = the valid tokens per clip (how does your stride change the length?);
        #    set the padded tokens to 0 between the convolutions
        # 2. LayerNorm, then add sinusoidal_positions(T', d_model)
        # 3. key_padding_mask [batch, T'] (True = padding) from out_lengths
        # 4. the transformer blocks, the final LayerNorm and Linear, log_softmax
        raise NotImplementedError

    # FIXED: name and arguments; returns a str. The grader calls only this.
    @torch.no_grad()
    def transcribe(self, waveform):
        """1-D float32 waveform tensor [num_samples] (on the device of the model) -> transcribed text (str).

        Features (`get_features`) -> network (a batch of one clip) -> `greedy_decode` -> `ids_to_text`. The grader calls
        it once per clip, with the model in eval mode.
        """
        ### TODO 4.7 ###
        raise NotImplementedError
