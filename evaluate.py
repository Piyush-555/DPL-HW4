"""Check your solution the way the grader does. GIVEN: do not change this file (it is not submitted).

1. Tests of the numbered TODOs in train.py, model.py and confs/config.yml on small synthetic data (no dataset needed).
2. With `--weights`: the CER of your weights on a split of the dataset, computed exactly like the grader does.

    python evaluate.py                                                      # only the tests
    python evaluate.py --data-dir data/normal/train --weights weights.pth   # tests + CER on that split
    python evaluate.py --tournament [--data-dir data/tournament/train --weights weights_tournament.pth]
                                         # tournament: checks of model_tournament.py (+ its CER) instead of the template
"""
import argparse
import contextlib
import csv
import importlib
import inspect
import io
import logging
import math
import os
import socket
import tempfile
import textwrap
import time
import tokenize
import wave

os.environ["TQDM_DISABLE"] = "1"  # no progress bars in the test output

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import RandomSampler, SequentialSampler

import model as M
import train

TESTS = []
CTX = {}  # "root": synthetic split, "config_path"
TEXTS = ["HELLO WORLD", "IT IS 5 PM", "WHERE ARE YOU?", "A B, C. D/E=F+G-H"]


def test(item, description):
    def register(fn):
        TESTS.append((item, description, fn))
        return fn
    return register


# ---------------------------------------------------------------- fixtures
def write_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(M.SAMPLE_RATE)
        w.writeframes(np.round(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def make_root(root):
    """Synthetic split: 4 clips (random tones of different lengths), labels.csv with tricky characters."""
    os.makedirs(os.path.join(root, "clips"))
    rng = np.random.default_rng(0)
    rows = []
    for i, text in enumerate(TEXTS):
        n = int(M.SAMPLE_RATE * (1.0 + 0.7 * i))
        t = np.arange(n) / M.SAMPLE_RATE
        x = 0.5 * np.sin(2 * np.pi * rng.uniform(200, 3000) * t) * (rng.random(n // 400 + 1)[np.arange(n) // 400] > 0.5) \
            + 0.05 * rng.standard_normal(n)
        cid = f"clip_{i:02d}"
        write_wav(os.path.join(root, "clips", cid + ".wav"), x)
        rows.append((cid, text))
    with open(os.path.join(root, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        w.writerows(rows)


def read_wav(path):
    """Reference reader (Python's wave module): float32 numpy array in [-1, 1]."""
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def dataset():
    return train.MorseDataset(CTX["root"])


def load_config():
    with open(CTX["config_path"]) as f:
        return yaml.safe_load(f)


def batch_of(n=3):
    ds = dataset()
    return train.collate_fn([ds[i] for i in range(n)])


# ---------------------------------------------------------------- 1. dataset
@test("1.1", "MorseDataset.samples: (wav path, text) per row of labels.csv, in file order")
def _():
    s = dataset().samples
    assert isinstance(s, list) and len(s) == len(TEXTS), f"expected a list of {len(TEXTS)} tuples, got {type(s)}"
    for (path, text), ref in zip(s, TEXTS):
        assert os.path.isfile(path), f"{path} is not a file (use <root>/clips/<id>.wav)"
        assert text == ref, f"expected the text {ref!r}, got {text!r}"


@test("1.2", "MorseDataset.__len__")
def _():
    assert len(dataset()) == len(TEXTS)


@test("1.3", "MorseDataset.load_waveform: 1-D float32 tensor in [-1, 1], the samples of the WAV file")
def _():
    ds = dataset()
    for i in range(len(TEXTS)):
        x = ds.load_waveform(i)
        ref = read_wav(ds.samples[i][0])
        assert isinstance(x, torch.Tensor) and x.dtype == torch.float32 and x.dim() == 1, \
            f"expected a 1-D float32 tensor, got {getattr(x, 'dtype', type(x))} {tuple(getattr(x, 'shape', ()))}"
        assert len(x) == len(ref), f"expected {len(ref)} samples, got {len(x)}"
        assert float(x.abs().max()) <= 1.0, "values must be in [-1, 1] (int16 / 32768)"
        assert np.allclose(x.numpy(), ref, atol=1e-3), "the values differ from the WAV samples / 32768"


@test("1.4", "MorseDataset.__getitem__: (get_features(waveform), text_to_ids(text)); also with train=True")
def _():
    ds = dataset()
    feats, target = ds[1]
    assert torch.allclose(feats, M.get_features(ds.load_waveform(1))), "features != get_features(load_waveform(idx))"
    assert isinstance(target, torch.Tensor) and target.dtype == torch.long, "the target must be a LongTensor"
    assert target.tolist() == M.text_to_ids(TEXTS[1]), "target != text_to_ids(label)"
    feats_t, target_t = train.MorseDataset(CTX["root"], train=True)[1]  # with your (optional) augmentation
    assert feats_t.dtype == torch.float32 and feats_t.dim() == 2 and feats_t.shape[0] == feats.shape[0], \
        f"train=True: expected float32 [{feats.shape[0]}, frames], got {feats_t.dtype} {tuple(feats_t.shape)}"
    assert target_t.tolist() == target.tolist(), "train=True: the target must not change"


# ---------------------------------------------------------------- 2. text
@test("2.1", "text_to_ids: ALPHABET[k] -> k + 1")
def _():
    assert list(M.text_to_ids(M.ALPHABET)) == list(range(1, len(M.ALPHABET) + 1))
    assert list(M.text_to_ids("AB C")) == [2, 3, 1, 4]


@test("2.2", "ids_to_text: inverse of text_to_ids, skips non-character ids such as 0")
def _():
    for t in TEXTS + [M.ALPHABET]:
        assert M.ids_to_text(M.text_to_ids(t)) == t, f"round trip failed for {t!r}"
    assert M.ids_to_text([0, 2, 0, 3, 0]) == "AB"


# ---------------------------------------------------------------- 3. features and batches
@test("3.1", "get_features: float32 [channels, frames], deterministic, fixed channels, more frames for longer clips")
def _():
    x1, x2 = torch.from_numpy(read_wav(dataset().samples[0][0])), torch.from_numpy(read_wav(dataset().samples[3][0]))
    f1, f2 = M.get_features(x1), M.get_features(x2)
    for f in (f1, f2):
        assert isinstance(f, torch.Tensor) and f.dtype == torch.float32 and f.dim() == 2, \
            f"expected a float32 tensor [channels, frames], got {getattr(f, 'dtype', type(f))} {tuple(getattr(f, 'shape', ()))}"
        assert torch.isfinite(f).all(), "features contain NaN / inf"
    assert f1.shape[0] == f2.shape[0], "the number of channels must not depend on the clip length"
    assert f2.shape[1] > f1.shape[1], "a longer clip must give more frames"
    assert torch.equal(f1, M.get_features(x1)), "get_features must be deterministic"


@test("3.2", "collate_fn: zero-padded features [B, C, T], lengths, targets padded with 0, target lengths")
def _():
    ds = dataset()
    items = [ds[i] for i in range(3)]
    feats, lengths, targets, tlens = train.collate_fn(items)
    T = max(f.shape[1] for f, _ in items)
    assert feats.shape == (3, items[0][0].shape[0], T), f"expected features {(3, items[0][0].shape[0], T)}, got {tuple(feats.shape)}"
    assert lengths.tolist() == [f.shape[1] for f, _ in items], "wrong lengths"
    for i, (f, t) in enumerate(items):
        assert torch.allclose(feats[i, :, :f.shape[1]], f), f"clip {i}: features changed"
        assert (feats[i, :, f.shape[1]:] == 0).all(), f"clip {i}: padding must be 0"
        assert targets[i, :len(t)].tolist() == t.tolist() and (targets[i, len(t):] == 0).all(), f"clip {i}: wrong target"
    assert tlens.tolist() == [len(t) for _, t in items], "wrong target lengths"
    assert targets.dtype == torch.long and lengths.dtype == torch.long and tlens.dtype == torch.long, "use LongTensors"


@test("3.3", "create_dataloaders: batches from collate_fn, training data shuffled, validation not")
def _():
    config = {**load_config(), "batch_size": 2, "num_workers": 0}
    ds = dataset()
    tl, vl = train.create_dataloaders(ds, ds, config)
    assert isinstance(tl.sampler, RandomSampler), "the training loader must shuffle"
    assert isinstance(vl.sampler, SequentialSampler), "the validation loader must not shuffle"
    assert tl.batch_size == 2 and vl.batch_size == 2, "use config['batch_size']"
    assert len(next(iter(vl))) == 4, "the loaders must use collate_fn"


@test("3.4", "confs/config.yml: every ❓ replaced by a value")
def _():
    config = load_config()
    for key, kind in (("batch_size", int), ("learning_rate", float), ("num_epochs", int), ("num_workers", int),
                      ("validate_every", int)):
        value = config.get(key)
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{key}: {value!r} is not a number"
        if kind is int:
            assert float(value).is_integer(), f"{key} must be an integer"
    assert config["batch_size"] >= 1 and config["learning_rate"] > 0 and config["validate_every"] >= 1


# ---------------------------------------------------------------- 4. model
BUILTIN_ATTENTION = ("scaled_dot_product_attention", "MultiheadAttention", "multi_head_attention_forward",
                     "Transformer", "TransformerEncoder", "TransformerEncoderLayer", "TransformerDecoderLayer")


def code_names(fn):
    """The identifiers used in the source of fn, without comments and strings (docstrings)."""
    src = textwrap.dedent(inspect.getsource(fn))
    return {t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.NAME}


@test("4.1", "attention: softmax(q k^T / sqrt(d)) v with a padding mask, basic tensor operations")
def _():
    used = sorted(code_names(M.attention) & set(BUILTIN_ATTENTION))
    assert not used, f"uses the built-in attention ({', '.join(used)}): write it with basic tensor operations"
    g = torch.Generator().manual_seed(0)
    for B, H, T, D, scale, pads in ((2, 3, 7, 8, 1.0, (0, 3)), (1, 1, 5, 16, 1.0, None), (3, 2, 1, 4, 1.0, (0, 0, 0)),
                                    (2, 4, 12, 32, 4.0, (5, 11))):
        q, k, v = (torch.randn(B, H, T, D, generator=g) * (scale if i < 2 else 1.0) for i in range(3))
        pad = None if pads is None else torch.arange(T)[None] >= (T - torch.tensor(pads))[:, None]
        s = q.double() @ k.double().transpose(-2, -1) / math.sqrt(D)
        if pad is not None:
            s = s.masked_fill(pad[:, None, None, :], float("-inf"))
        ref = torch.softmax(s, dim=-1) @ v.double()
        with torch.no_grad():
            out = M.attention(q, k, v, pad)
        assert isinstance(out, torch.Tensor) and out.shape == ref.shape, \
            f"expected a tensor {tuple(ref.shape)}, got {tuple(getattr(out, 'shape', ())) or type(out)}"
        assert torch.allclose(out.double(), ref, atol=1e-4, rtol=1e-3), \
            f"wrong output for q [{B}, {H}, {T}, {D}]" + (f", key_padding_mask padding {pads}" if pads else "")


def padded_pair(T=9, d=64, n_pad=3):
    """x [2, T, d] where clip 1 has n_pad padded tokens, the same x with other values at the padded tokens, mask."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, T, d, generator=g)
    pad = torch.zeros(2, T, dtype=torch.bool)
    pad[1, T - n_pad:] = True
    x2 = x.clone()
    x2[1, T - n_pad:] = 100 * torch.randn(n_pad, d, generator=g)
    return x, x2, pad


def check_block(module, x, x2, pad):
    out, out2 = module(x, pad), module(x2, pad)
    assert isinstance(out, torch.Tensor) and out.shape == x.shape, \
        f"expected the shape {tuple(x.shape)}, got {tuple(getattr(out, 'shape', ())) or type(out)}"
    assert torch.isfinite(out).all(), "the output contains NaN / inf"
    valid = ~pad
    assert torch.allclose(out[valid], out2[valid], atol=1e-4), \
        "the outputs at the valid tokens change when the padded tokens change: is key_padding_mask used?"


@test("4.2", "MultiHeadSelfAttention: [B, T, d] -> [B, T, d], uses attention, padded keys ignored, no positions inside")
def _():
    torch.manual_seed(0)
    mha = M.MultiHeadSelfAttention(64, 4, dropout=0.0).eval()
    assert sum(p.numel() for p in mha.parameters()) > 0, "no parameters (projections missing?)"
    calls = []
    attn = M.attention
    M.attention = lambda q, k, v, *a, **kw: (calls.append(tuple(q.shape)), attn(q, k, v, *a, **kw))[1]
    try:
        x, x2, pad = padded_pair()
        with torch.no_grad():
            check_block(mha, x, x2, pad)
            perm = torch.randperm(x.shape[1])
            out, out_p = mha(x[:1], None), mha(x[:1, perm], None)
    finally:
        M.attention = attn
    assert calls and all(len(c) == 4 and c[1] == 4 for c in calls), \
        "call your attention() on q, k, v split into heads ([batch, heads, T, head_dim])"
    assert torch.allclose(out[:, perm], out_p, atol=1e-4), \
        "reordering the tokens must reorder the outputs the same way (positions are added in MyModel, not here)"


@test("4.3", "TransformerBlock: [B, T, d] -> [B, T, d], padded tokens ignored, gradients reach all parameters")
def _():
    torch.manual_seed(0)
    block = M.TransformerBlock(64, 4, dropout=0.0)
    assert any(isinstance(m, M.MultiHeadSelfAttention) for m in block.modules()), "use MultiHeadSelfAttention"
    x, x2, pad = padded_pair()
    with torch.no_grad():
        check_block(block.eval(), x, x2, pad)
    block.train()
    block(x, pad)[~pad].sum().backward()
    missing = [n for n, p in block.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, f"no gradient reaches {missing}"


@test("4.4", "sinusoidal_positions: PE[t, 2i] = sin(t / 10000^(2i/d)), PE[t, 2i+1] = cos(...)")
def _():
    for T, d in ((7, 16), (50, 256)):
        pe = M.sinusoidal_positions(T, d)
        assert isinstance(pe, torch.Tensor) and tuple(pe.shape) == (T, d), f"expected a tensor [{T}, {d}]"
        t = torch.arange(T, dtype=torch.float64)[:, None]
        w = 10000.0 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
        assert torch.allclose(pe[:, 0::2].double(), torch.sin(t * w), atol=1e-4), "wrong even columns (sin)"
        assert torch.allclose(pe[:, 1::2].double(), torch.cos(t * w), atol=1e-4), "wrong odd columns (cos)"


@test("4.5", "MyModel(): an nn.Module with trainable parameters")
def _():
    m = M.MyModel()
    assert isinstance(m, nn.Module), "MyModel must be an nn.Module"
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) > 0, "MyModel has no trainable parameters yet"


@test("4.6", "MyModel.forward: (log_probs [B, T', NUM_CLASSES], out_lengths), independent of the padding, loss works")
def _():
    torch.manual_seed(0)
    m = M.MyModel().eval()
    ds = dataset()
    items = [ds[i] for i in (0, 3)]  # a short and a long clip: the short one is padded in the batch
    feats, lengths, targets, tlens = train.collate_fn(items)
    with torch.no_grad():
        out = m(feats, lengths)
        assert isinstance(out, (tuple, list)) and len(out) == 2, "forward must return (log_probs, out_lengths)"
        log_probs, out_lengths = out
        B, T = log_probs.shape[:2]
        assert log_probs.dim() == 3 and B == 2 and log_probs.shape[2] == M.NUM_CLASSES, \
            f"expected log_probs [2, steps, {M.NUM_CLASSES}], got {tuple(log_probs.shape)}"
        assert torch.isfinite(log_probs).all(), "log_probs contain NaN / inf"
        assert torch.allclose(log_probs.float().exp().sum(-1), torch.ones(B, T), atol=1e-3), \
            "log_probs must be log-probabilities (log_softmax over the classes)"
        out_lengths = torch.as_tensor(out_lengths).cpu()
        assert out_lengths.shape == (2,) and int(out_lengths.max()) == T and int(out_lengths.min()) >= 1, \
            f"out_lengths {out_lengths.tolist()}: expected the valid steps per clip (the longest = {T})"
        assert int(out_lengths[0]) < int(out_lengths[1]), "the shorter clip must have fewer valid steps"
        alone, alone_len = m(items[0][0][None], torch.tensor([items[0][0].shape[1]]))
        n = int(out_lengths[0])
        assert int(torch.as_tensor(alone_len)[0]) == n, "out_lengths of a clip must not depend on the batch"
        assert torch.allclose(alone[0, :n].float(), log_probs[0, :n].float(), atol=1e-3), \
            "the output of a clip changes when it is padded in a batch: mask the padding (front-end and attention)"
    m.train()
    log_probs, out_lengths = m(feats, lengths)
    assert int(torch.as_tensor(out_lengths).min()) > int(tlens.max()), \
        "fewer tokens than characters + 1: use a smaller stride (shorter tokens)"
    loss = M.sequence_loss(log_probs, out_lengths, targets, tlens)
    assert loss.dim() == 0 and torch.isfinite(loss), f"sequence_loss is not a finite scalar: {loss}"
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()), "no gradient reaches the parameters"


@test("4.7", "MyModel.transcribe: waveform -> str of ALPHABET characters (also for a short / silent clip)")
def _():
    m = M.MyModel().eval()
    ds = dataset()
    for x in (ds.load_waveform(0), torch.zeros(M.SAMPLE_RATE // 4)):
        with torch.no_grad():
            text = m.transcribe(x)
        assert isinstance(text, str), f"expected a str, got {type(text)}"
        assert set(text) <= set(M.ALPHABET), f"characters outside ALPHABET: {set(text) - set(M.ALPHABET)}"


# ---------------------------------------------------------------- 5. training loop
TRAINED = {}


def run_tiny_training():
    """train.run_training on the synthetic clips: 3 epochs, validation after every epoch."""
    if "result" in TRAINED:
        return TRAINED["result"]
    torch.manual_seed(0)
    device = train.get_device()
    m = M.MyModel().to(device)
    init = [p.detach().clone() for p in m.parameters()]
    config = {**load_config(), "batch_size": 2, "num_workers": 0, "num_epochs": 3, "validate_every": 1, "warmup_steps": 2}
    ds = dataset()
    tl, _ = train.create_dataloaders(ds, ds, config)
    logger = logging.getLogger("evaluate_tests")
    logger.propagate, logger.handlers = False, [logging.NullHandler()]
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "models"))
        best = train.run_training(tl, ds, config, tmp, logger, m, device)
        saved = os.path.isfile(os.path.join(tmp, "models", "best_model.pth"))
    TRAINED["result"] = (m, init, best, saved)
    return TRAINED["result"]


@test("5.1-5.6", "run_training: runs, changes the weights, finite loss, saves the best model")
def _():
    m, init, best, saved = run_tiny_training()
    assert any(not torch.equal(p.detach().cpu(), q.cpu()) for p, q in zip(m.parameters(), init)), \
        "the weights did not change (optimizer step missing?)"
    assert math.isfinite(best), "no validation CER (is the loss finite? is validation reached?)"
    assert saved, "best_model.pth was not saved"


# ---------------------------------------------------------------- 6. validation
class Spy(nn.Module):
    def __init__(self, answer):
        super().__init__()
        self.fc, self.answer, self.calls = nn.Linear(1, 1), answer, []

    def transcribe(self, waveform):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return self.answer


@test("6.1", "evaluate: runs without gradient tracking")
def _():
    spy = Spy("HELLO WORLD")
    train.evaluate(spy, dataset(), torch.device("cpu"))
    assert spy.calls and not any(g for _, g in spy.calls), "gradients are enabled during validation"


@test("6.2", "evaluate: switches the model to evaluation mode; correct mean CER")
def _():
    spy = Spy("HELLO WORLD")
    spy.train()
    score, _ = train.evaluate(spy, dataset(), torch.device("cpu"))
    assert spy.calls and not any(t for t, _ in spy.calls), "the model is in training mode during validation"
    expected = np.mean([train.cer(t, "HELLO WORLD") for t in TEXTS])
    assert abs(score - expected) < 1e-9, f"expected CER {expected:.4f}, got {score:.4f}"


# ---------------------------------------------------------------- main
# The parts that are graded in BRUTE (1 point each, see README): the grader runs the same checks.
GRADED = {"dataset + collate_fn": ["1.1", "1.2", "1.3", "1.4", "3.2"], "dataloaders": ["3.3"], "attention": ["4.1"],
          "multi-head self-attention": ["4.2"], "training loop": ["5.1-5.6"], "evaluation": ["6.1", "6.2"]}


def run_tests():
    passed, results = 0, {}
    for item, description, fn in TESTS:
        try:
            fn()
            status, msg = "PASS", ""
            passed += 1
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
            status = "FAIL"
            msg = "not implemented yet" if isinstance(e, NotImplementedError) or "ellipsis" in text.lower() else text
        results[item] = status == "PASS"
        graded = any(item in items for items in GRADED.values())
        print(f"[{status}] {item}{' (graded)' if graded else ''} {description}" + (f"\n         -> {msg}" if msg else ""))
    print(f"\nTests passed: {passed}/{len(TESTS)}")
    ok = {item for item, status in results.items() if status}
    parts = [name for name, items in GRADED.items() if all(i in ok for i in items)]
    print(f"Graded parts passing (1 point each in BRUTE, see README): {len(parts)}/{len(GRADED)}"
          + (f" ({', '.join(parts)})" if parts else ""))
    return passed == len(TESTS)


# ---------------------------------------------------------------- tournament (python evaluate.py --tournament)
@contextlib.contextmanager
def no_network():
    """Like the grader: every connection (and DNS lookup) fails."""
    def blocked(*args, **kwargs):
        raise OSError("no internet during the evaluation: do not download anything")
    connect, getaddrinfo = socket.socket.connect, socket.getaddrinfo
    socket.socket.connect, socket.getaddrinfo = blocked, blocked
    try:
        yield
    finally:
        socket.socket.connect, socket.getaddrinfo = connect, getaddrinfo


def run_tournament_tests():
    """model_tournament.py: MyModel() without internet, transcribe -> str. Returns True if both pass."""
    ok = True
    try:
        with no_network():
            T = importlib.import_module("model_tournament")
            m = T.MyModel().eval()
        print("[PASS] T.1 model_tournament.MyModel(): built without arguments and without internet")
        x = torch.from_numpy(read_wav(os.path.join(CTX["root"], "clips", "clip_00.wav")))
        with torch.no_grad(), no_network():
            text = m.transcribe(x)
        assert isinstance(text, str), f"expected a str, got {type(text)}"
        print("[PASS] T.3 model_tournament.MyModel.transcribe: returns a str")
    except Exception as e:
        ok = False
        msg = "not implemented yet" if isinstance(e, NotImplementedError) else f"{type(e).__name__}: {e}"
        print(f"[FAIL] model_tournament.py\n         -> {msg}")
    return ok


def compute_cer(args):
    """The grader's evaluation: MyModel(), load weights, eval mode, no gradients, transcribe every clip, mean CER."""
    device = torch.device("cpu") if args.cpu else train.get_device()
    print(f"Size of {args.weights}: {os.path.getsize(args.weights) / 2 ** 20:.1f} MB")
    m = (importlib.import_module("model_tournament") if args.tournament else M).MyModel()
    m.load_state_dict(torch.load(args.weights, map_location="cpu"))
    m.to(device).eval()
    with open(os.path.join(args.data_dir, "labels.csv"), newline="") as f:
        rows = list(csv.DictReader(f))[:args.max_clips]
    errors, t0 = [], time.time()
    for k, row in enumerate(rows):
        x = torch.from_numpy(read_wav(os.path.join(args.data_dir, "clips", row["id"] + ".wav"))).to(device)
        with torch.no_grad():
            hyp = m.transcribe(x)
        errors.append(train.cer(row["text"], hyp))
        if k < 5:
            print(f"  {row['id']}: label {row['text']!r}\n  {' ' * len(row['id'])}  model {hyp!r}")
    print(f"CER on {args.data_dir} ({len(rows)} clips): {np.mean(errors):.4f}  "
          f"({(time.time() - t0) / len(rows) * 1000:.0f} ms per clip on {device})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="confs/config.yml")
    parser.add_argument("--weights", help="weights.pth: also compute the CER on --data-dir")
    parser.add_argument("--data-dir", help="a split folder with labels.csv and clips/ (needed with --weights)")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="compute the CER on the CPU (the grader may have no GPU)")
    parser.add_argument("--tournament", action="store_true",
                        help="check model_tournament.py (and the CER of --weights with it) instead of the template")
    args = parser.parse_args()
    if args.weights and not args.data_dir:
        parser.error("--weights needs --data-dir")
    with tempfile.TemporaryDirectory() as root:
        make_root(os.path.join(root, "split"))
        CTX.update(root=os.path.join(root, "split"), config_path=args.config)
        all_passed = run_tournament_tests() if args.tournament else run_tests()
    if args.weights:
        if not all_passed:
            print("\nWARNING: some tests failed, the CER below may be wrong or the evaluation may crash.")
        compute_cer(args)


if __name__ == "__main__":
    main()
