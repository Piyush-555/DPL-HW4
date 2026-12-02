"""Training of your model. Submitted together with model.py (so that we can see how the weights were trained), but the
grader does not run it.

FIXED INTERFACE (used by evaluate.py; keep the names and the arguments, marked "FIXED" below):
    MorseDataset(root, train=False) with .samples, __len__, load_waveform(idx), __getitem__(idx)
    collate_fn(batch)    create_dataloaders(train_set, val_set, config)
    evaluate(model, dataset, device, max_clips=None)
    run_training(train_loader, val_set, config, exp_dir, logger, model, device)
GIVEN CODE (do not change): get_device, split_train_val, iter_clips, edit_distance, normalize, cer,
    warmup_cosine_scheduler, setup_experiment_dir, main. Write your code inside the TODO blocks; add your own helper functions if you need.
"""
import argparse
import csv
import logging
import math
import os
import sys
from datetime import datetime

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from model import ALPHABET, SAMPLE_RATE, MyModel, get_features, sequence_loss, text_to_ids


# GIVEN: do not change.
def get_device():
    """Get the device to be used for training (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# FIXED: the class name, the constructor arguments and the four members below. GRADED together with collate_fn
# (1 point, see README).
class MorseDataset(Dataset):
    """One split of the dataset: `<root>/labels.csv` (columns `id,text`) and `<root>/clips/<id>.wav`.

    Args:
        root (str): The split folder, e.g. `data/normal/train`.
        train (bool): True for the training data: `__getitem__` may then augment the clip (optional, TODO 1.4).
            Validation does not use `__getitem__` (it calls `load_waveform` and `transcribe`, like the grader).
    """

    def __init__(self, root, train=False):
        self.root = root
        self.train = train
        ### TODO 1.1 ###
        # List of (wav file path, label text) tuples, one per row of labels.csv, in the order of the file.
        self.samples = ...

    def __len__(self):
        """Return the total number of samples in the dataset."""
        ### TODO 1.2 ###
        raise NotImplementedError

    def load_waveform(self, idx):
        """The audio of sample `idx` as a 1-D float32 tensor with values in [-1, 1] (the files are 16-bit PCM WAV,
        8 kHz, mono; see eda.ipynb for ways to read them)."""
        ### TODO 1.3 ###
        raise NotImplementedError

    def __getitem__(self, idx):
        """Returns: (features, target)
            features (torch.Tensor): `get_features(waveform)`, float32 [num_channels, num_frames]
            target (torch.LongTensor): `text_to_ids(label)`, [label_length]
        """
        ### TODO 1.4 ###
        # Optional: if self.train, you may change the waveform (augmentation) before computing the features.
        raise NotImplementedError


# FIXED: name and arguments; returns the four tensors described below. GRADED with MorseDataset.
def collate_fn(batch):
    """List of (features [C, T_i], target [L_i]) -> one batch of clips of different lengths.

    Returns: (features, lengths, targets, target_lengths)
        features (torch.Tensor): [B, C, max T_i], zero-padded at the end
        lengths (torch.LongTensor): [B], the T_i
        targets (torch.LongTensor): [B, max L_i], padded with 0
        target_lengths (torch.LongTensor): [B], the L_i
    """
    ### TODO 3.2 ###
    raise NotImplementedError


# FIXED: name and arguments. GRADED (1 point).
def create_dataloaders(train_set, val_set, config):
    """Returns: (train_loader, val_loader). Both yield the batches of `collate_fn`."""
    ### TODO 3.3 ###
    # Use config["batch_size"] and config["num_workers"]; which loader needs shuffling?
    train_loader = ...
    val_loader = ...
    return train_loader, val_loader


# GIVEN: do not change.
def split_train_val(dataset, val_fraction, seed):
    """Random split of the training data into a training and a validation part (there is no separate val set)."""
    perm = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(round(val_fraction * len(dataset))))
    return Subset(dataset, perm[n_val:]), Subset(dataset, perm[:n_val])


# GIVEN: do not change.
def iter_clips(dataset):
    """Yields (waveform, label text) of every clip of a MorseDataset or of a Subset of it."""
    base, indices = (dataset.dataset, dataset.indices) if isinstance(dataset, Subset) else (dataset, range(len(dataset)))
    for i in indices:
        yield base.load_waveform(i), base.samples[i][1]


# GIVEN: do not change.
def edit_distance(a, b):
    """Levenshtein distance: the minimum number of character insertions, deletions and substitutions a -> b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# GIVEN: do not change.
def normalize(text):
    """What the grader compares: upper case, single spaces, no spaces at the ends."""
    return " ".join(str(text).upper().split())


# GIVEN: do not change.
def cer(reference, hypothesis):
    """Character error rate of one clip: edit distance / reference length, capped at 1 (the grader's metric)."""
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    return min(1.0, edit_distance(reference, hypothesis) / max(1, len(reference)))


# FIXED: name and arguments. GRADED (1 point).
### TODO 6.1 ###
# Validation needs no gradients: make this function run without gradient tracking (hint: a decorator from torch).
def evaluate(model, dataset, device, max_clips=None):
    """Mean CER of `model.transcribe` over the clips of `dataset` (the same as the grader does).

    Returns: (mean CER, list of (label, transcription) of the first clips)
    """
    ### TODO 6.2 ###
    # Switch the model to evaluation mode.
    errors, examples = [], []
    for k, (waveform, label) in enumerate(iter_clips(dataset)):
        if max_clips is not None and k >= max_clips:
            break
        hypothesis = model.transcribe(waveform.to(device))
        errors.append(cer(label, hypothesis))
        if len(examples) < 3:
            examples.append((label, hypothesis))
    return float(np.mean(errors)), examples


# GIVEN: do not change.
def warmup_cosine_scheduler(optimizer, warmup_steps, total_steps):
    """Learning rate schedule for transformers, updated after EVERY batch (`scheduler.step()` in run_training).

    The learning rate grows linearly from ~0 to config["learning_rate"] over the first `warmup_steps` batches (at the
    start the weights are random and big steps can break the training of a transformer), then decreases along a
    cosine to 0 at `total_steps` (the last batch of the last epoch): smaller steps at the end let it settle.
    """
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# FIXED: name and arguments. GRADED (1 point: a few epochs on synthetic clips must change the weights, give a finite
# loss and save the best model).
def run_training(train_loader, val_set, config, exp_dir, logger, model, device):
    """Train the model and validate it every `validate_every` epochs.

    Returns:
        float: The best (lowest) validation CER.
    """
    best_cer = float("inf")
    ### TODO 5.1 ###
    # The loss is given: `sequence_loss` in model.py (read its description). Create the optimizer with the learning
    # rate config["learning_rate"] (AdamW, e.g. with weight_decay=0.01, works well for transformers).
    criterion = sequence_loss
    optimizer = ...
    # GIVEN: warmup + cosine decay of the learning rate, updated after every batch (see warmup_cosine_scheduler).
    scheduler = warmup_cosine_scheduler(optimizer, config["warmup_steps"], config["num_epochs"] * len(train_loader))

    for epoch in range(config["num_epochs"]):
        ### TODO 5.2 ###
        # Switch the model to training mode.
        trn_loss, n_batches = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['num_epochs']} [Train]", leave=False, unit="batch")
        for features, lengths, targets, target_lengths in pbar:
            ### TODO 5.3 ###
            # Move the batch to the device.

            ### TODO 5.4 ###
            # Reset the gradients of the optimizer.

            ### TODO 5.5 ###
            # Run the model (it returns log_probs and out_lengths) and compute the loss with `criterion`.
            # Optional: torch.autocast("cuda", dtype=torch.bfloat16) around the forward pass is faster and saves memory.
            loss = ...

            ### TODO 5.6 ###
            # Backpropagate the loss and make an optimizer step (gradient clipping, e.g. to norm 1.0, helps stability).

            scheduler.step()  # GIVEN: the next learning rate (after the optimizer step)
            trn_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({"Loss": f"{trn_loss / n_batches:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.1e}"})

        logger.info(f"Epoch {epoch + 1}/{config['num_epochs']}, Train Loss: {trn_loss / max(1, n_batches):.4f}")

        if (epoch + 1) % config["validate_every"] == 0:
            val_cer, examples = evaluate(model, val_set, device)
            logger.info(f"Validation CER: {val_cer:.4f}")
            for label, hypothesis in examples:
                logger.info(f"    label: {label!r}\n    model: {hypothesis!r}")
            if val_cer < best_cer:
                best_cer = val_cer
                torch.save(model.state_dict(), os.path.join(exp_dir, "models", "best_model.pth"))
                logger.info(f"New best model saved (val CER {best_cer:.4f})")
    return best_cer


# GIVEN: do not change.
def setup_experiment_dir(config):
    """Create a timestamped experiment directory and set up logging. Returns: (exp_dir, logger)"""
    exp_dir = os.path.join("experiments", f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)
    with open(os.path.join(exp_dir, "config.yml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler(os.path.join(exp_dir, "logs", "experiment.log")),
                                  logging.StreamHandler(sys.stdout)])
    logger = logging.getLogger(__name__)
    logger.info(f"Experiment directory: {exp_dir}")
    return exp_dir, logger


# GIVEN: do not change.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="confs/config.yml")
    parser.add_argument("--overfit", type=int, metavar="N",
                        help="sanity check: train AND validate on the same N training clips; the transcriptions "
                             "should become (almost) perfect")
    args = parser.parse_args()
    if sys.platform == "darwin":
        torch.multiprocessing.set_start_method("fork")  # macOS: "spawn" restarts every DataLoader worker slowly

    with open(args.config) as f:
        config = yaml.safe_load(f)
    torch.manual_seed(config["random_seed"])
    exp_dir, logger = setup_experiment_dir(config)
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    device = get_device()

    full = MorseDataset(os.path.join(config["data_dir"], "train"), train=True)  # validation does not augment (see evaluate)
    train_set, val_set = split_train_val(full, config["val_fraction"], config["random_seed"])
    if args.overfit:
        train_set = val_set = Subset(full, list(range(args.overfit)))
        logger.info(f"OVERFIT TEST: training and validating on the same {args.overfit} clips")
    logger.info(f"Train clips: {len(train_set)}, validation clips: {len(val_set)}")
    train_loader, _ = create_dataloaders(train_set, val_set, config)

    model = MyModel().to(device)
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    best_cer = run_training(train_loader, val_set, config, exp_dir, logger, model, device)
    logger.info(f"Best validation CER: {best_cer:.4f}")


if __name__ == "__main__":
    main()
