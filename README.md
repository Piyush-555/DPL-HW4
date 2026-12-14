# 📻 DPL HW4 - Morse Code Transcription

**Edit 1: Deadline extended to 10.01.2027**

This repository contains the code template for the fourth homework assignment of the **DPL course at CTU**. The task is
to train a network that listens to a radio recording of **Morse code** and writes down the text that was sent:
**audio in, text out**.

> ⏰ **Deadline: 10.01.2027 23:59**
>
> ⚠️ **Homework (normal track, 10 points)**: complete the template (`model.py`, `train.py`) and improve it as you like
> (architecture, hyperparameters, features, training), but train it **from scratch**: no pretrained models or weights.
>
> 🏆 **Tournament (optional, up to 5 bonus points)**: anything goes (`model_tournament.py`): **pretrained models**, or
> a different architecture trained from scratch.

---

## 📖 What is new in this homework

You know CNNs, transformers and image classification from the lectures. New here:

**1. Audio.** A sound is stored as a sequence of numbers, the air pressure measured many times per second (the
*sample rate*; here 8000 samples per second, so a 15 s clip is a vector of 120 000 numbers). The same sound can also be
viewed as a **spectrogram**: which frequencies (pitches) are present at which moment, an image with time on one axis
and frequency on the other. [`eda.ipynb`](eda.ipynb) loads one clip, plays it and shows both views.

**2. Morse code.** The sender switches a tone on and off: short and long beeps (*dits* and *dahs*), separated by
pauses between them. The recordings are realistic and vary a lot. The labels are the text the sender **meant** to
send.

**3. The output is a sequence.** In classification one image gets one label. Here a clip gets a text of variable
length, and you are **not told where in the audio each character is**. The template solves this simply: the network
outputs one class (a character or **END**) per token, and the label is laid over the tokens from the start: token 0
predicts the first character, token 1 the second, ..., and the token after the last character predicts END. The
attention over the whole clip lets token k find the k-th character wherever it is in the audio; the sin-cos
positions you know from the lectures tell each token its k. The loss (`sequence_loss`) and the decoding
(`greedy_decode`) are **given** in `model.py`, with a description.

**4. Data in PyTorch: `Dataset`, `collate_fn`, `DataLoader`.** A `Dataset` gives one sample at a time
(`dataset[i]` -> here `(features, label ids)`); a `DataLoader` draws samples (shuffled for training), groups them
into batches and loads them in parallel worker processes; the `collate_fn` turns a list of samples into one batch.
The default `collate_fn` stacks equal-sized tensors (as with images of one size); here the clips and the labels have
different lengths, so yours pads them to the longest one in the batch and also returns the true lengths.

**The model.** The template leads you to a model that works for this task: a **transformer encoder** on a
spectrogram, written by you (attention, multi-head self-attention, transformer block, positions, the whole model).

**Metric.** The **character error rate (CER)**: the minimum number of character insertions, deletions and
substitutions that turn your transcription into the label ([edit or Levenshtein
distance](https://en.wikipedia.org/wiki/Levenshtein_distance)), divided by the length of the label, capped at 1 and
averaged over the clips. Lower is better; 0 is perfect. Both texts are compared in upper case with single spaces
(`cer()` and `normalize()` in `train.py`).

---

## 📁 Repository Structure

```
DPL-HW4/
├── data/                # a small dummy version of the dataset (see 3️⃣)
├── confs/config.yml     # Hyperparameters and paths
├── model.py             # Characters, features, model and transcribe() (everything the grader uses)
├── model_tournament.py  # Tournament (optional): a minimal template, any model (pretrained allowed)
├── train.py             # Dataset, batching, training loop and validation
├── evaluate.py          # Tests of the numbered TODOs + CER check of your weights
├── eda.ipynb            # Exploring one sample: reading, listening, plotting
├── train_job.sbatch     # SLURM job script for cluster training
├── README.md
└── requirements.txt
```

---

## 🚀 Getting Started

### 1️⃣ Clone the repository
```bash
git clone https://github.com/Piyush-555/DPL-HW4.git
cd DPL-HW4
```

### 2️⃣ Set up your environment
Use **Python 3.13** (the version of the grader; 3.10-3.12 also work). Create a virtual environment and install the
dependencies:
```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3️⃣ Get the dataset
The dataset is available to download via GDrive or located on the cluster (preferred, as you can directly use it).  There are two tracks with the same structure: **normal** (the homework) and **tournament** (optional, see
[Tournament](#-tournament-additional-part)). Both have the same sentences, senders and recording conditions (clean
and weak signals, noise, other stations nearby); the tournament adds two things:

| | Normal | Tournament |
|---|---|---|
| Morse alphabet | standard Morse | one of a few different Morse alphabets per clip, **announced at the start** of the clip (in standard Morse) |
| Sender mistakes | none | sometimes **keying mistakes** (wrong dits / dahs); the label is still the **intended** text |

| Version | Where | Use it for |
|---------|-------|------------|
| **dummy** (20 clips per track) | `data/` in this repository | Writing and debugging your code on your own computer |
| **full normal** (80 000 clips, 333 h of audio) | [`hw4_normal.zip`](https://drive.google.com/file/d/1qaXyHFQakcwfqMJM2P5zqrOAtaGVh57n/view) (19 GB) or it's located in `/mnt/datasets/dpl/hw4_normal/` | The real training of the homework |
| **full tournament** (160 000 clips, 779 h) | [`hw4_tournament.zip`](https://drive.google.com/file/d/1n-PZ1IPi3v0hkrcMqAcTTzXhn3VpdhRy/view) (45 GB) or `/mnt/datasets/dpl/hw4_tournament/` | The tournament (optional) |

All files: the [Google Drive folder](https://drive.google.com/drive/folders/1_TkwIuYOI1FAmIcNwBSsRscm_6PxvIYI), with [`SHA256SUMS`](https://drive.google.com/file/d/1f2wcSZtUKfdI0BdEPam9nTavTfjzRIsK/view) to check the downloads. Download them where
you train (e.g. on the GPU cluster, with `pip install --user gdown` and `gdown <file id>`; the id is the part of the
link after `/d/`), check them and unzip them **inside `data/`**:
```bash
sha256sum -c SHA256SUMS      # both zips: OK
cd data && unzip -q ../hw4_normal.zip     # -> data/normal/train/ (unzip hw4_tournament.zip the same way)
```
The full sets replace the dummy ones (same layout, the dummy clips are the first 20 of the full sets):
```
data/<track>/train/
├── labels.csv          # id,text
└── clips/<id>.wav      # mono, 16-bit PCM, 8000 Hz
```
There is **only a training split**, no validation set: you make it yourself. `split_train_val` in `train.py` holds out a
random `val_fraction` of the clips (fixed by `random_seed`, so it is the same in every run) and `main` validates on
them. Never train on these clips: the validation CER is your estimate of the grade, and it is how you compare models
and choose hyperparameters. 5 % of the normal set (4 000 clips) is plenty; a smaller part (e.g. 2 %) validates faster.
The grading is done on a **private** test set of the same kind (other sentences, the same recording conditions). Open [`eda.ipynb`](eda.ipynb) (`jupyter
notebook eda.ipynb`) to see what a sample looks like.

### 4️⃣ Implement and test
- Fill in the TODOs in `model.py`, `train.py` and `confs/config.yml` (look for `### TODO x.y ###`, listed in
  [Your Tasks](#-your-tasks)), in the order of the numbers.
- **Tests first:** `python evaluate.py` checks every numbered TODO on small synthetic data and prints `[PASS]`/`[FAIL]`.
  Make sure everything passes **before you start any training**.
- **Overfit test:** `python train.py --overfit 16` trains **and** validates on the same 16 clips. A correct pipeline
  memorizes them: the loss keeps going down and the validation CER gets close to 0 (set `num_epochs` high enough,
  e.g. a few hundred). If it never gets there, something is broken: fix it before you spend hours on the full
  dataset.
- **Train:** `python train.py`. The loss and the validation CER (with a few example transcriptions) are printed and
  saved to `experiments/<experiment>/logs/experiment.log`; the model with the **lowest validation CER** is saved to
  `experiments/<experiment>/models/best_model.pth` (weights only, `state_dict`).

### 5️⃣ Train on the GPU cluster (SLURM)
```bash
cd <path to this repository>
mkdir -p logs                     # SLURM does not create the output directory
sbatch train_job.sbatch           # submit; prints the job ID
squeue -u $USER                   # your jobs (PD = waiting, R = running)
tail -f logs/trn-<jobid>.out      # follow the training log
scancel <jobid>                   # cancel the job
```
The job requests 1 GPU, 8 CPU cores, 32 GB RAM and 24 hours; set `num_workers` to at most 8. Test a short run first
and estimate the time per epoch. Copy `experiments/` back with `rsync -avP`.

---

## ✅ Your Tasks

**1. 📂 Dataset** ⭐ (`MorseDataset` in `train.py`, graded together with 3.2)
- **1.1** `samples`: list of `(wav path, text)` for every row of `labels.csv`
- **1.2** `__len__`
- **1.3** `load_waveform`: the clip as a 1-D float32 tensor in [-1, 1]
- **1.4** `__getitem__`: `(get_features(waveform), text_to_ids(text))`; optionally augment the clip when `train=True`

**2. 🔤 Text** (`model.py`)
- **2.1** `text_to_ids`: character `ALPHABET[k]` -> id `k + 1` (0 is END)
- **2.2** `ids_to_text`: the inverse, skipping ids that are not characters

**3. 🎚️ Features and batches**
- **3.1** `get_features` (`model.py`): your input representation, `[channels, frames]` (e.g. a log spectrogram; see
  the hints in the docstring and [`eda.ipynb`](eda.ipynb))
- **3.2** ⭐ `collate_fn` (`train.py`): pad clips and labels of different lengths into one batch
- **3.3** ⭐ `create_dataloaders` (`train.py`): the training and the validation `DataLoader`
- **3.4** `confs/config.yml`: replace the ❓ by values (`warmup_steps` is given)

**4. 🏗️ Model** (`model.py`): a transformer encoder; the loss and the decoding are given
- **4.1** ⭐ `attention(q, k, v, key_padding_mask)`: scaled dot-product attention with a padding mask, written with
  basic tensor operations
- **4.2** ⭐ `MultiHeadSelfAttention`: projections, heads, your `attention`, output projection
- **4.3** `TransformerBlock`: pre-norm block (attention and feed-forward, each with a residual connection)
- **4.4** `sinusoidal_positions(T, d_model)`: the sin-cos position encoding
- **4.5** `MyModel.__init__`: front-end (convolutions from the features to tokens of ~40 ms), the blocks, the output
- **4.6** `MyModel.forward(features, lengths)` -> `(log_probs, out_lengths)` for `sequence_loss`; the padding must not
  change the output of a clip
- **4.7** `transcribe(waveform)`: features -> network -> `greedy_decode` -> text. **The grader calls this.**

**5. 🔄 Training loop** ⭐ (`run_training` in `train.py`)
- **5.1** the optimizer; the loss (`sequence_loss`) and the learning rate schedule (`warmup_cosine_scheduler`,
  warmup + cosine decay, stepped after every batch) are given
- **5.2** training mode
- **5.3** batch to the device
- **5.4** reset the gradients
- **5.5** forward pass and loss
- **5.6** backward pass and optimizer step

**6. ✔️ Validation** ⭐ (`evaluate` in `train.py`)
- **6.1** no gradient tracking
- **6.2** evaluation mode

**7. 🏋️ Overfit test** (no code): `python train.py --overfit 16` must reach a validation CER near 0.

**8. ⚙️ Tune and train** (no code): train on the full dataset on the cluster and submit the `best_model.pth` of your
best run as `weights.pth`.

⭐ = graded part, 1 point each (see [Evaluation](#-evaluation)); `python evaluate.py` runs the same checks.

### 🔒 What you must not change
The grader uses `MyModel()`, `load_state_dict` and `transcribe` of `model.py` and tests the ⭐ parts of `model.py`
and `train.py` by name; `evaluate.py` tests the other functions by name. Keep this interface (it is also marked `FIXED` / `GIVEN` in the code);
once everything works you may improve the model (layers, sizes, features, training) inside it:

| File | Keep the name and the arguments (the body is yours) | Do not change at all |
|------|------------------------------------------------------|----------------------|
| `model.py` | `text_to_ids(text)`, `ids_to_text(ids)`, `get_features(waveform)` (returns `[channels, frames]`), `sinusoidal_positions(T, d_model)`, `attention(q, k, v, key_padding_mask=None)`, `MultiHeadSelfAttention(d_model, num_heads, dropout=0.1)` and `TransformerBlock(d_model, num_heads, dropout=0.1)` with `forward(x, key_padding_mask)`, `MyModel` (`MyModel()` without arguments), `MyModel.forward(features, lengths)` (returns `(log_probs, out_lengths)`), `MyModel.transcribe(waveform)` (returns a `str`) | `SAMPLE_RATE`, `ALPHABET`, `END`, `NUM_CLASSES`, `sequence_loss`, `greedy_decode` |
| `train.py` | `MorseDataset(root, train=False)` with `samples`, `__len__`, `load_waveform(idx)`, `__getitem__(idx)`; `collate_fn(batch)`; `create_dataloaders(train_set, val_set, config)`; `evaluate(model, dataset, device, max_clips=None)`; `run_training(train_loader, val_set, config, exp_dir, logger, model, device)` | `get_device`, `split_train_val`, `iter_clips`, `edit_distance`, `normalize`, `cer`, `warmup_cosine_scheduler`, `setup_experiment_dir`, `main` |
| `model_tournament.py` (tournament) | `MyModel` (`MyModel()` without arguments, no downloads), `MyModel.transcribe(waveform)` (returns a `str`) | |
| `confs/config.yml` | | the existing keys (you may add your own) |
| `evaluate.py`, `data/` | | the whole file / folder |

- Write your code inside the TODO blocks; you may add your own functions, classes and config keys.
- `model.py` must be **self-contained** (no other files of yours) and may import only the packages of the grader (see
  [Grading environment](#-grading-environment)).

### 🧪 Check your work: `python evaluate.py`
Runs one test per TODO on synthetic data and prints which ones pass. With weights it also computes the CER exactly like
the grader:
```bash
python evaluate.py --data-dir data/normal/train --weights weights.pth
```
The tests expect the structure of the template (see [What you must not change](#-what-you-must-not-change)).

---

## 📊 Evaluation

Your submission gets at most **10 points**: 6 for the graded parts of the template and 4 for the CER of your
trained model. Points need a valid submission (all files, no ❓ in the config, `transcribe` runs on the whole test
set).

### 🧩 Graded parts (6 points)
The grader tests each ⭐ part on synthetic data, independently of the other parts (each one with reference versions
of the rest), like the matching tests of `python evaluate.py`; 1 point each:

| Part | TODO | Checked |
|------|------|---------|
| Dataset | 1.1-1.4, 3.2 | `samples`, `__len__`, `load_waveform`, `__getitem__` and `collate_fn` (padding, lengths) |
| Data loaders | 3.3 | batch size from the config, `collate_fn`, training shuffled, validation not |
| Attention | 4.1 | the output on random inputs with and without padding; no built-in attention of PyTorch (`F.scaled_dot_product_attention`, `nn.MultiheadAttention`, `nn.Transformer*`) |
| Multi-head self-attention | 4.2 | shapes, heads, padding mask, uses your `attention` |
| Training loop | 5.1-5.6 | trains a small model (the weights change), validates, keeps and saves the best |
| Validation | 6.1-6.2 | no gradients, evaluation mode, the mean CER |

### 🎯 Trained model (4 points)
Your `weights.pth` is evaluated on the private **normal** test set by the mean CER (lower is better):

| CER | Points |
|-----|--------|
| ≤ 0.50 | 1 |
| ≤ 0.20 | 2 |
| ≤ 0.12 | 3 |
| ≤ 0.08 | 4 |

The grader loads your model as `MyModel()` with `weights.pth`, puts it in eval mode and calls
`model.transcribe(waveform)` once per clip without gradients (`waveform`: 1-D float32 tensor, 8 kHz, on the same
device as the model). It runs on a GPU, with **no internet access** and a time limit of 9 minutes for the whole test set: keep
`transcribe` reasonably fast (check the time per clip with
`python evaluate.py --data-dir data/normal/train --weights weights.pth`). Weights trained with an older PyTorch
(e.g. 2.7 on the cluster) load fine.

### 🧰 Grading environment
The grader runs your `model.py` / `model_tournament.py` in a container with **Python 3.13** and:

| | Packages (versions) |
|---|---|
| homework and tournament | `torch` 2.8.0, `torchaudio` 2.8.0, `torchvision` 0.23.0, `numpy` 2.2.4, `scipy` 1.15.3, `PyYAML` 6.0.2, `tqdm` 4.67.1, `soundfile` 0.13.1 |
| tournament only | `transformers` 4.56.2, `safetensors` 0.6.2, `sentencepiece` 0.2.1, `timm` 1.0.20, `einops` 0.8.1, `librosa` 0.11.0 |

Anything else is not available, and there is no internet.

## 🏆 Tournament (additional part)
A separate, **optional** submission on the **tournament** track (`data/tournament/`): the same task on harder
recordings: the sender may use one of a few different Morse alphabets, announced at the start of the clip, and
sometimes makes keying mistakes (the label is still the intended text). Submissions are ranked by their CER on a
private tournament test set; you can submit **at most 11 times**. **Only your last submission counts**: BRUTE does
not keep your best one, so if an earlier submission was better, upload it again as your last one. **Bonus points** on
top of the 10 of the homework (max 5): every valid submission 1, the better half of the ranking 2, the best 25 % 3;
the winner gets +2 more, the second place +1 more.

Here you are **free**: you do not have to follow the template. Fine-tune a **pretrained model** (speech models, audio
models, anything you find) or train a **different architecture from scratch**; any loss and decoding. Write it in
[`model_tournament.py`](model_tournament.py), a minimal template; only its interface is fixed:
- `MyModel()` must work **without arguments and without internet**: build the architecture in `__init__`, but do not
  download anything there. The grader loads **all** weights (pretrained ones included, after your fine-tuning) from
  `weights_tournament.pth` with `load_state_dict`.
- `MyModel.transcribe(waveform)` returns the text (`str`), as in the homework.
- The time limit is 29 minutes for the whole tournament test set (pretrained models can be large and slow).
- `model_tournament.py` must be **self-contained** (no other files of yours) and may import only the packages of the
  grader, which for the tournament include `transformers`, `timm` and others (see
  [Grading environment](#-grading-environment)). Build pretrained architectures from their config in `__init__`
  (e.g. `SomeModel(SomeConfig(...))`, not `from_pretrained`, which downloads): the weights come from
  `weights_tournament.pth`.
- Train it with your own script: a copy of `train.py` that imports from `model_tournament` is fine.

Check it with `python evaluate.py --tournament` (builds the model without internet and calls `transcribe`) and its CER
with `python evaluate.py --tournament --data-dir data/tournament/train --weights weights_tournament.pth`.

---

## 📦 Submission
Upload to **BRUTE** a **zip file** of at most **500 MB** with the files **in the root of the zip**
(`zip hw4.zip model.py train.py confs/config.yml weights.pth`):
- ✅ `model.py` - characters, features, your model and `transcribe` (self-contained, the grader imports only this)
- ✅ `train.py` - the template filled in by you (the script that trained your weights)
- ✅ `confs/config.yml` - your hyperparameters
- ✅ `weights.pth` - trained weights (`state_dict`)

The tournament is a separate BRUTE task with its own zip (at most 500 MB): `model_tournament.py`, `train.py`
(the script that trained your tournament model, it may be a modified copy), `confs/config.yml` and
`weights_tournament.pth`.

If the weights exceed the limit, save them in half precision:
`torch.save({k: v.half() for k, v in model.state_dict().items()}, "weights.pth")`.

---

## 🚫 Important Policies

### 🤖 Models and data
✅ **Homework**: complete the template, then improve it as you like: architecture and its hyperparameters (sizes,
layers, token length, ...), features and how the audio is cut into tokens (the front-end), augmentation, training.
Keep the interface of [What you must not change](#-what-you-must-not-change).
❌ **Homework**: train **from scratch**: no pretrained models, weights or transfer learning; no external speech or
Morse models or libraries.
✅ **Tournament**: pretrained models and transfer learning are allowed, or any other architecture trained from scratch.
✅ Train on the provided data; augmenting it is fine.

### ❓ Questions
Contact **piyush.raikwar@cvut.cz**.

### 📝 Plagiarism Policy
✅ You are **strongly encouraged** to discuss ideas and approaches with your peers.
⚠️ However, the code you submit **must be your own work** and you must fully understand it.
❌ Copying code from others is **strictly prohibited** and will result in a **zero score** for the assignment.

---

<div align="center">

**Good luck! 🍀**

</div>
