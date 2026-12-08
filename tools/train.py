"""Train the line recogniser. Works on CPU.

By default it learns from synthetic Persian text (see synth.py):

    python train.py                                  # 25 minutes, saves ocr_fa.pt
    python train.py --minutes 60 --out my_model.pt
    python train.py --minutes 10 --resume ocr_fa.pt  # keep training from existing weights

It can also learn from real printed lines of the public IDPL-PFOD dataset (zip file, see
realdata.py), mixed with synthetic ones so the model does not forget the sizes and fonts of synth.py:

    python train.py --idpl IDPL-PFOD.zip --resume ocr_fa.pt --lr 5e-4 --batch-size 16 --minutes 30

Every 100 steps the model is checked on a fixed validation set and the weights with the best
character error rate so far are saved.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import argparse
import math
import os
import random
import time

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from config import LINE_HEIGHT
from metrics import cer_wer
from model import CRNN, WIDTH_STRIDE, encode, greedy_decode, load_model
from poster import random_sample as poster_sample
from realdata import samples as real_samples
from synth import random_sample, usable_fonts

cv2.setNumThreads(0)    # data workers already run in parallel; OpenCV threads would only compete


class Lines(IterableDataset):
    """Stream of training lines: synthetic, or a mix of synthetic and real (IDPL-PFOD).

    `n` stops the stream after n lines (used for the validation sets).
    """

    def __init__(self, seed, fonts, idpl=None, real_fraction=0.0, split="train", n=None,
                 poster_fraction=0.0):
        self.seed, self.fonts, self.n = seed, fonts, n
        self.idpl, self.real_fraction, self.split = idpl, real_fraction, split
        self.poster_fraction = poster_fraction      # share of big bold poster lines (poster.py)

    def __iter__(self):
        worker = get_worker_info()
        rng = random.Random(self.seed + (worker.id * 7919 if worker else 0))   # different stream per worker
        real = None
        if self.idpl:       # only the training part gets random changes; validation stays untouched
            real = real_samples(self.idpl, self.split, rng, forever=self.n is None, augment=self.split == "train")
        count = 0
        while self.n is None or count < self.n:
            if self.poster_fraction and rng.random() < self.poster_fraction:
                yield poster_sample(rng, self.fonts)
            elif real is not None and (self.real_fraction >= 1 or rng.random() < self.real_fraction):
                try:
                    yield next(real)
                except StopIteration:
                    return
            else:
                yield random_sample(rng, self.fonts)
            count += 1


def collate(batch):
    """Pad the lines of a batch to the same width with white."""
    width = max(img.shape[-1] for img, _ in batch)
    images = torch.ones(len(batch), 1, LINE_HEIGHT, width)
    for i, (img, _) in enumerate(batch):
        images[i, :, :, : img.shape[-1]] = img
    input_lengths = torch.tensor([img.shape[-1] // WIDTH_STRIDE for img, _ in batch])
    targets = [torch.tensor(encode(text)) for _, text in batch]
    return images, input_lengths, targets, [text for _, text in batch]


def validate(model, batches, device="cpu"):
    model.eval()
    pairs = []
    with torch.no_grad():
        for images, _, _, texts in batches:
            pairs += list(zip(greedy_decode(model(images.to(device))), texts))
    model.train()
    return cer_wer(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=25, help="training time budget")
    parser.add_argument("--out", default="ocr_fa.pt", help="where to save the best weights")
    parser.add_argument("--resume", help="start from these weights instead of a fresh model")
    parser.add_argument("--idpl", help="IDPL-PFOD.zip: also train on real lines from this dataset")
    parser.add_argument("--real-fraction", type=float, default=0.7, help="share of real lines when --idpl is used")
    parser.add_argument("--poster-fraction", type=float, default=0.0,
                        help="share of big bold poster lines (see poster.py)")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--workers", type=int, default=3, help="processes that generate data")
    parser.add_argument("--lr", type=float, default=2e-3, help="starting learning rate (decays to ~0)")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda. 'auto' uses the graphics card if there is one")
    parser.add_argument("--width", type=int, default=1,
                        help="how wide a fresh model is: 1 ships (1.3 M parameters), 2 is bigger "
                             "(5 M). Ignored with --resume, which keeps the width of its file.")
    args = parser.parse_args()

    fonts = usable_fonts()
    if not fonts:
        raise SystemExit("No usable fonts found. Check FONT_DIR / FONT_FILES in config.py.")
    print("fonts:", [f.name for f in fonts], flush=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    torch.set_num_threads(max(2, (os.cpu_count() or 4) - args.workers))
    model = (load_model(args.resume) if args.resume else CRNN(width=args.width)).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    fraction = args.real_fraction if args.idpl else 0.0
    train_data = DataLoader(Lines(1, fonts, args.idpl, fraction, poster_fraction=args.poster_fraction),
                            batch_size=args.batch_size,
                            num_workers=args.workers, collate_fn=collate)
    # validation: synthetic lines always; real lines (the 'val' part of the dataset) when --idpl is given
    synth_val = list(DataLoader(Lines(999, fonts, n=240), batch_size=args.batch_size, collate_fn=collate))
    poster_val = []
    if args.poster_fraction:
        poster_val = list(DataLoader(Lines(997, fonts, n=150, poster_fraction=1.0),
                                     batch_size=args.batch_size, collate_fn=collate))
    real_val = []
    if args.idpl:
        real_val = list(DataLoader(Lines(998, fonts, args.idpl, 1.0, "val", n=150),
                                   batch_size=args.batch_size, collate_fn=collate))

    budget = args.minutes * 60
    start = time.time()
    best_cer = float("inf")
    step = 0
    for images, input_lengths, targets, _ in train_data:
        elapsed = time.time() - start
        if elapsed > budget:
            break
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * elapsed / budget)) + 5e-5    # cosine decay
        for group in optimizer.param_groups:
            group["lr"] = lr

        log_probs = model(images.to(device)).log_softmax(-1).permute(1, 0, 2)   # CTC wants (time, batch, classes)
        target_lengths = torch.tensor([len(t) for t in targets])
        loss = ctc_loss(log_probs, torch.cat(targets), input_lengths, target_lengths)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        step += 1

        if step % 100 == 0:
            cer, wer = validate(model, synth_val, device)
            message = f"step {step}  {elapsed / 60:.1f} min  loss {loss.item():.3f}  synthetic val CER {cer:.2%}"
            if poster_val:
                message += f"  poster val CER {validate(model, poster_val, device)[0]:.2%}"
            if real_val:
                cer, wer = validate(model, real_val, device)   # real lines decide which weights are kept
                message += f"  real val CER {cer:.2%}  WER {wer:.2%}"
            print(message, flush=True)
            if cer < best_cer:
                best_cer = cer
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)

    cer, wer = validate(model, real_val or synth_val, device)
    print(f"finished after {step} steps: val CER {cer:.2%}  WER {wer:.2%}", flush=True)
    if cer <= best_cer:
        best_cer = cer
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    print(f"best CER {best_cer:.2%} -> {args.out}")


if __name__ == "__main__":
    main()
