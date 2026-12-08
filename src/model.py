"""The line recogniser: a small CNN + BiLSTM trained with CTC loss (CRNN).

Input is one text line as a (1, LINE_HEIGHT, W) image, output is one score vector per 4 pixels of width.
"""
import torch
import torch.nn as nn

from config import ALPHABET, WEIGHTS

CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}   # id 0 is the CTC "blank"
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}
NUM_CLASSES = len(ALPHABET) + 1
WIDTH_STRIDE = 4    # the CNN shrinks the width by this factor (two 2x2 poolings)


def _conv_block(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(True)]


class CRNN(nn.Module):
    """The line recogniser. `width` scales every layer, so the same class covers both sizes:

        CRNN()              the small model that ships (1.3 M parameters, 5 MB)
        CRNN(width=2)       a wider one for training experiments (about 5 M)

    A saved file knows its own width, so `load_model` picks the right shape by itself.
    NOTE: the layer names (cnn, proj, rnn, fc) are the keys inside ocr_fa.pt. Renaming them
    makes the saved weights unloadable.
    """

    def __init__(self, num_classes=NUM_CLASSES, width=1):
        super().__init__()
        c1, c2, c3, c4 = 32 * width, 64 * width, 128 * width, 192 * width
        hidden = 128 * width
        self.cnn = nn.Sequential(
            *_conv_block(1, c1), nn.MaxPool2d(2, 2),                              # height 16, width / 2
            *_conv_block(c1, c2), nn.MaxPool2d(2, 2),                             # height 8,  width / 4
            *_conv_block(c2, c3), *_conv_block(c3, c3), nn.MaxPool2d((2, 1), (2, 1)),  # height 4
            *_conv_block(c3, c4), nn.MaxPool2d((2, 1), (2, 1)),                   # height 2
        )
        self.proj = nn.Linear(c4 * 2, c4)
        self.rnn = nn.LSTM(c4, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        f = self.cnn(x)                                  # batch, channels, 2, time
        b, c, h, t = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, t, c * h)   # batch, time, features
        f, _ = self.rnn(torch.relu(self.proj(f)))
        return self.fc(f)                                # batch, time, classes


def width_of(state):
    """How wide the model in a saved file is (see CRNN). The first convolution gives it away."""
    channels = state["cnn.0.weight"].shape[0]
    return max(1, channels // 32)


def load_model(weights=WEIGHTS):
    """Load weights. Weights saved with a smaller alphabet are padded: the new characters get
    fresh (untrained) output rows and everything else is kept, so training can continue from them.
    A file saved from a wider model loads into a model of that same width."""
    state = torch.load(weights, map_location="cpu")
    model = CRNN(width=width_of(state))
    fresh = model.state_dict()
    for key in ("fc.weight", "fc.bias"):
        old_rows = state[key].shape[0]
        if old_rows < fresh[key].shape[0]:
            padded = fresh[key].clone()
            padded[:old_rows] = state[key]
            state[key] = padded
    model.load_state_dict(state)
    return model.eval()


def encode(text):
    """String -> list of class ids (characters outside the alphabet are dropped)."""
    return [CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID]


def decode_with_confidence(probs):
    """One line of model output (time, classes, already softmaxed) -> (characters, how sure).

    Same greedy CTC decoding as `greedy_decode`, but it also keeps the probability behind every
    character it writes, so the caller can tell a confident reading from a guess.
    """
    best, ids = probs.max(-1)
    chars, confidences, previous = [], [], 0
    for probability, i in zip(best.tolist(), ids.tolist()):
        if i != previous and i != 0:
            chars.append(ID_TO_CHAR[i])
            confidences.append(probability)
        previous = i
    return chars, confidences


def greedy_decode(logits):
    """Model output (batch, time, classes) -> list of strings in visual order.

    Takes the best class at every step, collapses repeats and removes blanks.
    """
    best = logits.argmax(-1).cpu().numpy()
    texts = []
    for row in best:
        chars, previous = [], 0
        for i in row:
            if i != previous and i != 0:
                chars.append(ID_TO_CHAR[int(i)])
            previous = i
        texts.append("".join(chars))
    return texts
