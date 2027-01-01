"""Generate a tiny synthetic Whisper model (model.bin) for RDNA 1 smoke testing."""
import json
import os
import sys
from pathlib import Path
import numpy as np

from ctranslate2.specs import whisper_spec

D, HEADS, FFN, LAYERS = 32, 2, 64, 1
rng = np.random.default_rng(42)

# Vocabulary layout expected by WhisperModel::initialize / WhisperReplica:
# text tokens..., <|endoftext|>, <|startoftranscript|>, lang tokens...,
# <|translate|>, <|transcribe|>, <|startoflm|>, <|startofprev|>,
# <|nospeech|>, <|notimestamps|>, time tokens...
VOCAB_TOKENS = [f"tok{i}" for i in range(8)]
VOCAB_TOKENS += ["<|endoftext|>", "<|startoftranscript|>"]
VOCAB_TOKENS += ["<|en|>", "<|zh|>"]
VOCAB_TOKENS += ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
                 "<|nospeech|>", "<|notimestamps|>"]
VOCAB_TOKENS += [f"<|{i}.00|>" for i in range(4)]
VOCAB = len(VOCAB_TOKENS)


def small(shape):
    return (rng.standard_normal(shape) * 0.02).astype(np.float32)


spec = whisper_spec.WhisperSpec(LAYERS, HEADS, LAYERS, HEADS)


def fill(obj, prefix=""):
    for k, v in vars(obj).items():
        if k.startswith("_"):
            continue
        p = f"{prefix}/{k}" if prefix else k
        if isinstance(v, list):
            for i, x in enumerate(v):
                fill(x, f"{p}_{i}")
        elif hasattr(v, "__dict__") and type(v).__module__.startswith("ctranslate2.specs"):
            fill(v, p)
        elif v is None:
            if p.endswith("conv1/weight"):
                shape = (D, 80, 3)
            elif p.endswith("conv2/weight"):
                shape = (D, D, 3)
            elif p.endswith("encodings"):
                shape = (1, 1500, D)
            elif p.endswith("gamma") or p.endswith("beta"):
                shape = (D,)
            elif p.endswith("embeddings/weight") or p.endswith("projection/weight"):
                shape = (VOCAB, D)
            elif "/self_attention/linear_0/weight" in p:
                shape = (3 * D, D)  # fused QKV
            elif "/attention/linear_1/weight" in p:
                shape = (2 * D, D)  # cross-attention fused K,V
            elif "/ffn/linear_0/weight" in p:
                shape = (FFN, D)
            elif "/ffn/linear_1/weight" in p:
                shape = (D, FFN)
            else:
                shape = (D, D)
            setattr(obj, k, small(shape))
            print(f"  set {p}: {shape}")


fill(spec)
# Whisper C++ requires the sinusoidal position encodings explicitly.
spec.encoder.position_encodings.encodings = small((1500, D))
spec.decoder.position_encodings.encodings = small((512, D))
spec.register_vocabulary(VOCAB_TOKENS)
spec.validate()

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "synthetic_whisper")
out.mkdir(parents=True, exist_ok=True)
spec.save(str(out))
vocab_path = out / "vocabulary.json"
if not vocab_path.exists():
    vocab_path.write_text(json.dumps([f"tok{i}" for i in range(VOCAB)]), encoding="utf-8")
print("saved model to", out)
