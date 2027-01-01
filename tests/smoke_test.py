"""CTranslate2 ROCm RDNA 1 smoke test using a tiny synthetic Whisper model.

Validates GPU encoder/decoder compute (GEMM, conv1d, attention) against CPU
reference, across compute types, on RX 5500 XT (gfx1012).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

# HIP DLL lookup: prefer HIP_PATH (matches wheel __init__.py behavior)
hip_path = os.environ.get("HIP_PATH")
if hip_path and os.path.isdir(os.path.join(hip_path, "bin")):
    os.add_dll_directory(os.path.join(hip_path, "bin"))

import ctranslate2

MODEL = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "synthetic_whisper")
if not os.path.isdir(MODEL):
    sys.exit(f"Synthetic model not found at {MODEL}; run make_synthetic_whisper.py first.")
assert ctranslate2.get_cuda_device_count() >= 1, "No HIP device found"

features = (np.random.default_rng(7).standard_normal((1, 80, 3000)) * 0.1).astype(np.float32)
features_sv = ctranslate2.StorageView.from_array(features)

print(f"ctranslate2 {ctranslate2.__version__} | CUDA/HIP devices: {ctranslate2.get_cuda_device_count()}")
print(f"supported compute types: {sorted(ctranslate2.get_supported_compute_types('cuda'))}")
print()

# StorageView roundtrip
sv_gpu = features_sv.to_device(ctranslate2.Device.cuda)
sv_back = np.array(sv_gpu.to_device(ctranslate2.Device.cpu))
print(f"StorageView CPU->CUDA->CPU float32: match={np.allclose(features, sv_back)}, "
      f"max_diff={np.max(np.abs(features - sv_back)):.6f}")
half = features.astype(np.float16)
sv_h = np.array(ctranslate2.StorageView.from_array(half).to_device(ctranslate2.Device.cuda)
                .to_device(ctranslate2.Device.cpu))
print(f"StorageView CPU->CUDA->CPU float16: match={np.array_equal(half, sv_h)}")
print()

cpu_model = ctranslate2.models.Whisper(MODEL, device="cpu", compute_type="float32")
ref = np.array(cpu_model.encode(features_sv, to_cpu=True))
print(f"CPU reference encoder output: shape={ref.shape}, finite={np.isfinite(ref).all()}")
print()

PROMPT = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "tok0"]

def out_to_numpy(out):
    if out.dtype == ctranslate2.DataType.bfloat16:
        out = out.to(ctranslate2.DataType.float32)
    return np.array(out)

for ctype in ["float32", "float16", "int8_float16", "int8", "bfloat16"]:
    t0 = time.perf_counter()
    try:
        model = ctranslate2.models.Whisper(MODEL, device="cuda", compute_type=ctype)
        out = out_to_numpy(model.encode(features_sv, to_cpu=True))
        corr = float(np.corrcoef(ref.flat, out.flat)[0, 1])
        err = float(np.max(np.abs(ref - out)))
        t_enc = (time.perf_counter() - t0) * 1000

        gen1 = model.generate(features_sv, [PROMPT], beam_size=1, max_length=16, suppress_tokens=[])
        gen5 = model.generate(features_sv, [PROMPT], beam_size=5, max_length=16,
                              num_hypotheses=2, suppress_tokens=[])
        print(f"[{ctype:13s}] encode corr={corr:.5f} max_err={err:.4f} "
              f"load+encode={t_enc:.0f}ms | beam1={gen1[0].sequences[0]} "
              f"| beam5={gen5[0].sequences}")
        del model
    except Exception as e:
        print(f"[{ctype:13s}] FAILED: {type(e).__name__}: {e}")
print("DONE")
# Work around the known shutdown hang when the CPU model is destroyed on
# Windows/HIP (documented in the initial RDNA 1 port); inference has finished.
os._exit(0)
