# AMD SageAttention Integration Plan

Status: research complete; integration not yet enabled
Target branch: `amd-rocm-windows`
Target hardware: Radeon RX 7800 XT 16 GB (`gfx1101`), Windows 11

## Executive summary

The strongest current candidate is [TwelveNights/SageAttention-rocm](https://github.com/TwelveNights/SageAttention-rocm), published on PyPI as `sageattention-rocm`. Its ROCm branch documents and tests the exact RX 7800 XT / gfx1101 / Windows 11 combination.

The port provides an RDNA3-native HIP attention kernel compiled at runtime with hipRTC, with a Triton implementation as a fallback. The public API is `from sageattention import sageattn`; for VecShape's existing `[batch, sequence, heads, head_dim]` tensors, call it with `tensor_layout="NHD"`.

**Do not enable it as the default backend yet.** The exact-card validation published by the project is ROCm 7.2.1 + PyTorch 2.9.1 + triton-windows 3.6.0.post26. VecShape's current documented environment is ROCm 10.2 + PyTorch 2.15.0. The SageAttention README documents the matching Windows Triton 3.9 series and ROCm 10+ SDK-devel installation for PyTorch 2.15, but does not explicitly report RX 7800 XT validation on that newer stack.

## Evidence and compatibility

### Exact hardware support

The SageAttention ROCm README lists:

- Radeon RX 7800 XT 16 GB, architecture gfx1101
- Windows 11
- Validated stack: ROCm 7.2.1, PyTorch 2.9.1, triton-windows 3.6.0.post26

It describes the RDNA3 path as INT8 QK using WMMA and FP16 PV using a hand-written HIP kernel compiled at first use with hipRTC. If native execution is unavailable or unsupported for a particular call, it falls back to Triton.

### Current VecShape stack

VecShape's AMD README currently specifies:

- Python 3.12
- ROCm 10.2.0 PyTorch wheels
- PyTorch 2.15.0 and torchvision 0.29.2
- gfx1101

AMD's ROCm 10.2 release notes list Windows PyTorch 2.15.0 support for gfx1101. This confirms the VecShape base stack, but does not by itself validate SageAttention against that stack.

### PyTorch 2.15 Windows dependencies

SageAttention's current ROCm README documents:

- `triton-windows` 3.9 series for PyTorch 2.15 (the Triton version must match the PyTorch release series).
- ROCm SDK-devel matching the installed ROCm wheels. For ROCm 10+, the documented package source is AMD's `whl-next` index and package `rocm-sdk-devel==<version>`.
- `sageattention-rocm` itself is pure Python and deliberately does not declare a torch dependency, so it should not replace the user's ROCm PyTorch installation.

Important nuance: the native RDNA3 HIP kernel itself is compiled with hipRTC and does not need hipcc/MSVC. However, the package imports its Triton implementation and uses Triton as its fallback; on Windows its documented setup therefore still requires the matching Triton-Windows package and ROCm SDK-devel environment. Do not describe the overall SageAttention package as Triton-free.

### Native kernel limitations

The current native gfx11 path is selected automatically where applicable. Its source documents these cases as unsupported by the native kernel and delegated to Triton:

- Attention masks
- Variable-length attention
- FP8 P·V
- Unsupported head dimensions (the native path supports padded head dimensions 64 or 128; source checks original dimensions in the range 33..128)
- Non-fp16/bf16 inputs

The RX 7800 XT is RDNA3 and has no FP8 matrix instructions; use FP16 P·V.

The API supports both HND and NHD layouts, causal attention, and unequal query/key sequence lengths in the general ROCm implementation. VecShape currently calls attention without a mask and uses equal query/key head dimensions, but self-attention and cross-attention sequence lengths must both be tested.

## Proposed VecShape integration

### Backend contract

Extend `vecshape/models/attention.py` with a `sage` backend:

- `VECSHAPE_ATTENTION=auto|sdpa|sage|flash`
- `sdpa`: always use PyTorch SDPA.
- `sage`: require `sageattention-rocm` and a ROCm PyTorch runtime; raise an actionable error if unavailable or unsupported.
- `flash`: retain the current NVIDIA-only FlashAttention behavior.
- `auto`: on ROCm, prefer SageAttention only when installed and compatible; otherwise fall back to SDPA. On NVIDIA, retain the current FlashAttention preference and SDPA fallback.

Use `sageattn(query, key, value, tensor_layout="NHD", is_causal=False)` directly because VecShape's internal tensor layout is already `[B,S,H,D]`. Do not transpose into HND and back.

### Compatibility checks before enabling

At runtime, check or safely handle:

1. ROCm runtime (`torch.version.hip is not None`).
2. Q/K/V same device and dtype; SageAttention requires fp16 or bf16.
3. Last-dimension contiguity. Use `.contiguous()` only if required and benchmark the cost.
4. Head dimension. Verify actual VecShape model configurations and test each used head dimension against native eligibility.
5. Native-kernel dispatch and fallback behavior on gfx1101.
6. Self-attention and cross-attention where query and key sequence lengths differ.
7. Numerical error against SDPA and end-to-end mesh output quality.

Do not silently catch arbitrary SageAttention runtime errors and fall back: that can conceal a broken install or kernel failure. Only use SDPA fallback for an absent optional package or a known unsupported configuration; surface unexpected runtime/kernel errors with context.

### Packaging

Add an optional AMD extra rather than making SageAttention mandatory, for example:

```toml
[options.extras_require]
amd-sage = ["sageattention-rocm>=2.2.0.post2"]
```

The actual repository uses setup.py, so implement the equivalent `extras_require` entry there. Keep the ROCm PyTorch, matching `triton-windows`, and matching `rocm-sdk-devel` as explicit environment setup steps in the README; do not let pip resolve or replace torch implicitly.

### Tests

Add CPU-safe unit tests that mock the SageAttention import and verify:

- NHD layout is passed without transposing.
- output shape is preserved.
- backend selection for explicit `sage`, explicit `sdpa`, and `auto`.
- missing SageAttention produces a clear error in explicit mode and SDPA fallback in auto mode.
- NVIDIA FlashAttention selection remains unchanged.

Add GPU tests (run by the user on RX 7800 XT) that compare SageAttention to SDPA for the actual VecShape attention shapes and dtypes, including self-attention, cross-attention, and decoder region attention. Record cosine similarity, max/mean absolute error, latency, and peak memory. Test both native mode and forced Triton mode if supported by the installed package.

## Validation sequence

1. Keep `sdpa` as the default until all checks pass.
2. Create a clean Python 3.12 environment using the currently documented ROCm 10.2 / PyTorch 2.15 stack.
3. Install the exact matching Triton-Windows 3.9 release and ROCm SDK-devel 10.2 package using the SageAttention project's documented AMD index.
4. Install `sageattention-rocm` without allowing pip to replace torch; verify `torch.__version__`, `torch.version.hip`, GPU name, and `gcnArchName`.
5. Run a minimal `sageattn(q, q, q, tensor_layout="NHD")` smoke test, then compare against SDPA.
6. Confirm logs/status indicate the native gfx11 kernel was selected rather than merely succeeding through Triton fallback.
7. Run VecShape attention tests and one complete mesh-generation run.
8. Only after successful results, consider making SageAttention the ROCm `auto` preference. Preserve `VECSHAPE_ATTENTION=sdpa` as the reliable fallback.

## Risks / open questions

- **Main unresolved risk:** the SageAttention project's published RX 7800 XT validation is on ROCm 7.2.1 / PyTorch 2.9.1, not VecShape's ROCm 10.2 / PyTorch 2.15 stack. Compatibility is plausible and documented dependencies exist for PyTorch 2.15, but gfx1101 native-kernel execution on ROCm 10.2 must be tested.
- Native kernel compilation depends on the matching hipRTC runtime library being discoverable from the ROCm PyTorch installation.
- The package imports Triton code and therefore needs the correct Windows Triton and SDK-devel setup even when the native kernel handles the attention call.
- SageAttention is quantized attention, not bit-identical SDPA. Validate numerical impact on generated meshes, not just tensor-level cosine similarity.
- VecShape's actual model head dimensions and activation dtypes must be confirmed against the checkpoint before enabling the native path by default.

## References

- SageAttention ROCm port: https://github.com/TwelveNights/SageAttention-rocm
- PyPI package: https://pypi.org/project/sageattention-rocm/
- AMD ROCm 10.2 release notes: https://rocm.docs.amd.com/en/latest/about/release-notes.html
- Triton-Windows: https://github.com/woct0rdho/triton-windows
