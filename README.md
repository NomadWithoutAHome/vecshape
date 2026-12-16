# VecShape

VecShape generates a 3D mesh from a single image.

## Install

Create and activate a virtual environment with Python 3.12. Install the PyTorch build that matches your GPU before installing VecShape.

### AMD Radeon on Windows 11 (ROCm)

For an AMD Radeon RX 7800 XT (RDNA 3, `gfx1101`), install the ROCm-enabled PyTorch wheels published by AMD. The current AMD ROCm 10.2 instructions list PyTorch 2.15.0 and Windows support for `gfx1101`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ `
  "torch[device-gfx1101]==2.15.0+rocm10.2.0" `
  "torchvision[device-gfx1101]==0.29.2+rocm10.2.0"

python -m pip install -e .
```

Verify that PyTorch sees the AMD GPU:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('HIP:', torch.version.hip); print('GPU available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not found')"
```

VecShape uses PyTorch scaled dot-product attention (SDPA) on ROCm. It does not require FlashAttention, Triton, or SageAttention for the AMD fallback. The ROCm build still exposes the familiar `torch.cuda` device API; use `cuda` as the PyTorch device string.

### NVIDIA

Install a CUDA-enabled PyTorch build appropriate for your system, then install VecShape. FlashAttention is an optional extra rather than a mandatory dependency:

```bash
pip install -e ".[nvidia]"
```

The original FlashAttention path remains available when FlashAttention is installed and the runtime is NVIDIA CUDA.

### Attention backend selection

The default `auto` mode selects FlashAttention on NVIDIA when available and SDPA otherwise. To force the portable SDPA implementation:

```powershell
$env:VECSHAPE_ATTENTION = "sdpa"
```

Supported values are `auto`, `sdpa`, and `flash`. The FlashAttention backend is intentionally rejected on ROCm. SageAttention is not wired in yet: its AMD support is experimental and the published guidance does not establish reliable support for the RX 7800 XT's `gfx1101` target.

## Inference

```python
from vecshape import VecShapePipeline

pipeline = VecShapePipeline.from_pretrained("wushuang98/VecShape").to("cuda")
mesh = pipeline(
    image="input.png",
    num_latents=4096,
    num_inference_steps=50,
    guidance_scale=5.0,
)
mesh.save_obj("output.obj")
```

`from_pretrained` also accepts a local model directory. The pipeline uses BiRefNet to segment RGB images and uses the supplied alpha channel for RGBA images. Adjust `num_latents` to choose the latent count. Mesh simplification is disabled by default.

## Acknowledgements

We thank [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet), [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), and [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM) for sharing their work.
