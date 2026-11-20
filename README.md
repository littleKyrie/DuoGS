# Duo Gaussian Splatting

## Overview
DuoGS forked from [DualGS](https://arxiv.org/abs/2409.08353) (Robust Dual Gaussian Splatting for Immersive Human-centric Volumetric Videos)

## Cloning the Repository

The repository contains submodules, thus please check it out with 
```shell
# HTTPS
git clone https://github.com/littleKyrie/DuoGS.git --recursive
```

## Setup

### Setup with Conda (original)

Our provided install method is based on Conda package and environment management:

Create a new environment
```shell
conda create -n dualgs python=3.10
conda activate dualgs
```
First install CUDA and PyTorch, our code is evaluated on CUDA 11.8 and PyTorch 2.1.2+cu118. Then install the following dependencies:
```shell
conda install pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
pip install submodules/fused-ssim
pip install -r requirements.txt
```

### Setup with uv (alternative)

The uv recipe uses **Python 3.12 / PyTorch 2.7.0 / CUDA 12.8** for both DuoGS and `DualRep_Dual`, including **Windows with NVIDIA RTX 50-series GPUs**. PyTorch 2.7 adds [Blackwell support and CUDA 12.8 wheels](https://pytorch.org/blog/pytorch-2-7/). The original Conda recipe above remains available for the older baseline. Run all commands from the repository root. This recipe uses the `uv pip` interface; no `pyproject.toml`, `uv sync`, or Conda environment is required.

**System prerequisites:** an NVIDIA GPU and driver compatible with CUDA 12.8, the **CUDA 12.8 Toolkit** including `nvcc`, and a CUDA-compatible C++ compiler. On Windows, run the extension build steps in an x64 MSVC developer shell with a compiler supported by CUDA 12.8; on Linux, use a supported GCC/G++ toolchain. uv installs Python packages, not the system CUDA compiler or GPU driver. See the [PyTorch CUDA extension documentation](https://docs.pytorch.org/docs/2.7/cpp_extension.html).

#### 1. Install uv and initialize submodules

Install uv using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). For Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

For Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new shell if needed so `uv` is on `PATH`, then initialize the registered submodules:

```shell
git submodule update --init --recursive
```

Use this repository's local `diff-gaussian-rasterization`, `simple-knn`, and `fused-ssim` sources. In particular, retain the bundled rasterizer required by DuoGS rather than substituting a different rasterizer release.

#### 2. Create the environment and install Python dependencies

Create a fresh environment for this stack. If `.venv` already contains the CUDA 11.8 baseline, retain it for existing runs and use a different directory (for example `.venv-cu128`) in every command below. Do not reuse extensions compiled for a different PyTorch/CUDA combination.

```shell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv --torch-backend cu128 -r requirements-uv.txt
```

[requirements-uv.txt](requirements-uv.txt) includes the shared [requirements.txt](requirements.txt), pins `torch==2.7.0+cu128`, `torchvision==0.22.0+cu128`, and `torchaudio==2.7.0+cu128`, and installs the extension build requirements. The shared file retains NumPy 1.26.4 and `opencv-python<4.12` to keep the NumPy 1.x baseline during this migration; it intentionally leaves the PyTorch selection to the installation recipe. Build-tool pins are retained. These files are direct dependency recipes, not a complete transitive lockfile.

`--python .venv` explicitly selects this environment even if a Conda environment is active. Use a recent uv with `--torch-backend` support. The explicit `cu128` backend selects the official CUDA 12.8 wheels for Windows/Linux instead of choosing a build from the installed driver. See [uv's PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/) and [PyTorch's previous-version combinations](https://pytorch.org/get-started/previous-versions/#v270).

#### 3. Select the CUDA Toolkit and build local extensions

Set `CUDA_HOME` to the actual CUDA 12.8 Toolkit location and verify `nvcc`. For Windows PowerShell:

```powershell
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
nvcc --version
```

For Linux:

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

After the Python dependencies are installed, build the three extensions separately:

```shell
uv pip install --python .venv --no-build-isolation --no-deps --reinstall --no-cache ./submodules/diff-gaussian-rasterization
uv pip install --python .venv --no-build-isolation --no-deps --reinstall --no-cache ./submodules/simple-knn
uv pip install --python .venv --no-build-isolation --no-deps --reinstall --no-cache ./submodules/fused-ssim
uv pip check --python .venv
```

The extension setup code needs the already-installed torch and build tools. `--no-build-isolation` makes those available, while `--no-deps` keeps this build step from replacing the selected package stack. `--reinstall --no-cache` forces a fresh extension package build instead of reusing a cached wheel from the old stack. Also remove any old local `build/` output in these extension source directories before rebuilding after a version change. This is why local extensions are installed after, and separately from, `requirements-uv.txt`. See [uv's build-isolation guidance](https://docs.astral.sh/uv/concepts/projects/config/#disabling-build-isolation).

#### 4. Check imports and run commands with the environment's Python

No shell activation is needed when using the interpreter explicitly. On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision, torchaudio; import diff_gaussian_rasterization, simple_knn._C, fused_ssim; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m DualRep_Dual.train --dry-run -s E:/path/to/data -m output/dualrep_dual_v1
```

On Linux:

```bash
.venv/bin/python -c "import torch, torchvision, torchaudio; import diff_gaussian_rasterization, simple_knn._C, fused_ssim; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.venv/bin/python -m DualRep_Dual.train --dry-run -s /path/to/data -m output/dualrep_dual_v1
```

For GPU training, the import check should print `2.7.0+cu128 12.8 True`. Use the same interpreter for the original `train.py`, `render.py`, and subsequent DualRep_Dual commands. The viewer remains a separate native C++ application. CUDA extension compilation, GPU imports, and training must still be verified on the target machine; a successful dependency resolution does not verify the bundled extensions on RTX 50-series hardware. When continuing an existing run, keep its original Python/PyTorch/CUDA combination and the corresponding extension builds rather than changing versions during checkpoint recovery.

## Dataset
Our code mainly evaluated on multi-view human centric datasets including [HiFi4G](https://github.com/moqiyinlun/HiFi4G_Dataset) and [DualGS](https://github.com/xyi1023/DualGS_Dataset) datasets. Please download the data you needed.

The overall file structure is as follows:
```shell
<location>
├── image_white
│    ├── %d                - The frame number, starts from 0.
│    │   └──%d.png         - Masked RGB images for each view. View number starts from 0.
│    └── transforms.json   - Camera extrinsics and intrinsics in instant-NGP format.
│
├── image_white_undistortion
│    ├── %d                - The frame number, starts from 0.
│    │   └──%d.png         - Undistorted maksed RGB images for each view. View number starts from 0.
│    └── colmap/sparse/0   - Camera extrinsics and intrinsics in Gaussian Splatting format.
```

### Extract frames from custom multi-view videos

Run from the repository root. Source frame indices are zero-based; `--start` is inclusive and `--end` is exclusive:

```powershell
.\.venv\Scripts\python.exe utils/extract_video_frames.py --input "E:\3dgs-exp\datasets\DanceSmash\0722\2026-07-22-213450" --output "data/DanceSmash/0722/2026-07-22-213450/full_scene" --start 100 --end 200 --mask false
```

This produces `0/001.png`, `0/002.png`, ..., `99/130.png`, plus `frame_manifest.json` recording the original frame indices and FPS. Omit `--output` to use `<repository>/data/test`; use `--keep-frame-ids` to retain source frame numbers. MP4 is selected by default; `--extensions .mp4 .mov .avi` enables other formats supported by the decoder.

FFmpeg is preferred when available; otherwise `--backend auto` uses the existing OpenCV dependency. Use `--backend ffmpeg --ffmpeg "C:/path/to/ffmpeg.exe"` to select FFmpeg explicitly. Extraction runs sequentially by camera and refuses existing frame directories instead of overwriting them.

With `--mask true`, select `--mask-method rembg` (the default) or `--mask-method rvm`. Both use `--mask-device auto` by default: prefer GPU and fall back to CPU when CUDA or the inference backend is unavailable. Use `--mask-device cpu` to force CPU, or `--mask-device cuda:1` to select another GPU (with the same CPU recovery). Device failures during inference retry the current frame once on CPU; invalid inputs/models remain errors. The console and `frame_manifest.json` report the actual device and fallback reason. The legacy `--rvm-device` name remains an alias.

Both methods accept a local file through `--mask-model`: rembg uses ONNX; RVM uses FP32 TorchScript with the existing PyTorch installation. If omitted, the script recursively searches `<repository>/checkpoints/<method>/`, then `<repository>/checkpoints/`, then the method's standard caches (rembg's `U2NET_HOME` or `~/.u2net`, followed by Torch Hub checkpoints). It loads existing files without downloading or copying them. Keep supported standard filenames for automatic discovery; explicit rembg files also need their standard name to select architecture-specific preprocessing. Missing or ambiguous models produce an actionable error. See [complete search rules and filenames](plans/DualRep_Dual/video_extraction.md).

RVM resets recurrent state per camera and preserves the preceding frame's state when recovering on CPU; `--rvm-warmup 10` processes preceding frames without saving them. Both methods composite original RGB over white using predicted alpha. Existing masks remain supported through `--mask-dir`; unmasked extraction and existing-mask compositing do not load a neural model or search for weights. The former `--rvm-checkpoint` option has been removed.

For rembg on the CUDA 12.8 environment, replace the CPU ONNX Runtime package before installing GPU support directly:

```powershell
uv pip uninstall --python .venv onnxruntime
uv pip install --python .venv -c requirements.txt "rembg[gpu]==2.0.69" "onnxruntime-gpu>=1.21,<1.27"
```

This selects the CUDA 12.x ONNX Runtime wheel family (`>=1.21,<1.27`); newer default PyPI GPU builds use CUDA 13. See the [official compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

The GPU package also provides CPU inference and fallback; do not install both ONNX Runtime distributions. For an installation that only needs CPU rembg, use:

```powershell
uv pip uninstall --python .venv onnxruntime-gpu
uv pip install --python .venv -c requirements.txt "rembg[cpu]==2.0.69"
```

With CPU ONNX Runtime, `auto` reports the unavailable CUDA backend and selects CPU. RVM does not need rembg. No separate mask requirements files are used. New segmentation backends follow the shared device and model resolution policy in [utils/AGENTS.md](utils/AGENTS.md).

This script prepares images only. Undistortion, centered camera calibration, and an initial point cloud must still be prepared before DuoGS/DualRep_Dual training. The source videos are read-only; root `data/` and `output/` are excluded from Git.

## Training

```shell
python train.py \
  -s <path to HiFi4G or DualGS dataset> -m <output path> \
  --frame_st 0 --frame_ed 1000 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2
```
</details>
Note that to achieve better training results, it is recommended to use undistorted images(image_white_undistortion) for training. 

### Core Parameters
| Parameter | Type | Description |
|-----------|------|-------------|
| <code style="white-space: nowrap;">--iterations</code> | int | Total training iterations for the **first frame** covering both stages:<br>- Stage 1: JointGS training.<br>- Stage 2: SkinGS training. |
| <code style="white-space: nowrap;">--subseq_iters</code> | int | Training iterations per frame for **subsequent frames** after the first frame. |
| <code style="white-space: nowrap;">--frame_st</code> | int | Start frame number. |
| <code style="white-space: nowrap;">--frame_ed</code> | int | End frame number. |
| <code style="white-space: nowrap;">--training_mode</code> | {0,1,2} | Training pipeline selection:<br>- <code>0</code>: Both stage training (JointGS + SkinGS).<br>- <code>1</code>: JointGS only.<br>- <code>2</code>: SkinGS only. |
| <code style="white-space: nowrap;">--ply_path</code> | str | The path to the point cloud used for initialization (defaults to points3d.ply in the dataset). |
| <code style="white-space: nowrap;">--motion_folder</code> | str | If you already have a trained JointGS and want to train only SkinGS, you can use this parameter to manually specify the path to JointGS. |
| <code style="white-space: nowrap;">--parallel_load</code> | flag | Enables multi-threaded image loading during dataset loading. |
| <code style="white-space: nowrap;">--seq</code> | flag | By default, training warps each frame from the first frame to the n-th frame. Enabling this parameter will instead warp from the (n-1)-th frame to the n-th frame. |

The results are as follows:
```shell
<location>
├── track
│    └── ckt                   - The results of JointGS.
│    │   ├── point_cloud_0.ply            
│    │   ...
│    │   └── point_cloud_n.ply  
│    ├── cameras.json    
│    └── cfg_args
├── ckt                        - The results of SkinGS.
│    ├── point_cloud_0.ply            
│    ...
│    └── point_cloud_n.ply   
├── joint_opt                  - The RT matrix of JointGS after stage2 optimization.
│    ├── joint_RT_0.npz    
│    ...
│    └── joint_RT_n.npz        
├── cameras.json    
└── cfg_args
```


## Evaluation
### Render
```shell
python render.py -m <path to trained model> -st <start frame number> -e <end frame number> --parallel_load # Generate renderings
```
You are able to select the desired views by using the --views parameter.

### Evaluate
```shell
python scripts/evaluation.py -g <path to gt> -r <path to renderings> # Compute error metrics on renderings
```
## Viewer

### Installation

Our modified Viewer is located in the `DynamicGaussianViewer/` directory.  
The build process is identical to that of the official Gaussian Splatting repository.

To compile the viewer, please follow the official instructions:  
👉 [https://github.com/graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)

```bash
cd DynamicGaussianViewer/
# Follow the same steps as in the official repo to build the viewer
```
### Usage
```
./install/bin/SIBR_gaussianViewer_app_rwdi.exe -m <path to the folder where cfg_args and cameras.json exist> -d <path to point clouds folder> -start <start frame> -end <end frame> 
# optional: --step 1 --rendering-size 1920 1080 
```

## Acknowledgments
We would like to thank the authors of [Taming 3DGS](https://github.com/humansensinglab/taming-3dgs) for their excellent implementation, which was used in our project to replace the original 3DGS for acceleration.

## License

This project contains code from multiple sources with distinct licensing terms:

### 1. Original Gaussian Splatting Code
The portions of code derived from the original [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) implementation are licensed under the **Gaussian Splatting Research License**.  
📄 See: [LICENSE.original](LICENSE.original.md)

### 2. Our Modifications and Additions
All code modifications, extensions, and new components developed by our team are licensed under MIT License.  
📄 See: [LICENSE](LICENSE.md)

<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <h2 class="title">BibTeX</h2>
    <pre><code>@article{jiang2024robust,
  title={Robust dual gaussian splatting for immersive human-centric volumetric videos},
  author={Jiang, Yuheng and Shen, Zhehao and Hong, Yu and Guo, Chengcheng and Wu, Yize and Zhang, Yingliang and Yu, Jingyi and Xu, Lan},
  journal={ACM Transactions on Graphics (TOG)},
  volume={43},
  number={6},
  pages={1--15},
  year={2024},
  publisher={ACM New York, NY, USA}
}</code></pre>
  </div>
</section>

