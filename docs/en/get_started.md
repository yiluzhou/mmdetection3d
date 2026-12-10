# Get Started

## Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

The `optimize-2026` branch trains and tests faster than `modernize-2026`,
with the same results; see [Training and test speed](#training-and-test-speed).
Like `modernize-2026` it runs on Python 3.13 and 3.14, PyTorch 2.10 to 2.15,
CUDA 13, NumPy 2 and OpenCV 5. The released MMEngine, MMCV and MMDetection
packages do not support this stack, and MMCV publishes no wheels for it, so
MMEngine and MMCV are built from their `optimize-2026` branches and
MMDetection from its `modernize-2026` branch. The sections after this one
describe the older stack and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | CPU  |
| 3.14   | 2.15.0  | 0.29.2      | CPU  |

Checked against MMDetection3D 1.4.0 on Python 3.8 and PyTorch 2.0 (MMCV
2.1.0, MMDetection 3.2.0, NumPy 1.26):

- The unit tests pass, on CPU and GPU.
- All 161 configs load and build their models the same way (the few that
  fail do so on both: they need optional packages such as TorchSparse or
  MinkowskiEngine, or compiled operators of their project folders).
- `tools/create_data.py` produces the same ground-truth databases (byte for
  byte) and the same info files (up to the last bit of a few floats) for
  KITTI and nuScenes.
- Released models give the same results: PointPillars and CenterPoint on
  nuScenes (v1.0-mini) within 0.0001 NDS, FCOS3D within 0.0003 NDS,
  PointPillars and SECOND on KITTI within 0.16 AP. SMOKE on KITTI differs by
  up to 1.25 AP per class and difficulty, because OpenCV 5 resamples images
  slightly differently in `cv2.warpAffine` (7 % of the pixels change by up to
  5 grey levels); fed the same images, the two versions give the same boxes.
- Short trainings on KITTI (10 epochs): PointPillars
  (cars) reaches 72.59 3D AP (moderate) on average over two seeds (1.4.0:
  72.47). SECOND (three classes) reaches 56.19 mean 3D AP (moderate) over
  eight seeds (1.4.0: 57.40, with seed-to-seed differences of up to 3.3);
  the data pipeline, the losses and gradients of a training step, the
  learning-rate schedule and the evaluation are identical, so the small
  difference comes from GPU arithmetic (spconv 2.3.8 and PyTorch 2.15
  against spconv 2.3.6 and PyTorch 2.0) and has not been traced further.
- Interrupted training resumes exactly: a deterministic PointPillars
  training stopped with Ctrl+C after an epoch, or while it saves a
  checkpoint, and resumed with `--resume` ends with the same weights,
  optimizer state and validation results as an uninterrupted one.

There are three ways to set it up; pick one: [Conda](#conda), [uv](#uv)
or [Docker](#docker).

### Before you start

- **Operating system:** Linux, or Windows through WSL2 (tested on Ubuntu
  under WSL2).
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and a driver for CUDA 13 (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2,
  install the driver on Windows only.
- **Tools (Conda and uv):** `git`, a C++ compiler (`sudo apt install build-essential`
  on Ubuntu) and a CUDA 13 toolkit, to compile MMCV's CUDA operators (10 to
  30 minutes).

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures MMCV is compiled for: your
GPU's compute capability, for example `7.5` (RTX 20 series, T4), `8.0`
(A100), `8.6` (RTX 30 series), `8.9` (RTX 40 series, L4), `9.0` (H100) or
`12.0` (RTX 50 series); several values separated by spaces build for each.

### Conda

```shell
conda create --name mmdet3d python=3.13 -y
conda activate mmdet3d

# a CUDA 13 toolkit for compiling MMCV, from Conda or one on the system
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
pip install -U pip setuptools wheel ninja numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026"

git clone -b optimize-2026 https://github.com/yiluzhou/mmdetection3d.git
cd mmdetection3d
pip install -r requirements/runtime.txt
pip install --no-deps nuscenes-devkit==1.2.0
pip install --no-build-isolation -e .
```

The PyTorch check should print `2.15.0+cu134 13.4 True`. To use a CUDA
toolkit installed on the system instead of Conda's, skip the
`conda install` line, set `CUDA_HOME` to it (for example
`/usr/local/cuda-13.4`) and add `$CUDA_HOME/bin` to `PATH`.

`--no-build-isolation` is needed because the `setup.py` files of MMCV,
MMDetection and MMDetection3D import PyTorch. nuscenes-devkit 1.2.0 pins
NumPy 1 and an older Shapely but works with NumPy 2: `--no-deps` skips its
pins, and `requirements/runtime.txt` lists its other dependencies.

### uv

With a CUDA 13 toolkit installed on the system:

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH

git clone -b optimize-2026 https://github.com/yiluzhou/mmdetection3d.git
cd mmdetection3d
uv venv --python 3.13
source .venv/bin/activate

uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8
uv pip install setuptools wheel ninja numpy opencv-python-headless
uv pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 uv pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
uv pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026"
uv pip install -r requirements/runtime.txt
uv pip install --no-deps nuscenes-devkit==1.2.0
uv pip install --no-build-isolation -e .
```

### Docker

Only Docker and the NVIDIA driver are needed on the host. Set up Docker
with GPU access as described in MMSegmentation's
[Docker](https://github.com/yiluzhou/mmsegmentation/blob/modernize-2026/docs/en/get_started.md#docker)
section, then build the image from the
[Dockerfile](https://github.com/yiluzhou/mmdetection3d/blob/optimize-2026/docker/Dockerfile)
(PyTorch 2.15.0, CUDA 13.4), which builds MMEngine, MMCV, MMDetection and
MMDetection3D from their branches on GitHub (`MMDET3D_BRANCH` and `BRANCH`,
for MMEngine and MMCV, default to `optimize-2026`; `MODERNIZE_BRANCH`, for
MMDetection, to `modernize-2026`):

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmdetection3d.git
cd mmdetection3d
docker build -t mmdetection3d --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
docker run --gpus all --shm-size=8g -it \
    -v /path/to/datasets:/mmdetection3d/data \
    -v $PWD/work_dirs:/mmdetection3d/work_dirs \
    mmdetection3d
```

Without `TORCH_CUDA_ARCH_LIST`, MMCV is built for every GPU CUDA 13
supports, which takes much longer. Rebuild with `--no-cache` to pick up new
commits.

### Optional: spconv

Voxel models with sparse convolution (SECOND, CenterPoint, PV-RCNN, ...)
run with MMCV's sparse convolution operators. [spconv](https://github.com/traveller59/spconv)
is faster and is used when installed; its CUDA 12.6 build works with
PyTorch's CUDA 13 builds, because it ships its own CUDA libraries:

```shell
pip install spconv-cu126
```

Both give the same results (checked with CenterPoint on nuScenes).

### Check the installation

```shell
wget https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth
python demo/pcd_demo.py demo/data/kitti/000008.bin \
    configs/pointpillars/pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py \
    hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth
```

writes `outputs/preds/000008.json` with ten cars, the best with a score of
about 0.97 (add `--device cpu` without a GPU, `--show` to view them with Open3D).
Then prepare data as described in [Dataset Preparation](./user_guides/dataset_prepare.md)
and train or test as in [Train and test](./user_guides/train_test.md). To
run models with ONNX Runtime or TensorRT, see
[Model Deployment](./user_guides/model_deployment.md).

### Training and test speed

What is faster on the `optimize-2026` branch, by default and with the same
results (300 deterministic training iterations of PointPillars give
bit-identical weights, optimizer state and losses on both branches; tests
give the same metrics, up to spconv, whose sparse convolutions are not
deterministic on the GPU on either branch):

- **Voxelization:** MMCV's hard voxelization on the GPU groups the points
  with a sort instead of comparing every point with every other one: about
  50 times faster (126 -> 2.4 ms for a nuScenes frame of 10 sweeps), with
  the same voxels, coordinates and point counts.
- **Anchors:** the anchor heads (PointPillars, SECOND, PartA2, ...) build
  their anchors once per feature map size instead of for every batch.
- **Memory:** `tools/train.py` and `tools/test.py` enable PyTorch's
  expandable CUDA memory segments, unless `PYTORCH_CUDA_ALLOC_CONF` is set
  (set it to `expandable_segments:False` for the previous behaviour).

On one RTX 3090 with the `tools/train.py` and `tools/test.py` defaults:

| Job                                                       | `modernize-2026` | `optimize-2026` |
| --------------------------------------------------------- | ---------------- | --------------- |
| Test PointPillars (3 classes) on KITTI val (3,769 frames) | 137 s            | 110 s           |
| Test SECOND (3 classes) on KITTI val                      | 167 s            | 164 s           |
| Test CenterPoint (0.1 voxels) on nuScenes v1.0-mini val   | 35 s             | 27 s            |
| Train PointPillars (cars, batch 6), time per iteration    | 0.202 s          | 0.182 s         |
| Train SECOND (3 classes, batch 6), time per iteration     | 0.360 s          | 0.328 s         |

Mixed precision is opt-in, because it changes the numerics: `--amp` trains
with float16 autocast and dynamic loss scaling (`--amp-dtype bfloat16` uses
bfloat16, on Ampere or newer GPUs). It makes PointPillars training 26 %
faster (0.134 s per iteration) and SECOND 7 % (0.304 s), and halves the
peak memory (5.0 -> 2.5 and 2.9 GB). The 10-epoch KITTI trainings of
[the checks above](#python-313-and-pytorch-210-optimize-2026-branch) reach
the same accuracy with `--amp`: PointPillars 72.82 3D AP (cars, moderate;
two seeds, full precision 72.59), SECOND 56.64 mean 3D AP (four seeds, full
precision 56.19 over eight). `env_cfg.cudnn_benchmark=True` does not help
these models and needs much more memory.

### Notes

- **KITTI evaluation on WSL2:** the KITTI metric computes rotated box
  overlaps with Numba on the GPU. If Numba fails there with
  `CUDA_ERROR_NO_DEVICE` or `Unsupported .version`, a Linux NVIDIA driver
  package (`libnvidia-compute-*`) is installed inside WSL and hides the
  Windows driver from Numba. Ubuntu installs it as a dependency of its CUDA
  packages (`nvidia-cuda-toolkit`), and removing it alone makes `apt` install
  another version of it. Instead, start Python with WSL's driver libraries
  first:
  `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$(dirname $(ls /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1 | head -1))`.
  PyTorch is not affected.
- **nuScenes v1.0-mini:** the nuScenes metric takes the dataset version from
  the dataset's metainfo, which says `v1.0-trainval`, not from the info
  file. To test on the mini split, add
  `--cfg-options test_dataloader.dataset.metainfo.version=v1.0-mini`.
- **CenterPoint test results vary from run to run** (by about 0.004 NDS on
  nuScenes-mini): its test pipeline picks 9 of the 10 previous sweeps at
  random. Pass `--cfg-options randomness.seed=0` for repeatable results.

## Prerequisites

In this section, we demonstrate how to prepare an environment with PyTorch.

MMDetection3D works on Linux, Windows (experimental support) and macOS. It requires Python 3.7+, CUDA 10.0+, and PyTorch 1.8+.

```{note}
If you are experienced with PyTorch and have already installed it, just skip this part and jump to the [next section](#installation). Otherwise, you can follow these steps for the preparation.
```

**Step 0.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 2.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch torchvision -c pytorch
```

On CPU platforms:

```shell
conda install pytorch torchvision cpuonly -c pytorch
```

## Installation

We recommend that users follow our best practices to install MMDetection3D. However, the whole process is highly customizable. See [Customize Installation](#customize-installation) section for more information.

### Best Practices

**Step 0.** Install [MMEngine](https://github.com/open-mmlab/mmengine), [MMCV](https://github.com/open-mmlab/mmcv) and [MMDetection](https://github.com/open-mmlab/mmdetection) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install mmengine
mim install 'mmcv>=2.0.0rc4'
mim install 'mmdet>=3.0.0'
```

**Note**: In MMCV-v2.x, `mmcv-full` is renamed to `mmcv`, if you want to install `mmcv` without CUDA ops, you can use `mim install "mmcv-lite>=2.0.0rc4"` to install the lite version.

**Step 1.** Install MMDetection3D.

Case a: If you develop and run mmdet3d directly, install it from source:

```shell
git clone https://github.com/open-mmlab/mmdetection3d.git -b dev-1.x
# "-b dev-1.x" means checkout to the `dev-1.x` branch.
cd mmdetection3d
pip install -v -e .
# "-v" means verbose, or more output
# "-e" means installing a project in edtiable mode,
# thus any local modifications made to the code will take effect without reinstallation.
```

Case b: If you use mmdet3d as a dependency or third-party package, install it with MIM:

```shell
mim install "mmdet3d>=1.1.0"
```

Note:

1. If you would like to use `opencv-python-headless` instead of `opencv-python`,
   you can install it before installing MMCV.

2. Some dependencies are optional. Simply running `pip install -v -e .` will only install the minimum runtime requirements. To use optional dependencies like `albumentations` and `imagecorruptions` either install them manually with `pip install -r requirements/optional.txt` or specify desired extras when calling `pip` (e.g. `pip install -v -e .[optional]`). Valid keys for the extras field are: `all`, `tests`, `build`, and `optional`.

   We have supported `spconv 2.0`. If the user has installed `spconv 2.0`, the code will use `spconv 2.0` first, which will take up less GPU memory than using the default `mmcv spconv`. Users can use the following commands to install `spconv 2.0`:

   ```shell
   pip install cumm-cuxxx
   pip install spconv-cuxxx
   ```

   Where `xxx` is the CUDA version in the environment.

   For example, using CUDA 10.2, the command will be `pip install cumm-cu102 && pip install spconv-cu102`.

   Supported CUDA versions include 10.2, 11.1, 11.3, and 11.4. Users can also install it by building from the source. For more details please refer to [spconv v2.x](https://github.com/traveller59/spconv).

   We also support `Minkowski Engine` as a sparse convolution backend. If necessary please follow original [installation guide](https://github.com/NVIDIA/MinkowskiEngine#installation) or use `pip` to install it:

   ```shell
   conda install openblas-devel -c anaconda
   export CPLUS_INCLUDE_PATH=CPLUS_INCLUDE_PATH:${YOUR_CONDA_ENVS_DIR}/include
   # replace ${YOUR_CONDA_ENVS_DIR} to your anaconda environment path e.g. `/home/username/anaconda3/envs/openmmlab`.
   pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps --install-option="--blas_include_dirs=/opt/conda/include" --install-option="--blas=openblas"
   ```

   We also support `Torchsparse` as a sparse convolution backend. If necessary please follow original [installation guide](https://github.com/mit-han-lab/torchsparse#installation) or use `pip` to install it:

   ```shell
   sudo apt-get install libsparsehash-dev
   pip install --upgrade git+https://github.com/mit-han-lab/torchsparse.git@v1.4.0
   ```

   or omit sudo install by following command:

   ```shell
   conda install -c bioconda sparsehash
   export CPLUS_INCLUDE_PATH=CPLUS_INCLUDE_PATH:${YOUR_CONDA_ENVS_DIR}/include
   # replace ${YOUR_CONDA_ENVS_DIR} to your anaconda environment path e.g. `/home/username/anaconda3/envs/openmmlab`.
   pip install --upgrade git+https://github.com/mit-han-lab/torchsparse.git@v1.4.0
   ```

3. The code can not be built for CPU only environment (where CUDA isn't available) for now.

### Verify the Installation

To verify whether MMDetection3D is installed correctly, we provide some sample codes to run an inference demo.

**Step 1.** We need to download config and checkpoint files.

```shell
mim download mmdet3d --config pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car --dest .
```

The downloading will take several seconds or more, depending on your network environment. When it is done, you will find two files `pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py` and `hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth` in your current folder.

**Step 2.** Verify the inference demo.

Case a: If you install MMDetection3D from source, just run the following command.

```shell
python demo/pcd_demo.py demo/data/kitti/000008.bin pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth --show
```

You will see a visualizer interface with point cloud, where bounding boxes are plotted on cars.

**Note**:

If you install MMDetection3D on a remote server without display device, you can leave out the `--show` argument. Demo will still save the predictions to  `outputs/pred/000008.json` file.

**Note**:

If you want to input a `.ply` file, you can use the following function and convert it to `.bin` format. Then you can use the converted `.bin` file to run demo.
Note that you need to install `pandas` and `plyfile` before using this script. This function can also be used for data preprocessing for training `ply data`.

```python
import numpy as np
import pandas as pd
from plyfile import PlyData

def convert_ply(input_path, output_path):
    plydata = PlyData.read(input_path)  # read file
    data = plydata.elements[0].data  # read data
    data_pd = pd.DataFrame(data)  # convert to DataFrame
    data_np = np.zeros(data_pd.shape, dtype=np.float)  # initialize array to store data
    property_names = data[0].dtype.names  # read names of properties
    for i, name in enumerate(
            property_names):  # read data by property
        data_np[:, i] = data_pd[name]
    data_np.astype(np.float32).tofile(output_path)
```

Examples:

```python
convert_ply('./test.ply', './test.bin')
```

If you have point clouds in other format (`.off`, `.obj`, etc.), you can use `trimesh` to convert them into `.ply`.

```python
import trimesh

def to_ply(input_path, output_path, original_type):
    mesh = trimesh.load(input_path, file_type=original_type)  # read file
    mesh.export(output_path, file_type='ply')  # convert to ply
```

Examples:

```python
to_ply('./test.obj', './test.ply', 'obj')
```

Case b: If you install MMDetection3D with MIM, open your python interpreter and copy&paste the following codes.

```python
from mmdet3d.apis import init_model, inference_detector

config_file = 'pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py'
checkpoint_file = 'hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth'
model = init_model(config_file, checkpoint_file)
inference_detector(model, 'demo/data/kitti/000008.bin')
```

You will see a list of `Det3DDataSample`, and the predictions are in the `pred_instances_3d`, indicating the detected bounding boxes, labels, and scores.

### Customize Installation

#### CUDA Versions

When installing PyTorch, you need to specify the version of CUDA. If you are not clear on which to choose, follow our recommendations:

- For Ampere-based NVIDIA GPUs, such as GeForce 30 series and NVIDIA A100, CUDA 11 is a must.
- For older NVIDIA GPUs, CUDA 11 is backward compatible, but CUDA 10.2 offers better compatibility and is more lightweight.

Please make sure the GPU driver satisfies the minimum version requirements. See [this table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions) for more information.

```{note}
Installing CUDA runtime libraries is enough if you follow our best practices, because no CUDA code will be compiled locally. However if you hope to compile MMCV from source or develop other CUDA operators, you need to install the complete CUDA toolkit from NVIDIA's [website](https://developer.nvidia.com/cuda-downloads), and its version should match the CUDA version of PyTorch. i.e., the specified version of cudatoolkit in `conda install` command.
```

#### Install MMEngine without MIM

To install MMEngine with pip instead of MIM, please follow [MMEngine installation guides](https://mmengine.readthedocs.io/en/latest/get_started/installation.html).

For example, you can install MMEngine by the following command:

```shell
pip install mmengine
```

#### Install MMCV without MIM

MMCV contains C++ and CUDA extensions, thus depending on PyTorch in a complex way. MIM solves such dependencies automatically and makes the installation easier. However, it is not a must.

To install MMCV with pip instead of MIM, please follow [MMCV installation guides](https://mmcv.readthedocs.io/en/2.x/get_started/installation.html). This requires manually specifying a find-url based on PyTorch version and its CUDA version.

For example, the following command install MMCV built for PyTorch 1.12.x and CUDA 11.6:

```shell
pip install "mmcv>=2.0.0rc4" -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.12.0/index.html
```

#### Install on Google Colab

[Google Colab](https://colab.research.google.com/) usually has PyTorch installed, thus we only need to install MMEngine, MMCV, MMDetection, and MMDetection3D with the following commands.

**Step 1.** Install [MMEngine](https://github.com/open-mmlab/mmengine), [MMCV](https://github.com/open-mmlab/mmcv) and [MMDetection](https://github.com/open-mmlab/mmdetection) using [MIM](https://github.com/open-mmlab/mim).

```shell
!pip3 install openmim
!mim install mmengine
!mim install "mmcv>=2.0.0rc4,<2.1.0"
!mim install "mmdet>=3.0.0,<3.1.0"
```

**Step 2.** Install MMDetection3D from source.

```shell
!git clone https://github.com/open-mmlab/mmdetection3d.git -b dev-1.x
%cd mmdetection3d
!pip install -e .
```

**Step 3.** Verification.

```python
import mmdet3d
print(mmdet3d.__version__)
# Example output: 1.1.0, or an another version.
```

```{note}
Within Jupyter, the exclamation mark `!` is used to call external executables and `%cd` is a [magic command](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-cd) to change the current working directory of Python.
```

#### Using MMDetection3D with Docker

We provide a [Dockerfile](https://github.com/open-mmlab/mmdetection3d/blob/dev-1.x/docker/Dockerfile) to build an image. Ensure that your [docker version](https://docs.docker.com/engine/install/) >= 19.03.

```shell
# build an image with PyTorch 1.9, CUDA 11.1
# If you prefer other versions, just modified the Dockerfile
docker build -t mmdetection3d docker/
```

Run it with:

```shell
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmdetection3d/data mmdetection3d
```

### Troubleshooting

If you have some issues during the installation, please first view the [FAQ](notes/faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmdetection3d/issues/new/choose) on GitHub if no solution is found.

### Use Multiple Versions of MMDetection3D in Development

Training and testing scripts have already been modified in `PYTHONPATH` in order to make sure the scripts are using their own versions of MMDetection3D.

To install the default version of MMDetection3D in your environment, you can exclude the following code in the related scripts:

```shell
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH
```
