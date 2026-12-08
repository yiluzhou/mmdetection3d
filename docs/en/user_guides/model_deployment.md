# Model Deployment

This page shows how to convert MMDetection3D models to ONNX Runtime and
TensorRT with [MMDeploy](https://github.com/yiluzhou/mmdeploy/tree/modernize-2026),
run them, and compare their speed and detections with the PyTorch model. On
the `modernize-2026` branch use the `modernize-2026` branch of MMDeploy,
which runs on the same stack (Python 3.13+, PyTorch 2.10+, CUDA 13) with
ONNX Runtime 1.32 (on the CPU and with the CUDA execution provider) and
TensorRT 11.5. The released MMDeploy 1.3.1 does not run on this stack.

MMDetection3D has two scripts for it in `tools/deployment/`:

- `convert.py` converts a model: it picks MMDeploy's deploy config for the
  model's task, the backend and the precision, sets the range of input
  sizes, and runs MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and how closely their boxes and scores match those of
  PyTorch.

MMDeploy supports two MMDetection3D tasks (MMDeploy's
[list](https://github.com/yiluzhou/mmdeploy/blob/modernize-2026/docs/en/04-supported-codebases/mmdet3d.md)):

- **Voxel detection** (lidar point clouds): models with a pillar encoder,
  such as PointPillars and CenterPoint with pillars. MMDeploy exports the
  network after voxelization: the pillar encoder, the scatter to a
  bird's-eye-view map, the backbone, the neck and the head. Voxelization,
  and the box decoding with NMS after the network, run in PyTorch. Models
  with a sparse 3D convolution encoder (SECOND, CenterPoint with voxels,
  PV-RCNN, ...) do not export.
- **Monocular detection** (one camera image): SMOKE. The network up to the
  head outputs is exported; the box decoding runs in PyTorch. FCOS3D and PGD
  do not export.

MMDeploy's SDK (its C++ runtime) does not support MMDetection3D: the
converted models run from Python, with MMDetection3D installed.

## Install MMDeploy

Install MMDeploy into the environment where MMDetection3D is installed (see
[Get Started](../get_started.md)), so that it uses your MMDetection3D, also
an editable clone. Building MMDeploy's custom operators (SMOKE needs the
deformable convolution one) needs a C++ compiler, CMake, Ninja, `wget`,
`unzip` and `zstd`. On Ubuntu:

```shell
sudo apt install build-essential cmake ninja-build wget unzip zstd
```

Without root rights, `pip install cmake ninja` and
`conda install -c conda-forge --override-channels zstd` give the tools.
With the environment active:

```shell
# ONNX Runtime and TensorRT for Python, and the FP16 converter
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
# CPU only, instead: pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

git clone -b modernize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn
# set the variables it prints (ONNXRUNTIME_DIR, TENSORRT_DIR, CUDNN_DIR and
# LD_LIBRARY_PATH), then build the custom operators
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR -DCUDNN_DIR=$CUDNN_DIR
cmake --build build -j 8 && cmake --install build
pip install --no-build-isolation -e .
export MMDEPLOY_DIR=$PWD    # for MMDetection3D's scripts
```

`86` is the compute capability of an RTX 30 series GPU; use your GPU's
(`nvidia-smi --query-gpu=compute_cap --format=csv`). MMDeploy's
[Build the custom operators and the SDK](https://github.com/yiluzhou/mmdeploy/blob/modernize-2026/docs/en/get_started.md#build-the-custom-operators-and-the-sdk)
explains the steps, and
[CPU only](https://github.com/yiluzhou/mmdeploy/blob/modernize-2026/docs/en/get_started.md#cpu-only)
the build without a GPU. The `LD_LIBRARY_PATH` lines are needed whenever
the converted models run, so add them to `~/.bashrc`.

Check it from the MMDetection3D folder:

```shell
python -c "import mmdeploy, mmdet3d; print(mmdeploy.__file__, mmdet3d.__file__)"
```

## Convert a model

```shell
python tools/deployment/convert.py \
    configs/pointpillars/pointpillars_hv_secfpn_8xb6-160e_kitti-3d-3class.py \
    https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/pointpillars_kitti
```

| Target     | Backend model                          | Runs on  |
| ---------- | -------------------------------------- | -------- |
| `ort-fp32` | ONNX Runtime, FP32                     | CPU, GPU |
| `ort-fp16` | ONNX Runtime, FP16 weights and compute | CPU, GPU |
| `trt-fp32` | TensorRT engine, FP32                  | GPU      |
| `trt-fp16` | TensorRT engine, FP16                  | GPU      |

Each target gets a folder in `--work-dir` with the backend model
(`end2end.onnx` or `end2end.engine`), the deploy config the script used
(`deploy_cfg.py`) and the conversion log. `--work-dir` also gets
`model_cfg.py`, the model config with your `--cfg-options`.

- **Input.** The conversion runs the model once. By default it uses the
  first sample of the model config's test dataset, which must be prepared
  (see [Dataset Preparation](./dataset_prepare.md)); `--cfg-options test_dataloader.dataset.data_root=...`
  points to it elsewhere. `--input` gives a point cloud file (`.bin`)
  instead, for monocular models an info file (`.pkl`) with one sample's
  image and camera parameters, like those in `demo/data`.
- **Input sizes of TensorRT engines.** The number of voxels (pillars) varies
  from frame to frame. Engines take 1000 (`--min-voxels`) up to the model's
  `max_voxels` at test time (`--max-voxels`), and are fastest at half of
  that (`--opt-voxels`); the points per voxel and the point features come
  from the model config. For monocular models the image size range is
  `--min-size` to `--max-size`, fastest at the size the test pipeline
  resizes to (`--opt-size`).
- TensorRT engines run only on the GPU model and the TensorRT version that
  built them: convert them on the machine that runs them.
- `--mmdeploy` (or the variable `MMDEPLOY_DIR`) is the MMDeploy folder;
  without it the script uses the folder of the installed `mmdeploy`.
- The script uses ONNX opset 13 (`--opset`) and runs MMDeploy's
  `tools/deploy.py`; the command it ran is at the top of the conversion log.

## Run a converted model

```python
import torch
from mmdeploy.apis.utils import build_task_processor
from mmdeploy.utils import load_config

work_dir = 'work_dirs/deploy/pointpillars_kitti'
deploy_cfg, model_cfg = load_config(f'{work_dir}/ort-fp32/deploy_cfg.py',
                                    f'{work_dir}/model_cfg.py')
task = build_task_processor(model_cfg, deploy_cfg, device='cuda')
model = task.build_backend_model([f'{work_dir}/ort-fp32/end2end.onnx'])

data, _ = task.create_input('demo/data/kitti/000008.bin')
with torch.no_grad():
    result = model.test_step(data)[0]
boxes = result.pred_instances_3d   # bboxes_3d, scores_3d, labels_3d
```

The result is the same `Det3DDataSample` as the PyTorch model's. For a
monocular model, pass the info file of the image (`.pkl`) to
`create_input`. MMDeploy's `mmdeploy.apis.inference_model` does not work
for MMDetection3D models yet.

## Compare with PyTorch

```shell
python tools/deployment/benchmark.py \
    configs/pointpillars/pointpillars_hv_secfpn_8xb6-160e_kitti-3d-3class.py \
    https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth \
    --work-dir work_dirs/deploy/pointpillars_kitti
```

runs the first `--num-samples` (50) samples of the test dataset with the
PyTorch model, PyTorch with automatic mixed precision (FP16; `--no-amp`
leaves it out) and every converted model in `--work-dir`, and prints, for
example on an RTX 3090:

| Model              | Network ms | Model ms/sample | vs PyTorch FP32: boxes matched / median, 99th pct box diff / max score diff |
| ------------------ | ---------- | --------------- | --------------------------------------------------------------------------- |
| PyTorch FP32       | 6.67       | 22.17           | 100.0 % / 0.0e+00 / 0.0e+00 / 0.000                                         |
| PyTorch AMP (FP16) | 5.42       | 21.24           | 99.3 % / 9.8e-04 / 2.7e-02 / 0.014                                          |
| ort-fp32           | 10.35      | 27.88           | 100.0 % / 1.9e-04 / 1.0e-03 / 0.001                                         |
| ort-fp16           | 7.93       | 28.40           | 74.6 % / 2.6e-02 / 9.2e-02 / 0.125                                          |
| trt-fp32           | 3.84       | 19.44           | 100.0 % / 1.7e-04 / 8.1e-04 / 0.001                                         |
| trt-fp16           | 1.70       | 18.08           | 80.1 % / 2.3e-02 / 9.1e-02 / 0.132                                          |

- **Network ms** is the exported part alone (for voxel models, from the
  voxels to the head outputs), on the same inputs for every model.
  **Model ms** is the whole model as you run it (`test_step`), with
  voxelization and box decoding in PyTorch: for voxel models these take
  most of the time, so a faster network gains less than its own speed-up.
- **Boxes matched** is the share of PyTorch's boxes that the model also
  finds (same class, every box value, centre, size, angle and for nuScenes
  velocity, within 0.1); the box diff is the largest difference of a box's
  values; the score diff that of the
  scores. FP16 moves boxes by a few centimetres and changes which boxes
  near the score threshold are kept, so fewer match, but the accuracy holds
  (next section).
- `--device cpu` compares on the CPU (ONNX Runtime only); `--out` writes
  the results to a JSON file; `--cuda-graph` also times TensorRT with CUDA
  graphs (MMDeploy's `optimize-2026` branch, static shapes only).

## Which models convert

Checked with the released checkpoints on the whole validation set (KITTI:
3,769 frames, 3D AP of the 11-point metric, moderate, mean over the
classes; nuScenes: v1.0-mini, 81 frames), and the network time on an RTX
3090:

| Model                    | Dataset  | Metric | PyTorch FP32   | ort-fp32      | ort-fp16      | trt-fp32     | trt-fp16     |
| ------------------------ | -------- | ------ | -------------- | ------------- | ------------- | ------------ | ------------ |
| PointPillars (3 classes) | KITTI    | 3D AP  | 64.01 / 6.7 ms | 64.01 / 10.3  | 64.48 / 7.9   | 64.00 / 3.8  | 64.54 / 1.7  |
| PointPillars             | nuScenes | NDS    | 0.4077 / 7.8   | 0.4077 / 17.3 | 0.4074 / 15.1 | 0.4077 / 4.2 | 0.4073 / 2.0 |
| CenterPoint (pillar 0.2) | nuScenes | NDS    | 0.4809 / 12.4  | 0.4809 / 10.4 | 0.4817 / 11.1 | 0.4812 / 6.5 | 0.4789 / 3.1 |
| SMOKE                    | KITTI    | 3D AP  | 8.53 / 16.7    | 8.53 / 2993   | 8.49 / 2993   | 8.52 / 13.3  | fails        |

- **SMOKE:** ONNX Runtime runs the deformable convolutions of the DLA-34
  backbone on the CPU, also with the CUDA execution provider: about 3 s
  per image. TensorRT FP32 takes 13 ms (PyTorch 17 ms). The TensorRT FP16
  engine fails to build (`ElementWiseOperation PROD must have same input types`, in the group normalization of the backbone).
- **Not convertible:** models with sparse 3D convolutions (SECOND,
  CenterPoint with voxels, PV-RCNN, PartA2), FCOS3D and PGD, and the other
  tasks (segmentation, multi-modal and multi-view models).
- PyTorch AMP fails for the PointPillars nuScenes model (its synchronized
  batch normalization accepts only FP32) and for SMOKE (an index assignment
  in its head); the converted FP16 models do not have this problem.
