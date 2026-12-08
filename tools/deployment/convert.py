# Copyright (c) OpenMMLab. All rights reserved.
"""Convert an MMDetection3D model to ONNX Runtime and TensorRT with MMDeploy.

    python tools/deployment/convert.py CONFIG CHECKPOINT \
        --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/pointpillars

For each target, picks MMDeploy's deploy config for the model's task, sets
the input ranges of TensorRT engines from the model config, saves it as
``<work-dir>/<target>/deploy_cfg.py`` and runs MMDeploy's
``tools/deploy.py``, which writes the backend model (``end2end.onnx`` or
``end2end.engine``) into the same folder (the MMDeploy SDK, MMDeploy's
C++ runtime, does not support MMDetection3D, so no SDK files are written).
``tools/deployment/benchmark.py`` then compares the speed and the
detections of the converted models with the PyTorch model.

MMDeploy supports two MMDetection3D tasks:

- **voxel detection** (lidar point clouds): pillar-based models such as
  PointPillars and CenterPoint with a pillar encoder. MMDeploy exports the
  network after voxelization (the voxel encoder, the scatter to a BEV map,
  the backbone, the neck and the head); voxelization and the box decoding
  with NMS run in PyTorch. Models with a sparse 3D convolution encoder
  (SECOND, CenterPoint with voxels, PV-RCNN, ...) do not export.
- **monocular detection** (one camera image): SMOKE. The network up to the
  head outputs is exported; box decoding runs in PyTorch. FCOS3D and PGD do
  not export (MMDeploy's head rewrite is SMOKE's).

Targets:

========  ====================================================  ======
Target    Backend model                                         Device
========  ====================================================  ======
ort-fp32  ONNX Runtime, FP32 (runs on the CPU and the CUDA EP)  any
ort-fp16  ONNX Runtime, FP16 weights and compute                any
trt-fp32  TensorRT engine, FP32                                 GPU
trt-fp16  TensorRT engine, FP16                                 GPU
========  ====================================================  ======

TensorRT engines are built for a range of input sizes. For voxel models the
number of voxels (pillars) varies from frame to frame: by default the range
is ``--min-voxels`` (1000) to the model's ``max_voxels`` at test time,
optimized for half of that; the points per voxel and the point features are
taken from the model config. For monocular models the image size range is
``--min-size`` to ``--max-size``, optimized for the size the test pipeline
resizes to (``--opt-size`` to change). TensorRT engines run only on the GPU
model and TensorRT version that built them.

The conversion runs the model on one input: a point cloud file (``.bin``)
for voxel models, or an info file (``.pkl``) with one sample's image and
camera parameters for monocular models, as in ``demo/data``. By default the
first sample of the model config's test dataset is used (the dataset must be
prepared; ``--cfg-options`` changes its location).
"""
import argparse
import os
import os.path as osp
import pickle
import subprocess
import sys
import time

from mmengine.config import Config, DictAction

TASK_CFGS = {
    'voxel': 'mmdet3d/voxel-detection/voxel-detection_dynamic.py',
    'mono': 'mmdet3d/mono-detection/mono-detection_dynamic.py',
}
BACKEND_CFGS = {
    'ort-fp32': 'onnxruntime.py',
    'ort-fp16': 'onnxruntime-fp16.py',
    'trt-fp32': 'tensorrt.py',
    'trt-fp16': 'tensorrt-fp16.py',
}
TARGETS = list(BACKEND_CFGS)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert an MMDetection3D model with MMDeploy')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--targets',
        nargs='+',
        default=['ort-fp32'],
        choices=TARGETS,
        help='backends and precisions to convert to')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='output folder; each target gets a subfolder')
    parser.add_argument(
        '--mmdeploy',
        default=os.environ.get('MMDEPLOY_DIR'),
        help='MMDeploy source folder (with tools/ and configs/). Defaults '
        'to $MMDEPLOY_DIR, or the folder of the installed mmdeploy package')
    parser.add_argument(
        '--input',
        help='input for the conversion: a .bin point cloud (voxel models) '
        'or a one-sample info .pkl (monocular models). Default: the first '
        'sample of the test dataset')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for the conversion (TensorRT needs cuda)')
    parser.add_argument(
        '--deploy-cfg',
        help='use this deploy config instead of picking one (one target)')
    parser.add_argument(
        '--opset',
        type=int,
        default=13,
        help='ONNX opset version (MMDeploy\'s configs use 11)')
    parser.add_argument(
        '--min-voxels',
        type=int,
        default=1000,
        help='fewest voxels (pillars) of TensorRT engines')
    parser.add_argument(
        '--opt-voxels',
        type=int,
        help='number of voxels TensorRT optimizes for (default: half of the '
        'model\'s max_voxels)')
    parser.add_argument(
        '--max-voxels',
        type=int,
        help='most voxels of TensorRT engines (default: the model\'s '
        'max_voxels at test time)')
    parser.add_argument(
        '--min-size',
        type=int,
        nargs=2,
        default=[320, 320],
        metavar=('H', 'W'),
        help='smallest image of TensorRT engines (monocular models)')
    parser.add_argument(
        '--opt-size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='image size TensorRT optimizes for (default: from the test '
        'pipeline)')
    parser.add_argument(
        '--max-size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='largest image of TensorRT engines (default: 1344 x 1344, or '
        'the optimized size if larger)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override settings of the model config, e.g. '
        'test_dataloader.dataset.data_root=data/kitti/')
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip targets whose backend model exists already')
    return parser.parse_args()


def find_mmdeploy(path):
    if path is None:
        try:
            import mmdeploy
        except ImportError:
            sys.exit('mmdeploy is not installed; install it (see '
                     'docs/en/user_guides/deploy.md) or pass --mmdeploy')
        path = osp.dirname(osp.dirname(osp.abspath(mmdeploy.__file__)))
    if not osp.isfile(osp.join(path, 'tools', 'deploy.py')):
        sys.exit(f'{path} is not an MMDeploy source folder (no '
                 'tools/deploy.py); pass --mmdeploy /path/to/mmdeploy')
    return osp.abspath(path)


def model_task(cfg):
    """'voxel' or 'mono' from the model config."""
    model = cfg.model
    if 'voxel_encoder' in model or 'pts_voxel_encoder' in model:
        middle = model.get('middle_encoder') or model.get(
            'pts_middle_encoder') or {}
        if middle.get('type') != 'PointPillarsScatter':
            sys.exit(f'{model.type} with {middle.get("type")}: MMDeploy only '
                     'exports pillar-based voxel models (PointPillarsScatter)')
        return 'voxel'
    if model.get('data_preprocessor', {}).get('type') == \
            'Det3DDataPreprocessor' and 'backbone' in model:
        return 'mono'
    sys.exit(f'{model.type}: not a task MMDeploy supports for MMDetection3D')


def voxel_shapes(cfg, args):
    """(max points per voxel, point features, min, opt, max voxels)."""
    model = cfg.model
    layer = model.data_preprocessor.voxel_layer
    encoder = model.get('voxel_encoder') or model.get('pts_voxel_encoder')
    max_voxels = layer.max_voxels
    if isinstance(max_voxels, (list, tuple)):
        max_voxels = max_voxels[-1]  # (training, test)
    mx = args.max_voxels or max_voxels
    opt = args.opt_voxels or max(args.min_voxels, mx // 2)
    return layer.max_num_points, encoder.in_channels, args.min_voxels, opt, mx


def pipeline_image_size(cfg):
    """(H, W) the test pipeline resizes images to, if it says."""
    for t in cfg.test_dataloader.dataset.pipeline:
        for k in ('img_scale', 'scale'):
            if k in t and t[k] is not None:
                w, h = t[k]  # MMCV order: (w, h)
                return [h, w]
    return [384, 1280]


def round32(x):
    return (x + 31) // 32 * 32


def build_deploy_cfg(mmdeploy_dir, task, target, model_cfg, args, out_path):
    base = [
        osp.join(mmdeploy_dir, 'configs', TASK_CFGS[task]),
        osp.join(mmdeploy_dir, 'configs', '_base_', 'backends',
                 BACKEND_CFGS[target])
    ]
    deploy_cfg = Config.fromfile(base[0])
    deploy_cfg.merge_from_dict(Config.fromfile(base[1]).to_dict())
    deploy_cfg.onnx_config.opset_version = args.opset
    if target.startswith('trt'):
        if task == 'voxel':
            pts, feats, mn, opt, mx = voxel_shapes(model_cfg, args)
            shapes = dict(
                voxels=dict(
                    min_shape=[mn, pts, feats],
                    opt_shape=[opt, pts, feats],
                    max_shape=[mx, pts, feats]),
                num_points=dict(
                    min_shape=[mn], opt_shape=[opt], max_shape=[mx]),
                coors=dict(
                    min_shape=[mn, 4], opt_shape=[opt, 4], max_shape=[mx, 4]))
        else:
            opt = args.opt_size or [
                round32(s) for s in pipeline_image_size(model_cfg)
            ]
            mx = args.max_size or [max(1344, opt[0]), max(1344, opt[1])]
            shapes = dict(
                input=dict(
                    min_shape=[1, 3] + list(args.min_size),
                    opt_shape=[1, 3] + list(opt),
                    max_shape=[1, 3] + list(mx)))
        deploy_cfg.backend_config.common_config = dict(
            deploy_cfg.backend_config.get('common_config', {}),
            max_workspace_size=1 << 32)
        deploy_cfg.backend_config.model_inputs = [dict(input_shapes=shapes)]
    deploy_cfg.dump(out_path)
    return ' + '.join(osp.basename(b) for b in base)


def default_input(model_cfg, task, work_dir):
    """The first sample of the test dataset, as the input tools/deploy.py
    takes."""
    ds = model_cfg.test_dataloader.dataset
    while 'dataset' in ds:
        ds = ds.dataset
    root = ds.get('data_root', '')
    with open(osp.join(root, ds.ann_file), 'rb') as f:
        infos = pickle.load(f)
    info = infos['data_list'][0]
    prefix = ds.get('data_prefix', {})
    if task == 'voxel':
        path = info['lidar_points']['lidar_path']
        return osp.join(root, prefix.get('pts', ''), path)
    # monocular: a one-sample info file whose image path is absolute
    cams = [c for c in ('CAM_FRONT', 'CAM2') if c in info['images']]
    cam = cams[0]
    item = dict(info['images'][cam])
    item['img_path'] = osp.abspath(
        osp.join(root, prefix.get(cam, prefix.get('img', '')),
                 osp.basename(item['img_path'])))
    out = osp.join(work_dir, 'input_sample.pkl')
    with open(out, 'wb') as f:
        pickle.dump(
            dict(
                metainfo=infos.get('metainfo', {}),
                data_list=[dict(images={cam: item})]), f)
    return out


def main():
    args = parse_args()
    mmdeploy_dir = find_mmdeploy(args.mmdeploy)
    os.makedirs(args.work_dir, exist_ok=True)
    if args.deploy_cfg and len(args.targets) != 1:
        sys.exit('--deploy-cfg needs exactly one target')
    model_cfg = Config.fromfile(args.config)
    if args.cfg_options:
        model_cfg.merge_from_dict(args.cfg_options)
    config = osp.abspath(osp.join(args.work_dir, 'model_cfg.py'))
    model_cfg.dump(config)
    task = model_task(model_cfg)
    inp = args.input or default_input(model_cfg, task, args.work_dir)
    print(f'MMDeploy: {mmdeploy_dir}\nTask: {task} detection, input {inp}')

    failed = []
    for target in args.targets:
        out = osp.abspath(osp.join(args.work_dir, target))
        os.makedirs(out, exist_ok=True)
        deploy_cfg = osp.join(out, 'deploy_cfg.py')
        if args.deploy_cfg:
            Config.fromfile(args.deploy_cfg).dump(deploy_cfg)
            base = args.deploy_cfg
        else:
            base = build_deploy_cfg(mmdeploy_dir, task, target, model_cfg,
                                    args, deploy_cfg)
        model_file = 'end2end.engine' if target.startswith('trt') \
            else 'end2end.onnx'
        if args.skip_existing and osp.exists(osp.join(out, model_file)):
            print(f'[{target}] exists: {out}')
            continue
        device = 'cuda' if target.startswith('trt') else args.device
        cmd = [
            sys.executable,
            osp.join(mmdeploy_dir, 'tools', 'deploy.py'), deploy_cfg, config,
            args.checkpoint, inp, '--work-dir', out, '--device', device
        ]  # no --dump-info: the MMDeploy SDK does not run 3D models
        print(f'[{target}] {base} -> {out}', flush=True)
        t0 = time.time()
        with open(osp.join(out, 'convert.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = ret.returncode == 0 and osp.exists(osp.join(out, model_file))
        if not ok:
            # a failed FP16 conversion can leave the FP32 export as
            # end2end.onnx; remove it so that it is not taken for the target
            for f in ('end2end.onnx', 'end2end.engine'):
                if osp.exists(osp.join(out, f)):
                    os.remove(osp.join(out, f))
        print(f'[{target}] {"done" if ok else "FAILED"} in '
              f'{time.time() - t0:.0f} s (log: {out}/convert.log)')
        if not ok:
            failed.append(target)
    if failed:
        sys.exit(f'Failed: {" ".join(failed)}')


if __name__ == '__main__':
    main()
