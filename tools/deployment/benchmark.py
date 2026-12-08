# Copyright (c) OpenMMLab. All rights reserved.
"""Compare the speed and detections of PyTorch and MMDeploy backend models
(MMDetection3D voxel and monocular detection).

    python tools/deployment/benchmark.py CONFIG CHECKPOINT \
        --work-dir work_dirs/deploy/pointpillars --device cuda

Reads the models that ``tools/deployment/convert.py`` wrote into the
subfolders of ``--work-dir`` and runs them, and the PyTorch model, on the
first ``--num-samples`` samples of the model config's test dataset (which
must be prepared; ``--cfg-options`` changes its location). Each sample goes
through the test pipeline once (loading the point cloud and its sweeps, or
the image); then it times:

- **network**: the part that MMDeploy exports, from the preprocessed input
  (voxels, or the normalized image) on the device to the head outputs:
  PyTorch, or the backend model through MMDeploy's wrapper;
- **model**: from the collated sample to the decoded 3D boxes, that is the
  data preprocessor (voxelization for voxel models), the network and the box
  decoding with NMS, per sample. For backend models only the network runs in
  the backend; voxelization and box decoding run in PyTorch.

and compares the detections of every model with PyTorch FP32: each box of
PyTorch FP32 is matched to the nearest box of the same class (largest
difference over the box values, within 0.1), giving the share of boxes
matched, the median and 99th percentile of the box differences and the
largest score difference of the matched boxes. Times are the lowest median
of three rounds of ``--iters / 3`` calls, after ``--warmup`` calls; on the
GPU each call waits for the GPU to finish.

The accuracy on the whole test set (mAP, NDS) is measured with MMDeploy's
``tools/test.py``; see docs/en/user_guides/deploy.md.
"""
import argparse
import json
import os.path as osp
import platform
import statistics
import sys
import time
from copy import deepcopy

import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import pseudo_collate

TARGETS = ('ort-fp32', 'ort-fp16', 'trt-fp32', 'trt-fp16')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare PyTorch and MMDeploy backend models')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='folder written by tools/deployment/convert.py')
    parser.add_argument(
        '--targets',
        nargs='+',
        choices=TARGETS,
        help='converted models to compare (default: all in --work-dir)')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=50,
        help='samples of the test dataset to run and compare')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iters', type=int, default=150)
    parser.add_argument(
        '--no-amp',
        action='store_true',
        help='leave out PyTorch with automatic mixed precision (FP16)')
    parser.add_argument(
        '--cuda-graph',
        action='store_true',
        help='also time TensorRT with CUDA graphs (MMDeploy optimize-2026 '
        'branch; input shapes must stay the same, so only for static '
        'shapes)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override settings of the model config, e.g. '
        'test_dataloader.dataset.data_root=data/kitti/')
    parser.add_argument('--out', help='write the results to this JSON file')
    return parser.parse_args()


# ------------------------------------------------------------------ timing


def median_ms(fn, warmup, iters, sync, rounds=3):
    """The lowest of the medians of ``rounds`` rounds of ``iters // rounds``
    calls, which is less sensitive to other load and clock changes than one
    median."""
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    medians = []
    for _ in range(rounds):
        times = []
        for _ in range(max(1, iters // rounds)):
            t0 = time.perf_counter()
            fn()
            if sync:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        medians.append(statistics.median(times))
    return min(medians)


class Cycle:

    def __init__(self, items):
        self.items, self.i = items, 0

    def __call__(self):
        item = self.items[self.i % len(self.items)]
        self.i += 1
        return item


# ---------------------------------------------------------- detections


def summarize(sample):
    """Boxes (N, D), scores (N,) and labels (N,) as NumPy arrays."""
    p = sample.pred_instances_3d
    return dict(
        boxes=p.bboxes_3d.tensor.detach().float().cpu().numpy(),
        scores=p.scores_3d.detach().float().cpu().numpy(),
        labels=p.labels_3d.detach().cpu().numpy())


def match(ref, other, tol=0.1):
    """Match every reference box to the nearest unused box of the same label
    (largest absolute difference over the box values), in reference score
    order.

    Returns the box and score differences of the matches and the number of
    reference boxes.
    """
    used = np.zeros(len(other['boxes']), bool)
    box_d, score_d = [], []
    for i in np.argsort(-ref['scores']):
        cand = np.where((other['labels'] == ref['labels'][i]) & ~used)[0]
        if not len(cand):
            continue
        d = np.abs(other['boxes'][cand] - ref['boxes'][i]).max(1)
        if d.min() > tol:
            continue
        j = cand[d.argmin()]
        used[j] = True
        box_d.append(d.min())
        score_d.append(abs(other['scores'][j] - ref['scores'][i]))
    return box_d, score_d, len(ref['boxes'])


def compare_all(refs, others):
    box_d, score_d, n = [], [], 0
    for r, o in zip(refs, others):
        b, s, k = match(r, o)
        box_d += b
        score_d += s
        n += k
    if not n:
        return dict(matched=1.0, boxes=0)
    return dict(
        boxes=n,
        matched=round(len(box_d) / n, 4),
        median_box_diff=float(np.median(box_d)) if box_d else None,
        p99_box_diff=float(np.percentile(box_d, 99)) if box_d else None,
        max_score_diff=float(max(score_d)) if score_d else None)


def format_comparison(c):
    if not c or c.get('median_box_diff') is None:
        return '-'
    return (f'{100 * c["matched"]:.1f} % / {c["median_box_diff"]:.1e} / '
            f'{c["p99_box_diff"]:.1e} / {c["max_score_diff"]:.3f}')


COMPARISON_HEADER = ('vs PyTorch FP32: boxes matched / median, 99th pct box '
                     'diff / max score diff')


def pytorch_net(model):
    """The network MMDeploy exports, from the preprocessed inputs to the head
    outputs."""
    if hasattr(model, 'pts_bbox_head'):  # MVX detectors (CenterPoint)

        def run(inputs, samples):
            feats = model.extract_pts_feat(
                inputs['voxels'],
                points=inputs.get('points'),
                img_feats=None,
                batch_input_metas=[s.metainfo for s in samples])
            return model.pts_bbox_head(feats)

        return run
    return lambda inputs, samples: model._forward(inputs, samples)


def backend_net(backend):
    """The backend model alone, called as MMDeploy's backend model calls it."""
    wrapper = backend.wrapper

    def run(inputs, samples):
        if 'voxels' in inputs:
            v = inputs['voxels']
            return wrapper(
                dict(
                    voxels=v['voxels'],
                    num_points=v['num_points'],
                    coors=v['coors']))
        return wrapper(dict(input=inputs['imgs']))

    return run


# ------------------------------------------------------------ main logic


def found_targets(work_dir, wanted):
    out = []
    for t in wanted or TARGETS:
        d = osp.join(work_dir, t)
        f = osp.join(
            d, 'end2end.engine' if t.startswith('trt') else 'end2end.onnx')
        if osp.exists(f) and osp.exists(osp.join(d, 'deploy_cfg.py')):
            out.append((t, d, f))
        elif wanted:
            sys.exit(f'{t}: no converted model in {d}')
    return out


def environment(device):
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cpu=platform.processor() or platform.machine())
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    info['cpu'] = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass
    if device.startswith('cuda'):
        info['gpu'] = torch.cuda.get_device_name()
    for mod in ('mmdeploy', 'onnxruntime', 'tensorrt'):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def load_samples(model_cfg, num):
    """The first ``num`` samples of the test dataset after the test pipeline,
    each collated as a batch of one."""
    from mmdet3d.registry import DATASETS
    from mmdet3d.utils import register_all_modules
    register_all_modules()
    dataset = DATASETS.build(model_cfg.test_dataloader.dataset)
    num = min(num, len(dataset))
    return [pseudo_collate([dataset[i]]) for i in range(num)]


def main():
    args = parse_args()
    from mmdeploy.apis.utils import build_task_processor

    device = args.device
    on_gpu = device.startswith('cuda')
    if on_gpu:
        torch.backends.cudnn.benchmark = True
    targets = found_targets(args.work_dir, args.targets)
    if not targets:
        sys.exit(f'No converted models in {args.work_dir}; run '
                 'tools/deployment/convert.py first')
    model_cfg = Config.fromfile(args.config)
    if args.cfg_options:
        model_cfg.merge_from_dict(args.cfg_options)
    samples = load_samples(model_cfg, args.num_samples)
    rows = []

    def run_rows(name, model, run_net):
        try:
            with torch.no_grad():
                outs = [
                    summarize(model.test_step(deepcopy(s))[0]) for s in samples
                ]
                next_sample = Cycle(samples)
                ms = median_ms(
                    lambda: model.test_step(deepcopy(next_sample())),
                    args.warmup, args.iters, on_gpu)
                prep = model.data_preprocessor(deepcopy(samples[0]), False)
                inputs, metas = prep['inputs'], prep['data_samples']
                net = median_ms(lambda: run_net(inputs, metas), args.warmup,
                                args.iters, on_gpu)
        except Exception as e:  # noqa: BLE001
            # e.g. PyTorch AMP with naiveSyncBN, which only takes FP32
            print(f'{name}: failed ({e!r:.200}); skipped', flush=True)
            rows.append(dict(name=name, error=repr(e)[:200]))
            return
        rows.append(
            dict(
                name=name,
                network_ms=round(net, 3),
                model_ms=round(ms, 3),
                outputs=outs))
        print(
            f'{name:28s} network {net:8.3f} ms   model {ms:8.3f} ms',
            flush=True)

    # PyTorch
    first_cfg = Config.fromfile(osp.join(targets[0][1], 'deploy_cfg.py'))
    task = build_task_processor(model_cfg, first_cfg, device)
    model = task.build_pytorch_model(args.checkpoint).eval().to(device)
    run_rows('PyTorch FP32', model, pytorch_net(model))
    if on_gpu and not args.no_amp:

        def amp(fn):

            def wrapped(*a, **k):
                with torch.autocast('cuda', dtype=torch.float16):
                    return fn(*a, **k)

            return wrapped

        class AmpModel:

            def __init__(self, m):
                self.data_preprocessor = m.data_preprocessor
                self.test_step = amp(m.test_step)

        run_rows('PyTorch AMP (FP16)', AmpModel(model),
                 amp(pytorch_net(model)))
    model = None
    if on_gpu:
        torch.cuda.empty_cache()

    # backends
    for target, folder, model_file in targets:
        if target.startswith('trt') and not on_gpu:
            continue
        deploy_cfg = Config.fromfile(osp.join(folder, 'deploy_cfg.py'))
        variants = [(False, deploy_cfg)]
        if args.cuda_graph and on_gpu and target.startswith('trt'):
            cg = deepcopy(deploy_cfg)
            cg.backend_config['cuda_graph'] = True
            variants.append((True, cg))
        for graph, cfg in variants:
            task = build_task_processor(model_cfg, cfg, device)
            backend = task.build_backend_model([model_file])
            # MMDeploy leaves the backend model's data preprocessor on the
            # CPU; voxelization must run on the backend's device
            backend.data_preprocessor.to(device)
            run_rows(target + (' + CUDA graph' if graph else ''), backend,
                     backend_net(backend))
            backend = None
            if on_gpu:
                torch.cuda.empty_cache()

    # comparisons with PyTorch FP32
    ref = rows[0]['outputs']
    for row in rows:
        if 'outputs' in row:
            row['vs_pytorch'] = compare_all(ref, row.pop('outputs'))

    env = environment(device)
    print(f'\n{args.config}, device {device}, {len(samples)} samples')
    print(', '.join(f'{k} {v}' for k, v in env.items()))
    head = ['Model', 'Network ms', 'Model ms/sample', COMPARISON_HEADER]
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '|'.join('---' for _ in head) + '|')
    for r in rows:
        if 'error' in r:
            print(f'| {r["name"]} | failed | failed | - |')
            continue
        print(f'| {r["name"]} | {r["network_ms"]:.2f} | '
              f'{r["model_ms"]:.2f} | {format_comparison(r["vs_pytorch"])} |')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(
                dict(
                    config=args.config,
                    device=device,
                    samples=len(samples),
                    environment=env,
                    rows=rows),
                f,
                indent=1)


if __name__ == '__main__':
    main()
