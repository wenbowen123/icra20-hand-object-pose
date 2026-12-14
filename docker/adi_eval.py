#!/usr/bin/env python
"""ADI error (Hinterstoisser et al.) of predicted vs ground-truth object poses,
as in scripts/eval_all.py, without open3d/scipy (numpy only).

usage: adi_eval.py <meshes_dir> <results.tsv>
results.tsv lines: <object> <pred_model2scene.txt or -> <gt ob_in_cam.txt>
Prints per-sample error and per-object recall at 5 mm (paper metric)."""
import sys
import numpy as np


def read_ply_xyz(path):
    with open(path, 'rb') as f:
        fmt, n, props = None, 0, []
        in_vertex = False
        while True:
            line = f.readline().decode('ascii', 'ignore').strip()
            if line.startswith('format'):
                fmt = line.split()[1]
            elif line.startswith('element'):
                in_vertex = line.split()[1] == 'vertex'
                if in_vertex:
                    n = int(line.split()[2])
            elif line.startswith('property') and in_vertex:
                t, name = line.split()[1], line.split()[2]
                props.append((str(name), str(t)))
            elif line == 'end_header':
                break
        tmap = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'uchar': 'u1',
                'uint8': 'u1', 'int': '<i4', 'uint': '<u4', 'short': '<i2', 'ushort': '<u2'}
        if fmt == 'ascii':
            data = np.loadtxt(f, max_rows=n, usecols=(0, 1, 2)) if False else \
                np.array([[float(v) for v in f.readline().split()[:3]] for _ in range(n)])
            return data
        dt = np.dtype([(nm, tmap[t]) for nm, t in props])
        arr = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        return np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float64)


def voxel_down(pts, v):
    keys = np.floor(pts / v).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = np.zeros((inv.max() + 1, 3))
    np.add.at(out, inv, pts)
    cnt = np.bincount(inv).astype(np.float64)
    return out / cnt[:, None]


def adi(pred, gt, pts):
    pe = pts.dot(pred[:3, :3].T) + pred[:3, 3]
    pg = pts.dot(gt[:3, :3].T) + gt[:3, 3]
    d = np.empty(len(pg))
    for i in range(0, len(pg), 512):
        blk = pg[i:i + 512]
        d2 = (blk ** 2).sum(1)[:, None] - 2 * blk.dot(pe.T) + (pe ** 2).sum(1)[None, :]
        d[i:i + 512] = np.sqrt(np.maximum(d2.min(1), 0))
    return d.mean()


def main():
    mdir, res = sys.argv[1], sys.argv[2]
    models, errs = {}, {}
    for line in open(res):
        if not line.strip():
            continue
        ob, pred_f, gt_f = line.split()
        if ob not in models:
            models[ob] = voxel_down(read_ply_xyz('%s/%s.ply' % (mdir, ob)), 0.001)
            print('model %s pts: %d' % (ob, len(models[ob])))
        gt = np.loadtxt(gt_f)
        pred = np.loadtxt(pred_f) if pred_f != '-' else np.eye(4)
        e = adi(pred, gt, models[ob])
        errs.setdefault(ob, []).append(e)
        print('[eval] object=%s pred=%s ADI=%.2f mm %s' % (ob, pred_f, e * 1000, 'OK' if e < 0.005 else 'MISS'))
    tot, ok = 0, 0
    for ob, es in sorted(errs.items()):
        es = np.array(es)
        print('[eval] object=%s total=%d recall@5mm=%.3f mean_ADI=%.2f mm' % (ob, len(es), (es < 0.005).mean(), es.mean() * 1000))
        tot += len(es)
        ok += (es < 0.005).sum()
    print('[eval] ALL total=%d recall@5mm=%.3f' % (tot, float(ok) / max(tot, 1)))


if __name__ == '__main__':
    main()
