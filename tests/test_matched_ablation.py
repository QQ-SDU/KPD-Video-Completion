"""Fast CPU tests for Reviewer-2 matched supervision protocol."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'ours_v7'))
sys.path.insert(0, str(ROOT / 'experiments' / 'common_ablation'))
from detail_refiner_v41 import DetailResidualCNN
from fair_paired_supervision import (validate_folds, make_paired_schedule,
                                     build_matched_patch, train_matched_branch,
                                     schedule_sha256)


def make_fixture():
    H, W, T = 16, 16, 5
    rng = np.random.default_rng(111)
    obs = rng.random((H, W, T))
    train_mask = np.ones_like(obs, dtype=bool)
    direct = np.full_like(obs, 0.4)
    states = []
    for f in range(2):
        target2 = np.zeros((H,W), dtype=bool)
        target2[:, f::2] = True
        tm = np.repeat(target2[:, :, None], T, axis=2)
        cm = train_mask & (~tm)
        cf_base = np.full_like(obs, 0.35 + f*0.02)
        cf_rvis = np.where(cm, obs-cf_base, 0.0)
        cf_targ = np.where(tm, obs-cf_base, 0.0)
        states.append(SimpleNamespace(backbone=cf_base, context_mask=cm,
                                      target_mask=tm, residual_context=cf_rvis,
                                      target_residual=cf_targ))
    return states, direct, obs, train_mask


def test_schedule_and_target_consistency():
    states,direct,obs,tm=make_fixture()
    validate_folds(states,tm)
    sch = make_paired_schedule(states,steps=3,batch_size=2,patch_t=4,
                               patch_h=8,patch_w=8,seed=7)
    sch2 = make_paired_schedule(states,steps=3,batch_size=2,patch_t=4,
                                patch_h=8,patch_w=8,seed=7)
    assert np.array_equal(sch,sch2)
    assert schedule_sha256(sch)==schedule_sha256(sch2)
    for f,t0,h0,w0 in sch.reshape(-1,4):
        d,td,md = build_matched_patch(states[f], direct, obs,branch='DIRECT',
                                      t0=t0,h0=h0,w0=w0,patch_t=4,patch_h=8,patch_w=8)
        c,tc,mc = build_matched_patch(states[f], direct, obs,branch='CROSSFIT',
                                      t0=t0,h0=h0,w0=w0,patch_t=4,patch_h=8,patch_w=8)
        assert np.array_equal(md,mc)
        assert np.array_equal(d[2],c[2])
        assert np.all(d[1][md[0]]==0) and np.all(c[1][mc[0]]==0)
        assert np.any(td[md]!=tc[mc])


def test_training_is_identical_when_backbones_are_identical():
    states,direct,obs,tm=make_fixture()
    for s in states:
        s.backbone = direct.copy()
        s.residual_context = np.where(s.context_mask,obs-direct,0.0)
        s.target_residual = np.where(s.target_mask,obs-direct,0.0)
    sch=make_paired_schedule(states,steps=2,batch_size=1,patch_t=3,
                             patch_h=7,patch_w=7,seed=19)
    torch.manual_seed(123)
    m1=DetailResidualCNN(hidden=2)
    m2=copy.deepcopy(m1)
    h1=train_matched_branch(m1,states,direct,obs,tm,sch,torch.device('cpu'),
                             branch='DIRECT',patch_t=3,patch_h=7,patch_w=7,
                             amp=False,print_every=1000)
    h2=train_matched_branch(m2,states,direct,obs,tm,sch,torch.device('cpu'),
                             branch='CROSSFIT',patch_t=3,patch_h=7,patch_w=7,
                             amp=False,print_every=1000)
    assert [r['n_targets'] for r in h1]==[r['n_targets'] for r in h2]
    assert [r['loss'] for r in h1]==[r['loss'] for r in h2]
    assert all(torch.equal(m1.state_dict()[k],m2.state_dict()[k]) for k in m1.state_dict())


def test_leakage_guard():
    states,direct,obs,tm=make_fixture()
    tm[0,0,0]=False
    try:
        validate_folds(states,tm)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid train mask not rejected')
