#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Matched Direct-vs-CrossFit KPD residual-supervision experiment.

This is a deliberately *paired* comparison. Both arms use the SAME:
- observed training tubes and strict-validation split;
- fold identities, pseudo-missing targets and visible-context masks;
- ordered (fold, t0, h0, w0) patch schedule;
- identical initial 3-D CNN weights, architecture and optimizer hyperparameters;
- loss, normalization, number of optimizer steps and final inference KPD.

Only the structural predictor differs:
- DIRECT: full-training KPD, which HAS fitted the target tubes;
- CROSSFIT: per-fold KPD, which has NOT fitted the target tubes.

Hence both the CNN features and target residual *values* differ as a consequence
of the intended treatment. Target locations, sampling and learning code do not.
This is not a comparison of 3-D CNN against 2-D CNN.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ablation_refiner import _assemble_input, _check_mode, _sample_patch_start


def validate_folds(states, train_mask):
    """Check partition, tube-wise masks, and disjoint context/targets."""
    if not states:
        raise ValueError("No cross-fit fold states")
    train_mask = np.asarray(train_mask, dtype=bool)
    if train_mask.ndim != 3 or not np.all(train_mask == train_mask[:, :, :1]):
        raise ValueError("Expected a tube-wise H,W,T training mask")
    assigned = np.zeros_like(train_mask, dtype=np.uint8)
    for s in states:
        cm = np.asarray(s.context_mask, dtype=bool)
        tm = np.asarray(s.target_mask, dtype=bool)
        if cm.shape != train_mask.shape or tm.shape != train_mask.shape:
            raise ValueError("Fold mask has an invalid shape")
        if not np.all(cm == cm[:, :, :1]) or not np.all(tm == tm[:, :, :1]):
            raise ValueError("Fold masks must be tube-wise")
        if np.any(cm & tm) or not np.array_equal(cm | tm, train_mask):
            raise ValueError("Context and pseudo-target masks must partition train_mask")
        if not tm.any():
            raise ValueError("Empty target fold")
        assigned += tm.astype(np.uint8)
    if not np.array_equal(assigned, train_mask.astype(np.uint8)):
        raise ValueError("Target folds must partition training tubes exactly once")


def make_paired_schedule(states, *, steps, batch_size, patch_t, patch_h, patch_w,
                         seed, min_target_voxels=None):
    """Return integer array [steps, batch, (fold_index, t0, h0, w0)]."""
    if not states:
        raise ValueError("Missing fold states")
    H, W, T = states[0].backbone.shape
    pt, ph, pw = min(patch_t, T), min(patch_h, H), min(patch_w, W)
    threshold = max(8, pt * 2) if min_target_voxels is None else int(min_target_voxels)
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    rng = np.random.default_rng(int(seed))
    schedule = np.empty((int(steps), int(batch_size), 4), dtype=np.int32)
    for step in range(int(steps)):
        for n in range(int(batch_size)):
            for _ in range(1000):
                f = int(rng.integers(0, len(states)))
                t0 = _sample_patch_start(T, pt, rng)
                h0 = _sample_patch_start(H, ph, rng)
                w0 = _sample_patch_start(W, pw, rng)
                tm = states[f].target_mask[h0:h0+ph, w0:w0+pw, t0:t0+pt]
                if int(tm.sum()) >= threshold:
                    schedule[step, n] = (f, t0, h0, w0)
                    break
            else:
                raise RuntimeError(
                    "Unable to find patches with enough shared target voxels. "
                    "Reduce the patch size or min_target_voxels, or increase sampling."
                )
    return schedule


def schedule_sha256(schedule):
    return hashlib.sha256(np.ascontiguousarray(schedule, dtype=np.int32).tobytes()).hexdigest()


def build_matched_patch(state, direct_backbone, observed_train, *,
                        branch, t0, h0, w0, patch_t, patch_h, patch_w):
    """Produce 3-channel base/context input, target residual and shared target mask.

    Input values at pseudo-targets are removed from the visible-residual channel
    for BOTH branches. The Direct backbone itself has seen these targets; this
    is exactly the intended distinction being evaluated.
    """
    if branch not in ("DIRECT", "CROSSFIT"):
        raise ValueError("branch must be DIRECT or CROSSFIT")
    H, W, T = state.backbone.shape
    pt, ph, pw = min(patch_t, T), min(patch_h, H), min(patch_w, W)
    sl = np.s_[h0:h0+ph, w0:w0+pw, t0:t0+pt]
    visible = state.context_mask[sl]
    target_mask = state.target_mask[sl]
    if np.any(visible & target_mask):
        raise AssertionError("Pseudo-targets leaked into visible-context mask")

    if branch == "CROSSFIT":
        backbone = state.backbone[sl]
        rvis = state.residual_context[sl]
        target = state.target_residual[sl]
    else:
        backbone = direct_backbone[sl]
        values = observed_train[sl]
        rvis = np.where(visible, values - backbone, 0.0)
        target = np.where(target_mask, values - backbone, 0.0)

    x3 = np.stack([
        np.transpose(backbone.astype(np.float32), (2, 0, 1)),
        np.transpose(rvis.astype(np.float32), (2, 0, 1)),
        np.transpose(visible.astype(np.float32), (2, 0, 1)),
    ], axis=0)
    yt = np.transpose(target.astype(np.float32), (2, 0, 1))[None]
    mt = np.transpose(target_mask.astype(bool), (2, 0, 1))[None]
    assert np.all(x3[1][mt[0]] == 0.0), "Pseudo-target residual leaked into CNN inputs"
    assert np.all(x3[2][mt[0]] == 0.0), "Pseudo-target mask leaked into CNN inputs"
    return x3, yt, mt


def train_matched_branch(model, states, direct_backbone, observed_train, train_mask,
                         schedule, device, *, branch, input_mode="FULL", patch_t=16,
                         patch_h=48, patch_w=48, lr=1e-3, detail_weight=2.0,
                         amp=True, print_every=200, smooth_l1_beta=0.02,
                         magnitude_scale=0.05, magnitude_cap=3.0,
                         residual_penalty=1e-4):
    """Same optimizer and training loop for both arms. No true-missing GT input."""
    mode = _check_mode(input_mode)
    train_mask = np.asarray(train_mask, dtype=bool)
    observed_train = np.asarray(observed_train, dtype=np.float64)
    direct_backbone = np.asarray(direct_backbone, dtype=np.float64)
    validate_folds(states, train_mask)
    if observed_train.shape != train_mask.shape or direct_backbone.shape != train_mask.shape:
        raise ValueError("Invalid observed_train/direct_backbone shape")
    if np.any(observed_train[~train_mask] != 0):
        raise ValueError("observed_train must be zero outside train_mask, including strict validation")
    if schedule.ndim != 3 or schedule.shape[2] != 4:
        raise ValueError("Schedule must have shape (steps,batch,4)")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    use_amp = bool(amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        autocast_fn = lambda: torch.autocast(device_type="cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=use_amp)

    history = []
    model.train()
    for step_idx, batch_def in enumerate(schedule, start=1):
        ins, outs, masks = [], [], []
        for f, t0, h0, w0 in batch_def:
            if f < 0 or f >= len(states):
                raise ValueError("Invalid fold index in schedule")
            x3, y, m = build_matched_patch(
                states[int(f)], direct_backbone, observed_train,
                branch=branch, t0=int(t0), h0=int(h0), w0=int(w0),
                patch_t=patch_t, patch_h=patch_h, patch_w=patch_w,
            )
            ins.append(x3); outs.append(y); masks.append(m)

        x3 = torch.from_numpy(np.stack(ins)).to(device)
        target = torch.from_numpy(np.stack(outs)).to(device)
        tmask = torch.from_numpy(np.stack(masks)).to(device).bool()
        base, rvis, mask = x3[:, 0:1], x3[:, 1:2], x3[:, 2:3]
        x = _assemble_input(base, rvis, mask, mode)
        if not bool(tmask.any()):
            raise RuntimeError("Empty shared targets in scheduled batch")

        optimizer.zero_grad(set_to_none=True)
        with autocast_fn():
            pred = model(x)
            pr, tg = pred[tmask], target[tmask]
            weight = 1.0 + detail_weight * torch.clamp(
                torch.abs(tg) / magnitude_scale, min=0.0, max=magnitude_cap
            )
            point_loss = F.smooth_l1_loss(pr, tg, reduction="none", beta=smooth_l1_beta)
            target_loss = (weight * point_loss).mean()
            magnitude_loss = pred.pow(2).mean()
            loss = target_loss + residual_penalty * magnitude_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(optimizer)
        scaler.update()

        row = {
            "step": step_idx,
            "loss": float(loss.detach().cpu()),
            "target_loss": float(target_loss.detach().cpu()),
            "magnitude_loss": float(magnitude_loss.detach().cpu()),
            "n_targets": int(tmask.sum().item()),
        }
        history.append(row)
        if step_idx == 1 or step_idx % max(1, print_every) == 0 or step_idx == len(schedule):
            print(f"[{branch}/{mode} {step_idx:04d}/{len(schedule)}] loss={row['loss']:.6f} "
                  f"targets={row['n_targets']}")
    return history


def save_schedule(schedule, out_path):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(schedule, dtype=np.int32), allow_pickle=False)
    return schedule_sha256(schedule)
