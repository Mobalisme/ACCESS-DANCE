"""Paired synthetic sequences and a common RGB/2D/3D input format."""
import math

import numpy as np
import torch

from hpm_model import EDGES, J, LABELS


FRAMES = 12


def pixel_grid():
    x = torch.linspace(-1.9, 1.9, 17)
    y = torch.linspace(-1.45, .45, 12)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1).reshape(-1, 2)


def synthetic_sequences(count, seed, split, stress=False):
    """Generate true articulated XYZ, projected RGB stick figures and corrupted pose priors."""
    rng = np.random.default_rng(seed)
    pixels = pixel_grid().numpy()
    rows = []
    for i in range(count):
        label = i % len(LABELS)
        time = np.linspace(0, 1, FRAMES)
        phase = 2 * np.pi * (rng.uniform(.80, 1.2) * time + rng.uniform(-.07, .07))
        amplitude = rng.uniform(.7, 1.2)
        # Angles depend on the class, but individual limb lengths stay constant in each sequence.
        a = np.repeat(np.array([[.75, .0], [-.75, .0]]), FRAMES, axis=0).reshape(2, FRAMES, 2).transpose(1, 0, 2)
        f = a.copy()
        f[..., 1] = .55
        pulse = (1 - np.cos(phase)) * .5 * amplitude
        yaw = np.zeros(FRAMES)
        roll = yaw.copy()
        if label == 0:
            a[:, 0, 1] += 1.30*pulse
            f[:, 0, 1] += .95*pulse
        elif label == 1:
            a[:, 0, 0] -= 1.2*pulse
            f[:, 0, 0] -= 2.0*pulse
            f[:, 1, 0] += 1.9*pulse
        elif label == 2:
            a[:, 0, 0] = .65 + amplitude*.96*np.sin(phase)
            a[:, 0, 1] = .55 + amplitude*.72*np.cos(phase)
            f[:, 0] = a[:, 0] + [.25, .20]
        elif label == 3:
            a[:, 0, 0] += .60*amplitude*np.sin(phase)
            f[:, 0, 0] += .75*amplitude*np.sin(phase - .9)
            f[:, 0, 1] += .31*np.sin(phase - .9)
        elif label == 4:
            yaw = .94 * amplitude * np.sin(phase)
        else:
            roll = .42 * amplitude * np.sin(phase)
        def arm_vector(angles):
            beta, alpha = angles[...,0], angles[...,1]
            return np.stack((np.sin(beta)*np.cos(alpha), -np.cos(beta)*np.cos(alpha), np.sin(alpha)), -1)
        truth = np.zeros((FRAMES, J, 3))
        truth[:, 0:2, 0] = [.5, -.5]
        truth[:, 2:4] = truth[:, 0:2] + arm_vector(a)*rng.uniform(.58,.76,(1,2,1))
        truth[:, 4:6] = truth[:, 2:4] + arm_vector(f)*rng.uniform(.48,.67,(1,2,1))
        truth[:, 6:8] = [[.38,-.93,0],[-.38,-.93,0]]
        truth[:, :6, [0,2]] = np.einsum("tij,tjk->tik", truth[:, :6, [0,2]],
                                         np.stack((np.cos(yaw),np.sin(yaw),-np.sin(yaw),np.cos(yaw)), -1).reshape(-1,2,2))
        for angle, axes in [(roll, [0,1]), (np.full(FRAMES,rng.uniform(-.48,.48)),[0,2])]:
            mat = np.stack((np.cos(angle),np.sin(angle),-np.sin(angle),np.cos(angle)), -1).reshape(-1,2,2)
            truth[...,axes] = np.einsum("tij,tjk->tik", truth[...,axes], mat)
        if rng.random() < .5:
            truth = truth[:, [1,0,3,2,5,4,7,6]]
            truth[...,0] *= -1
        uv = truth[..., :2] * (4.5 / (4.5 + truth[..., 2:3]))
        uv += rng.normal(0, .019, uv.shape)
        rgb = np.tile(rng.uniform(.13,.40,(1,1,3)), (FRAMES,len(pixels),1))
        color = rng.uniform(.56, .95, (1,1,3))
        for a0, a1 in EDGES:
            start, end = uv[:, a0, None], uv[:,a1,None]
            diff = pixels[None] - start
            arm = end-start
            fraction = ((diff*arm).sum(-1) / np.maximum((arm*arm).sum(-1), .001)).clip(0,1)
            distance = ((diff - fraction[...,None]*arm)**2).sum(-1)
            strength = np.exp(-distance/(2*.095**2))
            rgb += strength[...,None]*(color-rgb)
        rgb += rng.normal(0, .013, rgb.shape)
        pose = truth + rng.normal(0, [.045,.045,.15], truth.shape)
        confidence = rng.uniform(.72, .99,(FRAMES,J))
        start, wrist = rng.integers(1,FRAMES-3), rng.integers(4,6)
        stop = start + (5 if stress else 2)
        confidence[start:stop,wrist] *= rng.uniform(.18,.66)
        pose[start:stop,wrist,2] += rng.normal(0, .32)
        if stress:
            pose[start:stop,wrist,2] *= -1
        flip = np.zeros((FRAMES,J),bool)
        flip[start:stop,wrist] = stress
        rows.append({"pose":pose,"uv":uv,"confidence":confidence,"pixels":np.tile(pixels,(FRAMES,1,1)),
                     "rgb":rgb.clip(0,1),"target":truth,"label":label,"stress_mask":flip})
    if split not in ("train","test","stress"):
        raise ValueError(f"Unknown split {split}")
    return {key:torch.as_tensor(np.stack([r[key] for r in rows]),
                                dtype=torch.long if key == "label" else torch.bool if key == "stress_mask" else torch.float32)
            for key in rows[0]}
