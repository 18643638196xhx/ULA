"""GPU 批处理版的点云配准（与 pointcloud_registration.estimate_pointcloud_motion 等价）。

做法：把 config.yaw_starts_rad 的所有初始朝向放在 batch 维度上，一次在 GPU 上
并行跑完全部 trimmed point-to-point ICP 迭代，避免 5 次串行。
默认不启用；由 ULA_GPU_ICP=1 打开，失败时调用方回退 CPU 实现。
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .pointcloud_registration import RegistrationConfig, _cloud


def _torch():
    import torch  # 延迟导入，避免无用依赖
    return torch


def estimate_pointcloud_motion_gpu(reference_points, observed_points,
                                   config: RegistrationConfig = RegistrationConfig()):
    """返回 (motion 4x4 或 None, audit)；语义与 CPU 版一致。"""
    torch = _torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = _cloud(reference_points, config)
    obs = _cloud(observed_points, config)
    if len(ref) < config.min_points or len(obs) < config.min_points:
        return None, {"method": "gpu_batched_trimmed_icp", "accepted": False,
                      "failure_reason": "too_few_points", "attempts": []}

    K = len(config.yaw_starts_rad)
    starts = torch.tensor(config.yaw_starts_rad, dtype=torch.float32, device=dev)
    cs, sn = torch.cos(starts), torch.sin(starts)
    R = torch.zeros(K, 3, 3, device=dev)
    R[:, 0, 0] = cs; R[:, 0, 1] = -sn
    R[:, 1, 0] = sn; R[:, 1, 1] = cs; R[:, 2, 2] = 1.0

    Rf = torch.tensor(ref, dtype=torch.float32, device=dev)
    Of = torch.tensor(obs, dtype=torch.float32, device=dev)
    rm = torch.tensor(ref.mean(0), dtype=torch.float32, device=dev)
    om = torch.tensor(obs.mean(0), dtype=torch.float32, device=dev)
    t = om[None, :] - torch.einsum("kij,j->ki", R, rm)   # ref -> obs

    eyeK = torch.eye(3, device=dev).repeat(K, 1, 1)
    converged = torch.zeros(K, dtype=torch.bool, device=dev)

    for _ in range(config.iterations):
        Oc = Of[None, :, :] - t[:, None, :]
        P = torch.einsum("kji,knj->kni", R, Oc)          # obs -> ref 系
        D = torch.cdist(P, Rf)
        d, idx = D.min(-1)
        thr = torch.clamp(torch.quantile(d, 0.8, dim=1), max=config.correspondence_m)
        w = (d <= thr[:, None] + 1e-12).float()[:, :, None]
        n = w.sum(1).clamp(min=1.0)
        Q = Rf[idx]
        cq = (Q * w).sum(1) / n
        co = (Of * w).sum(1) / n
        H = torch.bmm(((Q - cq[:, None, :]) * w).transpose(1, 2), (Of - co[:, None, :]))
        U, S, Vt = torch.linalg.svd(H)
        det = torch.det(torch.bmm(Vt.transpose(1, 2), U.transpose(1, 2)))
        Dm = eyeK.clone(); Dm[:, 2, 2] = det
        R = torch.bmm(torch.bmm(Vt.transpose(1, 2), Dm), U.transpose(1, 2))
        t = co - torch.einsum("kij,kj->ki", R, cq)

    # 评价：把 ref 变到 obs 系
    Qw = torch.einsum("kij,nj->kni", R, Rf) + t[:, None, :]
    dist = torch.cdist(Qw, Of).min(-1)[0]            # (K,N)
    rmse_k = torch.sqrt((dist ** 2).mean(1))
    obs_overlap = (dist <= config.inlier_m).float().mean(1)

    # 反向一致性
    Oc = Of[None, :, :] - t[:, None, :]
    P = torch.einsum("kji,knj->kni", R, Oc)
    rev = torch.cdist(P, Rf).min(-1)[0]
    ref_overlap = (rev <= config.inlier_m).float().mean(1)

    tilt = torch.rad2deg(torch.arccos(torch.clamp(R[:, 2, 2], -1.0, 1.0)))
    ok = ((rmse_k <= config.max_rmse_m)
          & (obs_overlap >= config.min_observation_overlap)
          & (ref_overlap >= config.min_reference_overlap)
          & (tilt <= config.max_tilt_deg))

    rmse_np = rmse_k.detach().cpu().numpy()
    ov_np = obs_overlap.detach().cpu().numpy()
    rv_np = ref_overlap.detach().cpu().numpy()
    tilt_np = tilt.detach().cpu().numpy()
    ok_np = ok.detach().cpu().numpy()

    attempts = []
    for i, yaw in enumerate(config.yaw_starts_rad):
        attempts.append(dict(yaw_start_rad=float(yaw), iterations=config.iterations,
                             trimmed_rmse_m=float(rmse_np[i]),
                             observation_overlap=float(ov_np[i]),
                             reference_overlap=float(rv_np[i]),
                             inferred_tilt_deg=float(tilt_np[i]),
                             accepted=bool(ok_np[i]), failure=None))
    audit = dict(method="gpu_batched_trimmed_point_to_point_icp", config=asdict(config),
                 reference_points=len(ref), observed_points=len(obs),
                 uses_prepared_object_model=False, uses_simulator_truth=False,
                 reference_source="same_episode_pregrasp_segmented_rgbd",
                 semantic_6d_pose=False, symmetry_ambiguity_resolved=False,
                 attempts=attempts, accepted=bool(ok_np.any()), selected_attempt=None)
    if not audit["accepted"]:
        audit["failure_reason"] = "no_registration_passed_quality_gate"
        return None, audit

    scores = rmse_np + 0.005 * (1.0 - ov_np)
    scores = np.where(ok_np, scores, np.inf)
    k = int(np.argmin(scores))
    motion = np.eye(4)
    motion[:3, :3] = R[k].detach().cpu().numpy().astype(np.float64)
    motion[:3, 3] = t[k].detach().cpu().numpy().astype(np.float64)
    audit.update(selected_attempt=k, observed_rigid_motion=motion.tolist())
    return motion, audit
