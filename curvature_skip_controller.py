# curvature_skip_controller.py
# ============================================================
# Curvature-aware step skipping / gradient rescaling controller.
#
# Decision-only: reads Hessian eigenbases from HessianEnergyTrackerSwAV,
# does NOT compute Hessian itself.
#
# Active call sites from main:
#   skip_controller.start_task(task, tracker)
#   skip_controller.start_epoch(task, epoch, tracker, total_steps)
#   skip_controller.should_skip(task, epoch, step, model, use_rescale)
#   CurvatureSkipController.apply_rescale_plan(model, rescale_plan)
#   skip_controller.end_epoch()
# ============================================================

import json
import math
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch


def _split_named_params(model) -> Dict[str, List[torch.nn.Parameter]]:
    """Split model params into theta (backbone) and C (prototypes)."""
    theta, C = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "prototypes" in name:
            C.append(p)
        else:
            theta.append(p)
    return {"theta": theta, "C": C}


def _flatten_params_cpu(params: List[torch.nn.Parameter]) -> torch.Tensor:
    vecs = []
    for p in params:
        vecs.append(p.detach().cpu().reshape(-1))
    return torch.cat(vecs, dim=0) if len(vecs) > 0 else torch.empty(0)


class CurvatureSkipController:
    """Decision-only curvature skip controller.

    Two independent switches per block (theta, C):
      - tau_curr: threshold for coverage on previous-epoch Hessian basis (current task).
      - tau_prev: threshold for coverage on previous-task optimal Hessian basis.

    tau == -1 disables that rule.

    Modes:
      - skip_mode="hessian": compute coverage from tracker-provided bases.
      - skip_mode="random": replay skip counts from a previous run's skip_steps.jsonl.

    Rescale semantics (use_rescale argument to should_skip):
      0: skip if ratio >= tau (binary).
      1: damp top-m eig-coordinates until ratio hits tau.
      2: same as 1, then scale whole block gradient to preserve ||delta||.
    """

    def __init__(
        self,
        *,
        skip_mode: str = "hessian",
        tau_curr_c: float = -1.0,
        tau_prev_c: float = -1.0,
        tau_curr_theta: float = -1.0,
        tau_prev_theta: float = -1.0,
        topk_theta: Optional[int] = None,
        topk_C: Optional[int] = None,
        m_anchor_theta: int = -1,
        m_anchor_C: int = -1,
        m_optimal_theta: int = -1,
        m_optimal_C: int = -1,
        use_theta: bool = True,
        use_C: bool = True,
        replay_skip_log: Optional[str] = None,
        random_seed: int = 0,
        device: Optional[torch.device] = None,
    ):
        assert skip_mode in ("hessian", "random")
        self.topk_theta = topk_theta
        self.topk_C = topk_C
        self.skip_mode = skip_mode
        self.tau_curr_c = float(tau_curr_c)
        self.tau_prev_c = float(tau_prev_c)
        self.tau_curr_theta = float(tau_curr_theta)
        self.tau_prev_theta = float(tau_prev_theta)
        self.device = device
        self.use_theta = bool(use_theta)
        self.use_C = bool(use_C)
        self.m_anchor_theta = int(m_anchor_theta)
        self.m_anchor_C = int(m_anchor_C)
        self.m_optimal_theta = int(m_optimal_theta)
        self.m_optimal_C = int(m_optimal_C)

        self.replay_skip_log = replay_skip_log
        self.random_seed = int(random_seed)

        self._tracker = None
        self._task: Optional[int] = None
        self._epoch: Optional[int] = None
        self._enabled: bool = False

        self._replay_counts: Dict[Tuple[int, int], int] = {}
        self._random_skip_steps: Set[int] = set()

        if self.skip_mode == "random":
            if not self.replay_skip_log:
                raise ValueError("skip_mode='random' requires replay_skip_log path.")
            self._replay_counts = self._load_replay_counts(self.replay_skip_log)

    # -------------------------
    # Lifecycle hooks
    # -------------------------
    def start_task(self, *, task: int, tracker) -> None:
        self._task = int(task)
        self._tracker = tracker

    def start_epoch(self, *, task: int, epoch: int, tracker, total_steps: int) -> None:
        self._task = int(task)
        self._epoch = int(epoch)
        self._tracker = tracker
        self._enabled = True

        self._random_skip_steps = set()
        if self.skip_mode == "random":
            key = (self._task, self._epoch)
            k = int(self._replay_counts.get(key, 0))
            k = max(0, min(k, int(total_steps)))
            rng = np.random.RandomState(self.random_seed + 100000 * self._task + self._epoch)
            if k > 0:
                self._random_skip_steps = set(
                    rng.choice(int(total_steps), size=k, replace=False).tolist()
                )

        self._epoch_skip_count = 0
        self._epoch_total_steps = int(total_steps)
        self._epoch_skip_block_count = {"theta": 0, "C": 0}

    def end_epoch(self) -> None:
        if self._tracker is not None and self._task is not None and self._epoch is not None:
            payload = {
                "skip_mode": self.skip_mode,
                "tau_curr_c": self.tau_curr_c,
                "tau_prev_c": self.tau_prev_c,
                "tau_curr_theta": self.tau_curr_theta,
                "tau_prev_theta": self.tau_prev_theta,
                "skip_count": int(getattr(self, "_epoch_skip_count", 0)),
                "skip_block_count": {
                    b: int(getattr(self, "_epoch_skip_block_count", {}).get(b, 0))
                    for b in ("theta", "C")
                },
                "total_steps": int(getattr(self, "_epoch_total_steps", 0)),
            }
            if hasattr(self._tracker, "log_skip_epoch_summary"):
                self._tracker.log_skip_epoch_summary(
                    task=self._task, epoch=self._epoch, payload=payload
                )

    # -------------------------
    # Core decision
    # -------------------------
    def should_skip(
        self,
        *,
        task: int,
        epoch: int,
        step: int,
        model,
        use_rescale: int = 0,
    ) -> Tuple[set, Dict[str, Any], Dict[str, Any]]:
        """Block-wise skip / rescale controller.

        Call AFTER loss.backward(), BEFORE optimizer.step().

        Returns:
            skip_blocks: set[str] subset of {"theta", "C"}
            stats: dict of diagnostics
            rescale_plan: dict for apply_rescale_plan (empty if use_rescale==0)
        """
        assert use_rescale in (0, 1, 2)
        device = self.device
        t, e, s = int(task), int(epoch), int(step)

        stats: Dict[str, Any] = {
            "task": t, "epoch": e, "step": s,
            "skip_mode": self.skip_mode,
            "reasons": [],
            "use_rescale": int(use_rescale),
        }

        skip_blocks: set = set()
        rescale_plan: Dict[str, Any] = {}

        # --- Random baseline ---
        if self.skip_mode == "random":
            if s in self._random_skip_steps:
                skip_blocks = {"theta", "C"}
                stats["reasons"].append("random")
            stats["skip_blocks"] = sorted(skip_blocks)
            stats["skipped"] = bool(skip_blocks)
            return skip_blocks, stats, rescale_plan

        # --- Hessian-based ---
        if self._tracker is None:
            stats["skip_blocks"] = []
            stats["skipped"] = False
            return set(), stats, rescale_plan

        split = _split_named_params(model)

        def _maybe_build_rescale_step(
            *, U: torch.Tensor, delta: torch.Tensor,
            m: int, tau: float, basis_name: str, block: str,
        ) -> Optional[Dict[str, Any]]:
            """Compute coverage ratio and optionally build a rescale step."""
            proj = U.T @ delta
            energy = proj.pow(2)
            denom = energy.sum() + 1e-12
            m_eff = min(int(m), int(energy.numel()))
            if m_eff <= 0:
                return None
            num = energy[:m_eff].sum()
            ratio = float((num / denom).item())

            stats[f"{block}/{basis_name}_ratio"] = ratio
            stats[f"{block}/{basis_name}_tau"] = float(tau)
            stats[f"{block}/{basis_name}_m"] = int(m)

            if ratio < tau:
                return None

            if use_rescale == 0:
                stats["reasons"].append(f"{block}_{basis_name}")
                return {"trigger_only": True, "ratio": ratio, "tau": float(tau), "m": int(m_eff)}

            # Compute damping factor gamma so that ratio' == tau
            A = float(energy[:m_eff].sum().item())
            B = float((energy.sum() - energy[:m_eff].sum()).item())
            if A <= 0.0:
                return None

            if tau >= 1.0:
                gamma = 1.0
            else:
                gamma_sq = (tau * max(B, 0.0)) / ((1.0 - tau) * A + 1e-12)
                gamma_sq = max(0.0, min(1.0, gamma_sq))
                gamma = math.sqrt(gamma_sq)

            U_hi = U[:, :m_eff]
            proj_hi = proj[:m_eff].detach()

            stats["reasons"].append(f"{block}_{basis_name}_rescale")
            return {
                "trigger_only": False,
                "basis": basis_name,
                "block": block,
                "tau": float(tau),
                "m": int(m_eff),
                "k": int(U.shape[1]),
                "ratio_before": float(ratio),
                "ratio_target": float(tau),
                "gamma": float(gamma),
                "U_hi": U_hi.detach(),
                "proj_hi": proj_hi,
            }

        for block in ("theta", "C"):
            if block == "theta" and not self.use_theta:
                continue
            if block == "C" and not self.use_C:
                continue

            params = split.get(block, [])
            if len(params) == 0:
                continue

            if block == "theta":
                k_big = self.topk_theta
                m_anchor = self.m_anchor_theta
                m_optimal = self.m_optimal_theta
                tau_curr = self.tau_curr_theta
                tau_prev = self.tau_prev_theta
            else:
                k_big = self.topk_C
                m_anchor = self.m_anchor_C
                m_optimal = self.m_optimal_C
                tau_curr = self.tau_curr_c
                tau_prev = self.tau_prev_c

            # Use current gradients as delta
            grads = []
            for p in params:
                if p.grad is None:
                    continue
                grads.append(p.grad.detach().reshape(-1))
            if len(grads) == 0:
                continue

            delta = torch.cat(grads).to(device=device, dtype=torch.float32)
            delta_norm = float(delta.norm().item())
            stats[f"{block}/delta_norm"] = delta_norm

            block_triggered = False
            block_steps: List[Dict[str, Any]] = []

            # Rule A: previous-epoch (anchor) Hessian basis
            if tau_curr >= 0 and m_anchor > 0:
                ainfo = self._tracker.get_prev_epoch_hessian(e, block)
                if ainfo is not None:
                    U = ainfo["eigvecs"].to(device=device, dtype=torch.float32)
                    if k_big is not None:
                        U = U[:, :min(k_big, U.shape[1])]
                    step_info = _maybe_build_rescale_step(
                        U=U, delta=delta, m=m_anchor, tau=tau_curr,
                        basis_name="anchor", block=block,
                    )
                    if step_info is not None:
                        if step_info.get("trigger_only", False):
                            block_triggered = True
                        else:
                            block_steps.append(step_info)

            # Rule B: previous-task optimal Hessian basis
            if tau_prev >= 0 and m_optimal > 0:
                pinfo = self._tracker.get_prev_task_optimal(t, block)
                if pinfo is not None:
                    U = pinfo["eigvecs"].to(device=device, dtype=torch.float32)
                    if k_big is not None:
                        U = U[:, :min(k_big, U.shape[1])]
                    step_info = _maybe_build_rescale_step(
                        U=U, delta=delta, m=m_optimal, tau=tau_prev,
                        basis_name="optimal", block=block,
                    )
                    if step_info is not None:
                        if step_info.get("trigger_only", False):
                            block_triggered = True
                        else:
                            block_steps.append(step_info)

            # Decide: skip (use_rescale==0) or build plan (use_rescale>0)
            if use_rescale == 0:
                if block_triggered:
                    skip_blocks.add(block)
                    self._epoch_skip_block_count[block] += 1
            else:
                if len(block_steps) > 0:
                    rescale_plan[block] = {
                        "enabled": True,
                        "mode": int(use_rescale),
                        "delta_norm": float(delta_norm),
                        "steps": block_steps,
                    }
                else:
                    rescale_plan[block] = {
                        "enabled": False,
                        "mode": int(use_rescale),
                        "delta_norm": float(delta_norm),
                        "steps": [],
                    }

        if use_rescale == 0 and skip_blocks:
            self._epoch_skip_count += 1

        stats["skip_blocks"] = sorted(skip_blocks)
        stats["skipped"] = bool(skip_blocks)
        stats["rescale_blocks"] = (
            sorted([b for b, v in rescale_plan.items() if v.get("enabled", False)])
            if use_rescale > 0 else []
        )
        return skip_blocks, stats, rescale_plan

    # -------------------------
    # Gradient rescaling
    # -------------------------
    @staticmethod
    def apply_rescale_plan(
        model, rescale_plan: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        """Apply rescaling to model parameter grads in-place.

        Call AFTER loss.backward() and BEFORE optimizer.step().
        rescale_plan is the third return value from should_skip().

        Modes:
          1: damp only top-m eig-coordinates (ratio -> tau).
          2: same as 1, then scale whole block gradient to preserve ||delta||.
        """
        if not rescale_plan:
            return

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        split = _split_named_params(model)

        def _gather_flat_grads(params):
            chunks = []
            meta = []
            offset = 0
            for p in params:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                n = g.numel()
                chunks.append(g.reshape(-1))
                meta.append((p, offset, offset + n))
                offset += n
            if len(chunks) == 0:
                return torch.empty(0, device=device), []
            flat = torch.cat(chunks, dim=0).to(device=device, dtype=torch.float32)
            return flat, meta

        def _write_back_flat_grads(flat, meta):
            for (p, a, b) in meta:
                newg = flat[a:b].reshape(p.grad.shape).to(dtype=p.grad.dtype, device=p.grad.device)
                p.grad.copy_(newg)

        for block, plan in rescale_plan.items():
            if not plan or not plan.get("enabled", False):
                continue

            params = split.get(block, [])
            if not params:
                continue

            delta, meta = _gather_flat_grads(params)
            if delta.numel() == 0:
                continue

            norm0 = float(plan.get("delta_norm", float(delta.norm().item())))
            mode = int(plan.get("mode", 1))
            steps = plan.get("steps", [])

            for st in steps:
                gamma = float(st["gamma"])
                if gamma >= 1.0:
                    continue
                U_hi = st["U_hi"].to(device=device, dtype=torch.float32)
                proj_hi = st["proj_hi"].to(device=device, dtype=torch.float32)
                delta = delta + (gamma - 1.0) * (U_hi @ proj_hi)

            if mode == 2:
                norm1 = float(delta.norm().item())
                if norm1 > 0:
                    alpha = norm0 / (norm1 + 1e-12)
                    delta = alpha * delta

            _write_back_flat_grads(delta, meta)

    # -------------------------
    # Random baseline helpers
    # -------------------------
    @staticmethod
    def _load_replay_counts(path: str) -> Dict[Tuple[int, int], int]:
        """Parse a jsonl skip log and count skipped steps per (task, epoch)."""
        counts: Dict[Tuple[int, int], int] = {}
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not bool(rec.get("skipped", False)):
                    continue
                t = int(rec.get("task", -1))
                e = int(rec.get("epoch", -1))
                if t < 0 or e < 0:
                    continue
                key = (t, e)
                counts[key] = counts.get(key, 0) + 1
        return counts
