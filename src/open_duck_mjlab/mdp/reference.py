"""Batched polynomial reference motions.

Coefficients in the pickle are stored low-to-high. The NumPy viewer evaluates
them with ``np.polyval(np.flip(c), t)``, which is the same polynomial.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import torch

_CACHE: dict[tuple[str, str], "PolyReferenceMotion"] = {}


class PolyReferenceMotion:
  def __init__(self, path: str | Path, device: torch.device | str):
    with open(path, "rb") as handle:
      data = pickle.load(handle)

    dxs: list[float] = []
    dys: list[float] = []
    dthetas: list[float] = []
    grid: dict[tuple[float, float, float], list] = {}
    period = None
    fps = None
    for name, item in data.items():
      dx_s, dy_s, dtheta_s = name.split("_")
      dx, dy, dtheta = float(dx_s), float(dy_s), float(dtheta_s)
      if period is None:
        period = float(item["period"])
        fps = float(item["fps"])
      if dx not in dxs:
        dxs.append(dx)
      if dy not in dys:
        dys.append(dy)
      if dtheta not in dthetas:
        dthetas.append(dtheta)
      coeffs = item["coefficients"]
      if isinstance(coeffs, dict):
        ordered = [coeffs[key] for key in sorted(coeffs, key=lambda name: int(name.split("_")[-1]))]
      else:
        ordered = list(coeffs)
      grid[(dx, dy, dtheta)] = ordered

    if period is None or fps is None:
      raise ValueError(f"No reference motions in {path}")

    self.nb_steps_in_period = int(period * fps)
    dx_values = sorted(dxs)
    dy_values = sorted(dys)
    dtheta_values = sorted(dthetas)
    self.dxs = torch.tensor(dx_values, dtype=torch.float32, device=device)
    self.dys = torch.tensor(dy_values, dtype=torch.float32, device=device)
    self.dthetas = torch.tensor(dtheta_values, dtype=torch.float32, device=device)
    self.dx_range = (dx_values[0], dx_values[-1])
    self.dy_range = (dy_values[0], dy_values[-1])
    self.dtheta_range = (dtheta_values[0], dtheta_values[-1])

    sample = grid[(dx_values[0], dy_values[0], dtheta_values[0])]
    n_signals = len(sample)
    degree = len(sample[0])
    coeffs = torch.zeros(
      len(dx_values),
      len(dy_values),
      len(dtheta_values),
      n_signals,
      degree,
      dtype=torch.float32,
      device=device,
    )
    dx_index = {value: index for index, value in enumerate(dx_values)}
    dy_index = {value: index for index, value in enumerate(dy_values)}
    dtheta_index = {value: index for index, value in enumerate(dtheta_values)}
    for (dx, dy, dtheta), curves in grid.items():
      coeffs[dx_index[dx], dy_index[dy], dtheta_index[dtheta]] = torch.tensor(
        curves, dtype=torch.float32
      )
    self.coeffs = coeffs
    self.degree = degree

  def _nearest(self, values: torch.Tensor, grid: torch.Tensor, limits: tuple[float, float]) -> torch.Tensor:
    clipped = values.clamp(limits[0], limits[1])
    return torch.argmin((grid - clipped[:, None]).abs(), dim=1)

  def sample(
    self,
    lin_vel_x: torch.Tensor,
    lin_vel_y: torch.Tensor,
    ang_vel_yaw: torch.Tensor,
    step_index: torch.Tensor,
  ) -> torch.Tensor:
    """Return reference frames shaped [num_envs, n_signals]."""
    ix = self._nearest(lin_vel_x, self.dxs, self.dx_range)
    iy = self._nearest(lin_vel_y, self.dys, self.dy_range)
    itheta = self._nearest(ang_vel_yaw, self.dthetas, self.dtheta_range)
    period = max(self.nb_steps_in_period, 1)
    phase = (step_index % period).to(dtype=torch.float32) / period
    phase = phase.clamp(0.0, 1.0)
    powers = phase[:, None] ** torch.arange(self.degree, device=phase.device, dtype=phase.dtype)
    chosen = self.coeffs[ix, iy, itheta]
    return (chosen * powers[:, None, :]).sum(dim=-1)


def get_reference(path: str | Path, device: torch.device | str) -> PolyReferenceMotion:
  key = (str(path), str(device))
  cached = _CACHE.get(key)
  if cached is None:
    cached = PolyReferenceMotion(path, device)
    _CACHE[key] = cached
  return cached
