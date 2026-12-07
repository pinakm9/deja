"""Learned analogue-conditioned corrector for GraphCast-small forecast error.

Generalizes the linear ridge-Kalman correction in
`graphcast/enkf_single_check.py` (see that sibling project's
ENKF_EXPERIMENT.md) into a trainable model:

    ehat_q = attention-weighted combination of K analogues' true GraphCast
             errors, optionally refined by a small per-variable gate
    xhat_q = f_q + ehat_q

where an "analogue" is a historical timestamp with a known state, a known
true future, and therefore a known GraphCast error
`e_i = y_i - GraphCast(x_i)`. This is a direct, nonlinear generalization of
`enkf_single_check.py`'s `ehat = ebar + P_es (P_ss + lambda I)^-1 (s_t - sbar)`:
instead of one closed-form linear map fit by leave-one-out on a single
query's 19 analogues, this is a small neural net trained once across many
historical queries, each with its own analogue set found via
`analogue_search.py`'s latent k-NN search.

Why a dense residual MLP over the error field doesn't work: GraphCast-small's
full error vector (11 variables, 6 of them on 13 pressure levels, each on a
181x360 grid) is ~5.4M elements. A dense layer at that width is intractable.
The attention-weighted baseline avoids this because it's just a weighted sum
of already-known, full-resolution error fields (no parameters needed in the
error dimension itself -- same trick enkf_single_check.py relies on for its
`Pes @ k-vector` product, never inverting in error-space). The optional
residual step therefore isn't a dense MLP either: it's a per-variable/level
affine gate (scale + shift), i.e. a learned, FiLM-style generalization of the
single scalar `alpha*` enkf_single_check.py calibrates by LOO.

Parameter budget: the whole point of a "corrector" is that it's cheap next to
the ~36M-parameter forecaster it corrects (GRAPHCAST_SMALL_PARAM_COUNT below
is measured directly from the checkpoint this repo already uses, not a web
estimate). The same reasoning applies to the *other* side of the model: an
encoder that flattens z and feeds it through a dense layer has a first-layer
parameter count that scales with D_z = channels*H*W, and can quietly balloon
past 36M the moment the cache builder pools z less aggressively. AnalogueEncoder
is therefore a small CNN over z's (channels, H, W) grid, global-average-pooled
before a linear head -- its parameter count depends only on channel widths,
never on H*W. AnalogueCorrector.__init__ also enforces this directly: it
raises if the assembled model's total parameter count exceeds
GRAPHCAST_SMALL_PARAM_COUNT, rather than relying on config defaults alone.

What this module is, and isn't, responsible for:
  - IS: the model (encoder + attention aggregator + residual gate), the
    dataset class, the training loop, and evaluation/correction helpers.
  - ISN'T (yet): the cache builder. Training and inference here both read a
    pre-built "analogue forecast-error cache" -- one entry per timestamp,
    with a latent embedding `z` and a flattened GraphCast error vector `e` --
    which doesn't exist yet. Building it means, per cached timestamp: find
    its decoded latent (analogue_search.py / modules/enkf.py's
    decode_selected_analogues already do the reconstruction half of this),
    run GraphCast-small on it (enkf_single_check.py's build_forward/run_one
    already do the forward-pass half), and store (z, e). That's a separate,
    deliberately deferred script -- this module only specifies the cache's
    expected format (see `CacheEntry`, `load_schema`) so the two pieces can
    be built independently and still fit together.

Cache format expected under `CorrectorConfig.cache_dir` (not yet produced by
anything in this repo):
  - one `{timestamp}.npz` per cached timestamp, with arrays "z" (float32,
    1-D) and "e" (float32, 1-D, flattened in the order `schema` describes).
    `z` should already be a reasonably small descriptor (hundreds to a few
    thousand elements) -- NOT the raw (256, 72, 144) VAEformer latent
    (2.65M elements) `analogue_search.py` uses for its own brute-force L2
    search. `pool_latent()` below is a ready-made way to shrink it before
    caching, by spatial average-pooling.
  - a `schema.json` alongside the cache: a JSON list of [var_name, shape]
    pairs (shape's last two dims must be lat/lon) describing how to
    unflatten `e`, in the same style as enkf_single_check.py's
    flatten_vars()/unflatten_vec(). Needed to (a) compute the per-variable
    inverse-variance loss weights and (b) build the residual gate's
    per-channel layout.

Framework note: this is plain PyTorch, deliberately independent of
GraphCast's JAX/Haiku graph -- it only ever consumes precomputed numpy
tensors (embeddings, error vectors), never backprops through GraphCast
itself, and so doesn't need the `graphcast` conda env to train or run.
"""
import dataclasses
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEJA_ROOT = "/Users/pinak/Documents/Github/deja"
DEJA_DATA_DIR = f"{DEJA_ROOT}/data"

# Read-only external dependency (sibling project), same convention as
# modules/enkf.py: used only to reuse enkf_single_check.py's variable-weight
# computation, so losses/metrics here stay comparable to the existing linear
# EnKF's RMSE table.
GRAPHCAST_ROOT = "/Users/pinak/Documents/graphcast"

# Measured directly from graphcast/data/params/GraphCast_small.npz -- loaded
# with weathernext's checkpoint.load() and every leaf array's .size summed --
# not a web estimate (public figures for "GraphCast" vary 34-37M depending on
# which configuration they describe; this is the actual checkpoint this repo
# runs). The budget the corrector is meant to stay well under: see the
# "Parameter budget" note above and the check in AnalogueCorrector.__init__.
GRAPHCAST_SMALL_PARAM_COUNT = 35_979_347


# --------------------------------------------------------------------------
# Cache I/O
# --------------------------------------------------------------------------

@dataclasses.dataclass
class CacheEntry:
    timestamp: str
    z: np.ndarray  # (D_z,) float32 -- pooled/reduced latent embedding
    e: np.ndarray  # (D_e,) float32 -- flattened GraphCast error, per `schema`


def load_schema(schema_path: str) -> List[Tuple[str, Tuple[int, ...]]]:
    with open(schema_path) as f:
        raw = json.load(f)
    return [(var, tuple(shape)) for var, shape in raw]


def _entry_path(cache_dir: str, timestamp: str) -> str:
    return os.path.join(cache_dir, f"{timestamp}.npz")


def load_cache_entry(cache_dir: str, timestamp: str) -> CacheEntry:
    data = np.load(_entry_path(cache_dir, timestamp))
    return CacheEntry(
        timestamp=timestamp,
        z=data["z"].astype(np.float32),
        e=data["e"].astype(np.float32),
    )


def list_cache_timestamps(cache_dir: str) -> List[str]:
    return sorted(fn[:-4] for fn in os.listdir(cache_dir) if fn.endswith(".npz"))


def pool_latent(latent: np.ndarray, pool: int = 8) -> np.ndarray:
    """Spatially average-pool a (channels, lat, lon) VAEformer latent (as
    `analogue_search.py` loads it) by `pool` in each spatial dim, then
    flatten -- a ready-made way to shrink it to a cacheable `z` (e.g. the
    default (256, 72, 144) -> (256, 9, 18) -> 41,472 elements at pool=8,
    versus 2,654,208 raw). Crops any remainder rows/cols that don't evenly
    divide by `pool` rather than padding, since a few boundary cells don't
    matter for a k-NN distance comparison.
    """
    c, h, w = latent.shape
    h_crop, w_crop = h - h % pool, w - w % pool
    cropped = latent[:, :h_crop, :w_crop]
    pooled = cropped.reshape(c, h_crop // pool, pool, w_crop // pool, pool).mean(axis=(2, 4))
    return pooled.reshape(-1).astype(np.float32)


# Must match enkf_single_check.py's own LEVEL_VARS/LEVELS -- duplicated (not
# imported) so computing a weight vector doesn't pull in that module's
# top-level jax/haiku/weathernext imports, which would defeat the point of
# this module being pure-PyTorch/numpy.
_LEVEL_VARS = {"temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
               "vertical_velocity", "specific_humidity"}
_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]


def load_error_weight_vector(schema: List[Tuple[str, Tuple[int, ...]]]) -> np.ndarray:
    """Inverse-variance per-element weights for the flattened error vector,
    from GraphCast's own diffs_stddev_by_level stats -- same weighting (and,
    for level variables, the same `_LEVELS` selection) as
    enkf_single_check.py's build_weight_vector(), reimplemented here as
    plain numpy+xarray so loading it doesn't require the `graphcast` conda
    env's jax/haiku/weathernext stack."""
    import xarray as xr

    diffs_stddev_by_level = xr.load_dataset(
        f"{GRAPHCAST_ROOT}/data/stats/diffs_stddev_by_level.nc"
    ).compute()

    chunks = []
    for var, shape in schema:
        if var in _LEVEL_VARS:
            sigma = diffs_stddev_by_level[var].sel(level=_LEVELS).values.astype(np.float64)  # (13,)
            sigma = sigma.reshape((1,) * (len(shape) - 3) + (len(_LEVELS), 1, 1))
            sigma = np.broadcast_to(sigma, shape)
        else:
            sigma = np.full(shape, float(diffs_stddev_by_level[var].values), dtype=np.float64)
        chunks.append((1.0 / np.maximum(sigma, 1e-12) ** 2).reshape(-1))
    return np.concatenate(chunks).astype(np.float32)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

@dataclasses.dataclass
class CorrectorConfig:
    cache_dir: str
    schema_path: str
    # Must match the (channels, H, W) the cache builder pooled z to (before
    # flattening it for storage) -- e.g. (256, 9, 18) for pool_latent()'s
    # default pool=8 on a (256, 72, 144) VAEformer latent. Required, not
    # inferred, since a flat z alone doesn't carry its own spatial shape.
    z_grid_shape: Tuple[int, int, int]
    k_analogues: int = 32  # raise once the cache has enough timestamps to support it
    max_cache_size: Optional[int] = None  # cap how many cached timestamps to use, for a cheap pilot run
    exclude_days: float = 0.0  # drop candidate analogues within this many days of the query (leakage guard)
    conv_channels: int = 64  # AnalogueEncoder's conv width -- drives its parameter count, not z_grid_shape's H*W
    key_dim: int = 64
    residual_hidden: int = 128
    use_residual_head: bool = True
    dropout: float = 0.1


class AnalogueCacheDataset(torch.utils.data.Dataset):
    """One example per query timestamp. Its K nearest neighbours *within the
    cache's pool* (by latent L2 distance on the pooled `z`, excluding itself
    and -- if `exclude_days` > 0 -- near-duplicates in time) are its analogue
    set; the target is this timestamp's own cached true error.

    `pool_timestamps` and `query_timestamps` are separate on purpose: a
    train/val split should share one analogue pool (so val queries still
    get a full-size, realistic analogue set) while only the *query* role is
    split, so a given timestamp's true error is never used as both a
    training target and a validation target.
    """

    def __init__(
        self,
        config: CorrectorConfig,
        pool_timestamps: List[str],
        query_timestamps: Optional[List[str]] = None,
    ):
        self.config = config
        self.pool_timestamps = pool_timestamps
        self.query_timestamps = query_timestamps if query_timestamps is not None else pool_timestamps
        if len(self.pool_timestamps) <= config.k_analogues:
            raise ValueError(
                f"analogue pool has {len(self.pool_timestamps)} timestamps, need more than "
                f"k_analogues={config.k_analogues} to leave a usable analogue set per query"
            )

        needed = set(self.pool_timestamps) | set(self.query_timestamps)
        self._entries: Dict[str, CacheEntry] = {
            ts: load_cache_entry(config.cache_dir, ts) for ts in needed
        }
        self._pool_z = np.stack([self._entries[ts].z for ts in self.pool_timestamps])
        self._pool_dt = np.array([ts for ts in self.pool_timestamps], dtype="datetime64[s]")
        self._pool_index = {ts: i for i, ts in enumerate(self.pool_timestamps)}

    def __len__(self) -> int:
        return len(self.query_timestamps)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ts = self.query_timestamps[idx]
        query = self._entries[ts]

        dists = np.linalg.norm(self._pool_z - query.z[None, :], axis=1)
        self_idx = self._pool_index.get(ts)
        if self_idx is not None:
            dists[self_idx] = np.inf
        if self.config.exclude_days > 0:
            query_dt = np.datetime64(ts, "s")
            gap_hours = np.abs((self._pool_dt - query_dt).astype("timedelta64[h]").astype(float))
            dists[gap_hours < self.config.exclude_days * 24] = np.inf

        nn_idx = np.argsort(dists)[: self.config.k_analogues]
        z_analogues = np.stack([self._entries[self.pool_timestamps[j]].z for j in nn_idx])
        e_analogues = np.stack([self._entries[self.pool_timestamps[j]].e for j in nn_idx])

        return dict(
            z_query=torch.from_numpy(query.z),
            e_query=torch.from_numpy(query.e),
            z_analogues=torch.from_numpy(z_analogues),
            e_analogues=torch.from_numpy(e_analogues),
        )


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class AnalogueEncoder(nn.Module):
    """Maps a pooled latent embedding z (cached flat, shape (D_z,)) to a
    compact key vector k, shared between the query and every analogue -- a
    learned replacement for enkf_single_check.py's fixed PCA-reduced
    embedding.

    A small CNN over z's (channels, H, W) grid (reshaped internally from the
    flat cached vector, per `z_grid_shape`), global-average-pooled before a
    linear head -- deliberately not a flatten+dense layer, whose first-layer
    parameter count scales with D_z = channels*H*W (see the module
    docstring's "Parameter budget" note). A conv stack's parameter count
    depends only on channel widths, never on H*W, so it stays small
    regardless of how finely the cache builder pools z.
    """

    def __init__(self, z_grid_shape: Tuple[int, int, int], conv_channels: int, key_dim: int, dropout: float):
        super().__init__()
        self.z_grid_shape = z_grid_shape
        in_channels = z_grid_shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, padding=1), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(conv_channels, key_dim)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        b = z_flat.shape[0]
        z_grid = z_flat.reshape(b, *self.z_grid_shape)
        x = self.conv(z_grid)
        x = x.mean(dim=(-1, -2))  # global average pool -- fixed-size output regardless of H, W
        return self.head(x)


def _channel_layout(schema: List[Tuple[str, Tuple[int, ...]]]) -> List[Tuple[str, int, int]]:
    """Flat-vector (lo, hi) slice for each leading-dim "channel" in `schema`
    (one channel per pressure level for a level variable, one channel total
    for a surface variable) -- assumes each shape's last two dims are
    (lat, lon), matching enkf_single_check.py's flatten_vars()/schema."""
    layout = []
    offset = 0
    for var, shape in schema:
        spatial = shape[-2] * shape[-1]
        n_channels = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
        for ch in range(n_channels):
            lo = offset + ch * spatial
            layout.append((var, lo, lo + spatial))
        offset += n_channels * spatial
    return layout


class ResidualGate(nn.Module):
    """Per-variable/level affine correction (scale + shift) on top of the
    analogue-weighted baseline, conditioned on the query's key. Not a dense
    MLP over the full (multi-million element) error field -- that's
    intractable -- just one (scale, shift) pair per channel (~dozens to
    ~100, e.g. 13 per pressure-level variable + 1 per surface variable),
    broadcast across that channel's grid. This is the FiLM-style
    generalization of the single scalar `alpha*` enkf_single_check.py
    calibrates by leave-one-out.
    """

    def __init__(self, key_dim: int, schema: List[Tuple[str, Tuple[int, ...]]], hidden: int, dropout: float):
        super().__init__()
        self.layout = _channel_layout(schema)
        n_channels = len(self.layout)
        self.net = nn.Sequential(
            nn.Linear(key_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_channels * 2),
        )

    def forward(self, baseline_e: torch.Tensor, key_q: torch.Tensor) -> torch.Tensor:
        n = len(self.layout)
        params = self.net(key_q)
        # Near-identity at init (scale ~= 1, shift ~= 0) so training starts
        # from the analogue-weighted baseline, not from noise.
        scale = 1.0 + 0.1 * torch.tanh(params[:, :n])
        shift = 0.01 * params[:, n:]
        out = baseline_e.clone()
        for c, (_, lo, hi) in enumerate(self.layout):
            out[:, lo:hi] = scale[:, c:c + 1] * baseline_e[:, lo:hi] + shift[:, c:c + 1]
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class AnalogueCorrector(nn.Module):
    """ehat_q = attention-weighted combination of analogue errors, optionally
    refined by a per-channel ResidualGate. See module docstring for the
    derivation from enkf_single_check.py's linear ridge-Kalman correction."""

    def __init__(self, schema: List[Tuple[str, Tuple[int, ...]]], config: CorrectorConfig):
        super().__init__()
        self.encoder = AnalogueEncoder(config.z_grid_shape, config.conv_channels, config.key_dim, config.dropout)
        self.temperature = nn.Parameter(torch.tensor(float(config.key_dim) ** 0.5))
        self.use_residual_head = config.use_residual_head
        if config.use_residual_head:
            self.residual_gate = ResidualGate(config.key_dim, schema, config.residual_hidden, config.dropout)

        self.n_params = count_parameters(self)
        if self.n_params > GRAPHCAST_SMALL_PARAM_COUNT:
            raise ValueError(
                f"corrector has {self.n_params:,} parameters, more than GraphCast-small's own "
                f"{GRAPHCAST_SMALL_PARAM_COUNT:,} -- defeats the point of a cheap correction model. "
                f"Shrink config.conv_channels/key_dim/residual_hidden before cutting this check."
            )

    def forward(
        self, z_query: torch.Tensor, z_analogues: torch.Tensor, e_analogues: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z_query:     (B, D_z)
        z_analogues: (B, K, D_z)
        e_analogues: (B, K, D_e)
        returns (ehat, attention_weights): ((B, D_e), (B, K))
        """
        key_q = self.encoder(z_query)
        b, k, d_z = z_analogues.shape
        key_i = self.encoder(z_analogues.reshape(b * k, d_z)).reshape(b, k, -1)

        scores = torch.einsum("bd,bkd->bk", key_q, key_i) / self.temperature
        weights = F.softmax(scores, dim=-1)
        baseline = torch.einsum("bk,bkd->bd", weights, e_analogues)

        if self.use_residual_head:
            return self.residual_gate(baseline, key_q), weights
        return baseline, weights


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Per-element inverse-variance-weighted MSE -- same weighting as
    enkf_single_check.py's LOO calibration loss, so training/eval numbers
    here stay comparable to the existing linear-EnKF RMSE table."""
    return torch.mean(weight * (pred - target) ** 2)


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------

def train(
    config: CorrectorConfig,
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-3,
    val_fraction: float = 0.15,
    device: str = "cpu",
    seed: int = 0,
    checkpoint_path: Optional[str] = None,
) -> AnalogueCorrector:
    """Train on a cache built by the (not-yet-written) cache builder -- see
    module docstring for the expected format. Splits cached timestamps by
    *query role* only (both splits share the same analogue pool, so val
    queries still get a realistic, full-size analogue set) -- see
    AnalogueCacheDataset.
    """
    rng = np.random.default_rng(seed)
    pool = list_cache_timestamps(config.cache_dir)
    if config.max_cache_size is not None:
        pool = pool[: config.max_cache_size]
    pool = list(pool)
    rng.shuffle(pool)
    n_val = max(1, int(len(pool) * val_fraction))
    val_ts, train_ts = pool[:n_val], pool[n_val:]

    train_set = AnalogueCacheDataset(config, pool_timestamps=pool, query_timestamps=train_ts)
    val_set = AnalogueCacheDataset(config, pool_timestamps=pool, query_timestamps=val_ts)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=False)

    schema = load_schema(config.schema_path)
    weight = torch.from_numpy(load_error_weight_vector(schema)).float().to(device)

    sample = train_set[0]
    expected_z_dim = int(np.prod(config.z_grid_shape))
    actual_z_dim = sample["z_query"].shape[-1]
    if expected_z_dim != actual_z_dim:
        raise ValueError(
            f"config.z_grid_shape {config.z_grid_shape} implies a flat z of {expected_z_dim} "
            f"elements, but the cache's z vectors have {actual_z_dim}"
        )

    model = AnalogueCorrector(schema, config).to(device)
    print(f"corrector parameters: {model.n_params:,} "
          f"({model.n_params / GRAPHCAST_SMALL_PARAM_COUNT:.1%} of GraphCast-small's "
          f"{GRAPHCAST_SMALL_PARAM_COUNT:,})")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def run_epoch(loader, dataset, train_mode: bool) -> float:
        model.train(train_mode)
        total = 0.0
        context = torch.enable_grad() if train_mode else torch.no_grad()
        with context:
            for batch in loader:
                if train_mode:
                    opt.zero_grad()
                ehat, _ = model(
                    batch["z_query"].to(device),
                    batch["z_analogues"].to(device),
                    batch["e_analogues"].to(device),
                )
                loss = weighted_mse(ehat, batch["e_query"].to(device), weight)
                if train_mode:
                    loss.backward()
                    opt.step()
                total += loss.item() * batch["z_query"].shape[0]
        return total / len(dataset)

    best_val = np.inf
    for epoch in range(epochs):
        train_loss = run_epoch(train_loader, train_set, train_mode=True)
        val_loss = run_epoch(val_loader, val_set, train_mode=False)
        print(f"epoch {epoch + 1:3d}/{epochs}  train_loss={train_loss:.6g}  val_loss={val_loss:.6g}")
        if checkpoint_path is not None and val_loss < best_val:
            best_val = val_loss
            torch.save(
                dict(model_state=model.state_dict(), config=dataclasses.asdict(config), schema=schema),
                checkpoint_path,
            )

    return model


def evaluate_rmse_table(
    model: AnalogueCorrector,
    dataset: AnalogueCacheDataset,
    schema: List[Tuple[str, Tuple[int, ...]]],
    device: str = "cpu",
    batch_size: int = 16,
) -> List[dict]:
    """Per-variable RMSE of the model's predicted error vs. the true error,
    against the "raw" (do-nothing / predict-zero-correction) baseline --
    same shape of table as enkf_single_check.py's RMSE comparison, so this
    model's skill can be compared directly against ENKF_EXPERIMENT.md's
    linear-EnKF numbers."""
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    sq_err = {v: 0.0 for v, _ in schema}
    sq_raw = {v: 0.0 for v, _ in schema}
    counts = {v: 0 for v, _ in schema}

    with torch.no_grad():
        for batch in loader:
            ehat, _ = model(
                batch["z_query"].to(device),
                batch["z_analogues"].to(device),
                batch["e_analogues"].to(device),
            )
            ehat = ehat.cpu().numpy()
            e_true = batch["e_query"].numpy()
            i = 0
            for var, shape in schema:
                n = int(np.prod(shape))
                pred_chunk = ehat[:, i:i + n]
                true_chunk = e_true[:, i:i + n]
                sq_err[var] += float(np.sum((pred_chunk - true_chunk) ** 2))
                sq_raw[var] += float(np.sum(true_chunk ** 2))
                counts[var] += true_chunk.size
                i += n

    table = []
    for var, _ in schema:
        rmse_model = (sq_err[var] / counts[var]) ** 0.5
        rmse_raw = (sq_raw[var] / counts[var]) ** 0.5
        pct = 100 * (rmse_model - rmse_raw) / rmse_raw
        table.append(dict(variable=var, rmse_raw=rmse_raw, rmse_corrected=rmse_model, pct_change=pct))
    return table


def apply_correction(forecast, ehat: np.ndarray, schema: List[Tuple[str, Tuple[int, ...]]]):
    """xhat = f_q + ehat, unflattened back into GraphCast's native variable
    schema and added onto the real forecast dataset -- same convention as
    enkf_single_check.py's `real_pred_corrected`."""
    corrected = forecast.copy(deep=True)
    i = 0
    for var, shape in schema:
        n = int(np.prod(shape))
        delta = ehat[i:i + n].reshape(shape)
        corrected[var] = corrected[var] + delta
        i += n
    return corrected


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=f"{DEJA_DATA_DIR}/corrector_cache")
    parser.add_argument("--schema", default=f"{DEJA_DATA_DIR}/corrector_cache/schema.json")
    parser.add_argument("--z-channels", type=int, default=256, help="must match the cache's pooled z")
    parser.add_argument("--z-height", type=int, default=9, help="must match the cache's pooled z")
    parser.add_argument("--z-width", type=int, default=18, help="must match the cache's pooled z")
    parser.add_argument("--k-analogues", type=int, default=32)
    parser.add_argument("--max-cache-size", type=int, default=None)
    parser.add_argument("--no-residual-head", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=f"{DEJA_DATA_DIR}/corrector_checkpoint.pt")
    args = parser.parse_args()

    config = CorrectorConfig(
        cache_dir=args.cache_dir,
        schema_path=args.schema,
        z_grid_shape=(args.z_channels, args.z_height, args.z_width),
        k_analogues=args.k_analogues,
        max_cache_size=args.max_cache_size,
        use_residual_head=not args.no_residual_head,
    )
    train(
        config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint_path=args.checkpoint,
    )
