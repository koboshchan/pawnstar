"""Bounded-memory shuffled shards, partitioned between workers before loading."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
from training.legal import legal_masks

def value_targets(cp, mate):
    # Win probability, not [-1,1]. Mate signs map to exact 0/1 endpoints.
    cp = np.asarray(cp, dtype=np.float32)
    mate = np.asarray(mate)
    valid = np.isfinite(cp) | (mate != 0)
    value = 1 / (1 + np.exp(-np.clip(np.nan_to_num(cp) / 400, -40, 40)))
    value = np.where(mate != 0, (mate > 0).astype(np.float32), value)
    return value.astype(np.float32), valid.astype(np.float32)


def policy_weights(cp, mate, min_policy_cp=-600.0, mate_policy_weight=1.5):
    """Per-position policy loss weights for playing strength.

    - Masks out dead-lost / getting-mated states (mate < 0 or cp < min_policy_cp)
      where Stockfish PV moves are spite-check stalling moves, while keeping 100%
      of opponent-blunder refutations and value supervision.
    - Upweights forced-mate conversions (mate in 1..3 -> mate_policy_weight,
      longer forced mates -> midpoint, clear winning tactics >= +250 cp -> slight boost)
      so searchless and PUCT priors convert winning positions cleanly instead of repeating.
    """
    cp = np.asarray(cp, dtype=np.float32)
    mate = np.asarray(mate, dtype=np.int16)
    w = np.ones(len(mate), dtype=np.float32)
    if mate_policy_weight != 1.0:
        mw = float(mate_policy_weight)
        long_mw = 1.0 + 0.5 * (mw - 1.0)
        win_mw = 1.0 + 0.25 * (mw - 1.0)
        has_win_cp = (mate == 0) & np.isfinite(cp) & (cp >= 250.0)
        w = np.where(has_win_cp, win_mw, w)
        w = np.where(mate > 3, long_mw, w)
        w = np.where((mate >= 1) & (mate <= 3), mw, w)
    if min_policy_cp is not None:
        getting_mated = mate < 0
        dead_lost = (mate == 0) & np.isfinite(cp) & (cp < float(min_policy_cp))
        w = np.where(getting_mated | dead_lost, 0.0, w)
    return w.astype(np.float32)


class Shards(IterableDataset):
    def __init__(self, root, split, batch_size, seed=42, repeat=False, skip_batches=0,
                 masked_policy=False, min_policy_cp=None, mate_policy_weight=1.0):
        self.paths = sorted(Path(root).rglob("*.npz"))
        if not self.paths:
            raise ValueError(f"No NPZ shards in {root}")
        self.split, self.batch_size = split, batch_size
        self.seed, self.repeat = seed, repeat
        self.skip_batches = skip_batches
        self.masked_policy = masked_policy
        self.min_policy_cp = min_policy_cp
        self.mate_policy_weight = mate_policy_weight
        self._use_policy_weights = (min_policy_cp is not None) or (mate_policy_weight != 1.0)

    def __iter__(self):
        worker = get_worker_info()
        wid, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        skip = self.skip_batches // workers + int(wid < self.skip_batches % workers)
        epoch = 0
        while True:
            rng = np.random.default_rng(self.seed + epoch)
            paths = np.array(self.paths, dtype=object)
            if self.split == 0:
                rng.shuffle(paths)
            found = 0
            for path in paths[wid::workers]:
                with np.load(path, allow_pickle=False) as shard:
                    indices = np.flatnonzero(shard["split"] == self.split)
                    if not len(indices):
                        continue
                    tokens = shard["tokens"]
                    if tokens.shape[1] not in (69, 128):
                        raise ValueError(f"Unsupported token width in {path}")
                    if tokens.shape[1] == 128 and np.any(tokens[:, 69:]):
                        raise ValueError(f"Nonzero padding in {path}")
                    labels = shard["labels"]
                    if np.any(labels[indices] >= 1968):
                        raise ValueError(f"Invalid policy label in {path}")
                    cp, mate = shard["cp"], shard["mate"]
                    if self.split == 0:
                        rng.shuffle(indices)
                    for start in range(0, len(indices), self.batch_size):
                        ix = indices[start:start+self.batch_size]
                        found += len(ix)
                        if skip:
                            skip -= 1
                            continue
                        cp_b, mate_b = cp[ix], mate[ix]
                        target, valid = value_targets(cp_b, mate_b)
                        batch = (torch.from_numpy(tokens[ix, :69].astype(np.int64)),
                               torch.from_numpy(labels[ix].astype(np.int64)),
                               torch.from_numpy(target), torch.from_numpy(valid))
                        if self.masked_policy:
                            packed = shard["legal"][ix] if "legal" in shard else None
                            masks = legal_masks(tokens[ix, :69], labels[ix], packed)
                            batch += (torch.from_numpy(masks),)
                        if self._use_policy_weights:
                            pw = policy_weights(cp_b, mate_b, self.min_policy_cp, self.mate_policy_weight)
                            batch += (torch.from_numpy(pw),)
                        yield batch
            if not self.repeat or not found:
                return
            epoch += 1
