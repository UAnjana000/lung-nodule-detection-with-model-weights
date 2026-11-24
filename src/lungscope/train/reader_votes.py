"""Sparse LIDC training targets on the same grid as the original binary mask cache."""

from __future__ import annotations

import numpy as np


def load_vote_archive(path):
    with np.load(path) as archive:
        uids = archive["nodule_uids"].tolist()
        readers = archive["reader_counts"]
        offsets = archive["offsets"]
        indices = archive["indices"]
        votes = archive["votes"]
    if (
        not uids or len(set(uids)) != len(uids) or len(offsets) != len(uids) + 1
        or len(readers) != len(uids) or len(indices) != len(votes)
        or any(array.ndim != 1 or array.dtype.kind not in "iu" for array in (readers, offsets, indices, votes))
        or offsets[0] != 0 or offsets[-1] != len(votes) or np.any(offsets[1:] < offsets[:-1])
        or np.any((indices < 0) | (indices >= 128**3))
        or np.any((readers < 1) | (readers > 4))
    ):
        raise ValueError("invalid reader-vote archive structure")
    records = {}
    for i, uid in enumerate(uids):
        elements = slice(offsets[i], offsets[i + 1])
        positions, counts = indices[elements], votes[elements]
        readers_count = int(readers[i])
        if np.any(np.diff(positions.astype(np.int64)) <= 0) or np.any((counts < 1) | (counts > readers_count)):
            raise ValueError(f"invalid sparse reader votes for {uid}")
        if (readers_count == 1) != (len(positions) == 0):
            raise ValueError(f"unexpected sparse reader-vote occupancy for {uid}")
        records[uid] = (readers_count, positions, counts)
    return records


def materialize_votes(record, hard_mask):
    readers, positions, counts = record
    if readers == 1:
        return hard_mask, readers
    votes = np.zeros((128,) * 3, dtype=np.uint8)
    votes.ravel()[positions] = counts
    if not np.array_equal(votes >= (readers + 1) // 2, hard_mask):
        raise ValueError("reader votes do not reproduce the cached binary mask")
    return votes, readers
