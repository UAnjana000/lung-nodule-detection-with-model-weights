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
        explicit_reference = "reference_counts" in archive
        reference_counts = archive["reference_counts"] if explicit_reference else readers
        reference_votes = archive["reference_votes"] if explicit_reference else votes
    if (
        not uids or len(set(uids)) != len(uids) or len(offsets) != len(uids) + 1
        or len(readers) != len(uids) or len(indices) != len(votes)
        or len(reference_counts) != len(readers) or len(reference_votes) != len(votes)
        or any(array.ndim != 1 or array.dtype.kind not in "iu"
               for array in (readers, offsets, indices, votes, reference_counts, reference_votes))
        or offsets[0] != 0 or offsets[-1] != len(votes) or np.any(offsets[1:] < offsets[:-1])
        or np.any((indices < 0) | (indices >= 128**3))
        or np.any((readers < 1) | (readers > 8)) or np.any((reference_counts < readers) | (reference_counts > 8))
    ):
        raise ValueError("invalid reader-vote archive structure")
    records = {}
    for i, uid in enumerate(uids):
        elements = slice(offsets[i], offsets[i + 1])
        positions, counts = indices[elements], votes[elements]
        readers_count = int(readers[i])
        ref_count, ref_votes = int(reference_counts[i]), reference_votes[elements]
        if np.any(np.diff(positions.astype(np.int64)) <= 0) or np.any((counts < 1) | (counts > readers_count)):
            raise ValueError(f"invalid sparse reader votes for {uid}")
        if np.any((ref_votes < 1) | (ref_votes > ref_count)):
            raise ValueError(f"invalid sparse reference votes for {uid}")
        if not explicit_reference and (readers_count == 1) != (len(positions) == 0):
            raise ValueError(f"unexpected sparse reader-vote occupancy for {uid}")
        records[uid] = (readers_count, positions, counts, ref_count, ref_votes)
    return records


def materialize_votes(record, hard_mask):
    readers, positions, counts, ref_count, ref_votes = record
    if readers == 1 and not len(positions):
        return hard_mask, readers
    verified_reference = np.zeros((128,) * 3, dtype=bool)
    verified_reference.ravel()[positions] = ref_votes >= (ref_count + 1) // 2
    if not np.array_equal(verified_reference, hard_mask):
        raise ValueError("reader votes do not reproduce the cached binary mask")
    if readers == 1:
        return hard_mask, readers
    # Pack the original hard target with the reader votes for one nearest-neighbour warp.
    packed = np.zeros((128,) * 3, dtype=np.uint8)
    packed.ravel()[positions] = counts * 2 + hard_mask.ravel()[positions]
    return packed, readers
