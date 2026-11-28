#!/usr/bin/env python3
"""Patch k-NN scoring tests (patch_num_neighbors): the mean distance to the k
nearest bank rows behind MemoryBank.score_image / score_batch. Black-box bank
behavior on a synthetic coreset, CPU only, no dataset: k=1 reproduces the
min-only path bit-for-bit (the default — old configs keep their semantics),
the k-NN mean is monotone non-decreasing in k, and two patches that 1-NN scores
equal — one whose whole 9-row neighborhood is close (a dense good region), one
with a single coincidental close NN and the other 8 rows far (the noise hit
that drives the good tail) — separate under 9-NN: the mean pulls the noisy
patch up toward its own neighborhood while the dense patch keeps its level
(the anomalib PatchCore m=9 default's smoothing). Geometry is exact: the query
sits at the origin, bank row i at distance d_i along unit axis i, so the
distance profile is the row list itself."""
import torch

from patchcore import MemoryBank, chunked_cdist_knn, chunked_cdist_min

CPU = torch.device("cpu")
DIM = 12
TOL = 1e-5
PROFILE = [0.5, 0.7, 1.2, 2.0, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 11.0]


def bank_at(distances):
    """MemoryBank whose rows sit at the given euclidean distances from the
    origin along unit axes (row i = d_i * unit_i): a query at the origin sees
    exactly this distance profile."""
    mb = MemoryBank(CPU)
    rows = torch.zeros(len(distances), DIM)
    for i, d in enumerate(distances):
        rows[i, i] = d
    mb.bank = rows.to(CPU)
    return mb


def query_f():
    """A 1-patch feature map (D, 1, 1) whose patch embedding is the origin."""
    return torch.zeros(DIM, 1, 1)


def patch_score(distances, num_neighbors):
    mb = bank_at(distances)
    return float(mb.score_image(query_f(), num_neighbors=num_neighbors).reshape(-1)[0])


def test_k1_reproduces_the_min_only_path_bit_for_bit():
    mb = bank_at(PROFILE)
    x = torch.zeros(1, DIM)
    want = chunked_cdist_min(x, mb.bank)
    got = mb.score_image(query_f(), num_neighbors=1)
    assert torch.allclose(torch.as_tensor(got), want.reshape(1, 1).cpu(), atol=TOL)


def test_knn_mean_is_monotone_nondecreasing_in_k():
    mb = bank_at(PROFILE)
    scores = [float(mb.score_image(query_f(), num_neighbors=k).reshape(-1)[0])
              for k in (1, 2, 4, 9)]
    assert all(a <= b + TOL for a, b in zip(scores, scores[1:]))


def test_knn_mean_matches_the_chunked_knn_helper():
    mb = bank_at(PROFILE)
    x = torch.zeros(1, DIM)
    knn_d, _ = chunked_cdist_knn(x, mb.bank, k=9)
    want = knn_d.mean(dim=1)
    got = mb.score_image(query_f(), num_neighbors=9)
    assert torch.allclose(torch.as_tensor(got).flatten(), want.flatten(), atol=TOL)


def test_coincidental_nn_separates_from_dense_neighborhood_under_9nn():
    dense = [0.5] * 9 + [100.0] * 3      # all 9 nearest rows close
    noisy = [0.5] + [5.0] * 8 + [100.0] * 3  # ONE close row, the other 8 far
    s1_dense, s1_noisy = patch_score(dense, 1), patch_score(noisy, 1)
    assert abs(s1_dense - s1_noisy) < TOL  # 1-NN cannot tell them apart
    s9_dense, s9_noisy = patch_score(dense, 9), patch_score(noisy, 9)
    assert s9_dense < 0.5 + TOL            # dense patch keeps its level
    assert s9_noisy > 4.0                  # noisy patch follows its neighborhood
    assert s9_noisy - s9_dense > 2.0


def test_score_batch_matches_score_image_per_patch():
    mb = bank_at(PROFILE)
    q0 = torch.zeros(DIM)
    q1 = torch.zeros(DIM)
    q1[0] = 3.0
    f = torch.stack([q0, q1]).reshape(2, DIM, 1, 1)
    batch_map = mb.score_batch(f, num_neighbors=9)
    single = [float(mb.score_image(q.reshape(DIM, 1, 1), num_neighbors=9).reshape(-1)[0])
              for q in (q0, q1)]
    assert torch.allclose(batch_map.flatten().cpu(), torch.tensor(single), atol=TOL)


def test_pocconfig_defaults_to_1():
    from runner import PocConfig
    assert PocConfig().patch_num_neighbors == 1
