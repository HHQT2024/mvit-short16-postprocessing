"""Workflow decoder from HHQT2024/phase9-surgformer-hta short16."""

import numpy as np

STATES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 2, 8, 0])


def strict_viterbi(emission):
    n, k = len(emission), len(STATES)
    score = np.full(k, -np.inf)
    score[0] = emission[0, STATES[0]]
    back = np.zeros((n, k), dtype=np.uint8)
    for t in range(1, n):
        advance = np.r_[-np.inf, score[:-1]]
        stay = score >= advance
        back[t] = np.where(stay, np.arange(k), np.arange(k) - 1)
        score = np.maximum(score, advance) + emission[t, STATES]
    assert np.isfinite(score[-1])
    path = np.empty(n, dtype=np.uint8)
    path[-1] = k - 1
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    assert path[0] == 0
    boundaries = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, n]
    assert len(boundaries) == k + 1
    return STATES[path], boundaries


def refine(emission, baseline, prior, weight, radius):
    n = len(emission)
    candidates = [np.array([0])]
    for boundary in baseline[1:-1]:
        candidates.append(np.arange(max(1, boundary - radius), min(n, boundary + radius + 1)))
    candidates.append(np.array([n]))
    prefix = np.vstack([np.zeros((1, 9)), np.cumsum(emission, axis=0)])
    best = np.zeros(1)
    links = []
    for state in range(len(STATES)):
        left, right = candidates[state], candidates[state + 1]
        lengths = right[None, :] - left[:, None]
        label = STATES[state]
        score = best[:, None] + prefix[right, label][None, :] - prefix[left, label][:, None]
        if weight and 0 < state < len(STATES) - 1:
            valid = np.maximum(lengths, 1)
            log_d = np.log(valid)
            mu, sigma = prior[state]["mu"], prior[state]["sigma"]
            score += weight * (-0.5 * ((log_d - mu) / sigma) ** 2 - log_d - np.log(sigma))
        score = np.where(lengths > 0, score, -np.inf)
        previous = score.argmax(axis=0)
        links.append(previous)
        best = score[previous, np.arange(len(right))]
    selected = np.empty(len(candidates), dtype=np.int64)
    selected[-1] = n
    choice = 0
    for state in range(len(STATES) - 1, -1, -1):
        choice = int(links[state][choice])
        selected[state] = candidates[state][choice]
    assert np.all(np.diff(selected) > 0)
    decoded = np.empty(n, dtype=np.int64)
    for state in range(len(STATES)):
        decoded[selected[state]:selected[state + 1]] = STATES[state]
    return decoded, selected


def decode(emission, chunks, prior, weight, radius):
    baseline = np.empty(len(emission), dtype=np.int64)
    output = np.empty(len(emission), dtype=np.int64)
    boundaries = []
    for indices in chunks:
        raw, original = strict_viterbi(emission[indices])
        baseline[indices] = raw
        post, updated = (refine(emission[indices], original, prior, weight, radius)
                         if weight else (raw, original))
        output[indices] = post
        boundaries.append({"original": original.tolist(), "updated": updated.tolist()})
    return baseline, output, boundaries
