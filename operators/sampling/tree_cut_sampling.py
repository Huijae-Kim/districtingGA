"""Tree-cut sampling helpers."""

from __future__ import annotations

import random

from pymoo.core.sampling import Sampling

from ...core.tree_utils import TreeEncodingHelper


class TreeCutSamplingForLabels(Sampling):
    def __init__(self, helper: TreeEncodingHelper, K: int, seed: int):
        super().__init__()
        self.helper = helper
        self.K = K
        if seed is not None:
            helper.rng = random.Random(seed)

    def _do(self, problem, n_samples, **kwargs):
        samples = []
        for _ in range(n_samples):
            samples.append(self.helper.sample_one_label_vector(K=self.K))
        return __import__("numpy").row_stack(samples)
