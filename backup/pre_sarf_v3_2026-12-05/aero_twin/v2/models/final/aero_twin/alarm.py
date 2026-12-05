"""Causal alarm policy with finite release hysteresis and exact batch replay."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    throttle: float = 0.5
    thermal: float = 0.5
    gate: float = 0.
    thermal_confirm: int = 1
    hold: int = 0
    release_fraction: float = .8
    argmax: bool = False

    def as_dict(self):
        return asdict(self)


class Alarm:
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.streak = 0
        self.ticks = np.full(2, self.policy.hold + 1)

    def update(self, probability):
        p = self.policy
        if probability is None:
            self.reset()
            return None
        if p.argmax:
            return int(probability.argmax())
        score = probability[1:]
        thresholds = np.array([p.throttle, p.thermal])
        gate = score.sum() >= p.gate
        strong = (score >= thresholds) & gate
        self.streak = self.streak + 1 if strong[1] else 0
        trigger = [strong[0], self.streak >= p.thermal_confirm]
        release = (score < thresholds * p.release_fraction) | (score.sum() < p.gate * p.release_fraction)
        self.ticks = np.where(trigger, 0, np.where(release, p.hold + 1, self.ticks + 1))
        active = self.ticks <= p.hold
        return int((np.where(active, score / thresholds, 0)).argmax() + 1) if active.any() else 0


def decide(prob, segment_starts, policy):
    if policy.argmax:
        return prob.argmax(axis=1).astype(np.uint8)
    index = np.arange(len(prob), dtype=np.int32)
    segment_begin = np.maximum.accumulate(np.where(segment_starts, index, -1))
    thresholds = np.array([policy.throttle, policy.thermal])
    score = prob[:, 1:]
    strong = (score >= thresholds) & (score.sum(axis=1) >= policy.gate)[:, None]
    if policy.thermal_confirm > 1:
        failed = np.maximum.accumulate(np.where(~strong[:, 1], index, -1))
        strong[:, 1] &= (index - np.maximum(failed, segment_begin - 1)) >= policy.thermal_confirm
    if policy.hold:
        release = ((score < thresholds * policy.release_fraction) |
                   (score.sum(axis=1) < policy.gate * policy.release_fraction)[:, None])
        triggered = np.maximum.accumulate(np.where(strong, index[:, None], -policy.hold - 1), axis=0)
        released = np.maximum.accumulate(np.where(release, index[:, None], -1), axis=0)
        active = ((index[:, None] - triggered <= policy.hold) & (triggered > released) &
                  (triggered >= segment_begin[:, None]))
    else:
        active = strong
    return np.where(active.any(axis=1), np.where(active, score / thresholds, 0).argmax(axis=1)+1, 0).astype(np.uint8)
