"""PASPO Beta mode guard for deterministic evaluation only. No training changes."""
import torch
from action_distributions.stable_beta import StableBeta

def guarded_mode(distribution, epsilon=1e-4):
    """Limit normalized Beta modes, not portfolio weights or fixed allocations."""
    if not 0 <= epsilon < 0.5:
        raise ValueError(epsilon)
    values=[]
    for component in distribution.distributions:
        base=component.base_dist
        z=base.mode
        if isinstance(base, StableBeta) and epsilon:
            z=z.clamp(epsilon,1.0-epsilon)
        for transform in component.transforms:
            z=transform(z)
        values.append(z)
    return torch.stack(values,dim=-1)

def choose_rule(distribution_cls, epsilon):
    """Return a subclass, without mutating the original policy or action classes."""
    class EvaluationDistribution(distribution_cls):
        def _calc_mean(self, distribution):
            if epsilon == 0:
                return super()._calc_mean(distribution)
            return guarded_mode(distribution,epsilon)
        def sample(self):
            return self.deterministic_sample()
    return EvaluationDistribution

