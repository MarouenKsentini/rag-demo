# Pruning and Knowledge Distillation

Pruning removes weights, neurons, or entire layers that contribute little to
model output, based on magnitude or sensitivity criteria.

- Unstructured pruning removes individual weights, producing sparse matrices
  that need specialized hardware/kernels to speed up in practice.
- Structured pruning removes whole neurons, attention heads, or layers,
  giving real speedups on standard hardware but is more likely to hurt
  accuracy if done aggressively.

Knowledge distillation trains a smaller "student" model to mimic the output
distribution (soft labels) of a larger "teacher" model, transferring
generalization behavior rather than just compressing existing weights.

Both methods reduce the effective number of parameters, but neither directly
targets the correlation structure between weights the way tensor-network
methods do.
