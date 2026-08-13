# Tensor-Network Compression

Tensor networks represent a large, high-dimensional weight matrix as a chain
of smaller, connected tensors (for example, a Matrix Product Operator, MPO),
with a tunable "bond dimension" controlling how much correlation information
is preserved between them.

Originally developed to efficiently represent entangled quantum many-body
states, tensor networks have been applied to compress transformer weight
matrices (attention and MLP projections) by decomposing them directly,
rather than by truncating neurons (pruning) or reducing numeric precision
(quantization).

Because the decomposition targets the model's correlation space instead of
just truncating parameters, tensor-network compression can reach much higher
compression ratios (e.g. 70-95% parameter/size reduction) while recovering
most of the original accuracy after a brief retraining/"healing" step.
