# Quantization

Quantization reduces the numerical precision used to store and compute model
weights and activations, for example converting 32-bit floating point (fp32)
weights to 16-bit (fp16/bf16) or 8-bit/4-bit integers (int8/int4).

- Post-Training Quantization (PTQ): applied after training, fast but can lose
  more accuracy on sensitive layers.
- Quantization-Aware Training (QAT): the model is fine-tuned while simulating
  quantization noise, usually preserving more accuracy at the cost of extra
  training time.

Quantization keeps the number of parameters fixed and shrinks each parameter's
footprint. It is complementary to structural compression methods like pruning
or tensor-network decomposition, and is often combined with them.
