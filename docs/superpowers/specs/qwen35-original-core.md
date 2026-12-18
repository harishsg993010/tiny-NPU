# Qwen3.5 on the original tiny-NPU

Run the real-weight Qwen3.5-0.8B first-four-layer slice (linear/linear/linear/full)
on the existing Graph Mode RTL, using the original 16×16 array, Graph ISA,
DMA and 64 KiB SRAM0. Host code looks up embeddings and picks tokens from
device logits. Keep convolution history, DeltaNet state and the full-attention
KV cache in SRAM across steps. Stage weights and reuse scratch buffers so the
current memory and descriptor limits remain in force.

First acceptance milestone: layer 0 Gated DeltaNet, driven with real embedding
rows over multiple token positions, including the causal convolution, gates,
recurrence and output projection. Compare output, convolution history and
recurrent state against the Hugging Face slice supplied the same token IDs.
The original Graph wrapper must execute the test with no reset or host-side
state writes between token positions. Complete slice acceptance additionally
requires all four layers, final norm and tied head, a 32-position run, and
regression coverage for the original Qwen and ONNX paths.

`onnx_sim_top` is the existing integration for the real Graph engines. This
work is verified in simulation; the AXI `rtl/top.sv` wiring is a separate scope.
