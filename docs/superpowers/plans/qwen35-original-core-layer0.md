# Qwen3.5 Original-Core Layer 0 Implementation Plan

**Goal:** Verify real-weight Gated DeltaNet over several token positions on the original Graph Mode datapath.

**Architecture:** Use the existing Graph instruction stream, DMA, SRAM, and matrix engines. Extend the existing elementwise path for FP16 and a data-driven activation table. A serial program runs each token in order while reusing scratch and retaining the previous convolution samples and recurrent state.

**Tech stack:** SystemVerilog, Verilator, Python, NumPy, Transformers 5.3.0.

- [x] Assemble a Graph RTL fixture for FP16 vector arithmetic, scalar broadcast and table lookup in `python/tests/test_graph_fp16_vector.py`; run against the baseline `onnx_smoke_sim` and confirm the missing operation is rejected.
- [x] Add the generic operations in `rtl/graph/graph_dispatch.sv` and mirror the lookup opcode in both host ISA definitions. Rebuild `onnx_smoke_sim` and rerun the fixture.
- [x] Fix floating-point K-tile merges and preserve small FP16 products and results, with standalone RTL fixtures for the arithmetic failures.
- [x] In `python/tools/qwen35_graph_demo.py`, stage layer 0 weights once, reuse token scratch slots, and update the original SRAM state with Graph instructions. Use GEMM for projection, vector reduction, state-vector products and the outer product. Export each token's attention output and the final state for verification.
- [x] Reload program SRAM in pages without resetting the device. Verify data SRAM retention with a two-page fixture and run the real-weight layer over 32 positions.
- [x] Run the real-checkpoint test in `python/tests/test_qwen35_graph.py` with `ONNX_SMOKE_SIM` and `QWEN35_CHECKPOINT`. Compare against the Hugging Face attention output and persisted states, rerun Qwen3 and the existing ONNX regressions, and document the validated scope in `README.md`.
