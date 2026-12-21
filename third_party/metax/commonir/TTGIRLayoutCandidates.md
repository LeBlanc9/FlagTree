# Explore blocked layouts after TTGIR optimization

Build the MetaX backend with CommonIR enabled. The generator is opt-in and leaves the input module and the default JIT pipeline intact. The existing MMA tuner still operates on TTIR.

For a saved MetaX kernel targeting capability 80, run the following in a fresh output directory.

```python
from pathlib import Path
from triton._C.libtriton import ir, metax
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import IRSource, make_backend

target = GPUTarget("maca", 80, 64)
ctx = ir.context()
source = IRSource("kernel.ttgir", ctx, make_backend(target))
plans = metax.layout_tune.generate_ttgir_layout_candidates(source.module, max_alternatives=8)
for i, plan in enumerate(plans):
    Path(f"candidate-{i}.ttgir").write_text(plan["ttgir"])
    print(i, plan["region"], plan["layout"])
```

Entry zero contains the original module printed by MLIR. The budget counts additional modules. Each subsequent entry changes one connected region. Region IDs are local to this invocation. Use the same target, launch parameters and backend options when compiling the resulting TTGIR. The generator verifies MLIR only. Check numerical results before timing a candidate.

## Search rule

1. Start from a nonvolatile blocked tensor load of rank one or two on a single CTA with 64 threads per warp. Follow same-shape, same-encoding tensor edges inside its block through supported address calculations, arithmetic, loads and stores.
2. Limit contiguous elements per thread using the most restrictive access in the region, mask alignment and tile shape. Propose powers of two within that limit. In two dimensions also try shifting one factor of two between the warp grid axes while retaining the original vector width.
3. Skip mappings equivalent on this shape. Visit regions in round-robin order, materializing one change at a time on a clone. Convert incoming tensors once per value and restore outgoing types for external uses. The number of local choices grows additively.
4. Preserve explicitly marked operations. For kernels with user layout constraints, call the generator before CommonIR clears layout hints. A serialized module that has already lost its markers cannot recover those constraints.

This first implementation leaves MMA, shared memory, pipeline decisions and loop signatures in place. A conversion at a region boundary can introduce extra communication. The output order is deterministic exploration order and carries no performance prediction.

Run `python -m pytest -q test/CommonIR/MetaX/test_ttgir_layout_candidates.py` with a matching MetaX build. Use `-k 'not on_device'` to exercise the compiler without a device.
