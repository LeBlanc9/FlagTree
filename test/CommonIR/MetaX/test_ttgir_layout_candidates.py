"""Exercise the optional post-TTGIR generator without running the earlier passes again."""
import pytest
import triton
import triton.language as tl
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "metax" or not ENABLED, reason="requires MetaX CommonIR")


@triton.jit
def _add(a, b, y, n):
    x = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    tl.store(y + x, tl.load(a + x, x < n) + tl.load(b + x, x < n), x < n)


def _optimized_add():
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, make_backend

    backend = make_backend(GPUTarget("maca", 80, 64))
    options = backend.parse_options({"num_warps": 4})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    attrs = {(i, ): [["tt.divisibility", 16]] for i in range(4)}
    src = ASTSource(_add, {"a": "*fp32", "b": "*fp32", "y": "*fp32", "n": "i32"}, attrs=attrs)
    mod = backend.make_ir(src, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    mod = backend.make_ttir(mod, {}, options)
    return backend.make_ttgir(mod, {}, options, 80)


def test_connected_loads_change_together():
    from triton._C.libtriton import metax

    mod = _optimized_add()
    before = mod.str()
    generate = metax.layout_tune.generate_ttgir_layout_candidates
    candidates = generate(mod)
    assert mod.str() == before
    assert candidates[0]["region"] == -1
    assert generate(mod, max_alternatives=0) == candidates[:1]
    assert generate(mod, max_alternatives=1) == candidates[:2]
    assert len(candidates) == 3
    for candidate, width in zip(candidates, [4, 2, 1]):
        text = candidate["ttgir"]
        assert f"sizePerThread = [{width}]" in text
        assert text.count("tt.load ") == 2 and text.count("tt.store ") == 1
        assert "ttg.convert_layout" not in text


def test_explicit_loads_are_fixed(tmp_path):
    from triton._C.libtriton import ir, metax
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import IRSource, make_backend

    generate = metax.layout_tune.generate_ttgir_layout_candidates
    original = generate(_optimized_add(), 0)[0]["ttgir"]
    lines = [
        line.replace(" : tensor", " {tile.explicit_memory_encoding = #blocked} : tensor")
        if "tt.load " in line else line for line in original.splitlines()
    ]
    path = tmp_path / "explicit.ttgir"
    path.write_text("\n".join(lines))
    backend = make_backend(GPUTarget("maca", 80, 64))
    ctx = ir.context()
    mod = IRSource(str(path), ctx, backend).module
    default, = generate(mod)
    assert default["ttgir"].count("tile.explicit_memory_encoding") == 2


def test_candidates_run_on_device(tmp_path):
    import torch
    from triton._C.libtriton import metax

    n = 4112
    a = torch.randn(n, device="cuda")
    b = torch.randn_like(a)
    for i, candidate in enumerate(metax.layout_tune.generate_ttgir_layout_candidates(_optimized_add())):
        path = tmp_path / f"add-{i}.ttgir"
        path.write_text(candidate["ttgir"])
        kernel = triton.compile(str(path))
        out = torch.full_like(a, float("nan"))
        kernel[(triton.cdiv(n, 2048), 1, 1)](a, b, out, n)
        torch.testing.assert_close(out, a + b, rtol=0, atol=0)


def test_two_independent_warp_grid_choices(tmp_path):
    from triton._C.libtriton import ir, metax
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import IRSource, make_backend

    # The argument and return types are fixed. Each load needs two conversions
    # when the generator moves one factor of two to the other warp dimension.
    path = tmp_path / "split.ttgir"
    path.write_text("""
#b = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @split(%a: tensor<128x128x!tt.ptr<f32>, #b>, %b: tensor<128x128x!tt.ptr<f32>, #b>)
      -> (tensor<128x128xf32, #b>, tensor<128x128xf32, #b>) {
    %x = tt.load %a : tensor<128x128x!tt.ptr<f32>, #b>
    %y = tt.load %b : tensor<128x128x!tt.ptr<f32>, #b>
    tt.return %x, %y : tensor<128x128xf32, #b>, tensor<128x128xf32, #b>
  }
}
""")
    ctx = ir.context()
    backend = make_backend(GPUTarget("maca", 80, 64))
    mod = IRSource(str(path), ctx, backend).module
    variants = metax.layout_tune.generate_ttgir_layout_candidates(mod)
    assert [v["region"] for v in variants] == [-1, 0, 1]
    assert len({v["ttgir"] for v in variants}) == 3
    for variant in variants[1:]:
        assert "warpsPerCTA = [2, 2]" in variant["layout"]
        assert variant["ttgir"].count("ttg.convert_layout") == 2
