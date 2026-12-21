// MIT License
//
// Copyright (c) 2026 The FlagOS Contributors

#include "triton/Conversion/CommonIRToTTGIR/TTGIRLayoutCandidates.h"
#include "mlir-ext/Dialect/CommonIR/IR/LayoutHintAttrs.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::triton::metax {
namespace {
namespace ttg = mlir::triton::gpu;
using Blocked = ttg::BlockedEncodingAttr;

struct LoadRegion {
  llvm::SetVector<Operation *> ops;
  SmallVector<Blocked> choices;
};

template <typename T> std::string printIR(T value) {
  std::string text;
  llvm::raw_string_ostream os(text);
  value.print(os);
  return text;
}

// Only traverse operations whose tensors can all be retagged together.
// A tensor constant has a typed attribute and is treated as an input edge.
bool canRetag(Operation *op, RankedTensorType anchor) {
  if (!isa<LoadOp, StoreOp, AddPtrOp, MakeRangeOp, SplatOp>(op) &&
      !(op->hasTrait<OpTrait::Elementwise>() &&
        isa<arith::ArithDialect, math::MathDialect>(op->getDialect())))
    return false;
  if (auto load = dyn_cast<LoadOp>(op); load && load.getIsVolatile())
    return false;
  if (isa<LoadOp, StoreOp>(op)) {
    Attribute pinned;
    if (failed(tile::inferExplicitMemoryEncoding(op, pinned)) || pinned)
      return false;
  }
  if (llvm::any_of(op->getResults(), tile::getExplicitValueEncoding))
    return false;
  auto compatible = [&](Type t) {
    auto tensor = dyn_cast<RankedTensorType>(t);
    return !tensor || (tensor.getShape() == anchor.getShape() &&
                       tensor.getEncoding() == anchor.getEncoding());
  };
  return llvm::all_of(op->getOperandTypes(), compatible) &&
         llvm::all_of(op->getResultTypes(), compatible);
}

LoadRegion collectRegion(LoadOp seed) {
  LoadRegion region;
  auto type = cast<RankedTensorType>(seed.getType());
  auto visit = [&](Operation *op) {
    if (op && op->getBlock() == seed->getBlock() && canRetag(op, type))
      region.ops.insert(op);
  };
  visit(seed);
  for (size_t i = 0; i < region.ops.size(); ++i) {
    Operation *op = region.ops[i];
    for (Value operand : op->getOperands())
      if (isa<RankedTensorType>(operand.getType()))
        visit(operand.getDefiningOp());
    for (Value result : op->getResults())
      if (isa<RankedTensorType>(result.getType()))
        for (Operation *user : result.getUsers())
          visit(user);
  }
  return region;
}

void proposeLayouts(LoadRegion &region, RankedTensorType type,
                    ModuleAxisInfoAnalysis &axis) {
  auto base = cast<Blocked>(type.getEncoding());
  if (llvm::any_of(type.getShape(),
                   [](int64_t n) { return n <= 0 || !llvm::isPowerOf2_64(n); }))
    return;
  auto shape = ttg::getShapePerCTA(type);
  SmallVector<unsigned> order(base.getOrder());
  unsigned dim = order.front();
  SmallVector<unsigned> sizes(base.getSizePerThread());
  auto add = [&](Blocked candidate) {
    auto linear = ttg::toLinearLayout(type.getShape(), candidate);
    if (linear == ttg::toLinearLayout(type) ||
        llvm::any_of(region.choices, [&](Blocked old) {
          return linear == ttg::toLinearLayout(type.getShape(), old);
        }))
      return;
    region.choices.push_back(candidate);
  };

  // Reuse Coalesce's alignment/contiguity analysis. Explore narrower accesses
  // as well, without changing the CTA or the lane/warp assignment.
  unsigned limit =
      shape[dim] / base.getThreadsPerWarp()[dim] / base.getWarpsPerCTA()[dim];
  for (auto *op : region.ops) {
    if (!isa<LoadOp, StoreOp>(op))
      continue;
    Value ptr = getMemAccessPtr(op);
    auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
    if (!ptrType || !isa<PointerType>(ptrType.getElementType()) ||
        !axis.getAxisInfo(ptr))
      return;
    limit = std::min(limit, getNumElementsPerThread(op, order, axis, shape));
    Value mask = isa<LoadOp>(op) ? cast<LoadOp>(op).getMask()
                                 : cast<StoreOp>(op).getMask();
    if (mask)
      limit = std::min(limit, axis.getMaskAlignment(mask));
  }
  for (unsigned width = llvm::bit_floor(limit); width; width /= 2) {
    sizes[dim] = width;
    add(Blocked::get(type.getContext(), sizes, base.getThreadsPerWarp(),
                     base.getWarpsPerCTA(), order, base.getCTALayout()));
  }

  // Local 2-D neighbors: move one factor of two in the warp grid.
  if (type.getRank() == 2) {
    for (unsigned src : {0u, 1u}) {
      unsigned dst = 1 - src;
      SmallVector<unsigned> warps(base.getWarpsPerCTA());
      if (warps[src] < 2 || 2 * warps[dst] * base.getThreadsPerWarp()[dst] *
                                    base.getSizePerThread()[dst] >
                                shape[dst])
        continue;
      warps[src] /= 2;
      warps[dst] *= 2;
      add(Blocked::get(type.getContext(), base.getSizePerThread(),
                       base.getThreadsPerWarp(), warps, order,
                       base.getCTALayout()));
    }
  }
}

// Rewrite only a clone. Restore the original type at every external use.
// One conversion per boundary value suffices because all internal uses are
// in the same block and agree on the encoding.
OwningOpRef<ModuleOp> materialize(ModuleOp module, const LoadRegion &region,
                                  Blocked encoding) {
  IRMapping mapping;
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone(mapping)));
  DenseSet<Operation *> inside;
  for (auto *op : region.ops)
    inside.insert(mapping.lookup(op));
  Block *block = (*inside.begin())->getBlock();
  DenseMap<Value, Value> inputs;
  for (Operation &op : llvm::make_early_inc_range(*block)) {
    if (!inside.contains(&op))
      continue;
    OpBuilder builder(&op);
    for (OpOperand &use : op.getOpOperands()) {
      Value value = use.get();
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || inside.contains(value.getDefiningOp()))
        continue;
      Value &input = inputs[value];
      if (!input)
        input = ttg::ConvertLayoutOp::create(
            builder, op.getLoc(), type.cloneWithEncoding(encoding), value);
      use.set(input);
    }
    builder.setInsertionPointAfter(&op);
    for (Value result : op.getResults()) {
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type)
        continue;
      result.setType(type.cloneWithEncoding(encoding));
      SmallVector<OpOperand *> outside;
      for (auto &use : result.getUses())
        if (!inside.contains(use.getOwner()))
          outside.push_back(&use);
      if (!outside.empty()) {
        Value back =
            ttg::ConvertLayoutOp::create(builder, op.getLoc(), type, result);
        for (auto *use : outside)
          use->set(back);
      }
    }
  }
  return clone;
}
} // namespace

std::vector<TTGIRLayoutCandidate>
generateTTGIRLayoutCandidates(ModuleOp module, unsigned maxAlternatives) {
  std::vector<TTGIRLayoutCandidate> result{{-1, "default", printIR(module)}};
  if (!maxAlternatives || ttg::TritonGPUDialect::getNumCTAs(module) != 1 ||
      ttg::TritonGPUDialect::getThreadsPerWarp(module) != 64)
    return result;

  ModuleAxisInfoAnalysis axis(module);
  DenseSet<Operation *> seen;
  std::vector<LoadRegion> regions;
  module.walk([&](LoadOp load) {
    auto type = dyn_cast<RankedTensorType>(load.getType());
    if (!type || type.getRank() < 1 || type.getRank() > 2 ||
        !type.hasStaticShape() ||
        !isa_and_nonnull<Blocked>(type.getEncoding()) || seen.contains(load) ||
        !canRetag(load, type))
      return;
    auto region = collectRegion(load);
    seen.insert(region.ops.begin(), region.ops.end());
    proposeLayouts(region, type, axis);
    if (!region.choices.empty())
      regions.push_back(std::move(region));
  });

  // Round-robin across regions. Never form the Cartesian product.
  for (size_t i = 0;; ++i) {
    bool done = true;
    for (auto [index, region] : llvm::enumerate(regions)) {
      if (i >= region.choices.size())
        continue;
      done = false;
      auto layout = region.choices[i];
      auto clone = materialize(module, region, layout);
      if (succeeded(verify(*clone)))
        result.push_back({static_cast<int>(index), printIR(Attribute(layout)),
                          printIR(*clone)});
      if (result.size() > maxAlternatives)
        return result;
    }
    if (done)
      return result;
  }
}
} // namespace mlir::triton::metax
