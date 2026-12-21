#ifndef TRITON_METAX_TTGIR_LAYOUT_CANDIDATES_H
#define TRITON_METAX_TTGIR_LAYOUT_CANDIDATES_H

#include "mlir/IR/BuiltinOps.h"
#include <string>
#include <vector>

namespace mlir::triton::metax {

struct TTGIRLayoutCandidate {
  int region;
  std::string layout;
  std::string ttgir;
};

// The untouched module always comes first (region -1). The budget counts
// alternatives only. Generation does not compile, benchmark or mutate input.
std::vector<TTGIRLayoutCandidate>
generateTTGIRLayoutCandidates(ModuleOp module, unsigned maxAlternatives);

} // namespace mlir::triton::metax

#endif
