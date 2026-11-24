/*
 * OmniSubOperator keyHasher micro-operator — engine-side glue
 * (design doc §6.6 Block 3: OmniOperator integration).
 *
 * Declares the external batch-hash functions injected into
 * TaperHashTableBase via SetOmniSubOpBatchHash(). The implementations
 * live in omni_subop_hash_hook.cpp (compiled into the operator library
 * with the OmniSubOperator C ABI visible); this header is
 * declaration-only so that any translation unit instantiating the
 * injection (aggregation/join handlers, their tests) needs neither the
 * OmniSubOperator headers nor a direct link against libomni_subop —
 * the symbols resolve from the operator shared library.
 *
 * Math: single FIXED column, PACK_FIXED combine — per row the kernel
 * packs [1B flag + key bytes] and applies XXH3-64 (opDev-equivalent).
 * The n=1 call made by TaperHashTableBase::Hash() (rehash /
 * single-key operate) goes through the same kernel path, so batch and
 * scalar hashes are identical by construction (same-table-same-source,
 * design §7).
 *
 * Only usable when OMNI_SUBOP_ENABLED is defined. The whole body is
 * guarded, so includers do not need their own #ifdef around the
 * include.
 */

#ifndef OMNI_RUNTIME_OP_OMNI_SUBOP_HASH_HOOK_H
#define OMNI_RUNTIME_OP_OMNI_SUBOP_HASH_HOOK_H

#ifdef OMNI_SUBOP_ENABLED

#include <stdint.h>

namespace omniruntime {
namespace op {
namespace omni_subop {

/*
 * External batch hash for a flat array of fixed-width integer keys.
 * Signature matches TaperHashTableBase::OmniSubOpBatchHashFn:
 *   bool (*)(const Key*, uint32_t, uint64_t*)
 *
 * Returns true on OMNI_SUBOP_OK. Any failure is FATAL for the caller:
 * covered tables have no per-batch fallback (design doc §7 — native
 * math differs, recomputing would corrupt the table).
 */
bool FixedKeyBatchHash32(const int32_t* keys, uint32_t numRows, uint64_t* outHashes);
bool FixedKeyBatchHash64(const int64_t* keys, uint32_t numRows, uint64_t* outHashes);

} /* namespace omni_subop */
} /* namespace op */
} /* namespace omniruntime */

#endif /* OMNI_SUBOP_ENABLED */

#endif /* OMNI_RUNTIME_OP_OMNI_SUBOP_HASH_HOOK_H */
