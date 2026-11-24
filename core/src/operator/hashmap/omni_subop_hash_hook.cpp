/*
 * OmniSubOperator keyHasher micro-operator — engine-side glue
 * implementation (design doc §6.6 Block 3: OmniOperator integration).
 *
 * This is the ONLY translation unit in the engine that includes the
 * OmniSubOperator C ABI headers; every other file sees only the
 * declarations in omni_subop_hash_hook.h. Compiled into the operator
 * library, which links libomni_subop (CMake: OMNI_SUBOP_ENABLED +
 * OMNI_SUBOP_ROOT).
 */

#include "operator/hashmap/omni_subop_hash_hook.h"

#ifdef OMNI_SUBOP_ENABLED

#include "hash_keys_batch.h" /* OmniSubOperator kernel C ABI */
#include "util/compiler_util.h"

namespace omniruntime {
namespace op {
namespace omni_subop {

namespace {

/* Shared body: flat FIXED column -> C ABI KeyColumn -> kernel call. */
template <typename T>
inline bool FixedKeyBatchHashImpl(const T* keys, uint32_t numRows, uint64_t* outHashes)
{
    if (UNLIKELY(numRows > static_cast<uint32_t>(INT32_MAX))) {
        return false;
    }
    OmniSubOpKeyColumn col;
    col.col_type = OMNI_SUBOP_COL_FIXED;
    col.element_size = static_cast<int32_t>(sizeof(T));
    col.layout = OMNI_SUBOP_KEY_FLAT;
    col.values = keys;
    col.indices = nullptr;
    col.dict_size = 0;
    col.nulls = nullptr;
    col.has_nulls = 0;

    OmniSubOpHashKeysArgs args;
    args.num_rows = static_cast<int32_t>(numRows);
    args.active_rows = nullptr;
    args.keys = &col;
    args.num_keys = 1;
    args.algo = OMNI_SUBOP_HASH_XXH3;
    args.combine = OMNI_SUBOP_COMBINE_PACK_FIXED;
    args.hashes = outHashes;

    OmniSubOpHashKeysResult result = {};
    return omni_subop_hash_keys_batch(&args, &result) == OMNI_SUBOP_OK;
}

} /* anonymous namespace */

bool FixedKeyBatchHash32(const int32_t* keys, uint32_t numRows, uint64_t* outHashes)
{
    return FixedKeyBatchHashImpl(keys, numRows, outHashes);
}

bool FixedKeyBatchHash64(const int64_t* keys, uint32_t numRows, uint64_t* outHashes)
{
    return FixedKeyBatchHashImpl(keys, numRows, outHashes);
}

} /* namespace omni_subop */
} /* namespace op */
} /* namespace omniruntime */

#endif /* OMNI_SUBOP_ENABLED */
