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

#include <limits>
#include <string.h>

#include "kernel/hash_keys_batch.h" /* OmniSubOperator kernel C ABI */
#include "util/compiler_util.h"

/* omniruntime adapter: DecodedVector/RowContainer -> C ABI translation.
 * Installed by the OmniSubOperator build (include/adapters/omniruntime). */
#include "adapters/omniruntime/HashKeysBatch.h"

#include "operator/hashmap/row_container.h"
#include "type/data_type.h"
#include "vector/decoded_vector.h"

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

/* Shared body: prepared KeyColumn[] -> kernel call. */
inline bool KeyColumnsHashImpl(const OmniSubOpKeyColumn* columns, int32_t numKeys,
                               int32_t numRows, OmniSubOpCombine combine,
                               uint64_t* outHashes)
{
    /* numRows is int32_t, so the old `numRows > INT32_MAX` guard here was
     * dead code. The caller-facing contract is preserved by OMNI_CHECKing
     * every SerKeyBatchHash* call site ("covered table has no fallback"):
     * returning false makes those call sites fail loudly instead of
     * silently re-hashing with the native fold (which would split the
     * hash family on that table, design doc §7). */
    OmniSubOpHashKeysArgs args;
    args.num_rows = numRows;
    args.active_rows = nullptr;
    args.keys = columns;
    args.num_keys = numKeys;
    args.algo = OMNI_SUBOP_HASH_XXH3;
    args.combine = combine;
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

bool SerKeySchemaCovered(const std::vector<int32_t>& keyTypeIds)
{
    /* global qualification: the adapter's namespace is top-level
     * omni_subop::omniruntime_adapter, which the enclosing
     * omniruntime::op::omni_subop would otherwise shadow */
    return ::omni_subop::omniruntime_adapter::IsCoveredSerKeySchema(keyTypeIds);
}

bool SerKeyBatchHash(const omniruntime::vec::DecodedVector* decodedCols,
                     const std::vector<int32_t>& keyTypeIds,
                     int32_t rowBegin,
                     int32_t numRows,
                     uint64_t* outHashes)
{
    /* global qualification — see SerKeySchemaCovered */
    using namespace ::omni_subop::omniruntime_adapter;
    /* keyTypeIds.size() is size_t; the real truncation risk is here, not
     * in the (int32_t) numRows guard removed above. PR #917 review #6. */
    if (UNLIKELY(keyTypeIds.size() >
                 static_cast<size_t>(std::numeric_limits<int32_t>::max()))) {
        return false;
    }
    SerKeyScratch scratch;
    OmniSubOpCombine combine = FillSerKeyColumns(decodedCols, keyTypeIds,
                                                 rowBegin, numRows, scratch);
    return KeyColumnsHashImpl(scratch.columns.data(),
                              static_cast<int32_t>(keyTypeIds.size()),
                              numRows, combine, outHashes);
}

bool SerKeyBatchHashFromRows(char* const* rows,
                             int32_t numRows,
                             const omniruntime::op::RowContainer* rowContainer,
                             const std::vector<int32_t>& keyColIndices,
                             const std::vector<int32_t>& keyTypeIds,
                             const std::function<std::string_view(int32_t, int32_t)>& varcharAt,
                             uint64_t* outHashes)
{
    /* global qualification — see SerKeySchemaCovered */
    using namespace ::omni_subop::omniruntime_adapter;
    /* Same size_t -> int32_t truncation guard as SerKeyBatchHash
     * (PR #917 review #6). */
    if (UNLIKELY(keyTypeIds.size() >
                 static_cast<size_t>(std::numeric_limits<int32_t>::max()))) {
        return false;
    }
    SerKeyScratch scratch;

    auto isNullAt = [&](int32_t col, int32_t row) -> bool {
        auto column = rowContainer->ColumnAt(keyColIndices[col]);
        return RowContainer::IsNullAt(rows[row], column.NullByte(), column.NullMask());
    };
    auto fixedValueAt = [&](int32_t col, int32_t row, void* dst) -> void {
        auto column = rowContainer->ColumnAt(keyColIndices[col]);
        memcpy(dst, rows[row] + column.Offset(),
               static_cast<size_t>(FixedElementSize(keyTypeIds[col])));
    };

    OmniSubOpCombine combine = FillSerKeyColumnsFromRows(
        numRows, keyTypeIds, scratch, isNullAt, fixedValueAt, varcharAt);
    return KeyColumnsHashImpl(scratch.columns.data(),
                              static_cast<int32_t>(keyTypeIds.size()),
                              numRows, combine, outHashes);
}

} /* namespace omni_subop */
} /* namespace op */
} /* namespace omniruntime */

#endif /* OMNI_SUBOP_ENABLED */
