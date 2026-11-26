/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2024. All rights reserved.
 * Description: OmniSubOperator int64 SUM hook declarations.
 *
 * This header is declaration-only and does not expose OmniSubOperator adapter
 * or kernel types. The single hook TU owns that dependency.
 */
#ifndef OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H
#define OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H

#include <cstdint>
#include <vector>

#include "aggregator.h"

namespace omniruntime {
namespace op {
namespace omni_subop_hook {

struct Int64SumCallbacks {
    void *context = nullptr;
    int64_t (*valueAt)(void *, int32_t row) = nullptr;
    bool (*nullAt)(void *, int32_t row) = nullptr;
    int64_t *(*stateValueAt)(void *, int32_t row) = nullptr;
    bool (*stateInitializedAt)(void *, int32_t row) = nullptr;
    void (*markStateInitializedAt)(void *, int32_t row) = nullptr;
};

bool Int64SumRawGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks);

bool Int64SumMergeGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks);

bool Int64SumRawSingle(int32_t rowCount, int64_t *state, bool *initialized,
    const Int64SumCallbacks &callbacks);

} // namespace omni_subop_hook
} // namespace op
} // namespace omniruntime

#endif // OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H
