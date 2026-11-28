/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2024. All rights reserved.
 * Description: OmniSubOperator aggregate hook declarations.
 *
 * This header is intentionally declaration-only: it neither includes
 * OmniSubOperator adapters/kernels nor exposes libomni_subop types. The single
 * implementation TU, omni_subop_aggregate_hook.cpp, owns that dependency.
 */
#ifndef OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H
#define OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H

#include <cstdint>
#include <vector>

#include "aggregator.h"

namespace omniruntime {
namespace op {
namespace omni_subop_hook {

struct CountCallbacks {
    void *context = nullptr;
    bool (*nullAt)(void *, int32_t row) = nullptr;
    int64_t (*partialAt)(void *, int32_t row) = nullptr;
};

struct Int64SumCallbacks {
    void *context = nullptr;
    int64_t (*valueAt)(void *, int32_t row) = nullptr;
    bool (*nullAt)(void *, int32_t row) = nullptr;
    int64_t *(*stateValueAt)(void *, int32_t row) = nullptr;
    bool (*stateInitializedAt)(void *, int32_t row) = nullptr;
    void (*markStateInitializedAt)(void *, int32_t row) = nullptr;
};

#if defined(__SIZEOF_INT128__)
__extension__ using DecimalInt128 = __int128;
#else
struct DecimalInt128 {
    uint64_t low = 0;
    int64_t high = 0;
};
#endif

struct DecimalState {
    DecimalInt128 sum = 0;
    int64_t overflow = 0;
    int64_t count = 0;
    bool invalid = false;
};

struct DecimalSumCallbacks {
    void *context = nullptr;
    DecimalInt128 (*valueAt)(void *, int32_t row) = nullptr;
    bool (*nullAt)(void *, int32_t row) = nullptr;
    DecimalState (*loadStateAt)(void *, int32_t row) = nullptr;
    void (*storeStateAt)(void *, int32_t row, DecimalState state) = nullptr;
};

struct MinMaxState {
    int64_t value = 0;
    bool initialized = false;
};

struct MinMaxCallbacks {
    void *context = nullptr;
    int64_t (*valueAt)(void *, int32_t row) = nullptr;
    bool (*nullAt)(void *, int32_t row) = nullptr;
    MinMaxState (*loadStateAt)(void *, int32_t row) = nullptr;
    void (*storeStateAt)(void *, int32_t row, MinMaxState state) = nullptr;
};

bool CountRawGrouped(const std::vector<AggregateState *> &rowStates, bool countAll,
    const CountCallbacks &callbacks, uint32_t stateOffset);

bool CountMergeGrouped(const std::vector<AggregateState *> &rowStates,
    const CountCallbacks &callbacks, uint32_t stateOffset);

bool CountRawSingle(int32_t rowCount, int64_t *state, bool countAll,
    const CountCallbacks &callbacks);

bool CountMergeSingle(int32_t rowCount, int64_t *state,
    const CountCallbacks &callbacks);

bool Int64SumRawGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks);

bool Int64SumMergeGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks);

bool Int64SumRawSingle(int32_t rowCount, int64_t *state, bool *initialized,
    const Int64SumCallbacks &callbacks);

bool DecimalSumRawGrouped(const std::vector<AggregateState *> &rowStates,
    uint32_t stateOffset, const DecimalSumCallbacks &callbacks);

bool MinMaxRawGrouped(const std::vector<AggregateState *> &rowStates,
    uint32_t stateOffset, bool isMax, const MinMaxCallbacks &callbacks);

} // namespace omni_subop_hook
} // namespace op
} // namespace omniruntime

#endif // OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_HOOK_H
