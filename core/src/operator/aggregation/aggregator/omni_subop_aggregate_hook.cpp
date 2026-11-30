#include "omni_subop_aggregate_hook.h"

#ifdef OMNI_SUBOP_ENABLED

#include <string>

#include "adapters/omniruntime/CountBatch.h"
#include "adapters/omniruntime/DecimalSumBatch.h"
#include "adapters/omniruntime/MinMaxBatch.h"
#include "adapters/omniruntime/SumBatch.h"
#include "util/omni_exception.h"

namespace omniruntime {
namespace op {
namespace omni_subop_hook {
namespace {

[[noreturn]] void ThrowFatalStatus(const char *operation, int32_t status)
{
    throw omniruntime::exception::OmniException("OMNI_SUBOP_AGGREGATE_ERROR",
        std::string("OmniSubOperator ") + operation +
            " hook rejected the batch with status " + std::to_string(status));
}

bool CheckCountStatus(int32_t status)
{
    if (status == OMNI_SUBOP_COUNT_OK) {
        return true;
    }
    if (status == OMNI_SUBOP_COUNT_INVALID_ARGUMENT ||
        status == OMNI_SUBOP_COUNT_UNSUPPORTED_ENCODING) {
        return false;
    }
    ThrowFatalStatus("count", status);
}

bool CheckSumStatus(int32_t status)
{
    if (status == omni::subop::SUM_OK) {
        return true;
    }
    if (status == omni::subop::SUM_UNSUPPORTED) {
        return false;
    }
    ThrowFatalStatus("SUM", status);
}

void RequireCallbacks(bool present, const char *operation)
{
    if (!present) {
        throw omniruntime::exception::OmniException("OMNI_SUBOP_HOOK_ERROR",
            std::string("OmniSubOperator ") + operation +
                " hook received incomplete callbacks");
    }
}

} // namespace

bool CountRawGrouped(const std::vector<AggregateState *> &rowStates, bool countAll,
    const CountCallbacks &callbacks, uint32_t stateOffset)
{
    RequireCallbacks(callbacks.nullAt != nullptr, "count raw grouped");
    OmniSubOpCountResult result{};
    const auto status = omni::subop::omniruntime::CountRawBatch(
        rowStates, countAll,
        [&](std::size_t row) {
            return callbacks.nullAt(callbacks.context, static_cast<int32_t>(row));
        },
        stateOffset, &result);
    return CheckCountStatus(status);
}

bool CountMergeGrouped(const std::vector<AggregateState *> &rowStates,
    const CountCallbacks &callbacks, uint32_t stateOffset)
{
    RequireCallbacks(callbacks.nullAt != nullptr && callbacks.partialAt != nullptr,
        "count merge grouped");
    OmniSubOpCountResult result{};
    const auto status = omni::subop::omniruntime::CountMergeBatch(
        rowStates,
        [&](std::size_t row) {
            return callbacks.nullAt(callbacks.context, static_cast<int32_t>(row));
        },
        [&](std::size_t row) {
            return callbacks.partialAt(callbacks.context, static_cast<int32_t>(row));
        },
        stateOffset, &result);
    return CheckCountStatus(status);
}

bool CountRawSingle(int32_t rowCount, int64_t *state, bool countAll,
    const CountCallbacks &callbacks)
{
    RequireCallbacks(state != nullptr && callbacks.nullAt != nullptr,
        "count raw single");
    OmniSubOpCountResult result{};
    const auto status = omni::subop::omniruntime::CountRawSingleGroup(
        rowCount, state, countAll,
        [&](std::size_t row) {
            return callbacks.nullAt(callbacks.context, static_cast<int32_t>(row));
        },
        &result);
    return CheckCountStatus(status);
}

bool CountMergeSingle(int32_t rowCount, int64_t *state,
    const CountCallbacks &callbacks)
{
    RequireCallbacks(state != nullptr && callbacks.nullAt != nullptr &&
        callbacks.partialAt != nullptr, "count merge single");
    OmniSubOpCountResult result{};
    const auto status = omni::subop::omniruntime::CountMergeSingleGroup(
        rowCount, state,
        [&](std::size_t row) {
            return callbacks.nullAt(callbacks.context, static_cast<int32_t>(row));
        },
        [&](std::size_t row) {
            return callbacks.partialAt(callbacks.context, static_cast<int32_t>(row));
        },
        &result);
    return CheckCountStatus(status);
}

bool Int64SumRawGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks)
{
    RequireCallbacks(callbacks.valueAt != nullptr && callbacks.nullAt != nullptr &&
        callbacks.stateValueAt != nullptr && callbacks.stateInitializedAt != nullptr &&
        callbacks.markStateInitializedAt != nullptr, "int64 SUM raw grouped");
    const auto status = omni::subop::omniruntime::SumRawGrouped(
        rowCount,
        [&](int32_t row) { return callbacks.valueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.nullAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.stateValueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.stateInitializedAt(callbacks.context, row); },
        [&](int32_t row) { callbacks.markStateInitializedAt(callbacks.context, row); },
        nullptr);
    return CheckSumStatus(status);
}

bool Int64SumMergeGrouped(int32_t rowCount, const Int64SumCallbacks &callbacks)
{
    RequireCallbacks(callbacks.valueAt != nullptr && callbacks.nullAt != nullptr &&
        callbacks.stateValueAt != nullptr && callbacks.stateInitializedAt != nullptr &&
        callbacks.markStateInitializedAt != nullptr, "int64 SUM merge grouped");
    const auto status = omni::subop::omniruntime::SumMergeGrouped(
        rowCount,
        [&](int32_t row) { return callbacks.valueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.nullAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.stateValueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.stateInitializedAt(callbacks.context, row); },
        [&](int32_t row) { callbacks.markStateInitializedAt(callbacks.context, row); },
        nullptr);
    return CheckSumStatus(status);
}

bool Int64SumRawSingle(int32_t rowCount, int64_t *state, bool *initialized,
    const Int64SumCallbacks &callbacks)
{
    RequireCallbacks(state != nullptr && initialized != nullptr &&
        callbacks.valueAt != nullptr && callbacks.nullAt != nullptr,
        "int64 SUM raw single");
    bool newInitialized = *initialized;
    const auto status = omni::subop::omniruntime::SumRawSingleGroup(
        rowCount,
        [&](int32_t row) { return callbacks.valueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.nullAt(callbacks.context, row); },
        state, *initialized, &newInitialized, nullptr);
    if (CheckSumStatus(status)) {
        *initialized = newInitialized;
        return true;
    }
    return false;
}

bool DecimalSumRawGrouped(const std::vector<AggregateState *> &rowStates,
    uint32_t stateOffset, const DecimalSumCallbacks &callbacks)
{
    RequireCallbacks(callbacks.valueAt != nullptr && callbacks.nullAt != nullptr &&
        callbacks.loadStateAt != nullptr && callbacks.storeStateAt != nullptr,
        "decimal SUM raw grouped");
    const auto status = omni::subop::omniruntime::DecimalSumRawGrouped(
        rowStates, static_cast<int32_t>(stateOffset),
        [&](int32_t row) -> omni::subop::DecimalInt128 {
            return static_cast<omni::subop::DecimalInt128>(
                callbacks.valueAt(callbacks.context, row));
        },
        [&](int32_t row) { return callbacks.nullAt(callbacks.context, row); },
        [&](int32_t row) {
            const auto value = callbacks.loadStateAt(callbacks.context, row);
            omni::subop::DecimalSumState state;
            state.sum = static_cast<omni::subop::DecimalInt128>(value.sum);
            state.overflow = value.overflow;
            state.count = value.count;
            state.invalid = value.invalid;
            return state;
        },
        [&](int32_t row, omni::subop::DecimalSumState state) {
            DecimalState value;
            value.sum = static_cast<DecimalInt128>(state.sum);
            value.overflow = state.overflow;
            value.count = state.count;
            value.invalid = state.invalid;
            callbacks.storeStateAt(callbacks.context, row, value);
        },
        omni::subop::DECIMAL_SUM_STRICT_NULL, nullptr);
    return CheckSumStatus(status);
}

bool MinMaxRawGrouped(const std::vector<AggregateState *> &rowStates,
    uint32_t stateOffset, bool isMax, const MinMaxCallbacks &callbacks)
{
    RequireCallbacks(callbacks.valueAt != nullptr && callbacks.nullAt != nullptr &&
        callbacks.loadStateAt != nullptr && callbacks.storeStateAt != nullptr,
        "int64 min/max raw grouped");
    const auto status = omni::subop::omniruntime::MinMaxRawGrouped(
        rowStates, static_cast<int32_t>(stateOffset),
        [&](int32_t row) { return callbacks.valueAt(callbacks.context, row); },
        [&](int32_t row) { return callbacks.nullAt(callbacks.context, row); },
        [&](int32_t row) {
            const auto value = callbacks.loadStateAt(callbacks.context, row);
            return omni::subop::MinMaxState{value.value, value.initialized};
        },
        [&](int32_t row, omni::subop::MinMaxState state) {
            callbacks.storeStateAt(callbacks.context, row,
                MinMaxState{state.value, state.initialized});
        },
        isMax ? omni::subop::MIN_MAX_MAX : omni::subop::MIN_MAX_MIN, nullptr);
    return CheckSumStatus(status);
}

} // namespace omni_subop_hook
} // namespace op
} // namespace omniruntime

#endif // OMNI_SUBOP_ENABLED
