#include "omni_subop_aggregate_hook.h"

#ifdef OMNI_SUBOP_INT64_SUM_ENABLED

#include <string>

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

bool CheckSumStatus(int32_t status)
{
    if (status == omni::subop::SUM_OK) {
        return true;
    }
    if (status == omni::subop::SUM_UNSUPPORTED ||
        status == omni::subop::SUM_INVALID_ARGUMENT) {
        return false;
    }
    ThrowFatalStatus("int64 SUM", status);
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

} // namespace omni_subop_hook
} // namespace op
} // namespace omniruntime

#endif // OMNI_SUBOP_INT64_SUM_ENABLED
