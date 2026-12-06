#include "omni_subop_aggregate_v3.h"

#ifdef OMNI_SUBOP_ENABLED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "omni_subop/aggregate/aggregate_v3_provider.h"
#include "operator/aggregation/vector_getter.h"
#include "operator/aggregation/aggregator/min_aggregator.h"
#include "operator/aggregation/aggregator/max_aggregator.h"
#include "operator/aggregation/aggregator/sum_spark_decimal_aggregator.h"
#include "type/data_type.h"
#include "util/config_util.h"
#include "util/omni_exception.h"
#include "vector/unsafe_vector.h"

namespace omniruntime {
namespace op {

enum class Family {
    SumI64,
    Count,
    MinMaxI64,
    DecimalSum
};

struct Entry {
    OmniSubOpSumI64UpdateV3 sum_i64_update = nullptr;
    OmniSubOpSumI64MergeV3 sum_i64_merge;
    OmniSubOpSumI64ExtractV3 sum_i64_extract;
    OmniSubOpCountUpdateV3 count_update;
    OmniSubOpCountMergeV3 count_merge;
    OmniSubOpCountExtractV3 count_extract;
    OmniSubOpMinMaxI64UpdateV3 min_max_update;
    OmniSubOpMinMaxI64MergeV3 min_max_merge;
    OmniSubOpMinMaxI64ExtractV3 min_max_extract;
    OmniSubOpDecimalSumI64UpdateV3 decimal_i64_update;
    OmniSubOpDecimalSumI128UpdateV3 decimal_i128_update;
    OmniSubOpDecimalSumMergeV3 decimal_merge;
    OmniSubOpDecimalSumSoAMergeV3 decimal_soa_merge;
    OmniSubOpDecimalSumPartialExtractV3 decimal_partial_extract;
    OmniSubOpDecimalSumExtractV3 decimal_extract;
};

struct ProviderContext {
    OmniSubOpAggregateProvider *provider = nullptr;

    ~ProviderContext()
    {
        if (provider != nullptr) {
            (void)omni_subop_aggregate_provider_close_v3(provider);
        }
    }
};

using ProviderContextPtr = std::shared_ptr<ProviderContext>;

struct PlanHandle {
    ProviderContextPtr provider;
    Family family = Family::SumI64;
    OmniSubOpAggregatePhase phase = OMNI_SUBOP_PHASE_RAW_UPDATE;
    const void *plan = nullptr;
    const void *releasePlan = nullptr;
    Entry entry{};
    OmniSubOpAggregateMetrics metrics{};

    ~PlanHandle()
    {
        if (releasePlan != nullptr) {
            (void)omni_subop_aggregate_plan_release_v3(
                reinterpret_cast<const OmniSubOpAggregatePlanHeader *>(releasePlan));
        }
    }
};

using PlanHandlePtr = std::shared_ptr<PlanHandle>;

struct AggregateV3PlanSet {
    static constexpr size_t kInitialScratchRows = 4096;

    AggregateV3PlanSet()
    {
        // Input conversion scratch is intentionally absent. Equal-scale decimal
        // paths borrow native layouts directly; scratch is reserved only by an
        // explicit rescaling path.
        decimal_extract_values.reserve(kInitialScratchRows);
        decimal_extract_overflow.reserve(kInitialScratchRows);
        decimal_extract_nulls.reserve(kInitialScratchRows);
        decimal_extract_empty.reserve(kInitialScratchRows);
        decimal_extract_invalid.reserve(kInitialScratchRows);
        i64_extract_nulls.reserve(kInitialScratchRows);
    }

    Family family = Family::SumI64;
    bool partial_output = false;
    bool policy_requires_v3 = false;
    uint32_t plan_flags = 0;
    bool decimal_input_i64 = false;
    // Accumulator/state representation and published result representation are
    // distinct for DECIMAL128 input with a DECIMAL64 result.
    bool decimal_state_i128 = false;
    bool decimal_output_i128 = false;
    bool decimal_partial_output = false;
    OmniSubOpValueLayout decimal_last_input_layout = OMNI_SUBOP_VALUE_FLAT;
    size_t decimal_materialized_rows = 0;
    int32_t decimal_input_scale = 0;
    int32_t decimal_output_scale = 0;
    int32_t decimal_precision = 0;
    PlanHandlePtr raw;
    PlanHandlePtr merge;
    PlanHandlePtr extract;

    /* Per-aggregate reusable conversion/output scratch. Plan sets are bound to
     * one aggregator instance, so these buffers are never shared across live
     * aggregate calls. */
    std::vector<OmniSubOpDecimalValueI128> decimal_extract_values;
    std::vector<int64_t> decimal_extract_overflow;
    std::vector<uint8_t> decimal_extract_nulls;
    std::vector<uint8_t> decimal_extract_empty;
    std::vector<uint8_t> decimal_extract_invalid;
    std::vector<uint8_t> i64_extract_nulls;
};


namespace {

using vec::BaseVector;
using vec::NullsHelper;
using vec::VectorBatch;

constexpr int32_t kI64ValueOffset = 0;
#ifdef OMNI_SUBOP_TEST_HOOKS
int32_t gAbiVersionOverrideForTest = 0;
int32_t gPlanFaultStatusForTest = 0;
int32_t gProcessFaultStatusForTest = 0;
int32_t gExtractFaultStatusForTest = 0;
bool gExtractOutputValuesNullForTest = false;
uint64_t gPlanHandleCountForTest = 0;
#else
constexpr int32_t gAbiVersionOverrideForTest = 0;
constexpr int32_t gPlanFaultStatusForTest = 0;
constexpr int32_t gProcessFaultStatusForTest = 0;
constexpr int32_t gExtractFaultStatusForTest = 0;
constexpr bool gExtractOutputValuesNullForTest = false;
constexpr uint64_t gPlanHandleCountForTest = 0;
#endif

[[noreturn]] void ThrowAggregateFatal(const char *operation, int32_t status)
{
    throw omniruntime::exception::OmniException("OMNI_SUBOP_AGGREGATE_ERROR",
        std::string("OmniSubOperator v3 ") + operation +
            " failed with status " + std::to_string(status));
}

int32_t ExpectedAggregateAbiVersion()
{
    return gAbiVersionOverrideForTest == 0
        ? static_cast<int32_t>(OMNI_SUBOP_AGGREGATE_ABI_VERSION)
        : gAbiVersionOverrideForTest;
}

OmniSubOpBackendPolicy ConfiguredBackendPolicy()
{
    const int32_t backend = ConfigUtil::GetOmniSubOpV3BackendPolicy();
    if (backend < static_cast<int32_t>(OMNI_SUBOP_BACKEND_AUTO) ||
        backend > static_cast<int32_t>(OMNI_SUBOP_BACKEND_AVX512)) {
        ThrowAggregateFatal("configuration", OMNI_SUBOP_AGG_INVALID_PLAN);
    }
    return static_cast<OmniSubOpBackendPolicy>(backend);
}

uint32_t ConfiguredPlanFlags()
{
    return ConfigUtil::IsOmniSubOpV3MetricsEnabled()
        ? static_cast<uint32_t>(OMNI_SUBOP_PLAN_METRICS) : 0U;
}

OmniSubOpSumOverflowPolicy ConfiguredSumPolicy()
{
    const int32_t policy = ConfigUtil::GetOmniSubOpSumOverflowPolicy();
    if (policy == -2 || policy == 0) {
        return OMNI_SUBOP_SUM_WRAP;
    }
    if (policy == 1) {
        return OMNI_SUBOP_SUM_CHECKED;
    }
    ThrowAggregateFatal("sum overflow policy", OMNI_SUBOP_AGG_INVALID_PLAN);
}

OmniSubOpDecimalOverflowPolicy ConfiguredDecimalPolicy(bool isOverflowAsNull)
{
    const int32_t policy = ConfigUtil::GetOmniSubOpDecimalOverflowPolicy();
    if (policy == -2) {
        return isOverflowAsNull ? OMNI_SUBOP_DECIMAL_STRICT_NULL
                                : OMNI_SUBOP_DECIMAL_WRAP_TRACK;
    }
    if (policy == 0) {
        return OMNI_SUBOP_DECIMAL_WRAP_TRACK;
    }
    if (policy == 1) {
        return OMNI_SUBOP_DECIMAL_STRICT_NULL;
    }
    ThrowAggregateFatal("decimal overflow policy", OMNI_SUBOP_AGG_INVALID_PLAN);
}

bool PlanCreationSucceeded(const char *operation, int32_t status)
{
    if (status == OMNI_SUBOP_AGG_OK) {
        return true;
    }
    if (status == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE) {
        return false;
    }
    ThrowAggregateFatal(operation, status);
}

template <typename Plan, typename Entry>
bool PlanCreationSucceeded(const char *operation, int32_t status,
    const Plan *plan, Entry entry)
{
    if (status == OMNI_SUBOP_AGG_OK && (plan == nullptr || entry == nullptr)) {
        if (plan != nullptr) {
            (void)omni_subop_aggregate_plan_release_v3(
                reinterpret_cast<const OmniSubOpAggregatePlanHeader *>(plan));
        }
        ThrowAggregateFatal(operation, OMNI_SUBOP_AGG_INTERNAL_ERROR);
    }
    return PlanCreationSucceeded(operation, status);
}
constexpr int32_t kI64FlagOffset = static_cast<int32_t>(sizeof(int64_t));

struct PlanCreationState {
    ProviderContextPtr provider;
    std::shared_ptr<AggregateV3PlanSet> plans;
};

std::shared_ptr<ProviderContext> OpenProvider()
{
    const int32_t libraryAbi = omni_subop_aggregate_abi_version_v3();
    if (libraryAbi != ExpectedAggregateAbiVersion()) {
        ThrowAggregateFatal("library ABI validation", OMNI_SUBOP_AGG_INVALID_PLAN);
    }

    static std::mutex mutex;
    static std::weak_ptr<ProviderContext> cached;
    std::lock_guard<std::mutex> lock(mutex);
    auto existing = cached.lock();
    if (existing != nullptr) {
        return existing;
    }
    OmniSubOpAggregateProvider *provider = nullptr;
    const int32_t openStatus = omni_subop_aggregate_provider_open_v3(&provider);
    if (openStatus != OMNI_SUBOP_AGG_OK || provider == nullptr) {
        if (openStatus == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE) {
            return nullptr;
        }
        ThrowAggregateFatal("provider open", openStatus == OMNI_SUBOP_AGG_OK
            ? OMNI_SUBOP_AGG_INTERNAL_ERROR : openStatus);
    }
    const int32_t providerAbi =
        omni_subop_aggregate_provider_abi_version_v3(provider);
    if (providerAbi != ExpectedAggregateAbiVersion()) {
        (void)omni_subop_aggregate_provider_close_v3(provider);
        ThrowAggregateFatal("provider ABI validation", OMNI_SUBOP_AGG_INVALID_PLAN);
    }
    auto context = std::make_shared<ProviderContext>();
    context->provider = provider;
    cached = context;
    return context;
}

PlanHandlePtr MakeHandle(
    const ProviderContextPtr &provider,
    Family family,
    OmniSubOpAggregatePhase phase,
    const void *plan,
    Entry entry)
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    ++gPlanHandleCountForTest;
#endif
    auto handle = std::make_shared<PlanHandle>();
    handle->provider = provider;
    handle->family = family;
    handle->phase = phase;
    handle->plan = plan;
    handle->releasePlan = plan;
    handle->entry = entry;
    return handle;
}

bool IsId(const type::DataTypes &types, size_t index, type::DataTypeId id)
{
    return types.GetSize() > index && types.GetType(index)->GetId() == id;
}

bool IsI64Sum(const type::DataTypes &inputTypes, const type::DataTypes &outputTypes)
{
    return IsId(inputTypes, 0, OMNI_LONG) && IsId(outputTypes, 0, OMNI_LONG);
}

bool IsI64MinMax(const type::DataTypes &inputTypes, const type::DataTypes &outputTypes)
{
    return IsId(inputTypes, 0, OMNI_LONG) && IsId(outputTypes, 0, OMNI_LONG);
}

bool IsDecimalType(type::DataTypeId id)
{
    return id == OMNI_DECIMAL64 || id == OMNI_DECIMAL128;
}

std::unique_ptr<AggregateV3PlanSet> CreatePlansForSum(
    const ProviderContextPtr &provider,
    bool inputRaw,
    bool outputPartial,
    OmniSubOpSumOverflowPolicy overflowPolicy)
{
    auto plans = std::make_unique<AggregateV3PlanSet>();
    plans->family = Family::SumI64;
    plans->partial_output = outputPartial;
    plans->policy_requires_v3 = overflowPolicy == OMNI_SUBOP_SUM_CHECKED;
    plans->plan_flags = ConfiguredPlanFlags();

    if (inputRaw) {
        const OmniSubOpSumI64Plan *plan = nullptr;
        OmniSubOpSumI64UpdateV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_sum_i64_update_plan_v3(
                    provider->provider, overflowPolicy, ConfiguredBackendPolicy(),
                    ConfiguredPlanFlags(), &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_sum_i64_update_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.sum_i64_update = entry;
        plans->raw = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_RAW_UPDATE,
            plan, e);
    } else {
        const OmniSubOpSumI64Plan *plan = nullptr;
        OmniSubOpSumI64MergeV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_sum_i64_merge_plan_v3(
                    provider->provider, overflowPolicy, ConfiguredBackendPolicy(),
                    ConfiguredPlanFlags(), &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_sum_i64_merge_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.sum_i64_merge = entry;
        plans->merge = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_MERGE,
            plan, e);
    }

    const OmniSubOpSumI64Plan *plan = nullptr;
    OmniSubOpSumI64ExtractV3 entry = nullptr;
    const int32_t createStatus =
        omni_subop_provider_create_sum_i64_extract_plan_v3(
                provider->provider, overflowPolicy, ConfiguredBackendPolicy(),
                ConfiguredPlanFlags(), &plan, &entry);
    if (!PlanCreationSucceeded("omni_subop_provider_create_sum_i64_extract_plan_v3", createStatus, plan, entry)) {
        return nullptr;
    }
    Entry e{};
    e.sum_i64_extract = entry;
    plans->extract = MakeHandle(provider, plans->family,
        OMNI_SUBOP_PHASE_EXTRACT, plan, e);
    return plans;
}

std::unique_ptr<AggregateV3PlanSet> CreatePlansForCount(
    const ProviderContextPtr &provider,
    FunctionType aggregateType,
    bool inputRaw,
    bool outputPartial)
{
    auto plans = std::make_unique<AggregateV3PlanSet>();
    plans->family = Family::Count;
    plans->partial_output = outputPartial;
    plans->plan_flags = ConfiguredPlanFlags();
    const OmniSubOpCountMode mode =
        (inputRaw && aggregateType == OMNI_AGGREGATION_TYPE_COUNT_ALL)
        ? OMNI_SUBOP_COUNT_ALL : OMNI_SUBOP_COUNT_EXPR;

    if (inputRaw) {
        const OmniSubOpCountPlan *plan = nullptr;
        OmniSubOpCountUpdateV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_count_update_plan_v3(
                    provider->provider, mode, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                    &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_count_update_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.count_update = entry;
        plans->raw = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_RAW_UPDATE,
            plan, e);
    } else {
        const OmniSubOpCountPlan *plan = nullptr;
        OmniSubOpCountMergeV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_count_merge_plan_v3(
                    provider->provider, mode, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                    &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_count_merge_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.count_merge = entry;
        plans->merge = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_MERGE,
            plan, e);
    }

    const OmniSubOpCountPlan *plan = nullptr;
    OmniSubOpCountExtractV3 entry = nullptr;
    const int32_t createStatus =
        omni_subop_provider_create_count_extract_plan_v3(
                provider->provider, mode, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                &plan, &entry);
    if (!PlanCreationSucceeded("omni_subop_provider_create_count_extract_plan_v3", createStatus, plan, entry)) {
        return nullptr;
    }
    Entry e{};
    e.count_extract = entry;
    plans->extract = MakeHandle(provider, plans->family,
        OMNI_SUBOP_PHASE_EXTRACT, plan, e);
    return plans;
}

std::unique_ptr<AggregateV3PlanSet> CreatePlansForMinMax(
    const ProviderContextPtr &provider,
    bool isMin,
    bool inputRaw,
    bool outputPartial)
{
    auto plans = std::make_unique<AggregateV3PlanSet>();
    plans->family = Family::MinMaxI64;
    plans->partial_output = outputPartial;
    plans->plan_flags = ConfiguredPlanFlags();
    const OmniSubOpMinMaxKind kind =
        isMin ? OMNI_SUBOP_MIN_MAX_MIN : OMNI_SUBOP_MIN_MAX_MAX;

    if (inputRaw) {
        const OmniSubOpMinMaxI64Plan *plan = nullptr;
        OmniSubOpMinMaxI64UpdateV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_min_max_i64_update_plan_v3(
                    provider->provider, kind, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                    &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_min_max_i64_update_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.min_max_update = entry;
        plans->raw = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_RAW_UPDATE,
            plan, e);
    } else {
        const OmniSubOpMinMaxI64Plan *plan = nullptr;
        OmniSubOpMinMaxI64MergeV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_min_max_i64_merge_plan_v3(
                    provider->provider, kind, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                    &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_min_max_i64_merge_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.min_max_merge = entry;
        plans->merge = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_MERGE,
            plan, e);
    }

    const OmniSubOpMinMaxI64Plan *plan = nullptr;
    OmniSubOpMinMaxI64ExtractV3 entry = nullptr;
    const int32_t createStatus =
        omni_subop_provider_create_min_max_i64_extract_plan_v3(
                provider->provider, kind, ConfiguredBackendPolicy(), ConfiguredPlanFlags(),
                &plan, &entry);
    if (!PlanCreationSucceeded("omni_subop_provider_create_min_max_i64_extract_plan_v3", createStatus, plan, entry)) {
        return nullptr;
    }
    Entry e{};
    e.min_max_extract = entry;
    plans->extract = MakeHandle(provider, plans->family,
        OMNI_SUBOP_PHASE_EXTRACT, plan, e);
    return plans;
}

std::unique_ptr<AggregateV3PlanSet> CreatePlansForDecimal(
    const ProviderContextPtr &provider,
    const type::DataTypes &inputTypes,
    const type::DataTypes &outputTypes,
    bool inputRaw,
    bool outputPartial,
    OmniSubOpDecimalOverflowPolicy overflowPolicy)
{
    const auto inputId = inputTypes.GetType(0)->GetId();
    const auto outputId = outputTypes.GetType(0)->GetId();
    if (!IsDecimalType(inputId) || !IsDecimalType(outputId)) {
        return nullptr;
    }

    auto plans = std::make_unique<AggregateV3PlanSet>();
    plans->family = Family::DecimalSum;
    plans->partial_output = outputPartial;
    plans->plan_flags = ConfiguredPlanFlags();
    plans->decimal_input_i64 = inputId == OMNI_DECIMAL64;
    // DECIMAL128 input always requires a 128-bit engine accumulator. A
    // DECIMAL128 result also requires one; DECIMAL64 restricts publication,
    // not the state layout.
    plans->decimal_state_i128 =
        inputId == OMNI_DECIMAL128 || outputId == OMNI_DECIMAL128;
    plans->decimal_output_i128 = outputId == OMNI_DECIMAL128;
    plans->decimal_partial_output = outputPartial;

    auto *inputDecimal = static_cast<type::DecimalDataType *>(
        inputTypes.GetType(0).get());
    auto *outputDecimal = static_cast<type::DecimalDataType *>(
        outputTypes.GetType(0).get());
    const int32_t inputScale = inputDecimal->GetScale();
    const int32_t outputScale = outputDecimal->GetScale();
    const int32_t precision = outputDecimal->GetPrecision();
    if (inputScale < 0 || inputScale > 255 || outputScale < 0 ||
        outputScale > 255 || precision < 11 || precision > 38) {
        return nullptr;
    }
    plans->decimal_input_scale = inputScale;
    plans->decimal_output_scale = outputScale;
    plans->decimal_precision = precision;
    // The kernel adds unscaled values and therefore requires one scale for
    // its input and accumulator. Adapter-side rescaling applies the declared
    // output scale when a partial or final value is published.
    const int32_t planScale = inputScale;

    plans->policy_requires_v3 = overflowPolicy == OMNI_SUBOP_DECIMAL_STRICT_NULL;
    const auto accumulatorKind = plans->decimal_state_i128
        ? OMNI_SUBOP_DECIMAL_SUM_I128 : OMNI_SUBOP_DECIMAL_SUM_I64;

    if (inputRaw) {
        const OmniSubOpDecimalSumPlan *plan = nullptr;
        if (plans->decimal_state_i128) {
            OmniSubOpDecimalSumI128UpdateV3 entry = nullptr;
            const int32_t createStatus =
                omni_subop_provider_create_decimal_sum_i128_update_plan_v3(
                        provider->provider, overflowPolicy,
                        static_cast<uint8_t>(precision), static_cast<uint8_t>(planScale),
                        static_cast<uint8_t>(planScale), ConfiguredBackendPolicy(),
                        ConfiguredPlanFlags(), &plan, &entry);
            if (!PlanCreationSucceeded("omni_subop_provider_create_decimal_sum_i128_update_plan_v3", createStatus, plan, entry)) {
                return nullptr;
            }
            Entry e{};
            e.decimal_i128_update = entry;
            plans->raw = MakeHandle(provider, plans->family,
                OMNI_SUBOP_PHASE_RAW_UPDATE, plan, e);
        } else {
            OmniSubOpDecimalSumI64UpdateV3 entry = nullptr;
            const int32_t createStatus =
                omni_subop_provider_create_decimal_sum_i64_update_plan_v3(
                        provider->provider, overflowPolicy,
                        static_cast<uint8_t>(precision), static_cast<uint8_t>(planScale),
                        static_cast<uint8_t>(planScale), ConfiguredBackendPolicy(),
                        ConfiguredPlanFlags(), &plan, &entry);
            if (!PlanCreationSucceeded("omni_subop_provider_create_decimal_sum_i64_update_plan_v3", createStatus, plan, entry)) {
                return nullptr;
            }
            Entry e{};
            e.decimal_i64_update = entry;
            plans->raw = MakeHandle(provider, plans->family,
                OMNI_SUBOP_PHASE_RAW_UPDATE, plan, e);
        }
    } else {
        const OmniSubOpDecimalSumPlan *plan = nullptr;
        OmniSubOpDecimalSumSoAMergeV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_decimal_sum_soa_merge_plan_v3(
                    provider->provider, accumulatorKind, overflowPolicy,
                    static_cast<uint8_t>(precision), static_cast<uint8_t>(planScale),
                    static_cast<uint8_t>(planScale), ConfiguredBackendPolicy(),
                    ConfiguredPlanFlags(), &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_decimal_sum_soa_merge_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.decimal_soa_merge = entry;
        plans->merge = MakeHandle(provider, plans->family, OMNI_SUBOP_PHASE_MERGE,
            plan, e);
    }

    const OmniSubOpDecimalSumPlan *plan = nullptr;
    if (outputPartial) {
        OmniSubOpDecimalSumPartialExtractV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_decimal_sum_partial_extract_plan_v3(
                    provider->provider, accumulatorKind, overflowPolicy,
                    static_cast<uint8_t>(precision), static_cast<uint8_t>(planScale),
                    static_cast<uint8_t>(planScale), ConfiguredBackendPolicy(),
                    ConfiguredPlanFlags(), &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_decimal_sum_partial_extract_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.decimal_partial_extract = entry;
        plans->extract = MakeHandle(provider, plans->family,
            OMNI_SUBOP_PHASE_EXTRACT, plan, e);
    } else {
        OmniSubOpDecimalSumExtractV3 entry = nullptr;
        const int32_t createStatus =
            omni_subop_provider_create_decimal_sum_extract_plan_v3(
                    provider->provider, accumulatorKind, overflowPolicy,
                    static_cast<uint8_t>(precision), static_cast<uint8_t>(planScale),
                    static_cast<uint8_t>(planScale), ConfiguredBackendPolicy(),
                    ConfiguredPlanFlags(), &plan, &entry);
        if (!PlanCreationSucceeded("omni_subop_provider_create_decimal_sum_extract_plan_v3", createStatus, plan, entry)) {
            return nullptr;
        }
        Entry e{};
        e.decimal_extract = entry;
        plans->extract = MakeHandle(provider, plans->family,
            OMNI_SUBOP_PHASE_EXTRACT, plan, e);
    }
    return plans;
}

} // namespace

AggregateV3PlanSetPtr TryCreateAggregateV3Plans(
    FunctionType aggregateType,
    const DataTypes &inputTypes,
    const DataTypes &outputTypes,
    bool inputRaw,
    bool outputPartial,
    bool isOverflowAsNull)
{
    if (outputTypes.GetSize() == 0) {
        return nullptr;
    }

    const bool i64Sum = aggregateType == OMNI_AGGREGATION_TYPE_SUM &&
        IsI64Sum(inputTypes, outputTypes);
    const bool decimalSum = aggregateType == OMNI_AGGREGATION_TYPE_SUM &&
        inputTypes.GetSize() > 0 && outputTypes.GetSize() > 0 &&
        IsDecimalType(inputTypes.GetType(0)->GetId()) &&
        IsDecimalType(outputTypes.GetType(0)->GetId());
    const OmniSubOpSumOverflowPolicy sumPolicy = i64Sum
        ? ConfiguredSumPolicy() : OMNI_SUBOP_SUM_WRAP;
    const OmniSubOpDecimalOverflowPolicy decimalPolicy = decimalSum
        ? ConfiguredDecimalPolicy(isOverflowAsNull)
        : OMNI_SUBOP_DECIMAL_WRAP_TRACK;
    const bool policyRequiresV3 =
        (i64Sum && sumPolicy == OMNI_SUBOP_SUM_CHECKED) ||
        (decimalSum && decimalPolicy == OMNI_SUBOP_DECIMAL_STRICT_NULL);
    const bool explicitPolicyRequiresV3 =
        (i64Sum && sumPolicy == OMNI_SUBOP_SUM_CHECKED) ||
        (decimalSum &&
            ConfigUtil::GetOmniSubOpDecimalOverflowPolicy() == 1);

    if (!ConfigUtil::IsOmniSubOpAggregateV3Enabled()) {
        if (explicitPolicyRequiresV3) {
            ThrowAggregateFatal("policy-required v3 global gate",
                OMNI_SUBOP_AGG_INVALID_PLAN);
        }
        return nullptr;
    }

    bool operatorEnabled = false;
    switch (aggregateType) {
    case OMNI_AGGREGATION_TYPE_SUM:
        operatorEnabled = IsI64Sum(inputTypes, outputTypes)
            ? ConfigUtil::IsOmniSubOpSumI64V3Enabled()
            : ConfigUtil::IsOmniSubOpDecimalSumV3Enabled();
        break;
    case OMNI_AGGREGATION_TYPE_COUNT_COLUMN:
    case OMNI_AGGREGATION_TYPE_COUNT_ALL:
        operatorEnabled = ConfigUtil::IsOmniSubOpCountV3Enabled();
        break;
    case OMNI_AGGREGATION_TYPE_MIN:
    case OMNI_AGGREGATION_TYPE_MAX:
        operatorEnabled = ConfigUtil::IsOmniSubOpMinMaxI64V3Enabled();
        break;
    default:
        return nullptr;
    }
    if (!operatorEnabled) {
        if (explicitPolicyRequiresV3) {
            ThrowAggregateFatal("policy-required v3 family gate",
                OMNI_SUBOP_AGG_INVALID_PLAN);
        }
        return nullptr;
    }

    if (gPlanFaultStatusForTest != OMNI_SUBOP_AGG_OK) {
        if (gPlanFaultStatusForTest == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE) {
            if (policyRequiresV3) {
                ThrowAggregateFatal("injected plan creation", gPlanFaultStatusForTest);
            }
            return nullptr;
        }
        ThrowAggregateFatal("injected plan creation", gPlanFaultStatusForTest);
    }

    auto provider = OpenProvider();
    if (provider == nullptr) {
        if (policyRequiresV3) {
            ThrowAggregateFatal("policy-required v3 provider", OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        return nullptr;
    }

    switch (aggregateType) {
    case OMNI_AGGREGATION_TYPE_SUM: {
        if (i64Sum) {
            auto plans = CreatePlansForSum(provider, inputRaw, outputPartial, sumPolicy);
            if (plans == nullptr && policyRequiresV3) {
                ThrowAggregateFatal("checked int64 SUM plan creation",
                    OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
            }
            return plans;
        }
        if (!decimalSum) {
            return nullptr;
        }
        auto plans = CreatePlansForDecimal(provider, inputTypes, outputTypes,
            inputRaw, outputPartial, decimalPolicy);
        if (plans == nullptr && policyRequiresV3) {
            ThrowAggregateFatal("strict-null decimal SUM plan creation",
                OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        return plans;
    }
    case OMNI_AGGREGATION_TYPE_COUNT_COLUMN:
    case OMNI_AGGREGATION_TYPE_COUNT_ALL:
        return CreatePlansForCount(provider, aggregateType, inputRaw, outputPartial);
    case OMNI_AGGREGATION_TYPE_MIN:
        if (IsI64MinMax(inputTypes, outputTypes)) {
            return CreatePlansForMinMax(provider, true, inputRaw, outputPartial);
        }
        return nullptr;
    case OMNI_AGGREGATION_TYPE_MAX:
        if (IsI64MinMax(inputTypes, outputTypes)) {
            return CreatePlansForMinMax(provider, false, inputRaw, outputPartial);
        }
        return nullptr;
    default:
        return nullptr;
    }
}

namespace {

bool IsFallbackStatus(int32_t status)
{
    return status == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE ||
        status == OMNI_SUBOP_AGG_INVALID_BATCH;
}

bool CheckInjectedStatus(const AggregateV3PlanSetPtr &plans,
    const char *operation, int32_t injected)
{
    if (injected == OMNI_SUBOP_AGG_OK) {
        return true;
    }
    if (IsFallbackStatus(injected)) {
        if (plans != nullptr && plans->policy_requires_v3) {
            ThrowAggregateFatal(operation, injected);
        }
        return false;
    }
    ThrowAggregateFatal(operation, injected);
}

bool CheckStatus(const AggregateV3PlanSetPtr &plans,
    const char *operation, int32_t status)
{
    if (status == OMNI_SUBOP_AGG_OK) {
        return true;
    }
    if (IsFallbackStatus(status)) {
        if (plans != nullptr && plans->policy_requires_v3) {
            ThrowAggregateFatal(operation, status);
        }
        return false;
    }
    ThrowAggregateFatal(operation, status);
}

template <typename T>
void ResizeScratchExact(std::vector<T> &scratch, size_t count, const T &value = T{})
{
    if (count > scratch.capacity()) {
        scratch = std::vector<T>();
        scratch.reserve(count);
    }
    scratch.assign(count, value);
}

OmniSubOpRowWindow MakeRows(int32_t rowOffset, int32_t rowCount,
    const uint8_t *selectedBytes)
{
    OmniSubOpRowWindow rows{};
    rows.begin = 0;
    rows.end = rowCount;
    rows.value_row_offset = rowOffset;
    rows.selection_layout = selectedBytes == nullptr
        ? OMNI_SUBOP_SELECTION_ALL : OMNI_SUBOP_SELECTION_BYTE_ARRAY;
    rows.selected_bytes = selectedBytes;
    return rows;
}

OmniSubOpAggregateEmptyState MakeEnumEmptyState(int32_t flagOffset)
{
    OmniSubOpAggregateEmptyState empty{};
    empty.byte_offset = flagOffset;
    empty.state_model = OMNI_SUBOP_AGGREGATE_STATE_ENUM;
    empty.state_width = 1;
    empty.empty_value = 0;
    empty.normal_value = 1;
    empty.overflowed_value = 2;
    empty.polarity = OMNI_SUBOP_SET_MEANS_EMPTY;
    empty.count_policy = OMNI_SUBOP_NULL_COUNT_NONE;
    return empty;
}

OmniSubOpI64ValueStateView MakeI64State(
    bool single,
    AggregateState *singleBase,
    std::vector<AggregateState *> *groupBases,
    int32_t aggOffset)
{
    OmniSubOpI64ValueStateView state{};
    state.mapping = single ? OMNI_SUBOP_STATE_SINGLE : OMNI_SUBOP_STATE_GROUP_BASES;
    state.single_base = single ? reinterpret_cast<char *>(singleBase) : nullptr;
    state.group_bases = single ? nullptr
        : reinterpret_cast<char * const *>(groupBases->data());
    state.value_offset = single ? kI64ValueOffset : aggOffset + kI64ValueOffset;
    state.empty_state = MakeEnumEmptyState(
        single ? kI64FlagOffset : aggOffset + kI64FlagOffset);
    return state;
}

OmniSubOpI64CounterStateView MakeCounterState(
    bool single,
    AggregateState *singleBase,
    std::vector<AggregateState *> *groupBases,
    int32_t aggOffset)
{
    OmniSubOpI64CounterStateView state{};
    state.mapping = single ? OMNI_SUBOP_STATE_SINGLE : OMNI_SUBOP_STATE_GROUP_BASES;
    state.single_base = single ? reinterpret_cast<char *>(singleBase) : nullptr;
    state.group_bases = single ? nullptr
        : reinterpret_cast<char * const *>(groupBases->data());
    state.value_offset = single ? 0 : aggOffset;
    return state;
}

template <typename T>
int32_t DictionaryCardinality(BaseVector *vector)
{
    auto *dictionaryVector = reinterpret_cast<
        vec::Vector<vec::DictionaryContainer<T>> *>(vector);
    auto container = vec::unsafe::UnsafeDictionaryVector
        ::GetDictionaryOriginal(dictionaryVector);
    return container == nullptr ? 0
        : vec::unsafe::UnsafeDictionaryContainer::GetDictSize(container.get());
}

OmniSubOpNullMask MakeNullMask(
    BaseVector *vector,
    const std::shared_ptr<NullsHelper> &nullMap,
    int32_t rowCount)
{
    OmniSubOpNullMask mask{};
    mask.layout = OMNI_SUBOP_MASK_NONE;
    mask.polarity = OMNI_SUBOP_SET_MEANS_NULL;
    if (vector == nullptr || nullMap == nullptr) {
        return mask;
    }

    // A zero-length MASK_ROW is structurally invalid in the kernel, and an
    // empty window cannot observe any null bits. Publish the canonical no-mask
    // form instead.
    if (rowCount == 0) {
        return mask;
    }

    if (vector->GetEncoding() == OMNI_ENCODING_CONST) {
        mask.layout = OMNI_SUBOP_MASK_CONSTANT;
        mask.constant_is_null = vector->IsNull(0) ? 1 : 0;
        return mask;
    }

    const int32_t bitOffset = nullMap->GetOffset();
    const int32_t wordBase = bitOffset / 64;
    mask.layout = OMNI_SUBOP_MASK_ROW;
    mask.bit_offset = bitOffset % 64;
    mask.null_row_offset = 0;
    mask.bits = reinterpret_cast<const uint64_t *>(
        nullMap->GetNulls() + wordBase * 8);
    mask.bit_count = mask.bit_offset + rowCount;
    return mask;
}

std::shared_ptr<NullsHelper> MakeChildNullMap(BaseVector *vector, int32_t rowOffset)
{
    if (vector == nullptr || !vector->HasNull()) {
        return nullptr;
    }
    auto helper = vec::unsafe::UnsafeBaseVector::GetNullsHelper(vector);
    *helper += rowOffset;
    return helper;
}

OmniSubOpNullMask MakeChildNullMask(
    BaseVector *vector, int32_t rowOffset, int32_t rowCount)
{
    return MakeNullMask(vector, MakeChildNullMap(vector, rowOffset), rowCount);
}

OmniSubOpU8Column MakeU8Column(BaseVector *vector, uint8_t *constantValue)
{
    OmniSubOpU8Column column{};
    if (vector == nullptr) {
        return column;
    }
    if (vector->GetEncoding() == OMNI_ENCODING_CONST) {
        auto value = static_cast<vec::ConstVector<int8_t> *>(vector)->GetConstValue();
        *constantValue = value == 0 ? 0 : 1;
        column.layout = OMNI_SUBOP_VALUE_CONSTANT;
        column.values = constantValue;
        column.value_count = 1;
    } else if (vector->GetEncoding() == OMNI_DICTIONARY) {
        column.layout = OMNI_SUBOP_VALUE_DICTIONARY;
        column.values = static_cast<const uint8_t *>(
            GetValuesFromDict<OMNI_BOOLEAN>(vector));
        column.value_count = DictionaryCardinality<int8_t>(vector);
        column.dictionary = GetIdsFromDict<OMNI_BOOLEAN>(vector);
        column.dictionary_count = vector->GetSize();
    } else {
        column.layout = OMNI_SUBOP_VALUE_FLAT;
        column.values = static_cast<const uint8_t *>(
            GetValuesFromVector<OMNI_BOOLEAN>(vector));
        column.value_count = vector->GetSize();
    }
    return column;
}

OmniSubOpI64Column MakeI64Column(
    BaseVector *vector,
    int32_t rowOffset,
    int64_t *constantValue)
{
    OmniSubOpI64Column column{};
    if (vector == nullptr) {
        return column;
    }
    if (vector->GetEncoding() == OMNI_ENCODING_CONST) {
        *constantValue = static_cast<vec::ConstVector<int64_t> *>(
            vector)->GetConstValue();
        column.layout = OMNI_SUBOP_VALUE_CONSTANT;
        column.values = constantValue;
        column.value_count = 1;
        return column;
    }
    if (vector->GetEncoding() == OMNI_DICTIONARY) {
        column.layout = OMNI_SUBOP_VALUE_DICTIONARY;
        column.values = static_cast<const int64_t *>(
            GetValuesFromDict<OMNI_LONG>(vector));
        column.value_count = DictionaryCardinality<int64_t>(vector);
        column.dictionary = GetIdsFromDict<OMNI_LONG>(vector);
        column.dictionary_count = vector->GetSize();
        return column;
    }
    column.layout = OMNI_SUBOP_VALUE_FLAT;
    column.values = static_cast<const int64_t *>(
        GetValuesFromVector<OMNI_LONG>(vector));
    column.value_count = vector->GetSize();
    (void)rowOffset;
    return column;
}

OmniSubOpI64PartialColumn MakeI64PartialColumn(
    BaseVector *vector,
    int64_t *constantValue)
{
    OmniSubOpI64Column source = MakeI64Column(vector, 0, constantValue);
    OmniSubOpI64PartialColumn partial{};
    partial.layout = source.layout;
    partial.values = source.values;
    partial.value_count = source.value_count;
    partial.dictionary = source.dictionary;
    partial.dictionary_count = source.dictionary_count;
    return partial;
}

bool HasOverflowedState(
    const std::vector<AggregateState *> &rowStates,
    int32_t aggOffset)
{
    for (const auto *base : rowStates) {
        if (base == nullptr) {
            return true;
        }
        const auto flag = static_cast<AggValueState>(
            *(base + aggOffset + kI64FlagOffset));
        if (flag == AggValueState::OVERFLOWED) {
            return true;
        }
    }
    return false;
}

bool HasOverflowedSingleState(const AggregateState *base)
{
    if (base == nullptr) {
        return true;
    }
    return *reinterpret_cast<const AggValueState *>(base + kI64FlagOffset) ==
        AggValueState::OVERFLOWED;
}

OmniSubOpAggregateMetrics *MetricsFor(PlanHandle &handle)
{
    const auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(
        handle.plan);
    return header != nullptr && (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? &handle.metrics : nullptr;
}

int32_t InvokeSumUpdate(const PlanHandle &plan,
    const OmniSubOpSumI64Batch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.sum_i64_update(
        static_cast<const OmniSubOpSumI64Plan *>(plan.plan), batch, actualMetrics);
}

int32_t InvokeSumMerge(const PlanHandle &plan,
    const OmniSubOpSumI64MergeBatch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.sum_i64_merge(
        static_cast<const OmniSubOpSumI64Plan *>(plan.plan), batch, actualMetrics);
}

int32_t InvokeCountUpdate(const PlanHandle &plan,
    const OmniSubOpCountBatch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.count_update(
        static_cast<const OmniSubOpCountPlan *>(plan.plan), batch, actualMetrics);
}

int32_t InvokeCountMerge(const PlanHandle &plan,
    const OmniSubOpCountMergeBatch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.count_merge(
        static_cast<const OmniSubOpCountPlan *>(plan.plan), batch, actualMetrics);
}

int32_t InvokeMinMaxUpdate(const PlanHandle &plan,
    const OmniSubOpMinMaxI64Batch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.min_max_update(
        static_cast<const OmniSubOpMinMaxI64Plan *>(plan.plan), batch, actualMetrics);
}

int32_t InvokeMinMaxMerge(const PlanHandle &plan,
    const OmniSubOpMinMaxI64MergeBatch *batch,
    OmniSubOpAggregateMetrics *metrics)
{
    auto *header = static_cast<const OmniSubOpAggregatePlanHeader *>(plan.plan);
    auto *actualMetrics = header != nullptr &&
        (header->flags & OMNI_SUBOP_PLAN_METRICS) != 0
        ? const_cast<OmniSubOpAggregateMetrics *>(&plan.metrics) : nullptr;
    (void)metrics;
    return plan.entry.min_max_merge(
        static_cast<const OmniSubOpMinMaxI64Plan *>(plan.plan), batch, actualMetrics);
}

bool TryProcessDecimalGrouped(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    std::vector<AggregateState *> &rowStates,
    BaseVector *vector,
    int32_t rowOffset,
    const std::shared_ptr<NullsHelper> &nullMap,
    int32_t aggStateOffset,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels);

bool TryProcessDecimalSingle(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    AggregateState *state,
    BaseVector *vector,
    int32_t rowOffset,
    int32_t rowCount,
    const std::shared_ptr<NullsHelper> &nullMap,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels);

} // namespace

bool TryProcessAggregateGrouped(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    std::vector<AggregateState *> &rowStates,
    BaseVector *vector,
    int32_t rowOffset,
    const std::shared_ptr<NullsHelper> &nullMap,
    int32_t aggStateOffset,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels)
{
    if (plans == nullptr) {
        return false;
    }
    const auto &handle = merge ? plans->merge : plans->raw;
    if (handle == nullptr) {
        return CheckStatus(plans, "int64 aggregate process",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!CheckInjectedStatus(plans, "int64 aggregate process",
            gProcessFaultStatusForTest)) {
        return false;
    }
    const int32_t rowCount = static_cast<int32_t>(rowStates.size());
    const auto rows = MakeRows(rowOffset, rowCount, selectedBytes);
    const auto nulls = MakeNullMask(vector, nullMap, rowCount);

    switch (plans->family) {
    case Family::SumI64: {
        if (HasOverflowedState(rowStates, aggStateOffset)) {
            return CheckStatus(plans, "int64 SUM grouped overflowed state",
                OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        int64_t constant = 0;
        OmniSubOpI64Column values = MakeI64Column(vector, rowOffset, &constant);
        auto state = MakeI64State(false, nullptr, &rowStates, aggStateOffset);
        if (!merge) {
            OmniSubOpSumI64Batch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.values = values;
            v3Batch.nulls = nulls;
            v3Batch.state = state;
            return CheckStatus(plans, "int64 SUM raw grouped",
                InvokeSumUpdate(*handle, &v3Batch, nullptr));
        }
        OmniSubOpSumI64MergeBatch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.partials = MakeI64PartialColumn(vector, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = state;
        return CheckStatus(plans, "int64 SUM merge grouped",
            InvokeSumMerge(*handle, &v3Batch, nullptr));
    }
    case Family::Count: {
        auto state = MakeCounterState(false, nullptr, &rowStates, aggStateOffset);
        if (!merge) {
            OmniSubOpCountBatch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.nulls = nulls;
            v3Batch.state = state;
            return CheckStatus(plans, "COUNT raw grouped",
                InvokeCountUpdate(*handle, &v3Batch, nullptr));
        }
        int64_t constant = 0;
        OmniSubOpCountMergeBatch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.partials = MakeI64PartialColumn(vector, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = state;
        return CheckStatus(plans, "COUNT merge grouped",
            InvokeCountMerge(*handle, &v3Batch, nullptr));
    }
    case Family::MinMaxI64: {
        if (HasOverflowedState(rowStates, aggStateOffset)) {
            return CheckStatus(plans, "int64 SUM grouped overflowed state",
                OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        int64_t constant = 0;
        OmniSubOpI64Column values = MakeI64Column(vector, rowOffset, &constant);
        auto state = MakeI64State(false, nullptr, &rowStates, aggStateOffset);
        if (!merge) {
            OmniSubOpMinMaxI64Batch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.values = values;
            v3Batch.nulls = nulls;
            v3Batch.state = state;
            return CheckStatus(plans, "int64 MIN/MAX raw grouped",
                InvokeMinMaxUpdate(*handle, &v3Batch, nullptr));
        }
        OmniSubOpMinMaxI64MergeBatch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.partials = MakeI64PartialColumn(vector, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = state;
        return CheckStatus(plans, "int64 MIN/MAX merge grouped",
            InvokeMinMaxMerge(*handle, &v3Batch, nullptr));
    }
    case Family::DecimalSum:
        return TryProcessDecimalGrouped(plans, merge, rowStates, vector,
            rowOffset, nullMap, aggStateOffset, selectedBytes, batch, channels);
    }
    return false;
}

bool TryProcessAggregateSingle(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    AggregateState *state,
    BaseVector *vector,
    int32_t rowOffset,
    int32_t rowCount,
    const std::shared_ptr<NullsHelper> &nullMap,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels)
{
    if (plans == nullptr) {
        return false;
    }
    const auto &handle = merge ? plans->merge : plans->raw;
    if (handle == nullptr) {
        return CheckStatus(plans, "int64 aggregate process",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!CheckInjectedStatus(plans, "int64 aggregate process",
            gProcessFaultStatusForTest)) {
        return false;
    }
    const auto rows = MakeRows(rowOffset, rowCount, selectedBytes);
    const auto nulls = MakeNullMask(vector, nullMap, rowCount);

    switch (plans->family) {
    case Family::SumI64: {
        if (HasOverflowedSingleState(state)) {
            return CheckStatus(plans, "int64 SUM single overflowed state",
                OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        int64_t constant = 0;
        OmniSubOpSumI64Batch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.values = MakeI64Column(vector, rowOffset, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = MakeI64State(true, state, nullptr, 0);
        if (!merge) {
            return CheckStatus(plans, "int64 SUM raw single",
                InvokeSumUpdate(*handle, &v3Batch, nullptr));
        }
        OmniSubOpSumI64MergeBatch mergeBatch{};
        mergeBatch.rows = rows;
        mergeBatch.partials = MakeI64PartialColumn(vector, &constant);
        mergeBatch.nulls = nulls;
        mergeBatch.state = v3Batch.state;
        return CheckStatus(plans, "int64 SUM merge single",
            InvokeSumMerge(*handle, &mergeBatch, nullptr));
    }
    case Family::Count: {
        auto stateView = MakeCounterState(true, state, nullptr, 0);
        if (!merge) {
            OmniSubOpCountBatch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.nulls = nulls;
            v3Batch.state = stateView;
            return CheckStatus(plans, "COUNT raw single",
                InvokeCountUpdate(*handle, &v3Batch, nullptr));
        }
        int64_t constant = 0;
        OmniSubOpCountMergeBatch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.partials = MakeI64PartialColumn(vector, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = stateView;
        return CheckStatus(plans, "COUNT merge single",
            InvokeCountMerge(*handle, &v3Batch, nullptr));
    }
    case Family::MinMaxI64: {
        if (HasOverflowedSingleState(state)) {
            return CheckStatus(plans, "int64 SUM single overflowed state",
                OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
        }
        int64_t constant = 0;
        OmniSubOpMinMaxI64Batch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.values = MakeI64Column(vector, rowOffset, &constant);
        v3Batch.nulls = nulls;
        v3Batch.state = MakeI64State(true, state, nullptr, 0);
        if (!merge) {
            return CheckStatus(plans, "int64 MIN/MAX raw single",
                InvokeMinMaxUpdate(*handle, &v3Batch, nullptr));
        }
        OmniSubOpMinMaxI64MergeBatch mergeBatch{};
        mergeBatch.rows = rows;
        mergeBatch.partials = MakeI64PartialColumn(vector, &constant);
        mergeBatch.nulls = nulls;
        mergeBatch.state = v3Batch.state;
        return CheckStatus(plans, "int64 MIN/MAX merge single",
            InvokeMinMaxMerge(*handle, &mergeBatch, nullptr));
    }
    case Family::DecimalSum:
        return TryProcessDecimalSingle(plans, merge, state, vector,
            rowOffset, rowCount, nullMap, selectedBytes, batch, channels);
    }
    return false;
}

namespace {

OmniSubOpDecimalValueI128 ToNeutralDecimal(const Decimal128 &value)
{
    return OmniSubOpDecimalValueI128{value.HighBits(), value.LowBits()};
}

OmniSubOpDecimalValueI128 ToNeutralDecimal(int64_t value)
{
    return OmniSubOpDecimalValueI128{
        value < 0 ? -1 : 0, static_cast<uint64_t>(value)};
}

Decimal128 FromNeutralDecimal(const OmniSubOpDecimalValueI128 &value)
{
    return Decimal128(value.high, value.low);
}

int64_t FromNeutralDecimalI64(const OmniSubOpDecimalValueI128 &value)
{
    return static_cast<int64_t>(value.low);
}

static_assert(sizeof(Decimal128) == sizeof(OmniSubOpDecimalValueI128),
    "native I128 borrow requires matching 16-byte decimal storage");

OmniSubOpDecimalI128Column MakeNativeDecimalI128Column(
    BaseVector *vector,
    bool sourceIsI64,
    int64_t *constantI64,
    Decimal128 *constantI128)
{
    OmniSubOpDecimalI128Column column{};
    if (vector->GetEncoding() == OMNI_ENCODING_CONST) {
        if (sourceIsI64) {
            *constantI64 = static_cast<vec::ConstVector<int64_t> *>(
                vector)->GetConstValue();
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                constantI64);
            column.layout = OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I64;
        } else {
            *constantI128 = static_cast<vec::ConstVector<Decimal128> *>(
                vector)->GetConstValueRef();
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                constantI128);
            column.layout = OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I128;
        }
        column.value_count = 1;
    } else if (vector->GetEncoding() == OMNI_DICTIONARY) {
        if (sourceIsI64) {
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                GetValuesFromDict<OMNI_DECIMAL64>(vector));
            column.layout = OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64;
            column.value_count = DictionaryCardinality<int64_t>(vector);
            column.dictionary = GetIdsFromDict<OMNI_DECIMAL64>(vector);
        } else {
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                GetValuesFromDict<OMNI_DECIMAL128>(vector));
            column.layout = OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128;
            column.value_count = DictionaryCardinality<Decimal128>(vector);
            column.dictionary = GetIdsFromDict<OMNI_DECIMAL128>(vector);
        }
        column.dictionary_count = vector->GetSize();
    } else {
        if (sourceIsI64) {
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                GetValuesFromVector<OMNI_DECIMAL64>(vector));
            column.layout = OMNI_SUBOP_VALUE_FLAT_NATIVE_I64;
        } else {
            column.values = reinterpret_cast<const OmniSubOpDecimalValueI128 *>(
                GetValuesFromVector<OMNI_DECIMAL128>(vector));
            column.layout = OMNI_SUBOP_VALUE_FLAT_NATIVE_I128;
        }
        column.value_count = vector->GetSize();
    }
    return column;
}

OmniSubOpDecimalI64Column MakeDecimalI64Column(
    BaseVector *vector,
    int64_t *constantValue)
{
    OmniSubOpDecimalI64Column column{};
    if (vector->GetEncoding() == OMNI_ENCODING_CONST) {
        *constantValue = static_cast<vec::ConstVector<int64_t> *>(
            vector)->GetConstValue();
        column.layout = OMNI_SUBOP_VALUE_CONSTANT;
        column.values = constantValue;
        column.value_count = 1;
    } else if (vector->GetEncoding() == OMNI_DICTIONARY) {
        column.layout = OMNI_SUBOP_VALUE_DICTIONARY;
        column.values = static_cast<const int64_t *>(
            GetValuesFromDict<OMNI_DECIMAL64>(vector));
        column.value_count = DictionaryCardinality<int64_t>(vector);
        column.dictionary = GetIdsFromDict<OMNI_DECIMAL64>(vector);
        column.dictionary_count = vector->GetSize();
    } else {
        column.layout = OMNI_SUBOP_VALUE_FLAT;
        column.values = static_cast<const int64_t *>(
            GetValuesFromVector<OMNI_DECIMAL64>(vector));
        column.value_count = vector->GetSize();
    }
    return column;
}

bool AdjustDecimalSumForOverflow(const OmniSubOpDecimalValueI128 &sum,
    int64_t overflow, bool i128, OmniSubOpDecimalValueI128 *adjusted)
{
    if (overflow == 0) {
        *adjusted = sum;
        return true;
    }
    if (!i128) {
        const int64_t raw = static_cast<int64_t>(sum.low);
        if ((overflow == 1 && raw < 0) || (overflow == -1 && raw > 0)) {
            const uint64_t adjustedRaw = static_cast<uint64_t>(raw) +
                static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            *adjusted = ToNeutralDecimal(static_cast<int64_t>(adjustedRaw));
            return true;
        }
        return false;
    }

    const __uint128_t raw = (static_cast<__uint128_t>(
        static_cast<uint64_t>(sum.high)) << 64) | sum.low;
    const bool negative = sum.high < 0;
    const bool zero = sum.high == 0 && sum.low == 0;
    if ((overflow == 1 && negative) ||
        (overflow == -1 && !negative && !zero)) {
        const __uint128_t adjustedRaw = raw +
            (static_cast<__uint128_t>(1) << 127);
        adjusted->high = static_cast<int64_t>(adjustedRaw >> 64);
        adjusted->low = static_cast<uint64_t>(adjustedRaw);
        return true;
    }
    return false;
}

bool RescaleDecimalForOutput(
    int32_t scaleDiff,
    int32_t precision,
    OmniSubOpDecimalValueI128 *value)
{
    Decimal128Wrapper wrapper(Decimal128(value->high, value->low));
    if (scaleDiff != 0) {
        const RoundingMode mode = ConfigUtil::GetRoundingRule() == RoundingRule::DOWN
            ? RoundingMode::ROUND_FLOOR : RoundingMode::ROUND_UP;
        wrapper.ReScale(scaleDiff, mode).SetScale(0);
    }
    if (wrapper.IsOverflow(precision) != OpStatus::SUCCESS) {
        return false;
    }
    *value = ToNeutralDecimal(wrapper.ToDecimal128());
    return true;
}

OmniSubOpDecimalStateLayout MakeDecimalStateLayout(
    bool stateI128,
    bool single,
    int32_t aggOffset)
{
    OmniSubOpDecimalStateLayout layout{};
    layout.kind = stateI128
        ? OMNI_SUBOP_DECIMAL_SUM_I128 : OMNI_SUBOP_DECIMAL_SUM_I64;
    layout.sum_offset = single ? 0 : aggOffset;
    const int32_t sumBytes = stateI128
        ? static_cast<int32_t>(sizeof(Decimal128))
        : static_cast<int32_t>(sizeof(int64_t));
    layout.overflow_offset = layout.sum_offset + sumBytes;
    layout.flags_offset = layout.overflow_offset + static_cast<int32_t>(sizeof(int64_t));
    layout.state_model = OMNI_SUBOP_DECIMAL_STATE_ENUM;
    layout.state_width = 1;
    layout.empty_value = 0;
    layout.normal_value = 1;
    layout.overflowed_value = 2;
    if (stateI128) {
        layout.explicit_word_offsets = 1;
        layout.word_order = OMNI_SUBOP_DECIMAL_WORD_LOW_HIGH;
        layout.low_offset = layout.sum_offset;
        layout.high_offset = layout.sum_offset + 8;
    } else {
        layout.explicit_word_offsets = 0;
        layout.word_order = OMNI_SUBOP_DECIMAL_WORD_HIGH_LOW;
        layout.low_offset = -1;
        layout.high_offset = -1;
    }
    return layout;
}

bool TryProcessDecimalGrouped(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    std::vector<AggregateState *> &rowStates,
    BaseVector *vector,
    int32_t rowOffset,
    const std::shared_ptr<NullsHelper> &nullMap,
    int32_t aggStateOffset,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels)
{
    if (plans == nullptr) {
        return false;
    }
    const auto &handle = merge ? plans->merge : plans->raw;
    if (handle == nullptr) {
        return false;
    }
    const int32_t rowCount = static_cast<int32_t>(rowStates.size());
    const auto rows = MakeRows(rowOffset, rowCount, selectedBytes);
    const bool stateI128 = plans->decimal_state_i128;
    const auto stateLayout = MakeDecimalStateLayout(
        stateI128, false, aggStateOffset);
    const auto nulls = MakeNullMask(vector, nullMap, rowCount);

    if (!merge) {
        int64_t constantI64 = 0;
        Decimal128 constantI128(0);
        if (stateI128) {
            OmniSubOpDecimalI128Column values = MakeNativeDecimalI128Column(
                vector, plans->decimal_input_i64, &constantI64, &constantI128);
            plans->decimal_last_input_layout = values.layout;
            OmniSubOpDecimalSumI128Batch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.values = values;
            v3Batch.nulls = nulls;
            v3Batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
            v3Batch.group_bases = reinterpret_cast<char * const *>(rowStates.data());
            v3Batch.state_layout = stateLayout;
            return CheckStatus(plans, "decimal SUM raw grouped",
                handle->entry.decimal_i128_update(
                    static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
                    &v3Batch, MetricsFor(*handle)));
        }
        OmniSubOpDecimalSumI64Batch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.values = MakeDecimalI64Column(vector, &constantI64);
        plans->decimal_last_input_layout = v3Batch.values.layout;
        v3Batch.nulls = nulls;
        v3Batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
        v3Batch.group_bases = reinterpret_cast<char * const *>(rowStates.data());
        v3Batch.state_layout = stateLayout;
        return CheckStatus(plans, "decimal SUM raw grouped",
            handle->entry.decimal_i64_update(
                static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
                &v3Batch, MetricsFor(*handle)));
    }

    if (batch == nullptr || channels == nullptr || channels->size() < 2) {
        return CheckStatus(plans, "decimal SUM merge shape",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    BaseVector *emptyVector = batch->Get((*channels)[1]);
    if (emptyVector == nullptr) {
        return CheckStatus(plans, "decimal SUM empty child",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    int64_t constantSumI64 = 0;
    Decimal128 constantSumI128(0);
    OmniSubOpDecimalI128Column sums = MakeNativeDecimalI128Column(
        vector, plans->decimal_input_i64, &constantSumI64, &constantSumI128);
    plans->decimal_last_input_layout = sums.layout;

    uint8_t constantEmpty = 0;
    OmniSubOpDecimalSumSoAMergeBatch v3Batch{};
    v3Batch.rows = rows;
    // There is no independent whole-partial column in OmniRuntime's
    // ROW(sum, isEmpty) representation. A NULL sum is an embedded invalid
    // partial unless isEmpty says the partial is empty, so it belongs in
    // sum_nulls, not the top-level row-null mask.
    v3Batch.nulls = OmniSubOpNullMask{};
    v3Batch.sums = sums;
    v3Batch.sum_nulls = MakeChildNullMask(vector, rowOffset, rowCount);
    v3Batch.empty_flags = MakeU8Column(emptyVector, &constantEmpty);
    v3Batch.empty_nulls = MakeChildNullMask(emptyVector, rowOffset, rowCount);
    v3Batch.empty_value_row_offset = rowOffset;
    BaseVector *invalidVector = channels->size() > 2
        ? batch->Get((*channels)[2]) : nullptr;
    uint8_t constantInvalid = 0;
    if (invalidVector != nullptr) {
        v3Batch.invalid_flags = MakeU8Column(invalidVector, &constantInvalid);
        v3Batch.invalid_nulls = MakeChildNullMask(
            invalidVector, rowOffset, rowCount);
        v3Batch.invalid_value_row_offset = rowOffset;
    } else {
        v3Batch.invalid_flags.layout = OMNI_SUBOP_VALUE_FLAT;
        v3Batch.invalid_flags.values = nullptr;
        v3Batch.invalid_flags.value_count = 0;
    }
    v3Batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
    v3Batch.group_bases = reinterpret_cast<char * const *>(rowStates.data());
    v3Batch.state_layout = stateLayout;
    return CheckStatus(plans, "decimal SUM merge grouped",
        handle->entry.decimal_soa_merge(
            static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
            &v3Batch, MetricsFor(*handle)));
}

bool TryProcessDecimalSingle(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    AggregateState *state,
    BaseVector *vector,
    int32_t rowOffset,
    int32_t rowCount,
    const std::shared_ptr<NullsHelper> &nullMap,
    const uint8_t *selectedBytes,
    VectorBatch *batch,
    const std::vector<int32_t> *channels)
{
    if (plans == nullptr) {
        return false;
    }
    const auto &handle = merge ? plans->merge : plans->raw;
    if (handle == nullptr) {
        return false;
    }
    const auto rows = MakeRows(rowOffset, rowCount, selectedBytes);
    const bool stateI128 = plans->decimal_state_i128;
    const auto stateLayout = MakeDecimalStateLayout(stateI128, true, 0);
    const auto nulls = MakeNullMask(vector, nullMap, rowCount);

    if (!merge) {
        int64_t constantI64 = 0;
        Decimal128 constantI128(0);
        if (stateI128) {
            OmniSubOpDecimalI128Column values = MakeNativeDecimalI128Column(
                vector, plans->decimal_input_i64, &constantI64, &constantI128);
            plans->decimal_last_input_layout = values.layout;
            OmniSubOpDecimalSumI128Batch v3Batch{};
            v3Batch.rows = rows;
            v3Batch.values = values;
            v3Batch.nulls = nulls;
            v3Batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
            v3Batch.single_base = reinterpret_cast<char *>(state);
            v3Batch.state_layout = stateLayout;
            return CheckStatus(plans, "decimal SUM raw single",
                handle->entry.decimal_i128_update(
                    static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
                    &v3Batch, MetricsFor(*handle)));
        }
        OmniSubOpDecimalSumI64Batch v3Batch{};
        v3Batch.rows = rows;
        v3Batch.values = MakeDecimalI64Column(vector, &constantI64);
        plans->decimal_last_input_layout = v3Batch.values.layout;
        v3Batch.nulls = nulls;
        v3Batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
        v3Batch.single_base = reinterpret_cast<char *>(state);
        v3Batch.state_layout = stateLayout;
        return CheckStatus(plans, "decimal SUM raw single",
            handle->entry.decimal_i64_update(
                static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
                &v3Batch, MetricsFor(*handle)));
    }

    if (batch == nullptr || channels == nullptr || channels->size() < 2) {
        return CheckStatus(plans, "decimal SUM merge shape",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    BaseVector *emptyVector = batch->Get((*channels)[1]);
    if (emptyVector == nullptr) {
        return CheckStatus(plans, "decimal SUM empty child",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    int64_t constantSumI64 = 0;
    Decimal128 constantSumI128(0);
    OmniSubOpDecimalI128Column sums = MakeNativeDecimalI128Column(
        vector, plans->decimal_input_i64, &constantSumI64, &constantSumI128);
    plans->decimal_last_input_layout = sums.layout;
    uint8_t constantEmpty = 0;
    OmniSubOpDecimalSumSoAMergeBatch v3Batch{};
    v3Batch.rows = rows;
    v3Batch.nulls = OmniSubOpNullMask{};
    v3Batch.sums = sums;
    v3Batch.sum_nulls = MakeChildNullMask(vector, rowOffset, rowCount);
    v3Batch.empty_flags = MakeU8Column(emptyVector, &constantEmpty);
    v3Batch.empty_nulls = MakeChildNullMask(emptyVector, rowOffset, rowCount);
    v3Batch.empty_value_row_offset = rowOffset;
    BaseVector *invalidVector = channels->size() > 2
        ? batch->Get((*channels)[2]) : nullptr;
    uint8_t constantInvalid = 0;
    if (invalidVector != nullptr) {
        v3Batch.invalid_flags = MakeU8Column(invalidVector, &constantInvalid);
        v3Batch.invalid_nulls = MakeChildNullMask(
            invalidVector, rowOffset, rowCount);
        v3Batch.invalid_value_row_offset = rowOffset;
    } else {
        v3Batch.invalid_flags.layout = OMNI_SUBOP_VALUE_FLAT;
        v3Batch.invalid_flags.values = nullptr;
        v3Batch.invalid_flags.value_count = 0;
    }
    v3Batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
    v3Batch.single_base = reinterpret_cast<char *>(state);
    v3Batch.state_layout = stateLayout;
    return CheckStatus(plans, "decimal SUM merge single",
        handle->entry.decimal_soa_merge(
            static_cast<const OmniSubOpDecimalSumPlan *>(handle->plan),
            &v3Batch, MetricsFor(*handle)));
}

} // namespace

bool TryExtractAggregateI64(
    const AggregateV3PlanSetPtr &plans,
    bool single,
    const AggregateState *singleState,
    std::vector<AggregateState *> *groupStates,
    std::vector<BaseVector *> &vectors,
    int32_t rowOffset,
    int32_t rowCount,
    int32_t aggStateOffset)
{
    if (plans == nullptr) {
        return false;
    }
    if (plans->extract == nullptr || vectors.empty() || vectors[0] == nullptr) {
        return CheckStatus(plans, "aggregate extraction shape",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!CheckInjectedStatus(plans, "aggregate extraction", gExtractFaultStatusForTest)) {
        return false;
    }
    const auto &handle = plans->extract;
    const int32_t count = single ? 1 : rowCount;
    if (single && singleState == nullptr) {
        return CheckStatus(plans, "extraction single state",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!single && (groupStates == nullptr ||
        static_cast<int32_t>(groupStates->size()) < count)) {
        return CheckStatus(plans, "aggregate extraction group states",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }

    BaseVector *outputVector = vectors[0];
    char *singleBase = reinterpret_cast<char *>(
        const_cast<AggregateState *>(singleState));
    char *singleBases[1] = {singleBase};
    char *const *bases = single ? singleBases
        : reinterpret_cast<char * const *>(groupStates->data());
    auto *outputValues = gExtractOutputValuesNullForTest
        ? nullptr
        : static_cast<int64_t *>(GetValuesFromVector<OMNI_LONG>(outputVector));
    if (outputValues == nullptr) {
        return CheckStatus(plans, "aggregate extraction output values",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    outputValues += rowOffset;
    ResizeScratchExact(plans->i64_extract_nulls,
        static_cast<size_t>(count), static_cast<uint8_t>(0));
    auto &nullFlags = plans->i64_extract_nulls;

    OmniSubOpI64ValueStateView state{};
    state.mapping = OMNI_SUBOP_STATE_GROUP_BASES;
    state.group_bases = bases;
    state.value_offset = aggStateOffset;
    state.empty_state = MakeEnumEmptyState(aggStateOffset + kI64FlagOffset);

    int32_t status = OMNI_SUBOP_AGG_INVALID_BATCH;
    switch (plans->family) {
    case Family::SumI64: {
        OmniSubOpI64ExtractBatch batch{};
        batch.num_groups = count;
        batch.state = state;
        batch.output.values = outputValues;
        batch.output.null_flags = nullFlags.data();
        status = handle->entry.sum_i64_extract(
            static_cast<const OmniSubOpSumI64Plan *>(handle->plan), &batch);
        break;
    }
    case Family::Count: {
        OmniSubOpI64CounterStateView counter{};
        counter.mapping = OMNI_SUBOP_STATE_GROUP_BASES;
        counter.group_bases = bases;
        counter.value_offset = aggStateOffset;
        OmniSubOpCountExtractBatch batch{};
        batch.num_groups = count;
        batch.state = counter;
        batch.output.values = outputValues;
        batch.output.null_flags = nullptr;
        status = handle->entry.count_extract(
            static_cast<const OmniSubOpCountPlan *>(handle->plan), &batch);
        break;
    }
    case Family::MinMaxI64: {
        OmniSubOpMinMaxI64ExtractBatch batch{};
        batch.num_groups = count;
        batch.state = state;
        batch.output.values = outputValues;
        batch.output.null_flags = nullFlags.data();
        status = handle->entry.min_max_extract(
            static_cast<const OmniSubOpMinMaxI64Plan *>(handle->plan), &batch);
        break;
    }
    default:
        return CheckStatus(plans, "aggregate extraction family",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!CheckStatus(plans, "int64 extraction", status)) {
        return false;
    }

    if (plans->family == Family::Count) {
        return true;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (nullFlags[static_cast<size_t>(i)] != 0) {
            outputVector->SetNull(rowOffset + i);
        } else {
            outputVector->SetNotNull(rowOffset + i);
        }
    }
    return true;
}

bool TryExtractDecimal(
    const AggregateV3PlanSetPtr &plans,
    bool single,
    const AggregateState *singleState,
    std::vector<AggregateState *> *groupStates,
    std::vector<BaseVector *> &vectors,
    int32_t rowOffset,
    int32_t rowCount,
    int32_t aggStateOffset,
    bool outputPartial)
{
    if (plans == nullptr) {
        return false;
    }
    if (plans->extract == nullptr || vectors.empty() || vectors[0] == nullptr) {
        return CheckStatus(plans, "aggregate extraction shape",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (plans->family != Family::DecimalSum) {
        return CheckStatus(plans, "decimal extraction family",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!CheckInjectedStatus(plans, "decimal extraction", gExtractFaultStatusForTest)) {
        return false;
    }
    const int32_t count = single ? 1 : rowCount;
    if (single && singleState == nullptr) {
        return CheckStatus(plans, "extraction single state",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (!single && (groupStates == nullptr ||
        static_cast<int32_t>(groupStates->size()) < count)) {
        return CheckStatus(plans, "decimal extraction group states",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    // Single update receives the already-offset inner state, while extraction
    // receives the outer state. Normalize extraction to the same inner-base
    // and zero-layout convention used by single update.
    char *singleBase = single
        ? reinterpret_cast<char *>(const_cast<AggregateState *>(singleState)) + aggStateOffset
        : nullptr;
    char *singleBases[1] = {singleBase};
    char *const *bases = single ? singleBases
        : reinterpret_cast<char * const *>(groupStates->data());
    const auto layout = MakeDecimalStateLayout(
        plans->decimal_state_i128, single, aggStateOffset);

    ResizeScratchExact(plans->decimal_extract_values,
        static_cast<size_t>(count), OmniSubOpDecimalValueI128{});
    ResizeScratchExact(plans->decimal_extract_nulls,
        static_cast<size_t>(count), static_cast<uint8_t>(0));
    auto &values = plans->decimal_extract_values;
    auto &nulls = plans->decimal_extract_nulls;
    int32_t status = OMNI_SUBOP_AGG_INVALID_BATCH;

    if (outputPartial != plans->decimal_partial_output) {
        return CheckStatus(plans, "decimal partial extraction mode",
            OMNI_SUBOP_AGG_INVALID_BATCH);
    }
    if (outputPartial) {
        if (vectors.size() < 2 || vectors[1] == nullptr) {
            return CheckStatus(plans, "decimal partial extraction outputs",
                OMNI_SUBOP_AGG_INVALID_BATCH);
        }
        ResizeScratchExact(plans->decimal_extract_overflow,
            static_cast<size_t>(count), static_cast<int64_t>(0));
        ResizeScratchExact(plans->decimal_extract_empty,
            static_cast<size_t>(count), static_cast<uint8_t>(0));
        ResizeScratchExact(plans->decimal_extract_invalid,
            static_cast<size_t>(count), static_cast<uint8_t>(0));
        auto &overflow = plans->decimal_extract_overflow;
        auto &empty = plans->decimal_extract_empty;
        auto &invalid = plans->decimal_extract_invalid;
        OmniSubOpDecimalSumPartialExtractBatch batch{};
        batch.num_groups = count;
        batch.group_bases = bases;
        batch.state_layout = layout;
        batch.output.sums = values.data();
        batch.output.overflow = overflow.data();
        batch.output.null_flags = nulls.data();
        batch.output.empty_flags = empty.data();
        batch.output.invalid_flags = invalid.data();
        status = plans->extract->entry.decimal_partial_extract(
            static_cast<const OmniSubOpDecimalSumPlan *>(plans->extract->plan),
            &batch);
        if (!CheckStatus(plans, "decimal partial extraction", status)) {
            return false;
        }

        auto *sumVector = vectors[0];
        auto *emptyVector = vectors[1];
        const int32_t scaleDiff = plans->decimal_output_scale -
            plans->decimal_input_scale;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t row = rowOffset + i;
            const bool isEmpty = empty[static_cast<size_t>(i)] != 0;
            const bool isInvalid = invalid[static_cast<size_t>(i)] != 0;
            auto value = values[static_cast<size_t>(i)];
            if (isEmpty) {
                // Empty partials are valid Row(sum, isEmpty) inputs: publish a
                // zero child and a non-null sum slot so the next merge stage
                // observes the EMPTY child rather than an external NULL row.
                if (plans->decimal_output_i128) {
                    static_cast<vec::Vector<Decimal128> *>(sumVector)->SetValue(
                        row, Decimal128(0));
                } else {
                    static_cast<vec::Vector<int64_t> *>(sumVector)->SetValue(
                        row, 0);
                }
                sumVector->SetNotNull(row);
            } else if (nulls[static_cast<size_t>(i)] != 0 || isInvalid ||
                !AdjustDecimalSumForOverflow(value,
                    overflow[static_cast<size_t>(i)],
                    plans->decimal_state_i128, &value) ||
                !RescaleDecimalForOutput(scaleDiff,
                    plans->decimal_precision, &value)) {
                sumVector->SetNull(row);
            } else if (plans->decimal_output_i128) {
                static_cast<vec::Vector<Decimal128> *>(sumVector)->SetValue(
                    row, FromNeutralDecimal(value));
            } else {
                static_cast<vec::Vector<int64_t> *>(sumVector)->SetValue(
                    row, FromNeutralDecimalI64(value));
            }
            static_cast<vec::Vector<bool> *>(emptyVector)->SetValue(
                row, isEmpty);
        }
        (void)invalid;
        return true;
    }

    OmniSubOpDecimalSumExtractBatch batch{};
    batch.num_groups = count;
    batch.group_bases = bases;
    batch.state_layout = layout;
    batch.output.values = values.data();
    batch.output.null_flags = nulls.data();
    status = plans->extract->entry.decimal_extract(
        static_cast<const OmniSubOpDecimalSumPlan *>(plans->extract->plan),
        &batch);
    if (!CheckStatus(plans, "decimal final extraction", status)) {
        return false;
    }

    auto *output = vectors[0];
    const int32_t scaleDiff = plans->decimal_output_scale -
        plans->decimal_input_scale;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t row = rowOffset + i;
        auto value = values[static_cast<size_t>(i)];
        const bool valid = nulls[static_cast<size_t>(i)] == 0 &&
            RescaleDecimalForOutput(scaleDiff,
                plans->decimal_precision, &value);
        if (!valid) {
            output->SetNull(row);
        } else if (plans->decimal_output_i128) {
            static_cast<vec::Vector<Decimal128> *>(output)->SetValue(
                row, FromNeutralDecimal(value));
        } else {
            static_cast<vec::Vector<int64_t> *>(output)->SetValue(
                row, FromNeutralDecimalI64(value));
        }
    }
    return true;
}

bool ValidateAggregateV3Abi()
{
    try {
        return OpenProvider() != nullptr;
    } catch (const OmniException &) {
        return false;
    }
}

void SetAggregateV3AbiVersionOverrideForTest(int32_t version)
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    gAbiVersionOverrideForTest = version;
#else
    (void)version;
#endif
}

void SetAggregateV3FaultStatusForTest(int32_t planStatus, int32_t processStatus,
    int32_t extractStatus)
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    gPlanFaultStatusForTest = planStatus;
    gProcessFaultStatusForTest = processStatus;
    gExtractFaultStatusForTest = extractStatus;
#else
    (void)planStatus;
    (void)processStatus;
    (void)extractStatus;
#endif
}

void SetAggregateV3FamilyForTest(
    const AggregateV3PlanSetPtr &plans, int32_t family)
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    if (plans != nullptr) {
        plans->family = static_cast<Family>(family);
    }
#else
    (void)plans;
    (void)family;
#endif
}

void SetAggregateV3ExtractOutputValuesNullForTest(bool enabled)
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    gExtractOutputValuesNullForTest = enabled;
#else
    (void)enabled;
#endif
}

uint64_t GetAggregateV3PlanHandleCountForTest()
{
    return gPlanHandleCountForTest;
}

AggregateV3MetricsForTest GetAggregateV3MetricsForTest(
    const AggregateV3PlanSetPtr &plans, bool merge)
{
    AggregateV3MetricsForTest snapshot{};
    if (plans == nullptr) {
        return snapshot;
    }
    const auto &handle = merge ? plans->merge : plans->raw;
    if (handle == nullptr) {
        return snapshot;
    }
    const auto &metrics = handle->metrics;
    snapshot.selectedRows = metrics.selected_rows;
    snapshot.contributingRows = metrics.contributing_rows;
    snapshot.nullSkippedRows = metrics.null_skipped_rows;
    snapshot.stateUpdates = metrics.state_updates;
    snapshot.backendId = metrics.backend_id;
    return snapshot;
}

size_t GetAggregateV3DecimalInputScratchCapacityForTest(
    const AggregateV3PlanSetPtr &)
{
    return 0;
}

size_t GetAggregateV3DecimalMaterializedRowsForTest(
    const AggregateV3PlanSetPtr &plans)
{
    return plans == nullptr ? 0 : plans->decimal_materialized_rows;
}

int32_t GetAggregateV3LastDecimalInputLayoutForTest(
    const AggregateV3PlanSetPtr &plans)
{
    return plans == nullptr ? static_cast<int32_t>(OMNI_SUBOP_VALUE_FLAT)
        : static_cast<int32_t>(plans->decimal_last_input_layout);
}

size_t GetAggregateV3DecimalExtractScratchCapacityForTest(
    const AggregateV3PlanSetPtr &plans)
{
    return plans == nullptr ? 0
        : plans->decimal_extract_values.capacity();
}

size_t GetAggregateV3I64ExtractScratchCapacityForTest(
    const AggregateV3PlanSetPtr &plans)
{
    return plans == nullptr ? 0 : plans->i64_extract_nulls.capacity();
}

void ClearAggregateV3FaultStatusForTest()
{
#ifdef OMNI_SUBOP_TEST_HOOKS
    gPlanFaultStatusForTest = OMNI_SUBOP_AGG_OK;
    gProcessFaultStatusForTest = OMNI_SUBOP_AGG_OK;
    gExtractFaultStatusForTest = OMNI_SUBOP_AGG_OK;
    gExtractOutputValuesNullForTest = false;
    gAbiVersionOverrideForTest = 0;
#endif
}

} // namespace op
} // namespace omniruntime

#endif // OMNI_SUBOP_ENABLED
