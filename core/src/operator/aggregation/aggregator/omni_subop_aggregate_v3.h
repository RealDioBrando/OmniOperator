#ifndef OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_V3_H
#define OMNI_RUNTIME_OMNI_SUBOP_AGGREGATE_V3_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "operator/aggregation/aggregator/aggregator.h"
#include "vector/vector_batch.h"

namespace omniruntime {
namespace op {

/*
 * Opaque control-plane object. The implementation TU is the only engine code
 * that includes the OmniSubOperator aggregate v3 headers.
 */
struct AggregateV3PlanSet;
using AggregateV3PlanSetPtr = std::shared_ptr<AggregateV3PlanSet>;

AggregateV3PlanSetPtr TryCreateAggregateV3Plans(
    FunctionType aggregateType,
    const DataTypes &inputTypes,
    const DataTypes &outputTypes,
    bool inputRaw,
    bool outputPartial,
    bool isOverflowAsNull);

/* ABI is checked before any provider plan is constructed. */
bool ValidateAggregateV3Abi();

/* Test-only fault-injection and observability seams. */
void SetAggregateV3AbiVersionOverrideForTest(int32_t version);
void SetAggregateV3FaultStatusForTest(int32_t planStatus, int32_t processStatus,
    int32_t extractStatus);
void SetAggregateV3FamilyForTest(
    const AggregateV3PlanSetPtr &plans, int32_t family);
void SetAggregateV3ExtractOutputValuesNullForTest(bool enabled);
void ClearAggregateV3FaultStatusForTest();
uint64_t GetAggregateV3PlanHandleCountForTest();
/* Last metrics snapshot published by the raw or merge plan. */
struct AggregateV3MetricsForTest {
    uint64_t selectedRows = 0;
    uint64_t contributingRows = 0;
    uint64_t nullSkippedRows = 0;
    uint64_t stateUpdates = 0;
    uint32_t backendId = 0;
};
AggregateV3MetricsForTest GetAggregateV3MetricsForTest(
    const AggregateV3PlanSetPtr &plans, bool merge);
size_t GetAggregateV3DecimalInputScratchCapacityForTest(
    const AggregateV3PlanSetPtr &plans);
size_t GetAggregateV3DecimalMaterializedRowsForTest(
    const AggregateV3PlanSetPtr &plans);
int32_t GetAggregateV3LastDecimalInputLayoutForTest(
    const AggregateV3PlanSetPtr &plans);
size_t GetAggregateV3DecimalExtractScratchCapacityForTest(
    const AggregateV3PlanSetPtr &plans);
size_t GetAggregateV3I64ExtractScratchCapacityForTest(
    const AggregateV3PlanSetPtr &plans);

/*
 * TryProcess* return true only when the v3 kernel completed the batch.
 * false means unsupported/invalid before mutation and the caller may run the
 * native path. Fatal kernel statuses throw OmniException.
 */
bool TryProcessAggregateGrouped(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    std::vector<AggregateState *> &rowStates,
    vec::BaseVector *vector,
    int32_t rowOffset,
    const std::shared_ptr<vec::NullsHelper> &nullMap,
    int32_t aggStateOffset,
    const uint8_t *selectedBytes = nullptr,
    vec::VectorBatch *batch = nullptr,
    const std::vector<int32_t> *channels = nullptr);

bool TryProcessAggregateSingle(
    const AggregateV3PlanSetPtr &plans,
    bool merge,
    AggregateState *state,
    vec::BaseVector *vector,
    int32_t rowOffset,
    int32_t rowCount,
    const std::shared_ptr<vec::NullsHelper> &nullMap,
    const uint8_t *selectedBytes = nullptr,
    vec::VectorBatch *batch = nullptr,
    const std::vector<int32_t> *channels = nullptr);

bool TryExtractAggregateI64(
    const AggregateV3PlanSetPtr &plans,
    bool single,
    const AggregateState *singleState,
    std::vector<AggregateState *> *groupStates,
    std::vector<vec::BaseVector *> &vectors,
    int32_t rowOffset,
    int32_t rowCount,
    int32_t aggStateOffset);

bool TryExtractDecimal(
    const AggregateV3PlanSetPtr &plans,
    bool single,
    const AggregateState *singleState,
    std::vector<AggregateState *> *groupStates,
    std::vector<vec::BaseVector *> &vectors,
    int32_t rowOffset,
    int32_t rowCount,
    int32_t aggStateOffset,
    bool outputPartial);

} // namespace op
} // namespace omniruntime

#endif
