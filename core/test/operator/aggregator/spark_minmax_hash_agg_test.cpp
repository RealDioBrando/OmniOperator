/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: HashAgg group-path tests for Spark int64 min/max.
 */
#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "operator/aggregation/aggregator/aggregator_factory.h"
#include "operator/aggregation/aggregator/aggregator_util.h"
#include "operator/execution_context.h"
#include "type/data_type.h"
#include "vector/vector.h"
#include "vector/vector_helper.h"

namespace omniruntime {
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;

namespace {
struct GroupStateBundle {
    std::unique_ptr<AggregateState[]> buf;
    std::vector<AggregateState *> groups;
};

GroupStateBundle MakeGroups(Aggregator *agg, int32_t groupCount)
{
    GroupStateBundle b;
    b.buf = std::make_unique<AggregateState[]>(agg->GetStateSize() * static_cast<size_t>(groupCount));
    b.groups.resize(static_cast<size_t>(groupCount));
    for (int32_t i = 0; i < groupCount; ++i) {
        b.groups[static_cast<size_t>(i)] = b.buf.get() + static_cast<size_t>(i) * agg->GetStateSize();
    }
    agg->SetStateOffset(0);
    agg->InitStates(b.groups);
    return b;
}

std::unique_ptr<Aggregator> MakeMin()
{
    MinAggregatorFactory factory;
    std::vector<int32_t> channels = {0};
    return factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(LongType()).get(),
        *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
}

std::unique_ptr<Aggregator> MakeMax()
{
    MaxAggregatorFactory factory;
    std::vector<int32_t> channels = {0};
    return factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(LongType()).get(),
        *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
}
} // namespace

TEST(SparkMinMaxHashAggTest, GroupedMinAndMax)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto minAgg = MakeMin();
    auto maxAgg = MakeMax();
    minAgg->SetExecutionContext(executionContext.get());
    maxAgg->SetExecutionContext(executionContext.get());

    auto minGroups = MakeGroups(minAgg.get(), 2);
    auto maxGroups = MakeGroups(maxAgg.get(), 2);
    std::vector<AggregateState *> minRows = {
        minGroups.groups[0], minGroups.groups[1], minGroups.groups[0], minGroups.groups[1]};
    std::vector<AggregateState *> maxRows = {
        maxGroups.groups[0], maxGroups.groups[1], maxGroups.groups[0], maxGroups.groups[1]};

    auto *column = new Vector<int64_t>(4);
    column->SetValue(0, 9);
    column->SetValue(1, -5);
    column->SetNull(2);
    column->SetValue(3, 7);
    auto *batch = new VectorBatch(4);
    batch->Append(column);

    minAgg->ProcessGroup(minRows, batch, 0);
    maxAgg->ProcessGroup(maxRows, batch, 0);

    auto *min0 = new Vector<int64_t>(1);
    auto *min1 = new Vector<int64_t>(1);
    auto *max0 = new Vector<int64_t>(1);
    auto *max1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> minOut0 = {min0};
    std::vector<BaseVector *> minOut1 = {min1};
    std::vector<BaseVector *> maxOut0 = {max0};
    std::vector<BaseVector *> maxOut1 = {max1};
    minAgg->ExtractValues(minGroups.groups[0], minOut0, 0);
    minAgg->ExtractValues(minGroups.groups[1], minOut1, 0);
    maxAgg->ExtractValues(maxGroups.groups[0], maxOut0, 0);
    maxAgg->ExtractValues(maxGroups.groups[1], maxOut1, 0);
    EXPECT_EQ(9, min0->GetValue(0));
    EXPECT_EQ(-5, min1->GetValue(0));
    EXPECT_EQ(9, max0->GetValue(0));
    EXPECT_EQ(7, max1->GetValue(0));

    VectorHelper::FreeVecBatch(batch);
    delete min0;
    delete min1;
    delete max0;
    delete max1;
}

TEST(SparkMinMaxHashAggTest, AllNullGroupIsEmpty)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeMin();
    agg->SetExecutionContext(executionContext.get());
    auto groups = MakeGroups(agg.get(), 1);
    std::vector<AggregateState *> rowStates = {groups.groups[0]};
    auto *column = new Vector<int64_t>(1);
    column->SetNull(0);
    auto *batch = new VectorBatch(1);
    batch->Append(column);
    agg->ProcessGroup(rowStates, batch, 0);
    auto *out = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract = {out};
    agg->ExtractValues(groups.groups[0], extract, 0);
    EXPECT_TRUE(out->IsNull(0));
    VectorHelper::FreeVecBatch(batch);
    delete out;
}
#ifdef OMNI_SUBOP_ENABLED
TEST(SparkMinMaxHashAggTest, GroupedHooksHonorRowOffsetInNullMap)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto minAgg = MakeMin();
    auto maxAgg = MakeMax();
    minAgg->SetExecutionContext(executionContext.get());
    maxAgg->SetExecutionContext(executionContext.get());

    auto minGroups = MakeGroups(minAgg.get(), 1);
    auto maxGroups = MakeGroups(maxAgg.get(), 1);
    std::vector<AggregateState *> minRows = {minGroups.groups[0], minGroups.groups[0]};
    std::vector<AggregateState *> maxRows = {maxGroups.groups[0], maxGroups.groups[0]};
    auto *column = new Vector<int64_t>(4);
    column->SetValue(0, 999);
    column->SetValue(1, 9);
    column->SetNull(2);
    column->SetValue(3, -5);
    auto *batch = new VectorBatch(4);
    batch->Append(column);

    // Process rows 1 and 2 only. NullsHelper is shifted by rowOffset=1.
    minAgg->ProcessGroup(minRows, batch, 1);
    maxAgg->ProcessGroup(maxRows, batch, 1);

    auto *minOut = new Vector<int64_t>(1);
    auto *maxOut = new Vector<int64_t>(1);
    std::vector<BaseVector *> minExtract = {minOut};
    std::vector<BaseVector *> maxExtract = {maxOut};
    minAgg->ExtractValues(minGroups.groups[0], minExtract, 0);
    maxAgg->ExtractValues(maxGroups.groups[0], maxExtract, 0);
    EXPECT_EQ(9, minOut->GetValue(0));
    EXPECT_EQ(9, maxOut->GetValue(0));

    VectorHelper::FreeVecBatch(batch);
    delete minOut;
    delete maxOut;
}
#endif

} // namespace omniruntime
