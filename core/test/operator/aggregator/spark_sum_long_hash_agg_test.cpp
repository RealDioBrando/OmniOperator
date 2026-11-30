/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: HashAgg group-path tests for Spark sum(bigint) (SVE fast path when available)
 */
#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "operator/aggregation/aggregator/aggregator_factory.h"
#include "operator/aggregation/aggregator/aggregator_util.h"
#include "operator/aggregation/aggregator/sum_int64_sve_hash_agg.h"
#include "operator/execution_context.h"
#include "type/data_type.h"
#include "vector/vector.h"
#include "vector/vector_helper.h"

namespace omniruntime {
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;

namespace {
std::unique_ptr<Aggregator> MakeSparkSumLong(bool inputRaw = true, bool outputPartial = true)
{
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels = {0};
    auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(LongType()).get(),
        *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, inputRaw, outputPartial);
    return agg;
}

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
} // namespace

TEST(SparkSumLongHashAggTest, FlatWithNullsAndDuplicateGroups)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    // 2 groups; rows map as [g0, g1, g0, g1, null→g0] with duplicate groups in a 4-lane window.
    constexpr int32_t rowCount = 5;
    auto groups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> rowStates = {
        groups.groups[0], groups.groups[1], groups.groups[0], groups.groups[1], groups.groups[0]};

    auto *col = new Vector<int64_t>(rowCount);
    col->SetValue(0, 10);
    col->SetValue(1, 20);
    col->SetValue(2, 30);
    col->SetValue(3, 40);
    col->SetNull(4);

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);

    agg->ProcessGroup(rowStates, vecBatch, 0);

    auto *out0 = new Vector<int64_t>(1);
    auto *out1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract0 = {out0};
    std::vector<BaseVector *> extract1 = {out1};
    agg->ExtractValues(groups.groups[0], extract0, 0);
    agg->ExtractValues(groups.groups[1], extract1, 0);

    EXPECT_FALSE(out0->IsNull(0));
    EXPECT_FALSE(out1->IsNull(0));
    EXPECT_EQ(40, out0->GetValue(0)); // 10+30, null skipped
    EXPECT_EQ(60, out1->GetValue(0)); // 20+40

    VectorHelper::FreeVecBatch(vecBatch);
    delete out0;
    delete out1;
}

TEST(SparkSumLongHashAggTest, ConstantInput)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 4;
    auto groups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> rowStates = {
        groups.groups[0], groups.groups[1], groups.groups[0], groups.groups[1]};

    auto *col = new ConstVector<int64_t>(7, OMNI_LONG, rowCount);
    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);

    agg->ProcessGroup(rowStates, vecBatch, 0);

    auto *out0 = new Vector<int64_t>(1);
    auto *out1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract0 = {out0};
    std::vector<BaseVector *> extract1 = {out1};
    agg->ExtractValues(groups.groups[0], extract0, 0);
    agg->ExtractValues(groups.groups[1], extract1, 0);

    EXPECT_EQ(14, out0->GetValue(0));
    EXPECT_EQ(14, out1->GetValue(0));

    VectorHelper::FreeVecBatch(vecBatch);
    delete out0;
    delete out1;
}

TEST(SparkSumLongHashAggTest, DictionaryInput)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 4;
    auto groups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> rowStates = {
        groups.groups[0], groups.groups[0], groups.groups[1], groups.groups[1]};

    auto *dictSource = new Vector<int64_t>(3);
    dictSource->SetValue(0, 100);
    dictSource->SetValue(1, 200);
    dictSource->SetValue(2, 300);
    int32_t ids[4] = {0, 1, 2, 0};
    auto *dictVec = VectorHelper::CreateDictionary(ids, rowCount, dictSource);

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(dictVec);

    agg->ProcessGroup(rowStates, vecBatch, 0);

    auto *out0 = new Vector<int64_t>(1);
    auto *out1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract0 = {out0};
    std::vector<BaseVector *> extract1 = {out1};
    agg->ExtractValues(groups.groups[0], extract0, 0);
    agg->ExtractValues(groups.groups[1], extract1, 0);

    EXPECT_FALSE(out0->IsNull(0));
    EXPECT_FALSE(out1->IsNull(0));
    EXPECT_EQ(300, out0->GetValue(0)); // 100+200
    EXPECT_EQ(400, out1->GetValue(0)); // 300+100

    VectorHelper::FreeVecBatch(vecBatch);
    delete dictSource;
    delete out0;
    delete out1;
}

TEST(SparkSumLongHashAggTest, WrappingOverflowAcrossGroups)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 3;
    auto groups = MakeGroups(agg.get(), 1);
    std::vector<AggregateState *> rowStates = {groups.groups[0], groups.groups[0], groups.groups[0]};

    auto *col = new Vector<int64_t>(rowCount);
    col->SetValue(0, 9223372036854774807LL);
    col->SetValue(1, 9223372036854774807LL);
    col->SetValue(2, 9223372036854774807LL);

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);

    agg->ProcessGroup(rowStates, vecBatch, 0);

    auto *out = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract = {out};
    agg->ExtractValues(groups.groups[0], extract, 0);

    // Same wrapping result as spark_sum_long_overflow (3x near-max).
    EXPECT_FALSE(out->IsNull(0));
    EXPECT_EQ(9223372036854772805LL, out->GetValue(0));

    VectorHelper::FreeVecBatch(vecBatch);
    delete out;
}

TEST(SparkSumLongHashAggTest, FinalStagePartialSums)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong(false, false);
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 3;
    auto groups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> rowStates = {groups.groups[0], groups.groups[1], groups.groups[0]};

    auto *col = new Vector<int64_t>(rowCount);
    col->SetValue(0, 11);
    col->SetValue(1, 22);
    col->SetValue(2, 33);

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);

    agg->ProcessGroup(rowStates, vecBatch, 0);

    auto *out0 = new Vector<int64_t>(1);
    auto *out1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract0 = {out0};
    std::vector<BaseVector *> extract1 = {out1};
    agg->ExtractValues(groups.groups[0], extract0, 0);
    agg->ExtractValues(groups.groups[1], extract1, 0);

    EXPECT_EQ(44, out0->GetValue(0));
    EXPECT_EQ(22, out1->GetValue(0));

    VectorHelper::FreeVecBatch(vecBatch);
    delete out0;
    delete out1;
}

TEST(SparkSumLongHashAggTest, SpillRestoreAndFinalExtraction)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 4;
    auto sourceGroups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> sourceRows = {
        sourceGroups.groups[0], sourceGroups.groups[1], sourceGroups.groups[0], sourceGroups.groups[1]};
    auto *sourceColumn = new Vector<int64_t>(rowCount);
    sourceColumn->SetValue(0, 10);
    sourceColumn->SetValue(1, 20);
    sourceColumn->SetValue(2, 30);
    sourceColumn->SetValue(3, 40);
    auto *sourceBatch = new VectorBatch(rowCount);
    sourceBatch->Append(sourceColumn);
    agg->ProcessGroup(sourceRows, sourceBatch, 0);

    auto *spillValues = new Vector<int64_t>(2);
    std::vector<BaseVector *> spillVec = {spillValues};
    agg->ExtractValuesForSpill(sourceGroups.groups, spillVec);
    EXPECT_EQ(40, spillValues->GetValue(0));
    EXPECT_EQ(60, spillValues->GetValue(1));

    auto destinationGroups = MakeGroups(agg.get(), 2);
    std::vector<AggregateState *> destinationRows = {
        destinationGroups.groups[0], destinationGroups.groups[1]};
    auto *destinationColumn = new Vector<int64_t>(2);
    destinationColumn->SetValue(0, 5);
    destinationColumn->SetValue(1, 7);
    auto *destinationBatch = new VectorBatch(2);
    destinationBatch->Append(destinationColumn);
    agg->ProcessGroup(destinationRows, destinationBatch, 0);

    auto *spillBatch = new VectorBatch(2);
    spillBatch->Append(spillValues);
    std::vector<UnspillRowInfo> unspillRows = {
        UnspillRowInfo{destinationGroups.groups[0], spillBatch, 0},
        UnspillRowInfo{destinationGroups.groups[1], spillBatch, 1}};
    int32_t vectorIndex = 0;
    agg->ProcessGroupUnspill(unspillRows, 2, vectorIndex);
    EXPECT_EQ(1, vectorIndex);

    auto *out0 = new Vector<int64_t>(1);
    auto *out1 = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract0 = {out0};
    std::vector<BaseVector *> extract1 = {out1};
    agg->ExtractValues(destinationGroups.groups[0], extract0, 0);
    agg->ExtractValues(destinationGroups.groups[1], extract1, 0);
    EXPECT_EQ(45, out0->GetValue(0));
    EXPECT_EQ(67, out1->GetValue(0));

    VectorHelper::FreeVecBatch(spillBatch);
    VectorHelper::FreeVecBatch(destinationBatch);
    VectorHelper::FreeVecBatch(sourceBatch);
    delete out0;
    delete out1;
}

TEST(SparkSumLongHashAggTest, LargeBatchWithNulls)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 64;
    constexpr int32_t groupCount = 2;
    auto groups = MakeGroups(agg.get(), groupCount);
    std::vector<AggregateState *> rowStates(rowCount);
    auto *col = new Vector<int64_t>(rowCount);
    int64_t expect[groupCount] = {0, 0};
    for (int32_t i = 0; i < rowCount; ++i) {
        const int32_t g = i % groupCount;
        rowStates[static_cast<size_t>(i)] = groups.groups[static_cast<size_t>(g)];
        if (i % 5 == 0) {
            col->SetNull(i);
            continue;
        }
        const int64_t v = i + 1;
        col->SetValue(i, v);
        expect[g] += v;
    }

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);
    agg->ProcessGroup(rowStates, vecBatch, 0);

    for (int32_t g = 0; g < groupCount; ++g) {
        auto *out = new Vector<int64_t>(1);
        std::vector<BaseVector *> extract = {out};
        agg->ExtractValues(groups.groups[static_cast<size_t>(g)], extract, 0);
        EXPECT_EQ(expect[g], out->GetValue(0)) << "group " << g;
        delete out;
    }

    VectorHelper::FreeVecBatch(vecBatch);
}

TEST(SparkSumLongHashAggTest, LargeBatchFlatManyGroups)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    constexpr int32_t rowCount = 64;
    constexpr int32_t groupCount = 4;
    auto groups = MakeGroups(agg.get(), groupCount);
    std::vector<AggregateState *> rowStates(rowCount);
    auto *col = new Vector<int64_t>(rowCount);
    int64_t expect[groupCount] = {0, 0, 0, 0};
    for (int32_t i = 0; i < rowCount; ++i) {
        const int32_t g = i % groupCount;
        rowStates[static_cast<size_t>(i)] = groups.groups[static_cast<size_t>(g)];
        const int64_t v = i + 1;
        col->SetValue(i, v);
        expect[g] += v;
    }

    auto *vecBatch = new VectorBatch(rowCount);
    vecBatch->Append(col);
    agg->ProcessGroup(rowStates, vecBatch, 0);

    for (int32_t g = 0; g < groupCount; ++g) {
        auto *out = new Vector<int64_t>(1);
        std::vector<BaseVector *> extract = {out};
        agg->ExtractValues(groups.groups[static_cast<size_t>(g)], extract, 0);
        EXPECT_EQ(expect[g], out->GetValue(0)) << "group " << g;
        delete out;
    }

    VectorHelper::FreeVecBatch(vecBatch);
}

TEST(SparkSumLongHashAggTest, CanUseSveGateIsStable)
{
    // Gate must be side-effect free and consistent within a process.
    const bool a = CanUseSveHashAggSumInt64();
    const bool b = CanUseSveHashAggSumInt64();
    EXPECT_EQ(a, b);
}

TEST(SparkSumLongHashAggTest, MixedStateSerdeEmptyNormalOverflow)
{
    auto agg = MakeSparkSumLong();
    ASSERT_TRUE(agg->SupportsMixedStateSerde());

    auto source = MakeGroups(agg.get(), 3);
    auto *sourceEmpty = reinterpret_cast<SumInt64FlatState *>(source.groups[0]);
    auto *sourceNormal = reinterpret_cast<SumInt64FlatState *>(source.groups[1]);
    auto *sourceOverflow = reinterpret_cast<SumInt64FlatState *>(source.groups[2]);
    sourceEmpty->value = 0;
    sourceEmpty->valueState = AggValueState::EMPTY_VALUE;
    sourceNormal->value = 12;
    sourceNormal->valueState = AggValueState::NORMAL;
    sourceOverflow->value = 0;
    sourceOverflow->valueState = AggValueState::OVERFLOWED;

    const int32_t stateSize = agg->GetMixedStateSerializeSize(source.groups[0]);
    EXPECT_GT(stateSize, 0);
    std::vector<uint8_t> wire(static_cast<size_t>(stateSize) * source.groups.size());
    auto *cursor = wire.data();
    for (auto *group : source.groups) {
        cursor = agg->SerializeMixedState(group, cursor);
    }
    EXPECT_EQ(cursor, wire.data() + wire.size());

    auto destination = MakeGroups(agg.get(), 3);
    const uint8_t *reader = wire.data();
    for (auto *group : destination.groups) {
        reader = agg->MergeMixedState(group, reader);
    }
    EXPECT_EQ(reader, wire.data() + wire.size());

    auto *destinationEmpty = reinterpret_cast<SumInt64FlatState *>(destination.groups[0]);
    auto *destinationNormal = reinterpret_cast<SumInt64FlatState *>(destination.groups[1]);
    auto *destinationOverflow = reinterpret_cast<SumInt64FlatState *>(destination.groups[2]);
    EXPECT_EQ(AggValueState::EMPTY_VALUE, destinationEmpty->valueState);
    EXPECT_EQ(AggValueState::NORMAL, destinationNormal->valueState);
    EXPECT_EQ(12, destinationNormal->value);
    EXPECT_EQ(AggValueState::OVERFLOWED, destinationOverflow->valueState);

    auto existing = MakeGroups(agg.get(), 1);
    auto *existingNormal = reinterpret_cast<SumInt64FlatState *>(existing.groups[0]);
    existingNormal->value = 5;
    existingNormal->valueState = AggValueState::NORMAL;
    agg->MergeMixedState(existing.groups[0], wire.data() + stateSize);
    EXPECT_EQ(17, existingNormal->value);
    EXPECT_EQ(AggValueState::NORMAL, existingNormal->valueState);

    auto *out = new Vector<int64_t>(3);
    std::vector<BaseVector *> outputs = {out};
    agg->ExtractValuesBatch(destination.groups, outputs, 0, 3);
    EXPECT_TRUE(out->IsNull(0));
    EXPECT_FALSE(out->IsNull(1));
    EXPECT_EQ(12, out->GetValue(1));
    EXPECT_TRUE(out->IsNull(2));
    delete out;
}
#ifdef OMNI_SUBOP_ENABLED
TEST(SparkSumLongHashAggTest, GroupedHookHonorsRowOffsetInNullMap)
{
    auto executionContext = std::make_unique<ExecutionContext>();
    auto agg = MakeSparkSumLong();
    agg->SetExecutionContext(executionContext.get());

    auto groups = MakeGroups(agg.get(), 1);
    std::vector<AggregateState *> rowStates = {groups.groups[0], groups.groups[0]};
    auto *column = new Vector<int64_t>(4);
    column->SetValue(0, 999);
    column->SetValue(1, 100);
    column->SetNull(2);
    column->SetValue(3, 200);
    auto *batch = new VectorBatch(4);
    batch->Append(column);

    // Process rows 1 and 2 only. NullsHelper is shifted by rowOffset=1.
    agg->ProcessGroup(rowStates, batch, 1);

    auto *out = new Vector<int64_t>(1);
    std::vector<BaseVector *> extract = {out};
    agg->ExtractValues(groups.groups[0], extract, 0);
    EXPECT_EQ(100, out->GetValue(0));

    VectorHelper::FreeVecBatch(batch);
    delete out;
}
#endif

} // namespace omniruntime
