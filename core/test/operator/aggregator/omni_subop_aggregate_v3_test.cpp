#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "operator/aggregation/aggregation.h"
#include "operator/aggregation/aggregator/aggregator_factory.h"
#include "operator/aggregation/aggregator/aggregator_util.h"
#include "operator/aggregation/aggregator/omni_subop_aggregate_v3.h"
#include "operator/aggregation/aggregator/sum_spark_decimal_aggregator.h"
#include "operator/aggregation/aggregator/typed_aggregator.h"
#include "operator/aggregation/non_group_aggregation.h"
#include "operator/operator.h"
#include "type/data_type.h"
#include "util/config_util.h"
#include "util/test_agg_util.h"
#include "vector/vector.h"
#include "vector/vector_helper.h"
#ifdef OMNI_SUBOP_ENABLED
#include "omni_subop/aggregate/aggregate_v3.h"
#endif

using namespace omniruntime;
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;

namespace {

std::unique_ptr<DataTypes> LongTypes()
{
    return AggregatorUtil::WrapWithDataTypes(LongType());
}

std::unique_ptr<DataTypes> DecimalTypes(DataTypePtr type)
{
    return AggregatorUtil::WrapWithDataTypes(std::move(type));
}

template <typename T>
AggregateV3PlanSetPtr BindPlans(T &aggregator, omniruntime::op::FunctionType type,
    const DataTypes &input, const DataTypes &output,
    bool inputRaw, bool outputPartial, bool overflowAsNull = false)
{
    auto plans = TryCreateAggregateV3Plans(
        type, input, output, inputRaw, outputPartial, overflowAsNull);
    EXPECT_TRUE(plans != nullptr);
    static_cast<TypedAggregator *>(aggregator.get())->SetAggregateV3Plans(plans);
    return plans;
}

template <typename T>
std::unique_ptr<AggregateState[]> MakeState(T &aggregator)
{
    aggregator->SetStateOffset(0);
    auto state = std::make_unique<AggregateState[]>(aggregator->GetStateSize());
    aggregator->InitState(state.get());
    return state;
}

template <typename T>
std::unique_ptr<AggregateState[]> MakeStateAtOffset(T &aggregator, int32_t offset)
{
    aggregator->SetStateOffset(offset);
    auto state = std::make_unique<AggregateState[]>(offset + aggregator->GetStateSize());
    aggregator->InitState(state.get());
    return state;
}

std::unique_ptr<Vector<int64_t>> MakeLongInput(
    std::initializer_list<int64_t> values, DataTypeId typeId = OMNI_LONG)
{
    auto vector = std::make_unique<Vector<int64_t>>(
        static_cast<int32_t>(values.size()), typeId);
    int32_t index = 0;
    for (const auto value : values) {
        vector->SetValue(index++, value);
    }
    return vector;
}

std::unique_ptr<Vector<Decimal128>> MakeDecimal128Input(
    std::initializer_list<int64_t> values)
{
    auto vector = std::make_unique<Vector<Decimal128>>(
        static_cast<int32_t>(values.size()), OMNI_DECIMAL128);
    int32_t index = 0;
    for (const auto value : values) {
        vector->SetValue(index++, Decimal128(value));
    }
    return vector;
}

template <typename T>
std::unique_ptr<Vector<T>> MakeNullableEmptyVector(DataTypeId typeId)
{
    auto source = std::make_unique<Vector<T>>(1, typeId);
    source->SetNull(0);
    auto *empty = static_cast<Vector<T> *>(source->Slice(0, 0));
    empty->SetNullFlag(true);
    return std::unique_ptr<Vector<T>>(empty);
}

std::unique_ptr<BaseVector> MakeLongDictionary(
    const std::vector<int64_t> &dictionary,
    const std::vector<int32_t> &ids,
    DataTypeId typeId = OMNI_LONG,
    std::initializer_list<int32_t> nullRows = {})
{
    auto base = std::make_unique<Vector<int64_t>>(
        static_cast<int32_t>(dictionary.size()), typeId);
    for (int32_t i = 0; i < static_cast<int32_t>(dictionary.size()); ++i) {
        base->SetValue(i, dictionary[static_cast<size_t>(i)]);
    }
    auto idsCopy = ids;
    auto *vector = VectorHelper::CreateDictionaryVector(
        idsCopy.data(), static_cast<int32_t>(idsCopy.size()), base.get(), typeId);
    for (const int32_t row : nullRows) {
        vector->SetNull(row);
    }
    return std::unique_ptr<BaseVector>(vector);
}

std::unique_ptr<BaseVector> MakeDecimal128Dictionary(
    const std::vector<int64_t> &dictionary,
    const std::vector<int32_t> &ids,
    std::initializer_list<int32_t> nullRows = {})
{
    auto base = std::make_unique<Vector<Decimal128>>(
        static_cast<int32_t>(dictionary.size()), OMNI_DECIMAL128);
    for (int32_t i = 0; i < static_cast<int32_t>(dictionary.size()); ++i) {
        base->SetValue(i, Decimal128(dictionary[static_cast<size_t>(i)]));
    }
    auto idsCopy = ids;
    auto *vector = VectorHelper::CreateDictionaryVector(
        idsCopy.data(), static_cast<int32_t>(idsCopy.size()), base.get(),
        OMNI_DECIMAL128);
    for (const int32_t row : nullRows) {
        vector->SetNull(row);
    }
    return std::unique_ptr<BaseVector>(vector);
}

VectorBatch *MakeBatch(BaseVector *vector, int32_t rowCount)
{
    auto *batch = new VectorBatch(rowCount);
    batch->Append(vector);
    return batch;
}

VectorBatch *MakeFilterBatch(
    BaseVector *values, BaseVector *filter, int32_t rowCount)
{
    auto *batch = new VectorBatch(rowCount);
    batch->Append(values);
    batch->Append(filter);
    return batch;
}

void FreeBatch(VectorBatch *batch)
{
    if (batch != nullptr) {
        VectorHelper::FreeVecBatch(batch);
    }
}

std::unique_ptr<Vector<int64_t>> MakeNullLongInput(int32_t size)
{
    auto vector = std::make_unique<Vector<int64_t>>(size);
    for (int32_t i = 0; i < size; ++i) {
        vector->SetNull(i);
    }
    return vector;
}

using Decimal64To128Sum =
    SumSparkDecimalAggregator<OMNI_DECIMAL64, OMNI_DECIMAL128>;
using Decimal64To128SumState = Decimal64To128Sum::SumSparkDecimalState;
static_assert(std::is_same_v<Decimal64To128Sum::ResultType, Decimal128>);
static_assert(std::is_same_v<Decimal64To128Sum::StateType, Decimal128>);
using Decimal64To64Sum =
    SumSparkDecimalAggregator<OMNI_DECIMAL64, OMNI_DECIMAL64>;
using Decimal64To64SumState = Decimal64To64Sum::SumSparkDecimalState;
static_assert(std::is_same_v<Decimal64To64Sum::ResultType, int64_t>);
static_assert(std::is_same_v<Decimal64To64Sum::StateType, int64_t>);
using Decimal128To128Sum =
    SumSparkDecimalAggregator<OMNI_DECIMAL128, OMNI_DECIMAL128>;
using Decimal128To128SumState = Decimal128To128Sum::SumSparkDecimalState;
static_assert(std::is_same_v<Decimal128To128Sum::ResultType, Decimal128>);
static_assert(std::is_same_v<Decimal128To128Sum::StateType, Decimal128>);
using Decimal128To64Sum = SumSparkDecimalAggregator<
    OMNI_DECIMAL128, OMNI_DECIMAL64, OMNI_DECIMAL128>;
using Decimal128To64SumState = Decimal128To64Sum::SumSparkDecimalState;
static_assert(std::is_same_v<Decimal128To64Sum::ResultType, int64_t>);
static_assert(std::is_same_v<Decimal128To64Sum::StateType, Decimal128>);

} // namespace

#ifdef OMNI_SUBOP_ENABLED

class OmniSubOpAggregateV3Test : public ::testing::Test {
protected:
    void SetUp() override
    {
        ClearAggregateV3FaultStatusForTest();
        ConfigUtil::ResetOmniSubOpPolicyConfigForTest();
        ConfigUtil::SetSupportContainerVecRule(
            SupportContainerVecRule::NOT_SUPPORT);
        ConfigUtil::SetOmniSubOpAggregateV3Enabled(true);
        ConfigUtil::SetOmniSubOpSumI64V3Enabled(true);
        ConfigUtil::SetOmniSubOpCountV3Enabled(true);
        ConfigUtil::SetOmniSubOpMinMaxI64V3Enabled(true);
        ConfigUtil::SetOmniSubOpDecimalSumV3Enabled(true);
        ConfigUtil::SetOmniSubOpV3BackendPolicy(
            static_cast<int32_t>(OMNI_SUBOP_BACKEND_AUTO));
        ConfigUtil::SetOmniSubOpV3MetricsEnabled(false);
        ConfigUtil::SetOmniSubOpSumCheckedPolicy(false);
        ConfigUtil::SetConfigPropertyForTest(
            "omni_subop.decimal_sum.overflow_policy", "wrap_track");
    }

    void TearDown() override
    {
        ClearAggregateV3FaultStatusForTest();
        ConfigUtil::ResetOmniSubOpPolicyConfigForTest();
        ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
        ConfigUtil::SetOmniSubOpSumI64V3Enabled(false);
        ConfigUtil::SetOmniSubOpCountV3Enabled(false);
        ConfigUtil::SetOmniSubOpMinMaxI64V3Enabled(false);
        ConfigUtil::SetOmniSubOpDecimalSumV3Enabled(false);
        ConfigUtil::SetOmniSubOpV3MetricsEnabled(false);
        ConfigUtil::SetOmniSubOpSumCheckedPolicy(false);
        ConfigUtil::SetSupportContainerVecRule(
            SupportContainerVecRule::NOT_SUPPORT);
    }
};

TEST_F(OmniSubOpAggregateV3Test, NormalFactoryPathBindsPlans)
{
    auto inputTypes = std::vector<DataTypePtr>{LongType()};
    auto outputTypes = std::vector<DataTypePtr>{LongType()};
    auto factory = omniruntime::TestUtil::CreateAggregationOperatorFactory(
        {OMNI_AGGREGATION_TYPE_SUM}, {0}, inputTypes, outputTypes, {},
        true, false, false);
    ASSERT_NE(factory, nullptr);
    const uint64_t before = GetAggregateV3PlanHandleCountForTest();
    std::unique_ptr<omniruntime::op::Operator> op(factory->CreateOperator());
    ASSERT_NE(op, nullptr);
    EXPECT_GT(GetAggregateV3PlanHandleCountForTest(), before);

    auto values = MakeLongInput({1, 2, 3});
    op->AddInput(MakeBatch(values.release(), 3));
    VectorBatch *output = nullptr;
    ASSERT_EQ(op->GetOutput(&output), 1);
    ASSERT_NE(output, nullptr);
    auto *result = static_cast<Vector<int64_t> *>(output->Get(0));
    EXPECT_EQ(result->GetValue(0), 6);
    VectorHelper::FreeVecBatch(output);
}

TEST_F(OmniSubOpAggregateV3Test, ContainerVectorFactoryRoutesI64SumToV3)
{
    ConfigUtil::SetSupportContainerVecRule(SupportContainerVecRule::SUPPORT);
    auto inputTypes = std::vector<DataTypePtr>{LongType()};
    auto outputTypes = std::vector<DataTypePtr>{LongType()};
    auto makeFactory = [&]() {
        return omniruntime::TestUtil::CreateAggregationOperatorFactory(
            {OMNI_AGGREGATION_TYPE_SUM}, {0}, inputTypes, outputTypes, {},
            true, false, false);
    };

    const uint64_t before = GetAggregateV3PlanHandleCountForTest();
    auto factory = makeFactory();
    std::unique_ptr<omniruntime::op::Operator> op(factory->CreateOperator());
    ASSERT_NE(op, nullptr);
    EXPECT_GT(GetAggregateV3PlanHandleCountForTest(), before);
    auto values = MakeLongInput({1, 2, 3});
    op->AddInput(MakeBatch(values.release(), 3));
    VectorBatch *output = nullptr;
    ASSERT_EQ(op->GetOutput(&output), 1);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(static_cast<Vector<int64_t> *>(output->Get(0))->GetValue(0), 6);
    VectorHelper::FreeVecBatch(output);

    auto updateFactory = makeFactory();
    std::unique_ptr<omniruntime::op::Operator> updateOp(
        updateFactory->CreateOperator());
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_FATAL_AFTER_WRITE, OMNI_SUBOP_AGG_OK);
    auto updateValues = MakeLongInput({1, 2, 3});
    EXPECT_THROW(updateOp->AddInput(MakeBatch(updateValues.release(), 3)),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    auto extractFactory = makeFactory();
    std::unique_ptr<omniruntime::op::Operator> extractOp(
        extractFactory->CreateOperator());
    auto extractValues = MakeLongInput({1, 2, 3});
    extractOp->AddInput(MakeBatch(extractValues.release(), 3));
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_FATAL_AFTER_WRITE);
    VectorBatch *unusedOutput = nullptr;
    EXPECT_THROW(extractOp->GetOutput(&unusedOutput),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();
}

TEST_F(OmniSubOpAggregateV3Test, ConfigContractAndAbiValidation)
{
    auto input = LongTypes();
    auto output = LongTypes();

    ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
    EXPECT_EQ(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                  *input, *output, true, false, false), nullptr);
    ConfigUtil::SetOmniSubOpAggregateV3Enabled(true);

    ConfigUtil::SetOmniSubOpSumI64V3Enabled(false);
    EXPECT_EQ(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                  *input, *output, true, false, false), nullptr);
    ConfigUtil::SetOmniSubOpSumI64V3Enabled(true);

    ConfigUtil::SetOmniSubOpV3BackendPolicy(99);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);
    ConfigUtil::SetOmniSubOpV3BackendPolicy(
        static_cast<int32_t>(OMNI_SUBOP_BACKEND_SCALAR));

    ConfigUtil::SetOmniSubOpV3MetricsEnabled(true);
    const uint64_t before = GetAggregateV3PlanHandleCountForTest();
    auto metricsPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, false);
    ASSERT_NE(metricsPlans, nullptr);
    EXPECT_GT(GetAggregateV3PlanHandleCountForTest(), before);
    ConfigUtil::SetOmniSubOpV3MetricsEnabled(false);

    EXPECT_TRUE(ValidateAggregateV3Abi());
    SetAggregateV3AbiVersionOverrideForTest(999);
    EXPECT_FALSE(ValidateAggregateV3Abi());
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_OK);
    EXPECT_EQ(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                  *input, *output, true, false, false), nullptr);
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_INVALID_PLAN,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_OK);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();
}

TEST_F(OmniSubOpAggregateV3Test, AlignmentScopedToBoundPlans)
{
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(*input, *output, channels, true, false, false);
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(agg->GetStateAlignment(), 1U);
    BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    EXPECT_EQ(agg->GetStateAlignment(), alignof(int64_t));

    CountColumnAggregatorFactory countFactory;
    auto count = countFactory.CreateAggregator(*input, *output, channels, true, false, false);
    ASSERT_NE(count, nullptr);
    EXPECT_EQ(count->GetStateAlignment(), 1U);
}

TEST_F(OmniSubOpAggregateV3Test, SumRawGroupedAndExtract)
{
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto raw = factory.CreateAggregator(*input, *output, channels, true, false, false);
    ASSERT_NE(raw, nullptr);
    BindPlans(raw, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto state = MakeState(raw);

    auto values = MakeLongInput({5, 7, -2});
    auto *batch = MakeBatch(values.release(), 3);
    std::vector<AggregateState *> groups{state.get(), state.get(), state.get()};
    raw->ProcessGroup(groups, batch, 0);

    Vector<int64_t> result(1);
    std::vector<BaseVector *> outputs{&result};
    raw->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), 10);
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, SumShapesFiltersAndAllNull)
{
    auto input = LongTypes();
    auto output = LongTypes();
    std::vector<int32_t> channels{0};
    auto run = [&](BaseVector *vector, int32_t rows, int64_t expected) {
        SumSparkAggregatorFactory factory;
        auto agg = factory.CreateAggregator(*input, *output, channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
        auto state = MakeState(agg);
        agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
        Vector<int64_t> result(1);
        std::vector<BaseVector *> outputs{&result};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(result.GetValue(0), expected);
    };

    auto flat = MakeLongInput({1, 2, 3});
    flat->SetNull(1);
    run(flat.release(), 3, 4);
    run(new ConstVector<int64_t>(5, OMNI_LONG, 4), 4, 20);
    run(MakeLongDictionary({2, 7}, {0, 1, 0}, OMNI_LONG, {1}).release(), 3, 4);

    SumSparkAggregatorFactory nullFactory;
    auto nullAgg = nullFactory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(nullAgg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto nullState = MakeState(nullAgg);
    auto nulls = MakeNullLongInput(3);
    nullAgg->ProcessGroup(nullState.get(), MakeBatch(nulls.release(), 3), 0, 3);
    Vector<int64_t> nullResult(1);
    std::vector<BaseVector *> nullOutputs{&nullResult};
    nullAgg->ExtractValues(nullState.get(), nullOutputs, 0);
    EXPECT_TRUE(nullResult.IsNull(0));

    auto values = MakeLongInput({10, 20, 30});
    auto filter = std::make_unique<Vector<bool>>(3);
    filter->SetValue(0, true);
    filter->SetValue(1, false);
    filter->SetValue(2, true);
    auto filterAgg = SumSparkAggregatorFactory().CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(filterAgg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto filterState = MakeState(filterAgg);
    auto *filterBatch = MakeFilterBatch(values.release(), filter.release(), 3);
    filterAgg->ProcessGroupFilter(filterState.get(), filterBatch, 0, 1);
    Vector<int64_t> filterResult(1);
    std::vector<BaseVector *> filterOutputs{&filterResult};
    filterAgg->ExtractValues(filterState.get(), filterOutputs, 0);
    EXPECT_EQ(filterResult.GetValue(0), 40);
    FreeBatch(filterBatch);
}

TEST_F(OmniSubOpAggregateV3Test, SumMergeGroupedAndSingle)
{
    auto input = LongTypes();
    auto output = LongTypes();
    std::vector<int32_t> channels{0};

    SumSparkAggregatorFactory groupedFactory;
    auto grouped = groupedFactory.CreateAggregator(
        *input, *output, channels, false, false, false);
    BindPlans(grouped, OMNI_AGGREGATION_TYPE_SUM, *input, *output, false, false);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    auto partials = MakeLongInput({3, 4});
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    grouped->ProcessGroup(groups, MakeBatch(partials.release(), 2), 0);
    Vector<int64_t> groupedResult(2);
    std::vector<BaseVector *> groupedOutputs{&groupedResult};
    grouped->ExtractValuesBatch(groups, groupedOutputs, 0, 2);
    EXPECT_EQ(groupedResult.GetValue(0), 3);
    EXPECT_EQ(groupedResult.GetValue(1), 4);

    SumSparkAggregatorFactory singleFactory;
    auto single = singleFactory.CreateAggregator(
        *input, *output, channels, false, false, false);
    BindPlans(single, OMNI_AGGREGATION_TYPE_SUM, *input, *output, false, false);
    auto state = MakeState(single);
    auto merged = MakeLongInput({3, 4});
    single->ProcessGroup(state.get(), MakeBatch(merged.release(), 2), 0, 2);
    Vector<int64_t> singleResult(1);
    std::vector<BaseVector *> singleOutputs{&singleResult};
    single->ExtractValues(state.get(), singleOutputs, 0);
    EXPECT_EQ(singleResult.GetValue(0), 7);
}

TEST_F(OmniSubOpAggregateV3Test, CountShapesPartialExtractFiltersAndNullOffsets)
{
    auto input = LongTypes();
    auto output = LongTypes();
    CountColumnAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto runCount = [&](BaseVector *vector, int32_t rows, int64_t expected) {
        auto agg = factory.CreateAggregator(*input, *output, channels, true, true, false);
        BindPlans(agg, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
            *input, *output, true, true);
        auto state = MakeState(agg);
        agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
        Vector<int64_t> result(1);
        std::vector<BaseVector *> outputs{&result};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(result.GetValue(0), expected);
    };

    auto flat = MakeLongInput({1, 2, 3});
    flat->SetNull(1);
    runCount(flat.release(), 3, 2);
    runCount(new ConstVector<int64_t>(7, OMNI_LONG, 4), 4, 4);
    runCount(MakeLongDictionary({1, 2}, {0, 1, 0}, OMNI_LONG, {1}).release(), 3, 2);
    runCount(MakeNullLongInput(4).release(), 4, 0);

    for (const int32_t offset : {1, 63, 64, 65}) {
        auto agg = factory.CreateAggregator(*input, *output, channels, true, false, false);
        BindPlans(agg, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
            *input, *output, true, false);
        auto state = MakeState(agg);
        auto values = std::make_unique<Vector<int64_t>>(offset + 4);
        for (int32_t i = 0; i < offset + 4; ++i) {
            values->SetValue(i, 1);
        }
        values->SetNull(offset + 1);
        values->SetNull(offset + 3);
        agg->ProcessGroup(state.get(), MakeBatch(values.release(), offset + 4),
            offset, 4);
        Vector<int64_t> result(1);
        std::vector<BaseVector *> outputs{&result};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(result.GetValue(0), 2) << "offset=" << offset;
    }

    auto values = MakeLongInput({1, 2, 3, 4});
    auto filter = std::make_unique<Vector<bool>>(4);
    filter->SetValue(0, true);
    filter->SetValue(1, false);
    filter->SetValue(2, true);
    filter->SetValue(3, false);
    auto filterAgg = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(filterAgg, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, true, false);
    auto filterState = MakeState(filterAgg);
    auto *batch = MakeFilterBatch(values.release(), filter.release(), 4);
    filterAgg->ProcessGroupFilter(filterState.get(), batch, 0, 1);
    Vector<int64_t> filterResult(1);
    std::vector<BaseVector *> outputs{&filterResult};
    filterAgg->ExtractValues(filterState.get(), outputs, 0);
    EXPECT_EQ(filterResult.GetValue(0), 2);
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, NullMaskEncodings)
{
    auto input = LongTypes();
    auto output = LongTypes();
    CountColumnAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto run = [&](BaseVector *vector, int32_t rows, int64_t expected) {
        auto agg = factory.CreateAggregator(
            *input, *output, channels, true, true, false);
        BindPlans(agg, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
            *input, *output, true, true);
        auto state = MakeState(agg);
        agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
        Vector<int64_t> result(1);
        std::vector<BaseVector *> outputs{&result};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(result.GetValue(0), expected);
    };

    run(MakeLongInput({1, 2, 3}).release(), 3, 3);
    auto *constantNull = new ConstVector<int64_t>(5, OMNI_LONG, 4);
    constantNull->SetNull(0);
    run(constantNull, 4, 0);
    run(MakeLongDictionary({1}, {0, 0, 0}, OMNI_LONG, {0, 1, 2}).release(), 3, 0);
}

TEST_F(OmniSubOpAggregateV3Test, PlanLifetimeAndReopen)
{
    auto input = LongTypes();
    auto output = LongTypes();
    {
        auto plans = TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
            *input, *output, true, false, false);
        ASSERT_NE(plans, nullptr);
    }
    EXPECT_TRUE(ValidateAggregateV3Abi());
}

TEST_F(OmniSubOpAggregateV3Test, GroupedByteFilterSelection)
{
    auto input = LongTypes();
    auto output = LongTypes();
    CountColumnAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto grouped = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(grouped, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, true, false);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    auto values = MakeLongInput({1, 2});
    auto filter = std::make_unique<Vector<bool>>(2);
    filter->SetValue(0, true);
    filter->SetValue(1, false);
    auto *batch = MakeFilterBatch(values.release(), filter.release(), 2);
    grouped->ProcessGroupFilter(groups, 0, batch, 1, 0);
    Vector<int64_t> result(2);
    std::vector<BaseVector *> outputs{&result};
    grouped->ExtractValuesBatch(groups, outputs, 0, 2);
    EXPECT_EQ(result.GetValue(0), 1);
    EXPECT_EQ(result.GetValue(1), 0);
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, CountMergeGroupedAndSingle)
{
    auto input = LongTypes();
    auto output = LongTypes();
    CountColumnAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto grouped = factory.CreateAggregator(*input, *output, channels, false, true, false);
    BindPlans(grouped, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, false, true);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    auto partials = MakeLongInput({4, 6});
    grouped->ProcessGroup(groups, MakeBatch(partials.release(), 2), 0);
    Vector<int64_t> groupedResult(2);
    std::vector<BaseVector *> groupedOutputs{&groupedResult};
    grouped->ExtractValuesBatch(groups, groupedOutputs, 0, 2);
    EXPECT_EQ(groupedResult.GetValue(0), 4);
    EXPECT_EQ(groupedResult.GetValue(1), 6);

    auto single = factory.CreateAggregator(*input, *output, channels, false, true, false);
    BindPlans(single, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, false, true);
    auto state = MakeState(single);
    auto merged = MakeLongInput({4, 6});
    single->ProcessGroup(state.get(), MakeBatch(merged.release(), 2), 0, 2);
    Vector<int64_t> singleResult(1);
    std::vector<BaseVector *> singleOutputs{&singleResult};
    single->ExtractValues(state.get(), singleOutputs, 0);
    EXPECT_EQ(singleResult.GetValue(0), 10);
}

TEST_F(OmniSubOpAggregateV3Test, MinMaxShapesPartialExtractAndFilters)
{
    auto input = LongTypes();
    auto output = LongTypes();
    std::vector<int32_t> channels{0};

    auto run = [&](bool isMin, BaseVector *vector, int32_t rows,
                   int64_t expected) {
        if (isMin) {
            MinAggregatorFactory factory;
            auto agg = factory.CreateAggregator(*input, *output, channels, true, true, false);
            BindPlans(agg, OMNI_AGGREGATION_TYPE_MIN, *input, *output, true, true);
            auto state = MakeState(agg);
            agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
            Vector<int64_t> result(1);
            std::vector<BaseVector *> outputs{&result};
            agg->ExtractValues(state.get(), outputs, 0);
            EXPECT_EQ(result.GetValue(0), expected);
        } else {
            MaxAggregatorFactory factory;
            auto agg = factory.CreateAggregator(*input, *output, channels, true, true, false);
            BindPlans(agg, OMNI_AGGREGATION_TYPE_MAX, *input, *output, true, true);
            auto state = MakeState(agg);
            agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
            Vector<int64_t> result(1);
            std::vector<BaseVector *> outputs{&result};
            agg->ExtractValues(state.get(), outputs, 0);
            EXPECT_EQ(result.GetValue(0), expected);
        }
    };

    run(true, MakeLongInput({9, -1, 4}).release(), 3, -1);
    run(false, new ConstVector<int64_t>(42, OMNI_LONG, 3), 3, 42);
    run(true, MakeLongDictionary({3, 8}, {0, 1, 0}, OMNI_LONG, {1}).release(), 3, 3);
    run(false, MakeLongDictionary({3, 8}, {0, 1, 1}, OMNI_LONG, {1}).release(), 3, 8);

    auto values = MakeLongInput({5, 100, 7});
    auto filter = std::make_unique<Vector<bool>>(3);
    filter->SetValue(0, true);
    filter->SetValue(1, false);
    filter->SetValue(2, true);
    MinAggregatorFactory minFactory;
    auto minAgg = minFactory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(minAgg, OMNI_AGGREGATION_TYPE_MIN, *input, *output, true, false);
    auto minState = MakeState(minAgg);
    auto *minBatch = MakeFilterBatch(values.release(), filter.release(), 3);
    minAgg->ProcessGroupFilter(minState.get(), minBatch, 0, 1);
    Vector<int64_t> minResult(1);
    std::vector<BaseVector *> minOutputs{&minResult};
    minAgg->ExtractValues(minState.get(), minOutputs, 0);
    EXPECT_EQ(minResult.GetValue(0), 5);
    FreeBatch(minBatch);
}

TEST_F(OmniSubOpAggregateV3Test, MinMaxMergeGroupedAndSingle)
{
    auto input = LongTypes();
    auto output = LongTypes();
    std::vector<int32_t> channels{0};

    MinAggregatorFactory minFactory;
    auto groupedMin = minFactory.CreateAggregator(*input, *output, channels, false, true, false);
    BindPlans(groupedMin, OMNI_AGGREGATION_TYPE_MIN, *input, *output, false, true);
    auto m1 = MakeState(groupedMin);
    auto m2 = MakeState(groupedMin);
    std::vector<AggregateState *> groups{m1.get(), m2.get()};
    auto partials = MakeLongInput({4, 9});
    groupedMin->ProcessGroup(groups, MakeBatch(partials.release(), 2), 0);
    Vector<int64_t> groupedMinResult(2);
    std::vector<BaseVector *> groupedOutputs{&groupedMinResult};
    groupedMin->ExtractValuesBatch(groups, groupedOutputs, 0, 2);
    EXPECT_EQ(groupedMinResult.GetValue(0), 4);
    EXPECT_EQ(groupedMinResult.GetValue(1), 9);

    MaxAggregatorFactory maxFactory;
    auto singleMax = maxFactory.CreateAggregator(*input, *output, channels, false, true, false);
    BindPlans(singleMax, OMNI_AGGREGATION_TYPE_MAX, *input, *output, false, true);
    auto state = MakeState(singleMax);
    auto merged = MakeLongInput({4, 9});
    singleMax->ProcessGroup(state.get(), MakeBatch(merged.release(), 2), 0, 2);
    Vector<int64_t> singleResult(1);
    std::vector<BaseVector *> singleOutputs{&singleResult};
    singleMax->ExtractValues(state.get(), singleOutputs, 0);
    EXPECT_EQ(singleResult.GetValue(0), 9);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalPackedI64LayoutAndContainerSupport)
{
    auto input = DecimalTypes(Decimal64Type(18, 2));
    auto output = DecimalTypes(Decimal64Type(18, 2));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    EXPECT_EQ(offsetof(Decimal64To64SumState, value), 0U);
    EXPECT_EQ(offsetof(Decimal64To64SumState, overflow), 8U);
    EXPECT_EQ(offsetof(Decimal64To64SumState, valueState), 16U);

    auto run = [&](std::initializer_list<int64_t> values, int64_t expected) {
        auto agg = factory.CreateAggregator(*input, *output, channels, true, false, true);
        auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
            *input, *output, true, false, true);
        auto state = MakeState(agg);
        auto vector = MakeLongInput(values, OMNI_DECIMAL64);
        auto rows = static_cast<int32_t>(values.size());
        agg->ProcessGroup(state.get(), MakeBatch(vector.release(), rows), 0, rows);
        EXPECT_EQ(static_cast<int32_t>(
                      GetAggregateV3LastDecimalInputLayoutForTest(plans)),
            static_cast<int32_t>(OMNI_SUBOP_VALUE_FLAT));
        EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(plans), 0U);
        Vector<int64_t> result(1);
        std::vector<BaseVector *> outputs{&result};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(result.GetValue(0), expected);
    };

    run({100, 23}, 123);
    ConfigUtil::SetSupportContainerVecRule(SupportContainerVecRule::SUPPORT);
    run({40, 2}, 42);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalI64SoaMergeUsesNativeI64)
{
    auto input = DecimalTypes(Decimal64Type(18, 2));
    auto output = DecimalTypes(Decimal64Type(18, 2));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0, 1};
    auto grouped = factory.CreateAggregator(
        *input, *output, channels, false, false, true);
    auto plans = BindPlans(grouped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    auto sums = MakeLongDictionary({10, 20}, {0, 1}, OMNI_DECIMAL64, {1});
    auto empty = std::make_unique<Vector<bool>>(2);
    empty->SetValue(0, false);
    empty->SetValue(1, false);
    auto *batch = new VectorBatch(2);
    batch->Append(sums.release());
    batch->Append(empty.release());
    grouped->ProcessGroup(groups, batch, 0);
    EXPECT_EQ(static_cast<int32_t>(
                  GetAggregateV3LastDecimalInputLayoutForTest(plans)),
        static_cast<int32_t>(OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64));
    EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(plans), 0U);
    Vector<int64_t> result(2);
    std::vector<BaseVector *> outputs{&result};
    grouped->ExtractValuesBatch(groups, outputs, 0, 2);
    EXPECT_EQ(result.GetValue(0), 10);
    EXPECT_TRUE(result.IsNull(1));
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalInputAccumulatorMatrixAndRescale)
{
    const std::array<DataTypePtr, 2> inputs{
        Decimal64Type(18, 2), Decimal128Type(38, 2)};
    const std::array<DataTypePtr, 2> outputs{
        Decimal64Type(18, 4), Decimal128Type(38, 4)};

    for (const auto &inputType : inputs) {
        for (const auto &outputType : outputs) {
            auto input = DecimalTypes(inputType);
            auto output = DecimalTypes(outputType);
            SumSparkAggregatorFactory factory;
            std::vector<int32_t> channels{0};
            auto agg = factory.CreateAggregator(
                *input, *output, channels, true, false, true);
            ASSERT_NE(agg, nullptr);
            auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
                *input, *output, true, false, true);
            auto state = MakeState(agg);

            if (inputType->GetId() == OMNI_DECIMAL64) {
                auto values = MakeLongInput({100, 23}, OMNI_DECIMAL64);
                agg->ProcessGroup(state.get(), MakeBatch(values.release(), 2), 0, 2);
            } else {
                auto values = MakeDecimal128Input({100, 23});
                agg->ProcessGroup(state.get(), MakeBatch(values.release(), 2), 0, 2);
            }
            const auto expectedLayout =
                inputType->GetId() == OMNI_DECIMAL64 &&
                    outputType->GetId() == OMNI_DECIMAL64
                ? OMNI_SUBOP_VALUE_FLAT
                : (inputType->GetId() == OMNI_DECIMAL64
                    ? OMNI_SUBOP_VALUE_FLAT_NATIVE_I64
                    : OMNI_SUBOP_VALUE_FLAT_NATIVE_I128);
            EXPECT_EQ(static_cast<int32_t>(
                          GetAggregateV3LastDecimalInputLayoutForTest(plans)),
                static_cast<int32_t>(expectedLayout));
            EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(plans), 0U);
            EXPECT_EQ(GetAggregateV3DecimalInputScratchCapacityForTest(plans), 0U);

            if (outputType->GetId() == OMNI_DECIMAL64) {
                Vector<int64_t> result(1, OMNI_DECIMAL64);
                std::vector<BaseVector *> outputsVec{&result};
                agg->ExtractValues(state.get(), outputsVec, 0);
                EXPECT_EQ(result.GetValue(0), 12300);
            } else {
                Vector<Decimal128> result(1, OMNI_DECIMAL128);
                std::vector<BaseVector *> outputsVec{&result};
                agg->ExtractValues(state.get(), outputsVec, 0);
                EXPECT_EQ(result.GetValue(0), Decimal128(12300));
            }
        }
    }
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64Uses128BitEngineState)
{
    auto input = DecimalTypes(Decimal128Type(38, 2));
    auto output = DecimalTypes(Decimal64Type(18, 4));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false, true);
    ASSERT_NE(plans, nullptr);
    // The factory keeps the 128-bit state even when the result is DECIMAL64.
    ASSERT_EQ(agg->GetStateSize(), sizeof(Decimal128To64SumState));

    auto state = MakeState(agg);
    auto *sumState = Decimal128To64SumState::CastState(state.get());
    const auto *stateBytes = reinterpret_cast<const uint8_t *>(sumState);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&sumState->value), stateBytes);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&sumState->overflow),
        stateBytes + 16);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&sumState->valueState),
        stateBytes + 24);

    auto values = MakeDecimal128Input({-100, 23});
    agg->ProcessGroup(state.get(), MakeBatch(values.release(), 2), 0, 2);

    EXPECT_EQ(sumState->value, Decimal128(-77));
    EXPECT_EQ(sumState->value.HighBits(), static_cast<int64_t>(-1));
    int64_t overflowAt16 = 0;
    std::memcpy(&overflowAt16, stateBytes + 16, sizeof(overflowAt16));
    AggValueState valueStateAt24 = AggValueState::EMPTY_VALUE;
    std::memcpy(&valueStateAt24, stateBytes + 24, sizeof(valueStateAt24));
    EXPECT_EQ(overflowAt16, 0);
    EXPECT_EQ(valueStateAt24, AggValueState::NORMAL);

    Vector<int64_t> result(1, OMNI_DECIMAL64);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), -7700);
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64HighMagnitudeCancellation)
{
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal64Type(18, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false, true);
    ASSERT_NE(plans, nullptr);
    auto state = MakeState(agg);
    auto *sumState = Decimal128To64SumState::CastState(state.get());

    auto positive = std::make_unique<Vector<Decimal128>>(1, OMNI_DECIMAL128);
    positive->SetValue(0, Decimal128(1, 0));
    agg->ProcessGroup(state.get(), MakeBatch(positive.release(), 1), 0, 1);
    EXPECT_EQ(sumState->value, Decimal128(1, 0));
    EXPECT_EQ(sumState->overflow, 0);
    EXPECT_EQ(sumState->valueState, AggValueState::NORMAL);

    auto negative = std::make_unique<Vector<Decimal128>>(1, OMNI_DECIMAL128);
    negative->SetValue(0, Decimal128(-1, 1));
    agg->ProcessGroup(state.get(), MakeBatch(negative.release(), 1), 0, 1);
    EXPECT_EQ(sumState->value, Decimal128(1));
    EXPECT_EQ(sumState->overflow, 0);
    EXPECT_EQ(sumState->valueState, AggValueState::NORMAL);

    Vector<int64_t> result(1, OMNI_DECIMAL64);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), 1);
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64NativePathPublishesI64WithoutV3)
{
    ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
    auto input = DecimalTypes(Decimal128Type(38, 2));
    auto output = DecimalTypes(Decimal64Type(18, 4));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    ASSERT_EQ(static_cast<TypedAggregator *>(agg.get())->GetAggregateV3Plans(),
        nullptr);
    ASSERT_EQ(agg->GetStateSize(), sizeof(Decimal128To64SumState));

    auto state = MakeState(agg);
    auto values = MakeDecimal128Input({-100, 23});
    agg->ProcessGroup(state.get(), MakeBatch(values.release(), 2), 0, 2);

    auto *sumState = Decimal128To64SumState::CastState(state.get());
    EXPECT_EQ(sumState->value, Decimal128(-77));
    EXPECT_EQ(sumState->overflow, 0);
    EXPECT_EQ(sumState->valueState, AggValueState::NORMAL);

    Vector<int64_t> result(2, OMNI_DECIMAL64);
    result.SetValue(0, 123);
    result.SetValue(1, 424242);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_EQ(result.GetTypeId(), OMNI_DECIMAL64);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), -7700);
    // A Decimal128 store into this vector would overwrite the adjacent slot.
    EXPECT_EQ(result.GetValue(1), 424242);
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64NativePathEnforcesOutputPrecision)
{
    ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal64Type(18, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    ASSERT_EQ(static_cast<TypedAggregator *>(agg.get())->GetAggregateV3Plans(),
        nullptr);

    auto stateTooLarge = MakeState(agg);
    auto stateMax = MakeState(agg);
    auto *tooLarge = Decimal128To64SumState::CastState(stateTooLarge.get());
    auto *max = Decimal128To64SumState::CastState(stateMax.get());
    tooLarge->value = Decimal128(INT64_C(1000000000000000000));
    tooLarge->overflow = 0;
    tooLarge->valueState = AggValueState::NORMAL;
    max->value = Decimal128(INT64_C(999999999999999999));
    max->overflow = 0;
    max->valueState = AggValueState::NORMAL;

    std::vector<AggregateState *> states{stateTooLarge.get(), stateMax.get()};
    Vector<int64_t> result(2, OMNI_DECIMAL64);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValuesBatch(states, outputs, 0, 2);
    EXPECT_TRUE(result.IsNull(0));
    EXPECT_FALSE(result.IsNull(1));
    EXPECT_EQ(result.GetValue(1), INT64_C(999999999999999999));
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64SpillMarksUnrepresentableStateOverflow)
{
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal64Type(18, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);

    auto representable = MakeState(agg);
    auto tooLarge = MakeState(agg);
    auto empty = MakeState(agg);
    auto *representableState = Decimal128To64SumState::CastState(
        representable.get());
    auto *tooLargeState = Decimal128To64SumState::CastState(tooLarge.get());
    representableState->value = Decimal128(42);
    representableState->overflow = 0;
    representableState->valueState = AggValueState::NORMAL;
    tooLargeState->value = Decimal128(INT64_C(1000000000000000000));
    tooLargeState->overflow = 0;
    tooLargeState->valueState = AggValueState::NORMAL;

    std::vector<AggregateState *> spillStates{
        representable.get(), tooLarge.get(), empty.get()};
    auto spill = std::make_unique<Vector<int64_t>>(3, OMNI_DECIMAL64);
    std::vector<BaseVector *> spillOutputs{spill.get()};
    agg->ExtractValuesForSpill(spillStates, spillOutputs);
    EXPECT_FALSE(spill->IsNull(0));
    EXPECT_EQ(spill->GetValue(0), 42);
    EXPECT_TRUE(spill->IsNull(1));
    EXPECT_EQ(spill->GetValue(1), -1);
    EXPECT_TRUE(spill->IsNull(2));
    EXPECT_EQ(spill->GetValue(2), 0);

    auto targetRepresentable = MakeState(agg);
    auto targetOverflow = MakeState(agg);
    auto targetEmpty = MakeState(agg);
    auto *spillBatch = new VectorBatch(3);
    spillBatch->Append(spill.release());
    std::vector<UnspillRowInfo> unspillRows{
        {targetRepresentable.get(), spillBatch, 0},
        {targetOverflow.get(), spillBatch, 1},
        {targetEmpty.get(), spillBatch, 2}};
    int32_t vectorIndex = 0;
    agg->ProcessGroupUnspill(unspillRows, 3, vectorIndex);
    EXPECT_EQ(vectorIndex, 1);

    auto *representableResult = Decimal128To64SumState::CastState(
        targetRepresentable.get());
    EXPECT_EQ(representableResult->value, Decimal128(42));
    EXPECT_EQ(representableResult->valueState, AggValueState::NORMAL);
    auto *overflowResult = Decimal128To64SumState::CastState(
        targetOverflow.get());
    EXPECT_EQ(overflowResult->valueState, AggValueState::OVERFLOWED);
    auto *emptyResult = Decimal128To64SumState::CastState(targetEmpty.get());
    EXPECT_EQ(emptyResult->valueState, AggValueState::EMPTY_VALUE);
    FreeBatch(spillBatch);
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64PartialAndMergeUse128BitState)
{
    const auto rawInput = Decimal128Type(38, 2);
    const auto partialOutput = Decimal64Type(18, 4);
    auto input = DecimalTypes(rawInput);
    auto output = DecimalTypes(partialOutput);
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto partial = factory.CreateAggregator(
        *input, *output, channels, true, true, true);
    ASSERT_NE(partial, nullptr);
    auto partialPlans = BindPlans(partial, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, true, true);
    ASSERT_NE(partialPlans, nullptr);
    ASSERT_EQ(partial->GetStateSize(), sizeof(Decimal128To64SumState));
    auto partialStateStorage = MakeState(partial);
    auto *partialState = Decimal128To64SumState::CastState(
        partialStateStorage.get());
    auto values = MakeDecimal128Input({-100, 23});
    partial->ProcessGroup(
        partialStateStorage.get(), MakeBatch(values.release(), 2), 0, 2);
    EXPECT_EQ(partialState->value, Decimal128(-77));
    EXPECT_EQ(partialState->overflow, 0);
    EXPECT_EQ(partialState->valueState, AggValueState::NORMAL);

    Vector<int64_t> partialSum(1, OMNI_DECIMAL64);
    Vector<bool> partialEmpty(1);
    std::vector<BaseVector *> partialOutputs{&partialSum, &partialEmpty};
    partial->ExtractValues(partialStateStorage.get(), partialOutputs, 0);
    EXPECT_FALSE(partialSum.IsNull(0));
    EXPECT_EQ(partialSum.GetValue(0), -7700);
    EXPECT_FALSE(partialEmpty.GetValue(0));

    auto mergeInput = DecimalTypes(Decimal128Type(38, 4));
    auto mergeOutput = DecimalTypes(Decimal64Type(18, 4));
    std::vector<int32_t> mergeChannels{0, 1};
    auto final = factory.CreateAggregator(
        *mergeInput, *mergeOutput, mergeChannels, false, false, true);
    ASSERT_NE(final, nullptr);
    auto finalPlans = BindPlans(final, OMNI_AGGREGATION_TYPE_SUM,
        *mergeInput, *mergeOutput, false, false, true);
    ASSERT_NE(finalPlans, nullptr);
    ASSERT_EQ(final->GetStateSize(), sizeof(Decimal128To64SumState));
    auto finalStateStorage = MakeState(final);
    auto *finalState = Decimal128To64SumState::CastState(
        finalStateStorage.get());

    auto mergeSums = std::make_unique<Vector<Decimal128>>(
        1, OMNI_DECIMAL128);
    mergeSums->SetValue(0, Decimal128(partialSum.GetValue(0)));
    auto mergeEmpty = std::make_unique<Vector<bool>>(1);
    mergeEmpty->SetValue(0, false);
    auto *mergeBatch = new VectorBatch(1);
    mergeBatch->Append(mergeSums.release());
    mergeBatch->Append(mergeEmpty.release());
    final->ProcessGroup(finalStateStorage.get(), mergeBatch, 0, 1);
    EXPECT_EQ(finalState->value, Decimal128(-7700));
    EXPECT_EQ(finalState->overflow, 0);
    EXPECT_EQ(finalState->valueState, AggValueState::NORMAL);

    Vector<int64_t> result(1, OMNI_DECIMAL64);
    std::vector<BaseVector *> outputs{&result};
    final->ExtractValues(finalStateStorage.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), -7700);
    FreeBatch(mergeBatch);
}

TEST_F(OmniSubOpAggregateV3Test, Decimal128To64PartialHandsOffI64VectorToD64Merge)
{
    auto partialInput = DecimalTypes(Decimal128Type(38, 2));
    auto partialOutput = DecimalTypes(Decimal64Type(18, 4));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto partial = factory.CreateAggregator(
        *partialInput, *partialOutput, channels, true, true, true);
    ASSERT_NE(partial, nullptr);
    auto partialPlans = BindPlans(partial, OMNI_AGGREGATION_TYPE_SUM,
        *partialInput, *partialOutput, true, true, true);
    ASSERT_NE(partialPlans, nullptr);
    auto partialState = MakeState(partial);
    auto values = MakeDecimal128Input({-100, 23});
    partial->ProcessGroup(
        partialState.get(), MakeBatch(values.release(), 2), 0, 2);

    auto partialSum = std::make_unique<Vector<int64_t>>(1, OMNI_DECIMAL64);
    Vector<bool> partialEmpty(1);
    std::vector<BaseVector *> partialOutputs{partialSum.get(), &partialEmpty};
    partial->ExtractValues(partialState.get(), partialOutputs, 0);
    ASSERT_FALSE(partialSum->IsNull(0));
    ASSERT_EQ(partialSum->GetValue(0), -7700);
    ASSERT_FALSE(partialEmpty.GetValue(0));

    auto mergeInput = DecimalTypes(Decimal64Type(18, 4));
    auto mergeOutput = DecimalTypes(Decimal64Type(18, 4));
    std::vector<int32_t> mergeChannels{0, 1};
    auto final = factory.CreateAggregator(
        *mergeInput, *mergeOutput, mergeChannels, false, false, true);
    ASSERT_NE(final, nullptr);
    auto finalPlans = BindPlans(final, OMNI_AGGREGATION_TYPE_SUM,
        *mergeInput, *mergeOutput, false, false, true);
    ASSERT_NE(finalPlans, nullptr);
    ASSERT_EQ(final->GetStateSize(), sizeof(Decimal64To64SumState));
    auto finalStateStorage = MakeState(final);

    auto mergeEmpty = std::make_unique<Vector<bool>>(1);
    mergeEmpty->SetValue(0, false);
    auto *mergeBatch = new VectorBatch(1);
    mergeBatch->Append(partialSum.release());
    mergeBatch->Append(mergeEmpty.release());
    final->ProcessGroup(finalStateStorage.get(), mergeBatch, 0, 1);

    auto *finalState = Decimal64To64SumState::CastState(
        finalStateStorage.get());
    EXPECT_EQ(finalState->value, -7700);
    EXPECT_EQ(finalState->overflow, 0);
    EXPECT_EQ(finalState->valueState, AggValueState::NORMAL);
    Vector<int64_t> result(1, OMNI_DECIMAL64);
    std::vector<BaseVector *> outputs{&result};
    final->ExtractValues(finalStateStorage.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), -7700);
    FreeBatch(mergeBatch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalRawStateAndExtract)
{
    auto input = DecimalTypes(Decimal64Type(18, 6));
    auto output = DecimalTypes(Decimal128Type(28, 6));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(*input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, true);
    auto state = MakeState(agg);

    auto values = MakeLongInput({123456789, 876543211}, OMNI_DECIMAL64);
    auto *batch = MakeBatch(values.release(), 2);
    agg->ProcessGroup(state.get(), batch, 0, 2);

    auto *sumState = Decimal64To128SumState::CastState(state.get());
    ASSERT_EQ(sumState->overflow, 0);
    ASSERT_EQ(sumState->valueState, AggValueState::NORMAL);
    ASSERT_EQ(sumState->value.HighBits(), 0);
    ASSERT_EQ(sumState->value.LowBits(), 1000000000ULL);

    Vector<Decimal128> result(1);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), Decimal128(1000000000));
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalSingleExtractHonorsStateOffset)
{
    auto input = DecimalTypes(Decimal64Type(18, 6));
    auto output = DecimalTypes(Decimal128Type(28, 6));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(*input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, true);

    constexpr int32_t stateOffset = 8;
    auto state = MakeStateAtOffset(agg, stateOffset);
    auto values = MakeLongInput({20, 30}, OMNI_DECIMAL64);
    auto *batch = MakeBatch(values.release(), 2);
    agg->ProcessGroup(state.get(), batch, 0, 2);

    auto *sumState = Decimal64To128SumState::CastState(state.get() + stateOffset);
    ASSERT_EQ(sumState->value.HighBits(), 0);
    ASSERT_EQ(sumState->value.LowBits(), 50ULL);

    Vector<Decimal128> result(1);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), Decimal128(50));
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalMergeNullPrecedenceGroupedAndSingle)
{
    auto input = DecimalTypes(Decimal128Type(28, 6));
    auto output = DecimalTypes(Decimal128Type(28, 6));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0, 1};

    auto grouped = factory.CreateAggregator(*input, *output, channels, false, false, true);
    ASSERT_NE(grouped, nullptr);
    auto groupedPlans = BindPlans(grouped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    auto sums = std::make_unique<Vector<Decimal128>>(2, OMNI_DECIMAL128);
    sums->SetValue(0, Decimal128(0));
    sums->SetNull(0);
    sums->SetValue(1, Decimal128(20));
    auto empty = std::make_unique<Vector<bool>>(2);
    empty->SetValue(0, false);
    empty->SetValue(1, false);
    auto *batch = new VectorBatch(2);
    batch->Append(sums.release());
    batch->Append(empty.release());
    grouped->ProcessGroup(groups, batch, 0);
    EXPECT_EQ(static_cast<int32_t>(
                  GetAggregateV3LastDecimalInputLayoutForTest(groupedPlans)),
        static_cast<int32_t>(OMNI_SUBOP_VALUE_FLAT_NATIVE_I128));
    EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(groupedPlans), 0U);
    Vector<Decimal128> groupedResult(2);
    std::vector<BaseVector *> groupedOutputs{&groupedResult};
    grouped->ExtractValuesBatch(groups, groupedOutputs, 0, 2);
    EXPECT_TRUE(groupedResult.IsNull(0));
    EXPECT_FALSE(groupedResult.IsNull(1));
    EXPECT_EQ(groupedResult.GetValue(1), Decimal128(20));
    FreeBatch(batch);

    auto single = factory.CreateAggregator(*input, *output, channels, false, false, true);
    auto singlePlans = BindPlans(single, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    auto state = MakeState(single);
    auto singleSums = std::make_unique<Vector<Decimal128>>(2, OMNI_DECIMAL128);
    singleSums->SetValue(0, Decimal128(0));
    singleSums->SetNull(0);
    singleSums->SetValue(1, Decimal128(10));
    auto singleEmpty = std::make_unique<Vector<bool>>(2);
    singleEmpty->SetValue(0, false);
    singleEmpty->SetValue(1, false);
    auto *singleBatch = new VectorBatch(2);
    singleBatch->Append(singleSums.release());
    singleBatch->Append(singleEmpty.release());
    single->ProcessGroup(state.get(), singleBatch, 0, 2);
    EXPECT_EQ(static_cast<int32_t>(
                  GetAggregateV3LastDecimalInputLayoutForTest(singlePlans)),
        static_cast<int32_t>(OMNI_SUBOP_VALUE_FLAT_NATIVE_I128));
    EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(singlePlans), 0U);
    Vector<Decimal128> singleResult(1);
    std::vector<BaseVector *> singleOutputs{&singleResult};
    single->ExtractValues(state.get(), singleOutputs, 0);
    EXPECT_TRUE(singleResult.IsNull(0));
    FreeBatch(singleBatch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalMergeMetricsArePublished)
{
    ConfigUtil::SetOmniSubOpV3MetricsEnabled(true);
    auto input = DecimalTypes(Decimal128Type(28, 0));
    auto output = DecimalTypes(Decimal128Type(28, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0, 1};

    auto grouped = factory.CreateAggregator(
        *input, *output, channels, false, false, true);
    ASSERT_NE(grouped, nullptr);
    auto groupedPlans = BindPlans(grouped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    ASSERT_NE(groupedPlans, nullptr);
    auto group0 = MakeState(grouped);
    auto group1 = MakeState(grouped);
    std::vector<AggregateState *> groups{group0.get(), group1.get()};
    auto groupedSums = std::make_unique<Vector<Decimal128>>(
        2, OMNI_DECIMAL128);
    groupedSums->SetValue(0, Decimal128(10));
    groupedSums->SetValue(1, Decimal128(20));
    auto groupedEmpty = std::make_unique<Vector<bool>>(2);
    groupedEmpty->SetValue(0, false);
    groupedEmpty->SetValue(1, false);
    auto *groupedBatch = new VectorBatch(2);
    groupedBatch->Append(groupedSums.release());
    groupedBatch->Append(groupedEmpty.release());
    grouped->ProcessGroup(groups, groupedBatch, 0);
    const auto groupedMetrics =
        GetAggregateV3MetricsForTest(groupedPlans, true);
    EXPECT_EQ(groupedMetrics.selectedRows, 2U);
    EXPECT_EQ(groupedMetrics.contributingRows, 2U);
    EXPECT_EQ(groupedMetrics.nullSkippedRows, 0U);
    EXPECT_EQ(groupedMetrics.stateUpdates, 2U);
    FreeBatch(groupedBatch);

    auto single = factory.CreateAggregator(
        *input, *output, channels, false, false, true);
    ASSERT_NE(single, nullptr);
    auto singlePlans = BindPlans(single, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    ASSERT_NE(singlePlans, nullptr);
    auto state = MakeState(single);
    auto singleSums = std::make_unique<Vector<Decimal128>>(
        2, OMNI_DECIMAL128);
    singleSums->SetValue(0, Decimal128(10));
    singleSums->SetValue(1, Decimal128(20));
    auto singleEmpty = std::make_unique<Vector<bool>>(2);
    singleEmpty->SetValue(0, false);
    singleEmpty->SetValue(1, false);
    auto *singleBatch = new VectorBatch(2);
    singleBatch->Append(singleSums.release());
    singleBatch->Append(singleEmpty.release());
    single->ProcessGroup(state.get(), singleBatch, 0, 2);
    const auto singleMetrics =
        GetAggregateV3MetricsForTest(singlePlans, true);
    EXPECT_EQ(singleMetrics.selectedRows, 2U);
    EXPECT_EQ(singleMetrics.contributingRows, 2U);
    EXPECT_EQ(singleMetrics.nullSkippedRows, 0U);
    EXPECT_EQ(singleMetrics.stateUpdates, 2U);
    FreeBatch(singleBatch);

    auto nextSums = std::make_unique<Vector<Decimal128>>(1, OMNI_DECIMAL128);
    nextSums->SetValue(0, Decimal128(5));
    auto nextEmpty = std::make_unique<Vector<bool>>(1);
    nextEmpty->SetValue(0, false);
    auto *nextBatch = new VectorBatch(1);
    nextBatch->Append(nextSums.release());
    nextBatch->Append(nextEmpty.release());
    single->ProcessGroup(state.get(), nextBatch, 0, 1);
    const auto nextMetrics = GetAggregateV3MetricsForTest(singlePlans, true);
    EXPECT_EQ(nextMetrics.selectedRows, 1U);
    EXPECT_EQ(nextMetrics.contributingRows, 1U);
    EXPECT_EQ(nextMetrics.stateUpdates, 1U);
    FreeBatch(nextBatch);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalDictionaryNullRowPartialMergeFactoryPath)
{
    const auto decimalType = Decimal128Type(28, 6);
    DataTypes sourceTypes(std::vector<DataTypePtr>{decimalType, BooleanType()});
    std::vector<uint32_t> functions{OMNI_AGGREGATION_TYPE_SUM};
    std::vector<std::vector<uint32_t>> inputs{{0, 1}};
    std::vector<uint32_t> masks{static_cast<uint32_t>(Aggregator::INVALID_MASK_COL)};
    std::vector<DataTypes> outputs{DataTypes(std::vector<DataTypePtr>{decimalType})};
    std::vector<bool> rawInputs{false};
    std::vector<bool> partialOutputs{false};
    SumSparkAggregatorFactory directFactory;
    auto directInput = DecimalTypes(decimalType);
    auto directOutput = DecimalTypes(decimalType);
    std::vector<int32_t> directChannels{0, 1};
    auto directAgg = directFactory.CreateAggregator(
        *directInput, *directOutput, directChannels, false, false, true);
    auto directPlans = BindPlans(directAgg, OMNI_AGGREGATION_TYPE_SUM,
        *directInput, *directOutput, false, false, true);
    auto directState = MakeState(directAgg);
    auto directSums = MakeDecimal128Dictionary({10, 20}, {0, 1, 0});
    auto *directDict = static_cast<Vector<DictionaryContainer<Decimal128>> *>(
        directSums.get());
    EXPECT_EQ(directDict->GetValue(0), Decimal128(10));
    EXPECT_EQ(directDict->GetValue(1), Decimal128(20));
    EXPECT_EQ(directDict->GetValue(2), Decimal128(10));
    auto directEmpty = std::make_unique<Vector<bool>>(3);
    for (int32_t i = 0; i < 3; ++i) {
        directEmpty->SetValue(i, false);
    }
    auto *directBatch = new VectorBatch(3);
    directBatch->Append(directSums.release());
    directBatch->Append(directEmpty.release());
    directAgg->ProcessGroup(directState.get(), directBatch, 0, 3);
    auto *directNativeState = Decimal64To128SumState::CastState(
        directState.get());
    EXPECT_EQ(directNativeState->valueState, AggValueState::NORMAL);
    EXPECT_EQ(directNativeState->value, Decimal128(40));
    EXPECT_EQ(static_cast<int32_t>(
                  GetAggregateV3LastDecimalInputLayoutForTest(directPlans)),
        static_cast<int32_t>(OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128));
    Vector<Decimal128> directResult(1);
    std::vector<BaseVector *> directOutputs{&directResult};
    directAgg->ExtractValues(directState.get(), directOutputs, 0);
    EXPECT_FALSE(directResult.IsNull(0));
    EXPECT_EQ(directResult.GetValue(0), Decimal128(40));
    FreeBatch(directBatch);

    const uint64_t before = GetAggregateV3PlanHandleCountForTest();
    AggregationOperatorFactory factory(sourceTypes, functions, inputs, masks,
        outputs, rawInputs, partialOutputs, true);
    ASSERT_EQ(factory.Init(), OMNI_STATUS_NORMAL);
    std::unique_ptr<omniruntime::op::Operator> op(factory.CreateOperator());
    ASSERT_NE(op, nullptr);
    EXPECT_GT(GetAggregateV3PlanHandleCountForTest(), before);

    auto sums = MakeDecimal128Dictionary({10, 20}, {0, 1, 0});
    ASSERT_FALSE(sums->IsNull(0));
    ASSERT_FALSE(sums->IsNull(1));
    ASSERT_FALSE(sums->IsNull(2));
    auto empty = std::make_unique<Vector<bool>>(3);
    for (int32_t i = 0; i < 3; ++i) {
        empty->SetValue(i, false);
    }
    auto *batch = new VectorBatch(3);
    batch->Append(sums.release());
    batch->Append(empty.release());
    op->AddInput(batch);
    VectorBatch *output = nullptr;
    ASSERT_EQ(op->GetOutput(&output), 1);
    ASSERT_NE(output, nullptr);
    auto *result = static_cast<Vector<Decimal128> *>(output->Get(0));
    EXPECT_FALSE(result->IsNull(0));
    EXPECT_EQ(result->GetValue(0), Decimal128(40));
    VectorHelper::FreeVecBatch(output);

    {
        // NULL sum + empty=true is an EMPTY partial, not an invalid row.
        const auto decimalType = Decimal128Type(28, 6);
        DataTypes sourceTypes(std::vector<DataTypePtr>{decimalType, BooleanType()});
        std::vector<uint32_t> functions{OMNI_AGGREGATION_TYPE_SUM};
        std::vector<std::vector<uint32_t>> inputs{{0, 1}};
        std::vector<uint32_t> masks{static_cast<uint32_t>(Aggregator::INVALID_MASK_COL)};
        std::vector<DataTypes> outputs{DataTypes(std::vector<DataTypePtr>{decimalType})};
        std::vector<bool> rawInputs{false};
        std::vector<bool> partialOutputs{false};
        AggregationOperatorFactory factory(sourceTypes, functions, inputs, masks,
            outputs, rawInputs, partialOutputs, true);
        ASSERT_EQ(factory.Init(), OMNI_STATUS_NORMAL);
        std::unique_ptr<omniruntime::op::Operator> op(factory.CreateOperator());
        ASSERT_NE(op, nullptr);

        auto sums = MakeDecimal128Dictionary({10, 20}, {0, 1, 0, 0}, {1});
        auto empty = std::make_unique<Vector<bool>>(4);
        empty->SetValue(0, false);
        empty->SetValue(1, true);
        empty->SetValue(2, false);
        empty->SetValue(3, false);
        auto *batch = new VectorBatch(4);
        batch->Append(sums.release());
        batch->Append(empty.release());
        op->AddInput(batch);
        VectorBatch *output = nullptr;
        ASSERT_EQ(op->GetOutput(&output), 1);
        ASSERT_NE(output, nullptr);
        auto *result = static_cast<Vector<Decimal128> *>(output->Get(0));
        EXPECT_FALSE(result->IsNull(0));
        EXPECT_EQ(result->GetValue(0), Decimal128(30));
        VectorHelper::FreeVecBatch(output);
    }
}

TEST_F(OmniSubOpAggregateV3Test, DecimalShapesAndPartialExtraction)
{
    auto input = DecimalTypes(Decimal64Type(18, 2));
    auto output = DecimalTypes(Decimal128Type(28, 2));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto run = [&](BaseVector *vector, int32_t rows, bool expectedEmpty) {
        auto agg = factory.CreateAggregator(*input, *output, channels, true, true, true);
        BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, true, true);
        auto state = MakeState(agg);
        agg->ProcessGroup(state.get(), MakeBatch(vector, rows), 0, rows);
        Vector<Decimal128> result(1);
        Vector<bool> empty(1);
        std::vector<BaseVector *> outputs{&result, &empty};
        agg->ExtractValues(state.get(), outputs, 0);
        EXPECT_EQ(empty.GetValue(0), expectedEmpty);
    };

    auto flat = MakeLongInput({1, 2, 3}, OMNI_DECIMAL64);
    flat->SetNull(1);
    run(flat.release(), 3, false);
    run(new ConstVector<int64_t>(5, OMNI_DECIMAL64, 4), 4, false);
    run(MakeLongDictionary({2, 7}, {0, 1, 0},
        OMNI_DECIMAL64, {1}).release(), 3, false);
    run(MakeNullLongInput(3).release(), 3, true);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalPartialExtractEmptyPrecedence)
{
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal128Type(38, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, true, true);
    BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, true, true);
    auto emptyState = MakeState(agg);
    auto invalidState = MakeState(agg);
    auto normalState = MakeState(agg);

    auto overflow = std::make_unique<Vector<Decimal128>>(2, OMNI_DECIMAL128);
    overflow->SetValue(0, Decimal128(std::numeric_limits<int64_t>::max(),
        std::numeric_limits<uint64_t>::max()));
    overflow->SetValue(1, Decimal128(1));
    std::vector<AggregateState *> invalidGroup{invalidState.get(), invalidState.get()};
    agg->ProcessGroup(invalidGroup, MakeBatch(overflow.release(), 2), 0);
    // Wrap-tracking can carry a recoverable overflow delta; force the persisted
    // OVERFLOWED state used by the invalid-partial precedence assertion.
    Decimal128To128SumState::CastState(invalidState.get())->valueState =
        AggValueState::OVERFLOWED;

    auto normal = MakeDecimal128Input({5});
    std::vector<AggregateState *> normalGroup{normalState.get()};
    agg->ProcessGroup(normalGroup, MakeBatch(normal.release(), 1), 0);

    std::vector<AggregateState *> groups{
        emptyState.get(), invalidState.get(), normalState.get()};
    Vector<Decimal128> result(3);
    Vector<bool> empty(3);
    std::vector<BaseVector *> outputs{&result, &empty};
    agg->ExtractValuesBatch(groups, outputs, 0, 3);

    EXPECT_FALSE(result.IsNull(0));
    EXPECT_EQ(result.GetValue(0), Decimal128(0));
    EXPECT_TRUE(empty.GetValue(0));

    EXPECT_TRUE(result.IsNull(1));
    EXPECT_FALSE(empty.GetValue(1));

    EXPECT_FALSE(result.IsNull(2));
    EXPECT_EQ(result.GetValue(2), Decimal128(5));
    EXPECT_FALSE(empty.GetValue(2));
}

TEST_F(OmniSubOpAggregateV3Test, DecimalInvalidFlagPrecedence)
{
    auto input = DecimalTypes(Decimal128Type(28, 6));
    auto output = DecimalTypes(Decimal128Type(28, 6));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0, 1, 2};
    auto grouped = factory.CreateAggregator(
        *input, *output, channels, false, false, true);
    ASSERT_NE(grouped, nullptr);
    BindPlans(grouped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    auto g1 = MakeState(grouped);
    auto g2 = MakeState(grouped);
    std::vector<AggregateState *> groups{g1.get(), g2.get()};
    auto sums = std::make_unique<Vector<Decimal128>>(2, OMNI_DECIMAL128);
    sums->SetValue(0, Decimal128(5));
    sums->SetValue(1, Decimal128(7));
    auto empty = std::make_unique<Vector<bool>>(2);
    empty->SetValue(0, false);
    empty->SetValue(1, false);
    auto invalid = std::make_unique<Vector<bool>>(2);
    invalid->SetValue(0, false);
    invalid->SetValue(1, true);
    auto *batch = new VectorBatch(2);
    batch->Append(sums.release());
    batch->Append(empty.release());
    batch->Append(invalid.release());
    grouped->ProcessGroup(groups, batch, 0);
    Vector<Decimal128> result(2);
    std::vector<BaseVector *> outputs{&result};
    grouped->ExtractValuesBatch(groups, outputs, 0, 2);
    EXPECT_EQ(result.GetValue(0), Decimal128(5));
    EXPECT_TRUE(result.IsNull(1));
    FreeBatch(batch);
}

TEST_F(OmniSubOpAggregateV3Test, NativeDecimalLayoutsAvoidRowMaterialization)
{
    auto input = DecimalTypes(Decimal64Type(18, 2));
    auto output = DecimalTypes(Decimal128Type(28, 2));
    auto plans = TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, true, true);
    ASSERT_NE(plans, nullptr);
    EXPECT_EQ(GetAggregateV3DecimalInputScratchCapacityForTest(plans), 0U);
    EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(plans), 0U);

    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, true, true);
    static_cast<TypedAggregator *>(agg.get())->SetAggregateV3Plans(plans);
    auto state = MakeState(agg);

    constexpr int32_t rowCount = 5000;
    std::vector<int32_t> ids(static_cast<size_t>(rowCount));
    for (int32_t i = 0; i < rowCount; ++i) {
        ids[static_cast<size_t>(i)] = i & 1;
    }
    std::vector<int32_t> nullRows;
    for (int32_t i = 7; i < rowCount; i += 101) {
        nullRows.push_back(i);
    }
    auto dictionary = MakeLongDictionary({2, 7}, ids, OMNI_DECIMAL64);
    for (const int32_t row : nullRows) {
        dictionary->SetNull(row);
    }
    agg->ProcessGroup(state.get(),
        MakeBatch(dictionary.release(), rowCount), 0, rowCount);

    EXPECT_EQ(static_cast<int32_t>(
                  GetAggregateV3LastDecimalInputLayoutForTest(plans)),
        static_cast<int32_t>(OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64));
    EXPECT_EQ(GetAggregateV3DecimalInputScratchCapacityForTest(plans), 0U);
    EXPECT_EQ(GetAggregateV3DecimalMaterializedRowsForTest(plans), 0U);

    Vector<Decimal128> result(1);
    Vector<bool> empty(1);
    std::vector<BaseVector *> outputs{&result, &empty};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_FALSE(result.IsNull(0));
    EXPECT_FALSE(empty.GetValue(0));
    const size_t extractCapacity =
        GetAggregateV3DecimalExtractScratchCapacityForTest(plans);
    EXPECT_GE(extractCapacity, 1U);
    EXPECT_LE(extractCapacity, static_cast<size_t>(rowCount));
}

TEST_F(OmniSubOpAggregateV3Test, CheckedSumExtractionShapeFailsClosed)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    auto input = LongTypes();
    auto output = LongTypes();
    auto plans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, false);
    ASSERT_NE(plans, nullptr);

    Vector<int64_t> result(1);
    std::vector<BaseVector *> outputs{&result};
    EXPECT_THROW(TryExtractAggregateI64(
                     plans, false, nullptr, nullptr, outputs, 0, 1, 0),
        omniruntime::exception::OmniException);

    std::vector<AggregateState *> shortGroups;
    EXPECT_THROW(TryExtractAggregateI64(
                     plans, false, nullptr, &shortGroups, outputs, 0, 1, 0),
        omniruntime::exception::OmniException);

    std::vector<BaseVector *> noOutput{nullptr};
    EXPECT_THROW(TryExtractAggregateI64(
                     plans, false, nullptr, &shortGroups, noOutput, 0, 1, 0),
        omniruntime::exception::OmniException);

    std::vector<AggregateState *> groups{nullptr};
    SetAggregateV3ExtractOutputValuesNullForTest(true);
    EXPECT_THROW(TryExtractAggregateI64(
                     plans, false, nullptr, &groups, outputs, 0, 1, 0),
        omniruntime::exception::OmniException);
    SetAggregateV3ExtractOutputValuesNullForTest(false);

    SetAggregateV3FamilyForTest(plans, 999);
    EXPECT_THROW(TryExtractAggregateI64(
                     plans, false, nullptr, &groups, outputs, 0, 1, 0),
        omniruntime::exception::OmniException);
}

TEST_F(OmniSubOpAggregateV3Test, StrictNullDecimalExtractionShapeFailsClosed)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal128Type(38, 0));
    auto finalPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, true);
    ASSERT_NE(finalPlans, nullptr);

    Vector<Decimal128> finalResult(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> finalOutputs{&finalResult};
    EXPECT_THROW(TryExtractDecimal(
                     finalPlans, false, nullptr, nullptr, finalOutputs, 0, 1, 0, false),
        omniruntime::exception::OmniException);

    std::vector<AggregateState *> shortGroups;
    EXPECT_THROW(TryExtractDecimal(
                     finalPlans, false, nullptr, &shortGroups, finalOutputs, 0, 1, 0, false),
        omniruntime::exception::OmniException);

    std::vector<BaseVector *> noOutput{nullptr};
    EXPECT_THROW(TryExtractDecimal(
                     finalPlans, false, nullptr, &shortGroups, noOutput, 0, 1, 0, false),
        omniruntime::exception::OmniException);

    auto partialPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, true, true);
    ASSERT_NE(partialPlans, nullptr);
    std::vector<AggregateState *> groups{nullptr};
    Vector<Decimal128> partialSum(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> missingEmptyOutput{&partialSum};
    EXPECT_THROW(TryExtractDecimal(
                     partialPlans, false, nullptr, &groups, missingEmptyOutput,
                     0, 1, 0, true),
        omniruntime::exception::OmniException);

    SetAggregateV3FamilyForTest(finalPlans, 999);
    EXPECT_THROW(TryExtractDecimal(
                     finalPlans, false, nullptr, &groups, finalOutputs, 0, 1, 0, false),
        omniruntime::exception::OmniException);
}

TEST_F(OmniSubOpAggregateV3Test, OrdinaryPolicyExtractionShapeFallbackRemainsOpen)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "wrap");
    auto input = LongTypes();
    auto output = LongTypes();
    auto sumPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, false);
    ASSERT_NE(sumPlans, nullptr);
    Vector<int64_t> sumResult(1);
    std::vector<BaseVector *> sumOutputs{&sumResult};
    EXPECT_FALSE(TryExtractAggregateI64(
        sumPlans, false, nullptr, nullptr, sumOutputs, 0, 1, 0));
    std::vector<AggregateState *> sumGroups{nullptr};
    SetAggregateV3ExtractOutputValuesNullForTest(true);
    EXPECT_FALSE(TryExtractAggregateI64(
        sumPlans, false, nullptr, &sumGroups, sumOutputs, 0, 1, 0));
    SetAggregateV3ExtractOutputValuesNullForTest(false);
    SetAggregateV3FamilyForTest(sumPlans, 999);
    EXPECT_FALSE(TryExtractAggregateI64(
        sumPlans, false, nullptr, &sumGroups, sumOutputs, 0, 1, 0));

    for (const auto aggregateType : {OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
                 OMNI_AGGREGATION_TYPE_MIN, OMNI_AGGREGATION_TYPE_MAX}) {
        SCOPED_TRACE(static_cast<int32_t>(aggregateType));
        auto familyPlans = TryCreateAggregateV3Plans(
            aggregateType, *input, *output, true, false, false);
        ASSERT_NE(familyPlans, nullptr);
        Vector<int64_t> familyResult(1);
        std::vector<BaseVector *> familyOutputs{&familyResult};
        EXPECT_FALSE(TryExtractAggregateI64(
            familyPlans, false, nullptr, nullptr, familyOutputs, 0, 1, 0));
    }

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "wrap_track");
    auto decimalInput = DecimalTypes(Decimal128Type(38, 0));
    auto decimalOutput = DecimalTypes(Decimal128Type(38, 0));
    auto decimalPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *decimalInput, *decimalOutput,
        true, false, false);
    ASSERT_NE(decimalPlans, nullptr);
    Vector<Decimal128> decimalResult(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> decimalOutputs{&decimalResult};
    EXPECT_FALSE(TryExtractDecimal(
        decimalPlans, false, nullptr, nullptr, decimalOutputs, 0, 1, 0, false));
}

TEST_F(OmniSubOpAggregateV3Test, OmniSubOpBooleanConfigIsStrictAndFailClosed)
{
    using Getter = bool (*)();
    struct BooleanGate {
        const char *key;
        Getter getter;
    };
    const std::array<BooleanGate, 6> gates{{
        {"omni_subop.aggregate.enabled", &ConfigUtil::IsOmniSubOpAggregateV3Enabled},
        {"omni_subop.sum_i64.enabled", &ConfigUtil::IsOmniSubOpSumI64V3Enabled},
        {"omni_subop.count.enabled", &ConfigUtil::IsOmniSubOpCountV3Enabled},
        {"omni_subop.min_max_i64.enabled", &ConfigUtil::IsOmniSubOpMinMaxI64V3Enabled},
        {"omni_subop.decimal_sum.enabled", &ConfigUtil::IsOmniSubOpDecimalSumV3Enabled},
        {"omni_subop.metrics.enabled", &ConfigUtil::IsOmniSubOpV3MetricsEnabled}}};

    for (const auto &gate : gates) {
        SCOPED_TRACE(gate.key);
        ConfigUtil::SetConfigPropertyForTest(gate.key, "false");
        EXPECT_FALSE(gate.getter());
        ConfigUtil::SetConfigPropertyForTest(gate.key, "true");
        EXPECT_TRUE(gate.getter());

        for (const auto *invalid : {"TRUE", "False", "1", "yes", "", " true"}) {
            SCOPED_TRACE(invalid);
            EXPECT_THROW(ConfigUtil::SetConfigPropertyForTest(gate.key, invalid),
                omniruntime::exception::OmniException);
            // Invalid input must not deactivate an already-enabled gate.
            EXPECT_TRUE(gate.getter());
        }
    }

    // A malformed gate must not turn an explicitly checked policy into a
    // silent native fallback.
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    EXPECT_THROW(ConfigUtil::SetConfigPropertyForTest(
                     "omni_subop.sum_i64.enabled", "invalid"),
        omniruntime::exception::OmniException);
    EXPECT_TRUE(ConfigUtil::IsOmniSubOpSumI64V3Enabled());
}

TEST_F(OmniSubOpAggregateV3Test, PolicyRequiresV3RejectsDisabledGate)
{
    auto input = LongTypes();
    auto output = LongTypes();
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");

    ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);

    ConfigUtil::SetOmniSubOpAggregateV3Enabled(true);
    ConfigUtil::SetOmniSubOpSumI64V3Enabled(false);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);

    ConfigUtil::SetOmniSubOpSumI64V3Enabled(true);
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "wrap");
    auto decimalInput = DecimalTypes(Decimal128Type(38, 0));
    auto decimalOutput = DecimalTypes(Decimal128Type(38, 0));
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");

    ConfigUtil::SetOmniSubOpAggregateV3Enabled(false);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *decimalInput, *decimalOutput, true, false, true),
        omniruntime::exception::OmniException);

    ConfigUtil::SetOmniSubOpAggregateV3Enabled(true);
    ConfigUtil::SetOmniSubOpDecimalSumV3Enabled(false);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *decimalInput, *decimalOutput, true, false, true),
        omniruntime::exception::OmniException);
}
TEST_F(OmniSubOpAggregateV3Test, FallbackAndFatalStatus)
{
    auto input = LongTypes();
    auto output = LongTypes();
    CountColumnAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto fallback = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(fallback, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, true, false);
    auto fallbackState = MakeState(fallback);
    auto values = MakeLongInput({1, 2, 3});
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_INVALID_BATCH, OMNI_SUBOP_AGG_OK);
    fallback->ProcessGroup(fallbackState.get(), MakeBatch(values.release(), 3), 0, 3);
    ClearAggregateV3FaultStatusForTest();
    Vector<int64_t> fallbackResult(1);
    std::vector<BaseVector *> fallbackOutputs{&fallbackResult};
    fallback->ExtractValues(fallbackState.get(), fallbackOutputs, 0);
    EXPECT_EQ(fallbackResult.GetValue(0), 3);

    auto fatal = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(fatal, OMNI_AGGREGATION_TYPE_COUNT_COLUMN,
        *input, *output, true, false);
    auto fatalState = MakeState(fatal);
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_FATAL_AFTER_WRITE, OMNI_SUBOP_AGG_OK);
    auto fatalValues = MakeLongInput({1, 2, 3});
    EXPECT_THROW(fatal->ProcessGroup(fatalState.get(),
                     MakeBatch(fatalValues.release(), 3), 0, 3),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_INVALID_BATCH);
    Vector<int64_t> extractFallback(1);
    std::vector<BaseVector *> extractOutputs{&extractFallback};
    fallback->ExtractValues(fallbackState.get(), extractOutputs, 0);
    EXPECT_EQ(extractFallback.GetValue(0), 3);
    ClearAggregateV3FaultStatusForTest();
}

TEST_F(OmniSubOpAggregateV3Test, CheckedSumSingleGroupUsesRunningAccumulator)
{
    // D4 follows Ray optimization > native engine > SubOp extension. Checked
    // SUM mutates and checks the actual running state row by row; it does not
    // reduce a detached delta and does not compute an exact-total sum.
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto checked = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(checked, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto checkedState = MakeState(checked);
    *reinterpret_cast<int64_t *>(checkedState.get()) = -1;
    checkedState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto cancellationValues = MakeLongInput(
        {std::numeric_limits<int64_t>::max(), 1});
    EXPECT_NO_THROW(checked->ProcessGroup(checkedState.get(),
        MakeBatch(cancellationValues.release(), 2), 0, 2));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(checkedState.get()),
        std::numeric_limits<int64_t>::max());
    EXPECT_EQ(checkedState.get()[sizeof(int64_t)],
        static_cast<AggregateState>(AggValueState::NORMAL));

    // A separate ProcessGroup call must continue from the same running state.
    auto crossBatch = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(crossBatch, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false);
    auto crossBatchState = MakeState(crossBatch);
    *reinterpret_cast<int64_t *>(crossBatchState.get()) = -1;
    crossBatchState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto firstCancellation = MakeLongInput(
        {std::numeric_limits<int64_t>::max()});
    EXPECT_NO_THROW(crossBatch->ProcessGroup(crossBatchState.get(),
        MakeBatch(firstCancellation.release(), 1), 0, 1));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(crossBatchState.get()),
        std::numeric_limits<int64_t>::max() - 1);
    auto secondCancellation = MakeLongInput({1});
    EXPECT_NO_THROW(crossBatch->ProcessGroup(crossBatchState.get(),
        MakeBatch(secondCancellation.release(), 1), 0, 1));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(crossBatchState.get()),
        std::numeric_limits<int64_t>::max());

    auto overflow = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(overflow, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto overflowState = MakeState(overflow);
    *reinterpret_cast<int64_t *>(overflowState.get()) =
        std::numeric_limits<int64_t>::max();
    overflowState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto overflowValues = MakeLongInput({1, -1});
    EXPECT_THROW(overflow->ProcessGroup(overflowState.get(),
                     MakeBatch(overflowValues.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    EXPECT_EQ(*reinterpret_cast<int64_t *>(overflowState.get()),
        std::numeric_limits<int64_t>::max());
    EXPECT_EQ(overflowState.get()[sizeof(int64_t)],
        static_cast<AggregateState>(AggValueState::NORMAL));

    // {1,-2} distinguishes stop-on-first-overflow from replaying the later row
    // after storing the wrapped overflow value.
    auto noReplay = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    BindPlans(noReplay, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false);
    auto noReplayState = MakeState(noReplay);
    *reinterpret_cast<int64_t *>(noReplayState.get()) =
        std::numeric_limits<int64_t>::max();
    noReplayState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto noReplayValues = MakeLongInput({1, -2});
    EXPECT_THROW(noReplay->ProcessGroup(noReplayState.get(),
                     MakeBatch(noReplayValues.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    EXPECT_EQ(*reinterpret_cast<int64_t *>(noReplayState.get()),
        std::numeric_limits<int64_t>::max());
    EXPECT_EQ(noReplayState.get()[sizeof(int64_t)],
        static_cast<AggregateState>(AggValueState::NORMAL));

    // Single-group merge follows the same running-accumulator rule.
    auto merge = factory.CreateAggregator(
        *input, *output, channels, false, false, false);
    BindPlans(merge, OMNI_AGGREGATION_TYPE_SUM, *input, *output, false, false);
    auto mergeState = MakeState(merge);
    *reinterpret_cast<int64_t *>(mergeState.get()) = -1;
    mergeState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto mergeValues = MakeLongInput(
        {std::numeric_limits<int64_t>::max(), 1});
    EXPECT_NO_THROW(merge->ProcessGroup(mergeState.get(),
        MakeBatch(mergeValues.release(), 2), 0, 2));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(mergeState.get()),
        std::numeric_limits<int64_t>::max());

    auto mergeOverflow = factory.CreateAggregator(
        *input, *output, channels, false, false, false);
    BindPlans(mergeOverflow, OMNI_AGGREGATION_TYPE_SUM, *input, *output,
        false, false);
    auto mergeOverflowState = MakeState(mergeOverflow);
    *reinterpret_cast<int64_t *>(mergeOverflowState.get()) =
        std::numeric_limits<int64_t>::max();
    mergeOverflowState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto mergeOverflowValues = MakeLongInput({1, -1});
    EXPECT_THROW(mergeOverflow->ProcessGroup(mergeOverflowState.get(),
                     MakeBatch(mergeOverflowValues.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    EXPECT_EQ(*reinterpret_cast<int64_t *>(mergeOverflowState.get()),
        std::numeric_limits<int64_t>::max());

    // The no-plan/native path remains modular for the same sequences.
    auto native = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    auto nativeState = MakeState(native);
    *reinterpret_cast<int64_t *>(nativeState.get()) = -1;
    nativeState.get()[sizeof(int64_t)] =
        static_cast<AggregateState>(AggValueState::NORMAL);
    auto nativeCancellationValues = MakeLongInput(
        {std::numeric_limits<int64_t>::max(), 1});
    EXPECT_NO_THROW(native->ProcessGroup(nativeState.get(),
        MakeBatch(nativeCancellationValues.release(), 2), 0, 2));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(nativeState.get()),
        std::numeric_limits<int64_t>::max());
    auto nativeOverflowValues = MakeLongInput({1, -1});
    EXPECT_NO_THROW(native->ProcessGroup(nativeState.get(),
        MakeBatch(nativeOverflowValues.release(), 2), 0, 2));
    EXPECT_EQ(*reinterpret_cast<int64_t *>(nativeState.get()),
        std::numeric_limits<int64_t>::max());
    EXPECT_EQ(nativeState.get()[sizeof(int64_t)],
        static_cast<AggregateState>(AggValueState::NORMAL));
}

TEST_F(OmniSubOpAggregateV3Test, CheckedSumPolicy)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto positive = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(positive, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto positiveState = MakeState(positive);
    auto normal = MakeLongInput({1, 2});
    positive->ProcessGroup(positiveState.get(), MakeBatch(normal.release(), 2), 0, 2);
    Vector<int64_t> positiveResult(1);
    std::vector<BaseVector *> positiveOutputs{&positiveResult};
    positive->ExtractValues(positiveState.get(), positiveOutputs, 0);
    EXPECT_EQ(positiveResult.GetValue(0), 3);

    auto overflow = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(overflow, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto overflowState = MakeState(overflow);
    auto values = MakeLongInput({std::numeric_limits<int64_t>::max(), 1});
    EXPECT_THROW(overflow->ProcessGroup(overflowState.get(),
                     MakeBatch(values.release(), 2), 0, 2),
        omniruntime::exception::OmniException);

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "wrap");
    auto wrapped = factory.CreateAggregator(*input, *output, channels, true, false, false);
    BindPlans(wrapped, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false);
    auto wrappedState = MakeState(wrapped);
    auto wrappedValues = MakeLongInput({std::numeric_limits<int64_t>::max(), 1});
    wrapped->ProcessGroup(wrappedState.get(),
        MakeBatch(wrappedValues.release(), 2), 0, 2);
    Vector<int64_t> wrappedResult(1);
    std::vector<BaseVector *> wrappedOutputs{&wrappedResult};
    wrapped->ExtractValues(wrappedState.get(), wrappedOutputs, 0);
    EXPECT_EQ(wrappedResult.GetValue(0), std::numeric_limits<int64_t>::min());

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "invalid_value");
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalStrictOverflowPolicy)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal128Type(38, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(*input, *output, channels, true, false, true);
    BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, true);
    auto state = MakeState(agg);
    auto values = std::make_unique<Vector<Decimal128>>(4, OMNI_DECIMAL128);
    values->SetValue(0, Decimal128("99999999999999999999999999999999999999"));
    values->SetValue(1, Decimal128("99999999999999999999999999999999999999"));
    values->SetValue(2, Decimal128("99999999999999999999999999999999999999"));
    values->SetValue(3, Decimal128("99999999999999999999999999999999999999"));
    agg->ProcessGroup(state.get(), MakeBatch(values.release(), 4), 0, 4);
    Vector<Decimal128> result(1);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_TRUE(result.IsNull(0));

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "wrap_track");
    auto wrapped = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    auto wrappedPlans = BindPlans(wrapped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false, true);
    auto wrappedState = MakeState(wrapped);
    auto wrappedValues = std::make_unique<Vector<Decimal128>>(3, OMNI_DECIMAL128);
    wrappedValues->SetValue(0, Decimal128("99999999999999999999999999999999999999"));
    wrappedValues->SetValue(1, Decimal128("99999999999999999999999999999999999999"));
    wrappedValues->SetValue(2, Decimal128("-99999999999999999999999999999999999999"));
    wrapped->ProcessGroup(wrappedState.get(), MakeBatch(wrappedValues.release(), 3), 0, 3);
    Vector<Decimal128> wrappedResult(1);
    std::vector<BaseVector *> wrappedOutputs{&wrappedResult};
    wrapped->ExtractValues(wrappedState.get(), wrappedOutputs, 0);
    EXPECT_GT(GetAggregateV3DecimalExtractScratchCapacityForTest(wrappedPlans), 0U);
    EXPECT_FALSE(wrappedResult.IsNull(0));
    EXPECT_EQ(wrappedResult.GetValue(0), Decimal128("99999999999999999999999999999999999999"));
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "invalid_value");
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, true),
        omniruntime::exception::OmniException);
}

TEST_F(OmniSubOpAggregateV3Test, EmptyNullableCheckedSumSingleIsNoOp)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    ConfigUtil::SetOmniSubOpV3MetricsEnabled(true);
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    ASSERT_NE(agg, nullptr);
    auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false);
    ASSERT_NE(plans, nullptr);
    auto state = MakeState(agg);
    const size_t stateSize = agg->GetStateSize();
    std::vector<uint8_t> before(stateSize);
    std::memcpy(before.data(), state.get(), stateSize);

    auto values = MakeNullableEmptyVector<int64_t>(OMNI_LONG);
    ASSERT_EQ(values->GetSize(), 0);
    ASSERT_TRUE(values->HasNull());
    std::unique_ptr<VectorBatch> batch(MakeBatch(values.release(), 0));
    EXPECT_NO_THROW(agg->ProcessGroup(state.get(), batch.get(), 0, 0));
    EXPECT_EQ(std::memcmp(before.data(), state.get(), stateSize), 0);

    const auto metrics = GetAggregateV3MetricsForTest(plans, false);
    EXPECT_EQ(metrics.selectedRows, 0U);
    EXPECT_EQ(metrics.contributingRows, 0U);
    EXPECT_EQ(metrics.nullSkippedRows, 0U);
    EXPECT_EQ(metrics.stateUpdates, 0U);
    EXPECT_NE(metrics.backendId, 0U);

    Vector<int64_t> result(1);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_TRUE(result.IsNull(0));
}

TEST_F(OmniSubOpAggregateV3Test, EmptyNullableStrictDecimalSingleIsNoOp)
{
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");
    ConfigUtil::SetOmniSubOpV3MetricsEnabled(true);
    auto input = DecimalTypes(Decimal128Type(38, 0));
    auto output = DecimalTypes(Decimal128Type(38, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    auto agg = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(agg, nullptr);
    auto plans = BindPlans(agg, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false, true);
    ASSERT_NE(plans, nullptr);
    auto state = MakeState(agg);
    const size_t stateSize = agg->GetStateSize();
    std::vector<uint8_t> before(stateSize);
    std::memcpy(before.data(), state.get(), stateSize);

    auto values = MakeNullableEmptyVector<Decimal128>(OMNI_DECIMAL128);
    ASSERT_EQ(values->GetSize(), 0);
    ASSERT_TRUE(values->HasNull());
    std::unique_ptr<VectorBatch> batch(MakeBatch(values.release(), 0));
    EXPECT_NO_THROW(agg->ProcessGroup(state.get(), batch.get(), 0, 0));
    EXPECT_EQ(std::memcmp(before.data(), state.get(), stateSize), 0);

    const auto *sumState = Decimal128To128SumState::CastState(state.get());
    EXPECT_EQ(sumState->overflow, 0);
    EXPECT_EQ(sumState->valueState, AggValueState::EMPTY_VALUE);
    const auto metrics = GetAggregateV3MetricsForTest(plans, false);
    EXPECT_EQ(metrics.selectedRows, 0U);
    EXPECT_EQ(metrics.contributingRows, 0U);
    EXPECT_EQ(metrics.nullSkippedRows, 0U);
    EXPECT_EQ(metrics.stateUpdates, 0U);
    EXPECT_NE(metrics.backendId, 0U);

    Vector<Decimal128> result(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> outputs{&result};
    agg->ExtractValues(state.get(), outputs, 0);
    EXPECT_TRUE(result.IsNull(0));
}

TEST_F(OmniSubOpAggregateV3Test, EmptyNullableGroupedCheckedAndStrictAreNoOps)
{
    ConfigUtil::SetOmniSubOpV3MetricsEnabled(true);
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");
    auto longInput = LongTypes();
    auto longOutput = LongTypes();
    auto sum = factory.CreateAggregator(
        *longInput, *longOutput, channels, true, false, false);
    ASSERT_NE(sum, nullptr);
    auto sumPlans = BindPlans(sum, OMNI_AGGREGATION_TYPE_SUM,
        *longInput, *longOutput, true, false);
    ASSERT_NE(sumPlans, nullptr);
    auto sumValues = MakeNullableEmptyVector<int64_t>(OMNI_LONG);
    ASSERT_EQ(sumValues->GetSize(), 0);
    ASSERT_TRUE(sumValues->HasNull());
    std::unique_ptr<VectorBatch> sumBatch(MakeBatch(sumValues.release(), 0));
    std::vector<AggregateState *> noSumGroups;
    EXPECT_NO_THROW(sum->ProcessGroup(noSumGroups, sumBatch.get(), 0));
    const auto sumMetrics = GetAggregateV3MetricsForTest(sumPlans, false);
    EXPECT_EQ(sumMetrics.selectedRows, 0U);
    EXPECT_EQ(sumMetrics.contributingRows, 0U);
    EXPECT_EQ(sumMetrics.stateUpdates, 0U);
    EXPECT_NE(sumMetrics.backendId, 0U);

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");
    auto decimalInput = DecimalTypes(Decimal128Type(38, 0));
    auto decimalOutput = DecimalTypes(Decimal128Type(38, 0));
    auto decimal = factory.CreateAggregator(
        *decimalInput, *decimalOutput, channels, true, false, true);
    ASSERT_NE(decimal, nullptr);
    auto decimalPlans = BindPlans(decimal, OMNI_AGGREGATION_TYPE_SUM,
        *decimalInput, *decimalOutput, true, false, true);
    ASSERT_NE(decimalPlans, nullptr);
    auto decimalValues = MakeNullableEmptyVector<Decimal128>(OMNI_DECIMAL128);
    ASSERT_EQ(decimalValues->GetSize(), 0);
    ASSERT_TRUE(decimalValues->HasNull());
    std::unique_ptr<VectorBatch> decimalBatch(
        MakeBatch(decimalValues.release(), 0));
    std::vector<AggregateState *> noDecimalGroups;
    EXPECT_NO_THROW(decimal->ProcessGroup(noDecimalGroups, decimalBatch.get(), 0));
    const auto decimalMetrics =
        GetAggregateV3MetricsForTest(decimalPlans, false);
    EXPECT_EQ(decimalMetrics.selectedRows, 0U);
    EXPECT_EQ(decimalMetrics.contributingRows, 0U);
    EXPECT_EQ(decimalMetrics.stateUpdates, 0U);
    EXPECT_NE(decimalMetrics.backendId, 0U);
}

TEST_F(OmniSubOpAggregateV3Test, DecimalPartialExtractAdjustsOverflowAndChecksPrecision)
{
    auto input = DecimalTypes(Decimal128Type(28, 0));
    auto output = DecimalTypes(Decimal128Type(28, 0));
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};

    auto partial = factory.CreateAggregator(*input, *output, channels, true, true, true);
    ASSERT_NE(partial, nullptr);
    BindPlans(partial, OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, true, true);
    auto singleStateStorage = MakeState(partial);
    auto *singleState = Decimal128To128SumState::CastState(singleStateStorage.get());
    // (2^127 - 100) wrapped by +2^127 recovers to 100.
    singleState->value = Decimal128(std::numeric_limits<int64_t>::min(), 100);
    singleState->overflow = 1;
    singleState->valueState = AggValueState::NORMAL;

    Vector<Decimal128> singleSum(1, OMNI_DECIMAL128);
    Vector<bool> singleEmpty(1);
    std::vector<BaseVector *> singleOutputs{&singleSum, &singleEmpty};
    partial->ExtractValues(singleStateStorage.get(), singleOutputs, 0);
    EXPECT_FALSE(singleSum.IsNull(0));
    EXPECT_EQ(singleSum.GetValue(0), Decimal128(100));
    EXPECT_FALSE(singleEmpty.GetValue(0));

    auto group0 = MakeState(partial);
    auto group1 = MakeState(partial);
    auto group2 = MakeState(partial);
    auto *group0State = Decimal128To128SumState::CastState(group0.get());
    group0State->value = Decimal128(std::numeric_limits<int64_t>::min(), 100);
    group0State->overflow = 1;
    group0State->valueState = AggValueState::NORMAL;
    auto *group1State = Decimal128To128SumState::CastState(group1.get());
    group1State->value = Decimal128(7);
    group1State->overflow = 2;
    group1State->valueState = AggValueState::OVERFLOWED;
    auto *group2State = Decimal128To128SumState::CastState(group2.get());
    group2State->value = Decimal128(0);
    group2State->overflow = 0;
    group2State->valueState = AggValueState::EMPTY_VALUE;

    std::vector<AggregateState *> groups{
        group0.get(), group1.get(), group2.get()};
    Vector<Decimal128> groupedSum(3, OMNI_DECIMAL128);
    Vector<bool> groupedEmpty(3);
    std::vector<BaseVector *> groupedOutputs{&groupedSum, &groupedEmpty};
    partial->ExtractValuesBatch(groups, groupedOutputs, 0, 3);
    EXPECT_FALSE(groupedSum.IsNull(0));
    EXPECT_EQ(groupedSum.GetValue(0), Decimal128(100));
    EXPECT_FALSE(groupedEmpty.GetValue(0));
    EXPECT_TRUE(groupedSum.IsNull(1));
    EXPECT_FALSE(groupedEmpty.GetValue(1));
    EXPECT_FALSE(groupedSum.IsNull(2));
    EXPECT_EQ(groupedSum.GetValue(2), Decimal128(0));
    EXPECT_TRUE(groupedEmpty.GetValue(2));

    // A normal partial value outside the result precision must be NULL, even
    // when no scale change is requested.
    auto precisionInput = DecimalTypes(Decimal128Type(11, 0));
    auto precisionOutput = DecimalTypes(Decimal128Type(11, 0));
    auto precisionPartial = factory.CreateAggregator(
        *precisionInput, *precisionOutput, channels, true, true, true);
    ASSERT_NE(precisionPartial, nullptr);
    BindPlans(precisionPartial, OMNI_AGGREGATION_TYPE_SUM,
        *precisionInput, *precisionOutput, true, true, true);
    auto precisionStateStorage = MakeState(precisionPartial);
    auto *precisionState = Decimal128To128SumState::CastState(
        precisionStateStorage.get());
    precisionState->value = Decimal128(100000000000);
    precisionState->overflow = 0;
    precisionState->valueState = AggValueState::NORMAL;
    Vector<Decimal128> precisionSum(1, OMNI_DECIMAL128);
    Vector<bool> precisionEmpty(1);
    std::vector<BaseVector *> precisionOutputs{&precisionSum, &precisionEmpty};
    precisionPartial->ExtractValues(
        precisionStateStorage.get(), precisionOutputs, 0);
    EXPECT_TRUE(precisionSum.IsNull(0));
    EXPECT_FALSE(precisionEmpty.GetValue(0));

    // The adjusted partial feeds the normal intermediate merge and final
    // extraction path without reintroducing the wrapped value.
    std::vector<int32_t> mergeChannels{0, 1};
    auto final = factory.CreateAggregator(
        *input, *output, mergeChannels, false, false, true);
    ASSERT_NE(final, nullptr);
    BindPlans(final, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, false, false, true);
    auto finalStateStorage = MakeState(final);
    auto mergeSums = std::make_unique<Vector<Decimal128>>(1, OMNI_DECIMAL128);
    mergeSums->SetValue(0, Decimal128(100));
    auto mergeEmpty = std::make_unique<Vector<bool>>(1);
    mergeEmpty->SetValue(0, false);
    auto *mergeBatch = new VectorBatch(1);
    mergeBatch->Append(mergeSums.release());
    mergeBatch->Append(mergeEmpty.release());
    final->ProcessGroup(finalStateStorage.get(), mergeBatch, 0, 1);
    Vector<Decimal128> finalResult(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> finalOutputs{&finalResult};
    final->ExtractValues(finalStateStorage.get(), finalOutputs, 0);
    EXPECT_FALSE(finalResult.IsNull(0));
    EXPECT_EQ(finalResult.GetValue(0), Decimal128(100));
}

TEST_F(OmniSubOpAggregateV3Test, CheckedAndStrictPoliciesRejectPreWriteFallback)
{
    auto input = LongTypes();
    auto output = LongTypes();
    SumSparkAggregatorFactory factory;
    std::vector<int32_t> channels{0};
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "checked");

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_OK);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *input, *output, true, false, false),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    auto checked = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    ASSERT_NE(checked, nullptr);
    BindPlans(checked, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false);
    auto checkedState = MakeState(checked);
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_INVALID_BATCH, OMNI_SUBOP_AGG_OK);
    auto checkedValues = MakeLongInput({1, 2});
    EXPECT_THROW(checked->ProcessGroup(checkedState.get(),
                     MakeBatch(checkedValues.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    EXPECT_EQ(*reinterpret_cast<int64_t *>(checkedState.get()), 0);
    EXPECT_EQ(*(checkedState.get() + 8), 0);
    ClearAggregateV3FaultStatusForTest();

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE, OMNI_SUBOP_AGG_OK);
    auto checkedValues2 = MakeLongInput({1, 2});
    EXPECT_THROW(checked->ProcessGroup(checkedState.get(),
                     MakeBatch(checkedValues2.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_INVALID_BATCH);
    Vector<int64_t> checkedResult(1);
    std::vector<BaseVector *> checkedOutputs{&checkedResult};
    EXPECT_THROW(checked->ExtractValues(checkedState.get(), checkedOutputs, 0),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.decimal_sum.overflow_policy", "strict_null");
    auto decimalInput = DecimalTypes(Decimal128Type(38, 0));
    auto decimalOutput = DecimalTypes(Decimal128Type(38, 0));
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_OK);
    EXPECT_THROW(TryCreateAggregateV3Plans(OMNI_AGGREGATION_TYPE_SUM,
                     *decimalInput, *decimalOutput, true, false, true),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    auto strict = factory.CreateAggregator(
        *decimalInput, *decimalOutput, channels, true, false, true);
    ASSERT_NE(strict, nullptr);
    BindPlans(strict, OMNI_AGGREGATION_TYPE_SUM,
        *decimalInput, *decimalOutput, true, false, true);
    auto strictState = MakeState(strict);
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_INVALID_BATCH, OMNI_SUBOP_AGG_OK);
    auto strictValues = MakeDecimal128Input({1, 2});
    EXPECT_THROW(strict->ProcessGroup(strictState.get(),
                     MakeBatch(strictValues.release(), 2), 0, 2),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_OK, OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
    Vector<Decimal128> strictResult(1, OMNI_DECIMAL128);
    std::vector<BaseVector *> strictOutputs{&strictResult};
    EXPECT_THROW(strict->ExtractValues(strictState.get(), strictOutputs, 0),
        omniruntime::exception::OmniException);
    ClearAggregateV3FaultStatusForTest();

    // Default wrap policy remains allowed to fall back to native SUM.
    ConfigUtil::SetConfigPropertyForTest(
        "omni_subop.sum_i64.overflow_policy", "wrap");
    auto wrapped = factory.CreateAggregator(
        *input, *output, channels, true, false, false);
    ASSERT_NE(wrapped, nullptr);
    BindPlans(wrapped, OMNI_AGGREGATION_TYPE_SUM,
        *input, *output, true, false);
    auto wrappedState = MakeState(wrapped);
    SetAggregateV3FaultStatusForTest(OMNI_SUBOP_AGG_OK,
        OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE, OMNI_SUBOP_AGG_OK);
    auto wrappedValues = MakeLongInput({1, 2});
    EXPECT_NO_THROW(wrapped->ProcessGroup(wrappedState.get(),
        MakeBatch(wrappedValues.release(), 2), 0, 2));
    Vector<int64_t> wrappedResult(1);
    std::vector<BaseVector *> wrappedOutputs{&wrappedResult};
    wrapped->ExtractValues(wrappedState.get(), wrappedOutputs, 0);
    EXPECT_EQ(wrappedResult.GetValue(0), 3);
    ClearAggregateV3FaultStatusForTest();
}
TEST_F(OmniSubOpAggregateV3Test, DecimalPhaseHandleMismatchDoesNotMutateState)
{
    auto input = DecimalTypes(Decimal128Type(28, 0));
    auto output = DecimalTypes(Decimal128Type(28, 0));
    std::vector<int32_t> channels{0, 1};
    auto rawPlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, true, false, true);
    auto mergePlans = TryCreateAggregateV3Plans(
        OMNI_AGGREGATION_TYPE_SUM, *input, *output, false, false, true);
    ASSERT_NE(rawPlans, nullptr);
    ASSERT_NE(mergePlans, nullptr);

    SumSparkAggregatorFactory factory;
    auto aggregator = factory.CreateAggregator(
        *input, *output, channels, true, false, true);
    ASSERT_NE(aggregator, nullptr);
    auto state = MakeState(aggregator);
    const size_t stateSize = static_cast<size_t>(aggregator->GetStateSize());
    std::vector<uint8_t> before(stateSize);
    std::memcpy(before.data(), state.get(), stateSize);
    std::unique_ptr<VectorBatch> batch(
        MakeBatch(MakeDecimal128Input({7}).release(), 1));
    BaseVector *vector = batch->Get(0);
    std::vector<AggregateState *> groups{state.get()};

    auto expectUnchanged = [&]() {
        EXPECT_EQ(std::memcmp(before.data(), state.get(), stateSize), 0);
    };

    // A merge handle must not execute through the raw entry.
    EXPECT_FALSE(TryProcessAggregateSingle(mergePlans, false, state.get(),
        vector, 0, 1, nullptr, nullptr, batch.get(), &channels));
    expectUnchanged();

    // A raw handle must not execute through the merge entry.
    EXPECT_FALSE(TryProcessAggregateSingle(rawPlans, true, state.get(),
        vector, 0, 1, nullptr, nullptr, batch.get(), &channels));
    expectUnchanged();

    // Both directions must also be guarded on the grouped entry.
    EXPECT_FALSE(TryProcessAggregateGrouped(mergePlans, false, groups,
        vector, 0, nullptr, 0, nullptr, batch.get(), &channels));
    expectUnchanged();
    EXPECT_FALSE(TryProcessAggregateGrouped(rawPlans, true, groups,
        vector, 0, nullptr, 0, nullptr, batch.get(), &channels));
    expectUnchanged();
}
#else

TEST(OmniSubOpAggregateV3Test, OffBuildHasNoV3Integration)
{
    SUCCEED();
}

#endif
