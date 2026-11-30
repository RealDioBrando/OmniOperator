/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Unit tests for CountColumn and CountAll aggregators.
 * Covers all supported input types: scalar, string, decimal, complex (array, map, row).
 */

#include <limits>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include "operator/aggregation/aggregator/count_column_aggregator.h"
#include "operator/aggregation/aggregator/count_all_aggregator.h"
#include "operator/aggregation/aggregator/aggregator_factory.h"
#include "operator/aggregation/aggregator/aggregator_util.h"
#include "operator/aggregation/aggregator/aggregator.h"
#include "vector/vector_helper.h"
#include "vector/array_vector.h"
#include "vector/map_vector.h"
#include "vector/row_vector.h"
#include "vector/large_string_container.h"
#include "type/data_type.h"
#include "type/decimal128.h"
#include "util/type_util.h"
#include "util/test_util.h"
#include "operator/execution_context.h"

namespace omniruntime {
    using namespace omniruntime::vec;
    using namespace omniruntime::op;
    using namespace omniruntime::type;
    using namespace TestUtil;

    static std::unique_ptr<AggregateState[]> NewAndInitState(Aggregator *agg, int32_t off = 0)
    {
        auto state = std::make_unique<AggregateState[]>(agg->GetStateSize());
        agg->SetStateOffset(off);
        agg->InitState(state.get());
        return state;
    }

    template <typename T>
    static T *ExtractValueFromState(AggregateState *state)
    {
        return reinterpret_cast<T *>(state);
    }

    // Build a column of given type with rowCount rows: first nonNullCount rows non-null, rest null.
    // Caller owns returned BaseVector (append to VectorBatch then FreeVecBatch).
    static BaseVector *BuildCountInputColumn(const DataTypePtr &aggType, int32_t rowCount, int32_t nonNullCount)
    {
        switch (aggType->GetId()) {
            case OMNI_NONE: {
                auto *col = new Vector<int64_t>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    col->SetNull(j);
                }
                return col;
            }
            case OMNI_BOOLEAN: {
                auto *col = new Vector<bool>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, true);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_BYTE: {
                auto *col = new Vector<int8_t>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_SHORT: {
                auto *col = new Vector<int16_t>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_INT:
            case OMNI_DATE32:
            case OMNI_TIME32: {
                auto *col = new Vector<int32_t>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_LONG:
            case OMNI_DATE64:
            case OMNI_TIME64:
            case OMNI_TIMESTAMP:
            case OMNI_DECIMAL64: {
                auto *col = new Vector<int64_t>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_FLOAT: {
                auto *col = new Vector<float>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1.0f);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_DOUBLE: {
                auto *col = new Vector<double>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1.0);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_DECIMAL128: {
                auto *col = new Vector<Decimal128>(rowCount);
                Decimal128 val(0, 1);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, val);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_CONTAINER: {
                // Container uses double for count context
                auto *col = new Vector<double>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        col->SetValue(j, 1.0);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            case OMNI_VARCHAR:
            case OMNI_CHAR:
            case OMNI_VARBINARY: {
                auto *col = new Vector<LargeStringContainer<std::string_view>>(rowCount);
                for (int32_t j = 0; j < rowCount; ++j) {
                    if (j < nonNullCount) {
                        std::string str = "x";
                        std::string_view sv(str.c_str(), str.size());
                        col->SetValue(j, sv);
                    } else {
                        col->SetNull(j);
                    }
                }
                return col;
            }
            default:
                return nullptr;
        }
    }

    // ---- CountColumnAggregatorFactory: create for each supported type ----

    TEST(CountColumnAggregatorTest, FactoryCreatesForAllSupportedTypes)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel = {0};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto testType = [&](const DataTypePtr &inputType) {
            auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(inputType).get(),
                *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
            ASSERT_NE(agg, nullptr) << "CountColumn factory failed for type " << inputType->GetId();
            agg->SetExecutionContext(executionContext.get());
            EXPECT_EQ(agg->GetStateSize(), sizeof(int64_t));
        };

        testType(NoneType());
        testType(BooleanType());
        testType(ByteType());
        testType(ShortType());
        testType(Date32Type());
        testType(Time32Type());
        testType(IntType());
        testType(LongType());
        testType(Date64Type());
        testType(Time64Type());
        testType(TimestampType());
        testType(FloatType());
        testType(DoubleType());
        testType(Decimal64Type(18, 2));
        testType(Decimal128Type(38, 0));
        testType(ContainerType());
        testType(VarcharType(10));
        testType(CharType(10));
        testType(VarBinaryType(10));
        testType(std::make_shared<ArrayType>(IntType()));
        testType(std::make_shared<MapType>(IntType(), IntType()));
        std::vector<DataTypePtr> fieldTypes = {IntType()};
        testType(std::make_shared<RowType>(fieldTypes, std::vector<std::string>{"f0"}));
    }

    // ---- CountColumn: ProcessGroup returns count of non-null rows ----

    TEST(CountColumnAggregatorTest, CountColumnLongNonNullAndNull)
    {
        const int32_t rowCount = 200;
        const int32_t nonNullCount = 200;
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel0 = {0};
        std::vector<int32_t> channelNull = {1};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto countCol = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel0, true, false, false);
        auto countNullCol = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channelNull, true, false, false);
        countCol->SetExecutionContext(executionContext.get());
        countNullCol->SetExecutionContext(executionContext.get());

        BaseVector *longCol = BuildCountInputColumn(LongType(), rowCount, nonNullCount);
        BaseVector *nullCol = BuildCountInputColumn(NoneType(), rowCount, 0);
        VectorBatch *vecBatch = new VectorBatch(rowCount);
        vecBatch->Append(longCol);
        vecBatch->Append(nullCol);

        auto state = NewAndInitState(countCol.get());
        countCol->ProcessGroup(state.get(), vecBatch, 0, rowCount);
        EXPECT_EQ(nonNullCount, *ExtractValueFromState<int64_t>(state.get()));

        state = NewAndInitState(countNullCol.get());
        countNullCol->ProcessGroup(state.get(), vecBatch, 0, rowCount);
        EXPECT_EQ(0, *ExtractValueFromState<int64_t>(state.get()));

        VectorHelper::FreeVecBatch(vecBatch);
    }

    TEST(CountColumnAggregatorTest, CountColumnMixedNullScalarTypes)
    {
        const int32_t rowCount = 10;
        const int32_t nonNullCount = 6;
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel = {0};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto testScalarType = [&](const DataTypePtr &inputType) {
            auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(inputType).get(),
                *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
            ASSERT_NE(agg, nullptr);
            agg->SetExecutionContext(executionContext.get());
            BaseVector *col = BuildCountInputColumn(inputType, rowCount, nonNullCount);
            if (col == nullptr) {
                return;
            }
            VectorBatch *batch = new VectorBatch(rowCount);
            batch->Append(col);
            auto state = NewAndInitState(agg.get());
            agg->ProcessGroup(state.get(), batch, 0, rowCount);
            EXPECT_EQ(nonNullCount, *ExtractValueFromState<int64_t>(state.get())) << "type id " << inputType->GetId();
            VectorHelper::FreeVecBatch(batch);
        };

        testScalarType(BooleanType());
        testScalarType(ByteType());
        testScalarType(ShortType());
        testScalarType(IntType());
        testScalarType(LongType());
        testScalarType(FloatType());
        testScalarType(DoubleType());
        testScalarType(Decimal64Type(18, 2));
        testScalarType(Decimal128Type(38, 0));
        testScalarType(VarcharType(10));
        testScalarType(CharType(10));
        testScalarType(VarBinaryType(10));
    }

    TEST(CountColumnAggregatorTest, CountColumnComplexTypeArray)
    {
        const int32_t rowCount = 5;
        const int32_t nonNullCount = 3;
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel = {0};
        auto arrayType = std::make_shared<ArrayType>(IntType());
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(arrayType).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto *elemVec = new Vector<int32_t>(nonNullCount);
        for (int32_t i = 0; i < nonNullCount; i++) {
            elemVec->SetValue(i, i + 1);
        }
        auto *arrayCol = new ArrayVector(rowCount, std::shared_ptr<BaseVector>(elemVec));
        arrayCol->SetOffset(0, 0);
        arrayCol->SetSize(0, 1);
        arrayCol->SetOffset(1, 1);
        arrayCol->SetSize(1, 1);
        arrayCol->SetOffset(2, 2);
        arrayCol->SetSize(2, 1);
        arrayCol->SetOffset(3, 3);
        arrayCol->SetSize(3, 0);
        arrayCol->SetOffset(4, 3);
        arrayCol->SetSize(4, 0);
        arrayCol->SetNull(3);
        arrayCol->SetNull(4);

        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(arrayCol);
        auto state = NewAndInitState(agg.get());
        agg->ProcessGroup(state.get(), batch, 0, rowCount);
        EXPECT_EQ(nonNullCount, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    TEST(CountColumnAggregatorTest, CountColumnComplexTypeMap)
    {
        const int32_t rowCount = 5;
        const int32_t nonNullCount = 3;
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel = {0};
        auto mapType = std::make_shared<MapType>(IntType(), IntType());
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(mapType).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto keyVec = std::make_shared<Vector<int32_t>>(nonNullCount);
        auto valVec = std::make_shared<Vector<int32_t>>(nonNullCount);
        for (int32_t i = 0; i < nonNullCount; i++) {
            keyVec->SetValue(i, i);
            valVec->SetValue(i, i + 10);
        }
        auto *mapCol = new MapVector(rowCount, keyVec, valVec);
        mapCol->SetOffset(0, 0);
        mapCol->SetSize(0, 1);
        mapCol->SetOffset(1, 1);
        mapCol->SetSize(1, 1);
        mapCol->SetOffset(2, 2);
        mapCol->SetSize(2, 1);
        mapCol->SetOffset(3, 3);
        mapCol->SetSize(3, 0);
        mapCol->SetOffset(4, 3);
        mapCol->SetSize(4, 0);
        mapCol->SetNull(3);
        mapCol->SetNull(4);

        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(mapCol);
        auto state = NewAndInitState(agg.get());
        agg->ProcessGroup(state.get(), batch, 0, rowCount);
        EXPECT_EQ(nonNullCount, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    TEST(CountColumnAggregatorTest, CountColumnComplexTypeRow)
    {
        const int32_t rowCount = 5;
        const int32_t nonNullCount = 3;
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channel = {0};
        std::vector<DataTypePtr> fieldTypes = {IntType()};
        auto rowType = std::make_shared<RowType>(fieldTypes, std::vector<std::string>{"f0"});
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(rowType).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto childVec = std::make_shared<Vector<int32_t>>(rowCount);
        for (int32_t i = 0; i < rowCount; i++) {
            childVec->SetValue(i, i + 1);
        }
        childVec->SetNull(3);
        childVec->SetNull(4);
        std::vector<std::shared_ptr<BaseVector>> children = {childVec};
        auto *rowCol = new RowVector(rowCount, children);
        rowCol->SetNull(3);
        rowCol->SetNull(4);

        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(rowCol);
        auto state = NewAndInitState(agg.get());
        agg->ProcessGroup(state.get(), batch, 0, rowCount);
        EXPECT_EQ(nonNullCount, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    // ---- CountAllAggregator: counts all rows (ignores column nulls) ----

    TEST(CountColumnAggregatorTest, CountAllCountsAllRows)
    {
        const int32_t rowCount = 200;
        CountAllAggregatorFactory factory;
        std::vector<int32_t> channel = {-1};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(NoneType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        BaseVector *anyCol = BuildCountInputColumn(LongType(), rowCount, rowCount);
        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(anyCol);
        auto state = NewAndInitState(agg.get());
        agg->ProcessGroup(state.get(), batch, 0, rowCount);
        EXPECT_EQ(rowCount, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    TEST(CountColumnAggregatorTest, CountAllCountsAllRowsEvenWhenColumnIsNull)
    {
        const int32_t rowCount = 200;
        CountAllAggregatorFactory factory;
        std::vector<int32_t> channel = {-1};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(*AggregatorUtil::WrapWithDataTypes(NoneType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channel, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        BaseVector *nullCol = BuildCountInputColumn(NoneType(), rowCount, 0);
        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(nullCol);
        auto state = NewAndInitState(agg.get());
        agg->ProcessGroup(state.get(), batch, 0, rowCount);
        EXPECT_EQ(rowCount, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    // ---- Exception: Create with wrong output type returns nullptr ----

    TEST(CountColumnAggregatorTest, CreateWithNonLongOutputReturnsNull)
    {
        DataTypes inputTypes(std::vector<DataTypePtr>{DoubleType()});
        DataTypes outputTypes(std::vector<DataTypePtr>{DoubleType()});
        std::vector<int32_t> channels = {0};
        bool rawIn = false, partialOut = false, isOverflowAsNull = false;

        auto countAgg = CountColumnAggregator<OMNI_DOUBLE, OMNI_DOUBLE>::Create(
            inputTypes, outputTypes, channels, rawIn, partialOut, isOverflowAsNull);
        EXPECT_EQ(countAgg, nullptr);

        auto countAllAgg = CountAllAggregator<OMNI_NONE, OMNI_DOUBLE>::Create(
            inputTypes, outputTypes, channels, rawIn, partialOut, isOverflowAsNull);
        EXPECT_EQ(countAllAgg, nullptr);
    }

    TEST(CountColumnAggregatorTest, PartialMergeExpectsLongInput)
    {
        DataTypes inputTypes(std::vector<DataTypePtr>{DoubleType()});
        DataTypes outputTypes(std::vector<DataTypePtr>{LongType()});
        std::vector<int32_t> channels = {0};
        bool rawIn = false, partialOut = false, isOverflowAsNull = false;

        auto countAgg = CountColumnAggregator<OMNI_DOUBLE, OMNI_LONG>::Create(
            inputTypes, outputTypes, channels, rawIn, partialOut, isOverflowAsNull);
        EXPECT_EQ(countAgg, nullptr);

        auto countAllAgg = CountAllAggregator<OMNI_DOUBLE, OMNI_LONG>::Create(
            inputTypes, outputTypes, channels, rawIn, partialOut, isOverflowAsNull);
        EXPECT_EQ(countAllAgg, nullptr);
    }

    // ---- Grouped shared-kernel compatibility ----

    TEST(CountColumnAggregatorTest, GroupedRawCountMatchesNativeSemantics)
    {
        const int32_t rowCount = 6;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto columnAgg = CountColumnAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(columnAgg, nullptr);
        columnAgg->SetExecutionContext(executionContext.get());

        auto columnState0 = NewAndInitState(columnAgg.get());
        auto columnState1 = NewAndInitState(columnAgg.get());
        std::vector<AggregateState *> columnStates = {
            columnState0.get(), columnState0.get(), columnState1.get(),
            columnState1.get(), columnState0.get(), columnState1.get()};

        auto *columnValues = new Vector<int64_t>(rowCount);
        for (int32_t row = 0; row < rowCount; ++row) {
            columnValues->SetValue(row, row + 1);
        }
        columnValues->SetNull(1);
        columnValues->SetNull(4);
        VectorBatch *columnBatch = new VectorBatch(rowCount);
        columnBatch->Append(columnValues);

        columnAgg->ProcessGroup(columnStates, columnBatch, 0);
        EXPECT_EQ(1, *ExtractValueFromState<int64_t>(columnState0.get()));
        EXPECT_EQ(3, *ExtractValueFromState<int64_t>(columnState1.get()));
        VectorHelper::FreeVecBatch(columnBatch);

        auto allAgg = CountAllAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(NoneType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(allAgg, nullptr);
        allAgg->SetExecutionContext(executionContext.get());

        auto allState0 = NewAndInitState(allAgg.get());
        auto allState1 = NewAndInitState(allAgg.get());
        std::vector<AggregateState *> allStates = {
            allState0.get(), allState0.get(), allState1.get(),
            allState1.get(), allState0.get(), allState1.get()};

        auto *anyValues = new Vector<int64_t>(rowCount);
        for (int32_t row = 0; row < rowCount; ++row) {
            anyValues->SetValue(row, row + 1);
        }
        anyValues->SetNull(1);
        anyValues->SetNull(4);
        VectorBatch *allBatch = new VectorBatch(rowCount);
        allBatch->Append(anyValues);

        allAgg->ProcessGroup(allStates, allBatch, 0);
        EXPECT_EQ(3, *ExtractValueFromState<int64_t>(allState0.get()));
        EXPECT_EQ(3, *ExtractValueFromState<int64_t>(allState1.get()));
        VectorHelper::FreeVecBatch(allBatch);
    }

    TEST(CountColumnAggregatorTest, GroupedPartialMergeAcrossEncodings)
    {
        const int32_t rowCount = 6;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto createPartialAgg = [&]() {
            return CountColumnAggregatorFactory().CreateAggregator(
                *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
                *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, false, false, false);
        };

        auto flatAgg = createPartialAgg();
        ASSERT_NE(flatAgg, nullptr);
        flatAgg->SetExecutionContext(executionContext.get());
        auto flatState0 = NewAndInitState(flatAgg.get());
        auto flatState1 = NewAndInitState(flatAgg.get());
        std::vector<AggregateState *> flatStates = {
            flatState0.get(), flatState0.get(), flatState1.get(),
            flatState1.get(), flatState0.get(), flatState1.get()};
        auto *flatValues = new Vector<int64_t>(rowCount);
        for (int32_t row = 0; row < rowCount; ++row) {
            flatValues->SetValue(row, row + 1);
        }
        flatValues->SetNull(2);
        flatValues->SetNull(5);
        VectorBatch *flatBatch = new VectorBatch(rowCount);
        flatBatch->Append(flatValues);
        flatAgg->ProcessGroup(flatStates, flatBatch, 0);
        EXPECT_EQ(8, *ExtractValueFromState<int64_t>(flatState0.get()));
        EXPECT_EQ(4, *ExtractValueFromState<int64_t>(flatState1.get()));
        VectorHelper::FreeVecBatch(flatBatch);

        auto constAgg = createPartialAgg();
        ASSERT_NE(constAgg, nullptr);
        constAgg->SetExecutionContext(executionContext.get());
        auto constState0 = NewAndInitState(constAgg.get());
        auto constState1 = NewAndInitState(constAgg.get());
        std::vector<AggregateState *> constStates = {
            constState0.get(), constState1.get(), constState0.get(), constState1.get()};
        VectorBatch *constBatch = new VectorBatch(4);
        constBatch->Append(new ConstVector<int64_t>(7L, OMNI_LONG, 4));
        constAgg->ProcessGroup(constStates, constBatch, 0);
        EXPECT_EQ(14, *ExtractValueFromState<int64_t>(constState0.get()));
        EXPECT_EQ(14, *ExtractValueFromState<int64_t>(constState1.get()));
        VectorHelper::FreeVecBatch(constBatch);

        auto dictAgg = createPartialAgg();
        ASSERT_NE(dictAgg, nullptr);
        dictAgg->SetExecutionContext(executionContext.get());
        auto dictState0 = NewAndInitState(dictAgg.get());
        auto dictState1 = NewAndInitState(dictAgg.get());
        std::vector<AggregateState *> dictStates = {
            dictState0.get(), dictState1.get(), dictState0.get(), dictState1.get()};
        auto *dictBase = new Vector<int64_t>(4);
        for (int32_t row = 0; row < 4; ++row) {
            dictBase->SetValue(row, row + 1);
        }
        int32_t ids[4] = {0, 1, 2, 3};
        VectorBatch *dictBatch = new VectorBatch(4);
        dictBatch->Append(CreateDictionary<OMNI_LONG>(dictBase, ids, 4));
        dictAgg->ProcessGroup(dictStates, dictBatch, 0);
        EXPECT_EQ(4, *ExtractValueFromState<int64_t>(dictState0.get()));
        EXPECT_EQ(6, *ExtractValueFromState<int64_t>(dictState1.get()));
        VectorHelper::FreeVecBatch(dictBatch);
    }
    TEST(CountColumnAggregatorTest, SingleGroupRawAndMergeAcrossEncodings)
    {
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();

        auto rawAgg = CountColumnAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(rawAgg, nullptr);
        rawAgg->SetExecutionContext(executionContext.get());

        auto constRawState = NewAndInitState(rawAgg.get());
        VectorBatch *constRawBatch = new VectorBatch(4);
        constRawBatch->Append(new ConstVector<int64_t>(7L, OMNI_LONG, 4));
        rawAgg->ProcessGroup(constRawState.get(), constRawBatch, 0, 4);
        EXPECT_EQ(4, *ExtractValueFromState<int64_t>(constRawState.get()));
        VectorHelper::FreeVecBatch(constRawBatch);

        auto dictRawState = NewAndInitState(rawAgg.get());
        auto *dictRawBase = new Vector<int64_t>(4);
        dictRawBase->SetValue(0, 1);
        dictRawBase->SetNull(1);
        dictRawBase->SetValue(2, 3);
        dictRawBase->SetValue(3, 4);
        int32_t ids[4] = {0, 1, 2, 3};
        VectorBatch *dictRawBatch = new VectorBatch(4);
        dictRawBatch->Append(CreateDictionary<OMNI_LONG>(dictRawBase, ids, 4));
        rawAgg->ProcessGroup(dictRawState.get(), dictRawBatch, 0, 4);
        EXPECT_EQ(3, *ExtractValueFromState<int64_t>(dictRawState.get()));
        VectorHelper::FreeVecBatch(dictRawBatch);

        auto mergeAgg = CountColumnAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, false, false, false);
        ASSERT_NE(mergeAgg, nullptr);
        mergeAgg->SetExecutionContext(executionContext.get());

        auto constMergeState = NewAndInitState(mergeAgg.get());
        VectorBatch *constMergeBatch = new VectorBatch(4);
        constMergeBatch->Append(new ConstVector<int64_t>(5L, OMNI_LONG, 4));
        mergeAgg->ProcessGroup(constMergeState.get(), constMergeBatch, 0, 4);
        EXPECT_EQ(20, *ExtractValueFromState<int64_t>(constMergeState.get()));
        VectorHelper::FreeVecBatch(constMergeBatch);

        auto dictMergeState = NewAndInitState(mergeAgg.get());
        auto *dictMergeBase = new Vector<int64_t>(4);
        for (int32_t row = 0; row < 4; ++row) {
            dictMergeBase->SetValue(row, row + 1);
        }
        VectorBatch *dictMergeBatch = new VectorBatch(4);
        dictMergeBatch->Append(CreateDictionary<OMNI_LONG>(dictMergeBase, ids, 4));
        mergeAgg->ProcessGroup(dictMergeState.get(), dictMergeBatch, 0, 4);
        EXPECT_EQ(10, *ExtractValueFromState<int64_t>(dictMergeState.get()));
        VectorHelper::FreeVecBatch(dictMergeBatch);
    }

    TEST(CountColumnAggregatorTest, CountAllSingleGroupHonorsFilterMask)
    {
        constexpr int32_t rowCount = 6;
        auto executionContext = std::make_unique<ExecutionContext>();
        std::vector<int32_t> channels = {-1};
        auto agg = CountAllAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(NoneType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto state = NewAndInitState(agg.get());
        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(BuildCountInputColumn(LongType(), rowCount, rowCount));
        auto *filter = new Vector<bool>(rowCount);
        for (int32_t row = 0; row < rowCount; ++row) {
            filter->SetValue(row, row % 2 == 0);
        }
        batch->Append(filter);

        agg->ProcessGroupFilter(state.get(), batch, 0, 1);
        EXPECT_EQ(3, *ExtractValueFromState<int64_t>(state.get()));
        VectorHelper::FreeVecBatch(batch);
    }

    TEST(CountColumnAggregatorTest, CountAllGroupedHonorsFilterMask)
    {
        constexpr int32_t rowCount = 6;
        auto executionContext = std::make_unique<ExecutionContext>();
        std::vector<int32_t> channels = {-1};
        auto agg = CountAllAggregatorFactory().CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(NoneType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto state0 = NewAndInitState(agg.get());
        auto state1 = NewAndInitState(agg.get());
        std::vector<AggregateState *> rowStates = {
            state0.get(), state1.get(), state0.get(), state1.get(), state0.get(), state1.get()};
        VectorBatch *batch = new VectorBatch(rowCount);
        batch->Append(BuildCountInputColumn(LongType(), rowCount, rowCount));
        auto *filter = new Vector<bool>(rowCount);
        const bool selected[rowCount] = {true, false, true, true, false, false};
        for (int32_t row = 0; row < rowCount; ++row) {
            filter->SetValue(row, selected[row]);
        }
        batch->Append(filter);

        agg->ProcessGroupFilter(rowStates, 0, batch, 1, 0);
        EXPECT_EQ(2, *ExtractValueFromState<int64_t>(state0.get()));
        EXPECT_EQ(1, *ExtractValueFromState<int64_t>(state1.get()));
        VectorHelper::FreeVecBatch(batch);
    }
    TEST(CountColumnAggregatorTest, SharedStateSpillRestoreAndFinalExtraction)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());
        agg->SetStateOffset(0);

        constexpr int32_t groupCount = 2;
        std::unique_ptr<AggregateState[]> groupStateBuffer =
            std::make_unique<AggregateState[]>(agg->GetStateSize() * groupCount);
        std::vector<AggregateState *> groupStates;
        for (int32_t group = 0; group < groupCount; ++group) {
            groupStates.push_back(groupStateBuffer.get() + group * agg->GetStateSize());
        }
        agg->InitStates(groupStates);

        VectorBatch *rawBatch = new VectorBatch(6);
        rawBatch->Append(BuildCountInputColumn(LongType(), 6, 6));
        std::vector<AggregateState *> rowStates = {
            groupStates[0], groupStates[1], groupStates[0],
            groupStates[1], groupStates[0], groupStates[0]};
        agg->ProcessGroup(rowStates, rawBatch, 0);
        EXPECT_EQ(4, *ExtractValueFromState<int64_t>(groupStates[0]));
        EXPECT_EQ(2, *ExtractValueFromState<int64_t>(groupStates[1]));

        auto *spillCounts = new Vector<int64_t>(groupCount);
        std::vector<BaseVector *> spillVectors = {spillCounts};
        agg->ExtractValuesForSpill(groupStates, spillVectors);
        EXPECT_EQ(4, spillCounts->GetValue(0));
        EXPECT_EQ(2, spillCounts->GetValue(1));

        std::unique_ptr<AggregateState[]> restoredStateBuffer =
            std::make_unique<AggregateState[]>(agg->GetStateSize() * groupCount);
        std::vector<AggregateState *> restoredStates;
        for (int32_t group = 0; group < groupCount; ++group) {
            restoredStates.push_back(restoredStateBuffer.get() + group * agg->GetStateSize());
        }
        agg->InitStates(restoredStates);
        *ExtractValueFromState<int64_t>(restoredStates[0]) = 10;
        *ExtractValueFromState<int64_t>(restoredStates[1]) = 20;

        VectorBatch *spillBatch = new VectorBatch(groupCount);
        spillBatch->Append(spillCounts);
        std::vector<UnspillRowInfo> unspillRows = {
            UnspillRowInfo{restoredStates[0], spillBatch, 0},
            UnspillRowInfo{restoredStates[1], spillBatch, 1}};
        int32_t vectorIndex = 0;
        agg->ProcessGroupUnspill(unspillRows, groupCount, vectorIndex);
        EXPECT_EQ(1, vectorIndex);
        EXPECT_EQ(14, *ExtractValueFromState<int64_t>(restoredStates[0]));
        EXPECT_EQ(22, *ExtractValueFromState<int64_t>(restoredStates[1]));

        auto *finalCounts = new Vector<int64_t>(groupCount);
        std::vector<BaseVector *> finalVectors = {finalCounts};
        agg->ExtractValuesBatch(restoredStates, finalVectors, 0, groupCount);
        EXPECT_EQ(14, finalCounts->GetValue(0));
        EXPECT_EQ(22, finalCounts->GetValue(1));
        delete finalCounts;

        VectorHelper::FreeVecBatch(spillBatch);
        VectorHelper::FreeVecBatch(rawBatch);
    }

    TEST(CountColumnAggregatorTest, SpillOverflowIsFatalAndLeavesState)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());
        agg->SetStateOffset(0);

        auto state = NewAndInitState(agg.get());
        *ExtractValueFromState<int64_t>(state.get()) = std::numeric_limits<int64_t>::max() - 1;
        VectorBatch *batch = new VectorBatch(1);
        auto *spillCount = new Vector<int64_t>(1);
        spillCount->SetValue(0, 2);
        batch->Append(spillCount);
        std::vector<UnspillRowInfo> rows = {
            UnspillRowInfo{state.get(), batch, 0}};
        int32_t vectorIndex = 0;
        EXPECT_THROW(
            agg->ProcessGroupUnspill(rows, 1, vectorIndex),
            omniruntime::exception::OmniException);
        EXPECT_EQ(
            *ExtractValueFromState<int64_t>(state.get()),
            std::numeric_limits<int64_t>::max() - 1);
        VectorHelper::FreeVecBatch(batch);
    }

    TEST(CountColumnAggregatorTest, MixedStateSerdePreservesSharedCount)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto sourceState = NewAndInitState(agg.get());
        auto targetState = NewAndInitState(agg.get());
        VectorBatch *batch = new VectorBatch(7);
        batch->Append(BuildCountInputColumn(LongType(), 7, 7));
        agg->ProcessGroup(sourceState.get(), batch, 0, 7);
        EXPECT_EQ(7, *ExtractValueFromState<int64_t>(sourceState.get()));
        *ExtractValueFromState<int64_t>(targetState.get()) = 5;

        const MixedStateSerdeOps *ops = agg->GetMixedStateSerdeOps();
        ASSERT_NE(ops, nullptr);
        std::vector<uint8_t> serialized(static_cast<size_t>(ops->size(sourceState.get())));
        uint8_t *serializedEnd = ops->serialize(sourceState.get(), serialized.data());
        EXPECT_EQ(serialized.data() + serialized.size(), serializedEnd);
        const uint8_t *mergedEnd = ops->merge(agg.get(), targetState.get(), serialized.data());
        EXPECT_EQ(serialized.data() + serialized.size(), mergedEnd);
        EXPECT_EQ(12, *ExtractValueFromState<int64_t>(targetState.get()));

        VectorHelper::FreeVecBatch(batch);
    }
#ifdef OMNI_SUBOP_ENABLED
    TEST(CountColumnAggregatorTest, SharedKernelFailuresDoNotFallBack)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto state = NewAndInitState(agg.get());
        auto *value = ExtractValueFromState<int64_t>(state.get());
        VectorBatch *batch = new VectorBatch(1);
        batch->Append(new ConstVector<int64_t>(1L, OMNI_LONG, 1));

        *value = -1;
        EXPECT_THROW(agg->ProcessGroup(state.get(), batch, 0, 1),
            omniruntime::exception::OmniException);
        EXPECT_EQ(-1, *value);

        *value = std::numeric_limits<int64_t>::max();
        EXPECT_THROW(agg->ProcessGroup(state.get(), batch, 0, 1),
            omniruntime::exception::OmniException);
        EXPECT_EQ(std::numeric_limits<int64_t>::max(), *value);

        VectorHelper::FreeVecBatch(batch);
    }
#endif
#ifdef OMNI_SUBOP_ENABLED
    TEST(CountColumnAggregatorTest, GroupedHookHonorsRowOffsetInNullMap)
    {
        CountColumnAggregatorFactory factory;
        std::vector<int32_t> channels = {0};
        auto executionContext = std::make_unique<ExecutionContext>();
        auto agg = factory.CreateAggregator(
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(),
            *AggregatorUtil::WrapWithDataTypes(LongType()).get(), channels, true, false, false);
        ASSERT_NE(agg, nullptr);
        agg->SetExecutionContext(executionContext.get());

        auto state = NewAndInitState(agg.get());
        std::vector<AggregateState *> rowStates(2, state.get());

        auto *column = new Vector<int64_t>(4);
        column->SetValue(0, 1);
        column->SetValue(1, 2);
        column->SetNull(2);
        column->SetValue(3, 4);
        auto *batch = new VectorBatch(4);
        batch->Append(column);

        // Only rows 1 and 2 are processed. NullsHelper has already been shifted
        // by rowOffset=1, so the hook must read nullAt(row), not nullAt(row + 1).
        agg->ProcessGroup(rowStates, batch, 1);
        EXPECT_EQ(1, *ExtractValueFromState<int64_t>(state.get()));

        VectorHelper::FreeVecBatch(batch);
    }
#endif

}
