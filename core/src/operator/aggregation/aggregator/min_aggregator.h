/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2024. All rights reserved.
 * Description: Min aggregate
 */
#ifndef OMNI_RUNTIME_MIN_AGGREGATOR_H
#define OMNI_RUNTIME_MIN_AGGREGATOR_H

#include <cstdint>
#include <cfloat>
#include <cstring>

#include "typed_aggregator.h"
#include "min_varchar_aggregator.h"
#ifdef OMNI_SUBOP_ENABLED
#include "omni_subop_aggregate_hook.h"
#endif

namespace omniruntime {
namespace op {
template <typename T> T GetMax()
{
    if constexpr (std::is_same_v<T, int8_t>) {
        return std::numeric_limits<int8_t>::max();
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return std::numeric_limits<int16_t>::max();
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return std::numeric_limits<int32_t>::max();
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return std::numeric_limits<int64_t>::max();
    } else if constexpr (std::is_same_v<T, float>) {
        return std::numeric_limits<float>::max();
    } else if constexpr (std::is_same_v<T, double>) {
        return std::numeric_limits<double>::max();
    } else if constexpr (std::is_same_v<T, int128_t>) {
        return std::numeric_limits<int128_t>::max();
    } else if constexpr (std::is_same_v<T, omniruntime::type::Decimal128>) {
        return Decimal128(type::DECIMAL128_MAX_VALUE);
    } else {
        throw OmniException("LogicalError", "Unsupoorted data type");
    }
}

template <typename IN, typename OUT>
SIMD_ALWAYS_INLINE void MinOp(OUT *res, AggValueState &flag, const IN &in, const int64_t notUsed)
{
    const OUT cur = static_cast<OUT>(in);
    *res = std::min(*res, cur);
    flag = AggValueState::NORMAL;
}

template <typename IN, typename OUT, bool addIf>
SIMD_ALWAYS_INLINE void MinConditionalOp(OUT *res, AggValueState &flag, const IN &in, const int64_t notUsed,
    const uint8_t &condition)
{
    if (condition == addIf) {
        const OUT cur = static_cast<OUT>(in);
        *res = std::min(*res, cur);
        flag = AggValueState::NORMAL;
    }
}

template <DataTypeId IN_ID, DataTypeId OUT_ID> class MinAggregator : public TypedAggregator {
    using InType = typename AggNativeAndVectorType<IN_ID>::type;
    using OutVector = typename AggNativeAndVectorType<OUT_ID>::vector;
    using OutType = typename AggNativeAndVectorType<OUT_ID>::type;
    // note: for some reason when g++ vectorizes min operation loop, it cannot correctly
    // evaluate min value for int16_t, so for that type intermediate result is promoted to int32
    // once we figure out how to resolve this issue in g++m we can set ResultType = InType
    using ResultType = std::conditional_t<IN_ID == OMNI_SHORT, int32_t, InType>;
    static constexpr bool kMixedStateSerdeSupported =
        IsMixedSerdeArithmeticType<IN_ID>() && IsMixedSerdeArithmeticType<OUT_ID>();

    // inner class for aggregate state, the member depends on ResultType of Aggregator
#pragma pack(push, 1)
    struct MinState : BaseState<ResultType> {
        static const MinAggregator<IN_ID, OUT_ID>::MinState *ConstCastState(const AggregateState *state)
        {
            return reinterpret_cast<const MinAggregator<IN_ID, OUT_ID>::MinState *>(state);
        }

        static MinAggregator<IN_ID, OUT_ID>::MinState *CastState(AggregateState *state)
        {
            return reinterpret_cast<MinAggregator<IN_ID, OUT_ID>::MinState *>(state);
        }

        template <typename TypeIn, typename TypeOut> static void UpdateState(AggregateState *state, const TypeIn &in)
        {
            auto *maxState = CastState(state);
            MinOp<TypeIn, TypeOut>(&(maxState->value), maxState->valueState, in, 1ULL);
        }

        template <typename TypeIn, typename TypeOut, bool addIf>
        static void UpdateStateWithCondition(AggregateState *state, const TypeIn &in, const uint8_t &condition)
        {
            if (condition == addIf) {
                UpdateState<TypeIn, TypeOut>(state, in);
            }
        }
    };
#pragma pack(pop)

public:
    ~MinAggregator() override = default;

    void ExtractValues(const AggregateState *state, std::vector<BaseVector *> &vectors, int32_t rowIndex) override;
    void ExtractValuesBatch(std::vector<AggregateState *> &groupStates, std::vector<BaseVector *> &vectors,
        int32_t rowOffset, int32_t rowCount) override;
    void ExtractValuesForSpill(std::vector<AggregateState *> &groupStates, std::vector<BaseVector *> &vectors) override;
    void InitState(AggregateState *state) override;
    void InitStates(std::vector<AggregateState *> &groupStates) override;
    std::vector<DataTypePtr> GetSpillType() override;

    size_t GetStateSize() override
    {
        return sizeof(MinState);
    }

    static void MergeMixedStateImpl(MinAggregator<IN_ID, OUT_ID> *, MinState *targetState,
        const MinState *sourceState)
    {
        if constexpr (kMixedStateSerdeSupported) {
            if (sourceState->IsOverFlowed()) {
                targetState->SetOverFlow();
            } else if (!sourceState->IsEmpty()) {
                MinOp<ResultType, ResultType>(&targetState->value, targetState->valueState, sourceState->value, 1LL);
            }
        } else {
            (void)targetState;
            (void)sourceState;
        }
    }

    const MixedStateSerdeOps *GetMixedStateSerdeOps() const override
    {
        if constexpr (kMixedStateSerdeSupported) {
            return RawMixedStateSerde<MinState, MinAggregator<IN_ID, OUT_ID>, &MinAggregator::MergeMixedStateImpl>::Ops();
        } else {
            return nullptr;
        }
    }

    static std::unique_ptr<Aggregator> Create(const DataTypes &inputTypes, const DataTypes &outputTypes,
        std::vector<int32_t> &channels, bool rawIn, bool partialOut, bool isOverflowAsNull)
    {
        if constexpr (IN_ID == OMNI_VARCHAR || IN_ID == OMNI_CHAR || IN_ID == OMNI_VARBINARY) {
            return MinVarcharAggregator<IN_ID, OUT_ID>::Create(inputTypes, outputTypes, channels, rawIn, partialOut,
                isOverflowAsNull);
        } else if constexpr (!(IN_ID == OMNI_BYTE || IN_ID == OMNI_SHORT || IN_ID == OMNI_INT || IN_ID == OMNI_LONG ||
            IN_ID == OMNI_DOUBLE || IN_ID == OMNI_FLOAT || IN_ID == OMNI_DECIMAL128 || IN_ID == OMNI_DECIMAL64 ||
            IN_ID == OMNI_BOOLEAN)) {
            LogError("Error in min aggregator: Unsupported input type %s", TypeUtil::TypeToStringLog(IN_ID).c_str());
            return nullptr;
        } else if constexpr (!(OUT_ID == OMNI_BYTE || OUT_ID == OMNI_SHORT || OUT_ID == OMNI_INT || OUT_ID == OMNI_LONG ||
            OUT_ID == OMNI_DOUBLE || OUT_ID == OMNI_FLOAT || OUT_ID == OMNI_DECIMAL128 || OUT_ID == OMNI_DECIMAL64 ||
            OUT_ID == OMNI_BOOLEAN)) {
            LogError("Error in min aggregator: Unsupported output type %s", TypeUtil::TypeToStringLog(OUT_ID).c_str());
            return nullptr;
        } else {
            if (!TypedAggregator::CheckTypes("min", inputTypes, outputTypes, IN_ID, OUT_ID)) {
                return nullptr;
            }

            return std::unique_ptr<MinAggregator<IN_ID, OUT_ID>>(new MinAggregator<IN_ID, OUT_ID>(inputTypes,
                outputTypes, channels, rawIn, partialOut, isOverflowAsNull));
        }
    }

    void ProcessGroupUnspill(std::vector<UnspillRowInfo> &unspillRows, int32_t rowCount, int32_t &vectorIndex) override;

    void ProcessAlignAggSchema(VectorBatch *result, BaseVector *originVector,
        const std::shared_ptr<NullsHelper> nullMap, const bool aggFilter) override;

protected:
    MinAggregator(const DataTypes &inputTypes, const DataTypes &outputTypes, std::vector<int32_t> &channels,
        const bool inputRaw, const bool outputPartial, const bool isOverflowAsNull);

#ifdef OMNI_SUBOP_ENABLED
    struct MinMaxHookContext {
        std::vector<AggregateState *> *rowStates;
        BaseVector *vector;
        int32_t rowOffset;
        const std::shared_ptr<NullsHelper> *nullMap;
        size_t stateOffset;
    };

    static int64_t MinMaxHookValueAt(void *rawContext, int32_t row)
    {
        if constexpr (IN_ID != OMNI_LONG || OUT_ID != OMNI_LONG) {
            return 0;
        } else {
            const auto *context = static_cast<const MinMaxHookContext *>(rawContext);
            const int32_t vectorRow = context->rowOffset + row;
            if (context->vector->GetEncoding() == vec::OMNI_ENCODING_CONST) {
                return static_cast<int64_t>(
                    static_cast<vec::ConstVector<InType> *>(context->vector)->GetConstValue());
            }
            if (context->vector->GetEncoding() == vec::OMNI_DICTIONARY) {
                auto *values = reinterpret_cast<InType *>(
                    GetValuesFromDict<IN_ID>(context->vector));
                auto *indices = GetIdsFromDict<IN_ID>(context->vector);
                return static_cast<int64_t>(values[indices[vectorRow]]);
            }
            auto *values = reinterpret_cast<InType *>(
                GetValuesFromVector<IN_ID>(context->vector));
            return static_cast<int64_t>(values[vectorRow]);
        }
    }

    static bool MinMaxHookNullAt(void *rawContext, int32_t row)
    {
        const auto *context = static_cast<const MinMaxHookContext *>(rawContext);
        return context->nullMap != nullptr && *context->nullMap != nullptr &&
            (**context->nullMap)[row] != 0;
    }

    static omni_subop_hook::MinMaxState MinMaxHookLoadStateAt(
        void *rawContext, int32_t row)
    {
        if constexpr (IN_ID != OMNI_LONG || OUT_ID != OMNI_LONG) {
            return {};
        } else {
            const auto *context = static_cast<const MinMaxHookContext *>(rawContext);
            const auto *state = MinState::CastState(
                (*context->rowStates)[static_cast<size_t>(row)] + context->stateOffset);
            return omni_subop_hook::MinMaxState{
                state->value, state->valueState != AggValueState::EMPTY_VALUE};
        }
    }

    static void MinMaxHookStoreStateAt(
        void *rawContext, int32_t row, omni_subop_hook::MinMaxState state)
    {
        if constexpr (IN_ID != OMNI_LONG || OUT_ID != OMNI_LONG) {
            return;
        } else {
            const auto *context = static_cast<const MinMaxHookContext *>(rawContext);
            auto *dest = MinState::CastState(
                (*context->rowStates)[static_cast<size_t>(row)] + context->stateOffset);
            dest->value = state.value;
            dest->valueState = state.initialized
                ? AggValueState::NORMAL : AggValueState::EMPTY_VALUE;
        }
    }

    bool TrySharedMinMaxRaw(std::vector<AggregateState *> &rowStates, BaseVector *vector,
        const int32_t rowOffset, const std::shared_ptr<NullsHelper> &nullMap)
    {
        if constexpr (IN_ID == OMNI_LONG && OUT_ID == OMNI_LONG) {
            for (auto *base : rowStates) {
                if (base == nullptr) {
                    throw omniruntime::exception::OmniException(
                        "OMNI_SUBOP_AGGREGATE_ERROR",
                        "OmniSubOperator int64 min/max received a null group state");
                }
                if (MinState::CastState(base + aggStateOffset)->valueState ==
                    AggValueState::OVERFLOWED) {
                    return false;
                }
            }
            MinMaxHookContext context{
                &rowStates, vector, rowOffset, &nullMap, aggStateOffset};
            const omni_subop_hook::MinMaxCallbacks callbacks{
                &context,
                &MinMaxHookValueAt,
                &MinMaxHookNullAt,
                &MinMaxHookLoadStateAt,
                &MinMaxHookStoreStateAt};
            return omni_subop_hook::MinMaxRawGrouped(
                rowStates, static_cast<uint32_t>(aggStateOffset), false, callbacks);
        }
        return false;
    }
#endif

    void ProcessSingleInternal(AggregateState *state, BaseVector *vector, const int32_t rowOffset,
        const int32_t rowCount, const std::shared_ptr<NullsHelper> nullMap) override;

    void ProcessGroupInternal(std::vector<AggregateState *> &rowStates, BaseVector *vector, const int32_t rowOffset,
                              const std::shared_ptr<NullsHelper> nullMap) override;

    template <typename T>
    void ProcessAlignAggSchemaInternal(VectorBatch *result, BaseVector *originVector,
        const std::shared_ptr<NullsHelper> nullMap);
};
}
}
#endif // OMNI_RUNTIME_MIN_AGGREGATOR_H
