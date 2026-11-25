/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: MD5(CONCAT_WS()) vector function and semantic fallback.
 */

#include "vectorization/functions/FusedMd5ConcatWsFunction.h"

#ifdef OMNI_SUBOP_ENABLED
#include "adapters/omniruntime/Md5ConcatWs.h"
#endif

#include <algorithm>
#include <memory>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "codegen/functions/md5.h"
#include "type/string_Impl.h"
#include "util/compiler_util.h"
#include "util/debug.h"
#include "vector/vector_helper.h"

namespace omniruntime::vectorization {
using namespace omniruntime::codegen;
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;

namespace {

using FusedOutput =
    Vector<LargeStringContainer<std::string_view>>;

ALWAYS_INLINE bool IsNullAt(BaseVector *vector, int32_t row)
{
    const int32_t index = vector->GetEncoding() == OMNI_ENCODING_CONST ? 0 : row;
    return vector->IsNull(index);
}

void MaterializeAndScalarMd5(
    const std::vector<BaseVector *> &inputs,
    int32_t rowSize,
    FusedOutput *output)
{
    int64_t outputBytes = 0;
    for (int32_t row = 0; row < rowSize; ++row) {
        if (IsNullAt(inputs[0], row)) {
            output->SetNull(row);
            continue;
        }

        const std::string_view separator =
            VectorHelper::GetStringValueFromVector(inputs[0], row);
        std::string materialized;
        bool hasValue = false;
        for (size_t arg = 1; arg < inputs.size(); ++arg) {
            if (IsNullAt(inputs[arg], row)) {
                continue;
            }
            if (hasValue) {
                materialized.append(separator);
            }
            materialized.append(
                VectorHelper::GetStringValueFromVector(inputs[arg], row));
            hasValue = true;
        }

        codegen::function::Md5Function scalar(
            materialized.data(), materialized.size());
        outputBytes += 32;
        if (outputBytes > std::numeric_limits<int32_t>::max()) {
            OMNI_THROW("FusedMd5ConcatWs function Error", "MD5 output exceeds string container capacity");
        }
        char digest[32];
        scalar.FinishHex(digest);
        output->SetValue(row, std::string_view(digest, sizeof(digest)));
        output->SetNotNull(row);
    }
}

} // namespace

void FusedMd5ConcatWsFunction::Apply(
    std::stack<BaseVector *> &args,
    const DataTypePtr &,
    BaseVector *&result,
    ExecutionContext *context) const
{
    if (numArgs_ == 0 || args.size() < numArgs_) {
        OMNI_THROW(
            "FusedMd5ConcatWs function Error",
            "FusedMd5ConcatWs requires a separator");
    }

    std::vector<std::unique_ptr<BaseVector>> ownedInputs;
    std::vector<BaseVector *> inputs;
    ownedInputs.reserve(numArgs_);
    inputs.reserve(numArgs_);
    for (size_t i = 0; i < numArgs_; ++i) {
        ownedInputs.emplace_back(args.top());
        args.pop();
    }
    for (auto it = ownedInputs.rbegin(); it != ownedInputs.rend(); ++it) {
        inputs.push_back(it->get());
    }

    const int32_t rowSize = context->GetResultRowSize();
    std::unique_ptr<BaseVector> output(
        VectorHelper::CreateStringVector(rowSize));
    auto *outputTyped = static_cast<
        Vector<LargeStringContainer<std::string_view>> *>(output.get());

#ifdef OMNI_SUBOP_ENABLED
    int32_t rc = OMNI_SUBOP_ERR_INTERNAL;
    try {
        rc = omni::subop::omniruntime::Md5ConcatWs(
            inputs, rowSize, outputTyped);
    } catch (...) {
        rc = OMNI_SUBOP_ERR_INTERNAL;
    }
    if (rc == OMNI_SUBOP_OK) {
        result = output.release();
        return;
    }

    // Adapter/core failures discard the candidate and restart from original
    // inputs. The fallback materializes only for this call.
    output.reset();
    LogWarn("OmniSubOperator md5_concat_ws_batch failed (rc=%d), fall back to unfused MD5", rc);
    output.reset(VectorHelper::CreateStringVector(rowSize));
    outputTyped = static_cast<
        Vector<LargeStringContainer<std::string_view>> *>(output.get());
#endif

    MaterializeAndScalarMd5(inputs, rowSize, outputTyped);
    result = output.release();
}

std::vector<std::shared_ptr<FunctionSignature>>
FusedMd5ConcatWsSignatures(const std::string &name)
{
    return {
        FunctionSignature::Variadic(
            name, OMNI_VARCHAR, OMNI_VARCHAR, 1)};
}

std::shared_ptr<VectorFunction> MakeFusedMd5ConcatWsFunction(
    const std::string &,
    const std::vector<DataTypeId> &inputArgs,
    const config::QueryConfig &)
{
    return std::make_shared<FusedMd5ConcatWsFunction>(
        inputArgs.size());
}

} // namespace omniruntime::vectorization
