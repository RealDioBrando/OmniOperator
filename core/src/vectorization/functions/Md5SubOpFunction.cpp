/*
 * OmniOperator MD5 wrapper backed by the OmniSubOperator C ABI.
 */

#include "vectorization/functions/Md5VectorFunction.h"

#ifdef OMNI_SUBOP_ENABLED

#include "adapters/omniruntime/Md5.h"

#include "codegen/functions/md5.h"
#include "type/string_Impl.h"
#include "util/debug.h"
#include "vector/vector_helper.h"

#include <memory>
#include <limits>
#include <stack>
#include <string_view>

namespace omniruntime::vectorization {
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;

namespace {

using Md5Output =
    Vector<LargeStringContainer<std::string_view>>;

void scalarMd5Fallback(
    BaseVector* input,
    int32_t numRows,
    Md5Output* output) {
    int64_t outputBytes = 0;
    for (int32_t row = 0; row < numRows; ++row) {
        const int32_t index =
            input->GetEncoding() == OMNI_ENCODING_CONST ? 0 : row;
        if (input->IsNull(index)) {
            output->SetNull(row);
            continue;
        }
        const auto value =
            VectorHelper::GetStringValueFromVector(input, row);
        outputBytes += 32;
        if (outputBytes > std::numeric_limits<int32_t>::max()) {
            OMNI_THROW("Md5 function Error", "MD5 output exceeds string container capacity");
        }
        codegen::function::Md5Function scalar(value.data(), value.size());
        char digest[32];
        scalar.FinishHex(digest);
        output->SetValue(row, std::string_view(digest, sizeof(digest)));
        output->SetNotNull(row);
    }
}

} // namespace

void Md5VectorFunction::Apply(
    std::stack<BaseVector*>& args,
    const DataTypePtr&,
    BaseVector*& result,
    ExecutionContext* context) const {
    if (args.empty()) {
        OMNI_THROW("Md5 function Error", "Md5 requires one argument");
    }

    // The wrapper owns the popped input immediately. The SubOp adapter only
    // borrows it, so both success and fallback release it exactly once.
    std::unique_ptr<BaseVector> input(args.top());
    args.pop();
    const int32_t numRows = context->GetResultRowSize();

    std::unique_ptr<BaseVector> output(
        VectorHelper::CreateStringVector(numRows));
    auto* outputTyped = static_cast<Md5Output*>(output.get());

    int32_t rc = OMNI_SUBOP_ERR_INTERNAL;
    try {
        rc = omni::subop::omniruntime::Md5(
            input.get(), numRows, outputTyped);
    } catch (...) {
        rc = OMNI_SUBOP_ERR_INTERNAL;
    }
    if (rc != OMNI_SUBOP_OK) {
        // A partially written container is discarded before scalar fallback.
        output.reset();
        LogWarn("OmniSubOperator md5_batch failed (rc=%d), fall back to scalar MD5", rc);
        output.reset(VectorHelper::CreateStringVector(numRows));
        outputTyped = static_cast<Md5Output*>(output.get());
        scalarMd5Fallback(input.get(), numRows, outputTyped);
    }

    result = output.release();
}

std::shared_ptr<VectorFunction> MakeMd5VectorFunction(
    const std::string&,
    const std::vector<DataTypeId>&,
    const config::QueryConfig&) {
    return std::make_shared<Md5VectorFunction>();
}

} // namespace omniruntime::vectorization

#endif // OMNI_SUBOP_ENABLED
