/*
 * Focused runtime smoke for the real Omni vector and wrapper path.
 *
 * This executable is only added when OMNI_BUILD_MD5_SUBOP_SMOKE=ON. It links
 * the normal vectorization library and uses real Omni vectors/ExecutionContext.
 */

#include "codegen/functions/md5.h"
#include "type/data_type.h"
#include "vector/unsafe_string_container.h"
#include "vector/vector_helper.h"
#include "vectorization/functions/FusedMd5ConcatWsFunction.h"
#include "vectorization/functions/Md5VectorFunction.h"
#include "vectorization/VectorFunction.h"
#include "adapters/omniruntime/Md5.h"
#include "adapters/omniruntime/Md5ConcatWs.h"

#ifndef OMNI_SUBOP_TEST_INJECTION
#error "Build this smoke with OMNI_BUILD_MD5_SUBOP_SMOKE=ON"
#endif

#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stack>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace omniruntime;
using namespace omniruntime::op;
using namespace omniruntime::type;
using namespace omniruntime::vec;
using namespace omniruntime::vectorization;

using VarcharVector =
    Vector<LargeStringContainer<std::string_view>>;

constexpr const char* kAbc =
    "900150983cd24fb0d6963f7d28e17f72";
constexpr const char* kACommaB =
    "b345e1dc09f20fdefdea469f09167892";
constexpr const char* kBCommaC =
    "74aefa13d6ab8e4bfbd241583749dfe8";
constexpr const char* kComma =
    "c0cb5f0fcf239ab3d9c1fcd31fff1efc";
constexpr const char* kCommaComma =
    "2a83c78593d5f21a22b739aaeaf17871";
constexpr const char* kEmpty =
    "d41d8cd98f00b204e9800998ecf8427e";
constexpr const char* kX128 =
    "d69cb61a6ee87200676eb0d4b90edbcb";

void clearInjection() {
    unsetenv("OMNI_SUBOP_TEST_INJECTION_MODE");
    unsetenv("OMNI_SUBOP_TEST_FORCE_MD5_FAILURE");
}

void setInjection(const char* mode) {
    setenv("OMNI_SUBOP_TEST_INJECTION_MODE", mode, 1);
}

class WarningCapture {
public:
    WarningCapture() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~WarningCapture() { Stop(); }
    void Stop() {
        if (previous_ != nullptr) {
            std::cout.rdbuf(previous_);
            previous_ = nullptr;
        }
    }
    bool Matches(bool failed) const {
        const std::string text = buffer_.str();
        const auto first = text.find("OmniSubOperator md5");
        if (!failed) {
            return first == std::string::npos;
        }
        return first != std::string::npos &&
            text.find("OmniSubOperator md5", first + 1) == std::string::npos &&
            text.find("rc=") != std::string::npos;
    }
private:
    std::ostringstream buffer_;
    std::streambuf* previous_;
};

bool expectAdapterPath(int32_t rows) {
    using namespace omni::subop::omniruntime;
    const auto& state = md5AdapterTestState;
    if (state.adapterCalls != 1) {
        std::cerr << "expected one real adapter call, got " << state.adapterCalls << '\n';
        return false;
    }
    if (md5TestModeIs("core_failure") || md5TestModeIs("adapter_exception")) {
        return state.lastStatus == OMNI_SUBOP_ERR_INTERNAL &&
            state.commitCalls == 0 && state.finishCalls == 0;
    }
    if (md5TestModeIs("commit_half_write")) {
        return state.lastStatus == OMNI_SUBOP_ERR_SINK_UNSUPPORTED &&
            state.commitCalls == 1 && state.rowsCommitted == 1 && state.finishCalls == 0;
    }
    if (md5TestModeIs("finish_failure")) {
        return state.lastStatus == OMNI_SUBOP_ERR_SINK_UNSUPPORTED &&
            state.commitCalls == 1 && state.rowsCommitted == rows && state.finishCalls == 1;
    }
    return state.lastStatus == OMNI_SUBOP_OK &&
        state.commitCalls == (rows == 0 ? 0 : 1) && state.finishCalls == 1;
}

VarcharVector* makeStringVector(
    const std::vector<std::string>& values,
    const std::vector<bool>& nulls = {}) {
    auto* raw = VectorHelper::CreateStringVector(
        static_cast<int32_t>(values.size()));
    auto* output = dynamic_cast<VarcharVector*>(raw);
    if (output == nullptr) {
        std::abort();
    }
    for (size_t row = 0; row < values.size(); ++row) {
        output->SetValue(
            static_cast<int32_t>(row),
            std::string_view(values[row]));
        if (!nulls.empty() && nulls[row]) {
            output->SetNull(static_cast<int32_t>(row));
        } else {
            output->SetNotNull(static_cast<int32_t>(row));
        }
    }
    return output;
}

BaseVector* makeStringDictionary(
    const std::vector<std::string>& dictionaryValues,
    const std::vector<bool>& dictionaryNulls,
    const std::vector<int32_t>& ids) {
    std::unique_ptr<VarcharVector> dictionary(
        makeStringVector(dictionaryValues, dictionaryNulls));
    return VectorHelper::CreateStringDictionary(
        ids.data(),
        static_cast<int32_t>(ids.size()),
        dictionary.get());
}

bool expectValue(
    VarcharVector* vector,
    int32_t row,
    const std::string& expected) {
    return vector != nullptr && !vector->IsNull(row) &&
        std::string(vector->GetValue(row)) == expected;
}

bool runOrdinary(
    BaseVector* input,
    int32_t rows,
    const std::vector<std::string>& expected,
    const std::vector<bool>& nulls) {
    omni::subop::omniruntime::md5AdapterTestState = {};
    std::stack<BaseVector*> args;
    args.push(input);

    ExecutionContext context;
    context.SetResultRowSize(rows);
    Md5VectorFunction function;
    BaseVector* result = nullptr;
    WarningCapture log;
    function.Apply(
        args,
        std::make_shared<DataType>(OMNI_VARCHAR),
        result,
        &context);
    log.Stop();
    auto* output = dynamic_cast<VarcharVector*>(result);
    bool ok = output != nullptr && output->GetSize() == rows && expectAdapterPath(rows) &&
        log.Matches(omni::subop::omniruntime::md5AdapterTestState.lastStatus != OMNI_SUBOP_OK);
    for (int32_t row = 0; ok && row < rows; ++row) {
        if (!nulls.empty() && nulls[row]) {
            if (!output->IsNull(row)) {
                std::cerr << "fused row " << row
                          << " expected NULL but got "
                          << std::string(output->GetValue(row)) << '\n';
                ok = false;
            }
        } else {
            if (!expectValue(output, row, expected[row])) {
                std::cerr << "fused row " << row
                          << " expected " << expected[row]
                          << " but got "
                          << (output->IsNull(row)
                                  ? "NULL"
                                  : std::string(output->GetValue(row)))
                          << '\n';
                ok = false;
            }
        }
    }
    delete result;
    return ok;
}

bool runOrdinaryFlat() {
    const std::vector<std::string> values{
        "abc",
        std::string(128, 'x'),
        "",
        "unused"};
    const std::vector<bool> nulls{false, false, false, true};
    return runOrdinary(
        makeStringVector(values, nulls),
        4,
        {kAbc, kX128, kEmpty, ""},
        nulls);
}

bool runOrdinaryDictionary() {
    const std::vector<std::string> values{
        "abc",
        "",
        std::string(128, 'x'),
        "unused"};
    const std::vector<bool> nulls{false, true, false, true};
    return runOrdinary(
        makeStringDictionary(
            values, nulls, {0, 1, 2, 1}),
        4,
        {kAbc, "", kX128, ""},
        {false, true, false, true});
}

bool runOrdinaryConst(bool nullValue) {
    constexpr int32_t rows = 3;
    auto* input = new ConstVector<std::string_view>(
        std::string_view("abc"), OMNI_VARCHAR, rows);
    if (nullValue) {
        input->SetNull(0);
    }
    return runOrdinary(
        input,
        rows,
        {kAbc, kAbc, kAbc},
        {nullValue, nullValue, nullValue});
}

bool runOrdinaryInjection(const char* mode) {
    setInjection(mode);
    const bool ok = runOrdinary(
        makeStringVector({"abc", std::string(128, 'x'), ""}),
        3,
        {kAbc, kX128, kEmpty},
        {});
    clearInjection();
    return ok && runOrdinary(
        makeStringVector({"abc", std::string(128, 'x'), ""}),
        3, {kAbc, kX128, kEmpty}, {});
}

bool runFused(
    std::stack<BaseVector*> args,
    int32_t rows,
    const std::vector<std::string>& expected,
    const std::vector<bool>& nulls) {
    omni::subop::omniruntime::md5AdapterTestState = {};
    ExecutionContext context;
    context.SetResultRowSize(rows);
    FusedMd5ConcatWsFunction function(
        static_cast<int32_t>(args.size()));
    BaseVector* result = nullptr;
    WarningCapture log;
    function.Apply(
        args,
        std::make_shared<DataType>(OMNI_VARCHAR),
        result,
        &context);
    log.Stop();
    auto* output = dynamic_cast<VarcharVector*>(result);
    bool ok = output != nullptr && output->GetSize() == rows && expectAdapterPath(rows) &&
        log.Matches(omni::subop::omniruntime::md5AdapterTestState.lastStatus != OMNI_SUBOP_OK);
    for (int32_t row = 0; ok && row < rows; ++row) {
        if (!nulls.empty() && nulls[row]) {
            if (!output->IsNull(row)) {
                std::cerr << "fused row " << row
                          << " expected NULL but got "
                          << std::string(output->GetValue(row)) << '\n';
                ok = false;
            }
        } else {
            if (!expectValue(output, row, expected[row])) {
                std::cerr << "fused row " << row
                          << " expected " << expected[row]
                          << " but got "
                          << (output->IsNull(row)
                                  ? "NULL"
                                  : std::string(output->GetValue(row)))
                          << '\n';
                ok = false;
            }
        }
    }
    delete result;
    return ok;
}

bool runFusedFlat() {
    constexpr int32_t rows = 4;
    std::stack<BaseVector*> args;
    args.push(makeStringVector(
        {",", ",", ",", ","},
        {false, false, false, true}));
    args.push(makeStringVector(
        {"a", "unused", "", "unused"},
        {false, true, false, true}));
    args.push(makeStringVector(
        {"b", "unused", "", "unused"},
        {false, true, false, true}));
    return runFused(
        std::move(args),
        rows,
        {kACommaB, kEmpty, kComma, ""},
        {false, false, false, true});
}

bool runFusedConstAndDictionary() {
    constexpr int32_t rows = 4;
    std::stack<BaseVector*> args;
    args.push(new ConstVector<std::string_view>(
        std::string_view(","), OMNI_VARCHAR, rows));
    args.push(makeStringDictionary(
        {"a", "b", ",", "unused"},
        {false, false, false, true},
        {0, 1, 2, 0}));
    args.push(makeStringVector({"b", "c", "", "b"}));
    return runFused(
        std::move(args),
        rows,
        {kACommaB, kBCommaC, kCommaComma, kACommaB},
        {});
}

bool runFusedInjection(const char* mode) {
    setInjection(mode);
    constexpr int32_t rows = 2;
    std::stack<BaseVector*> args;
    args.push(makeStringVector({",", ","}));
    args.push(makeStringVector({"a", "a"}));
    args.push(makeStringVector({"b", "b"}));
    const bool ok = runFused(
        std::move(args),
        rows,
        {kACommaB, kACommaB},
        {});
    clearInjection();
    std::stack<BaseVector*> nextArgs;
    nextArgs.push(makeStringVector({",", ","}));
    nextArgs.push(makeStringVector({"a", "a"}));
    nextArgs.push(makeStringVector({"b", "b"}));
    return ok && runFused(std::move(nextArgs), rows, {kACommaB, kACommaB}, {});
}

bool runDirectAdapterAndOffsets() {
    using namespace omni::subop::omniruntime;
    std::unique_ptr<VarcharVector> input(
        makeStringVector({"abc", "ignored", ""}, {false, true, false}));
    std::unique_ptr<VarcharVector> output(makeStringVector({"", "", "", ""}));
    if (Md5(input.get(), 3, output.get()) != OMNI_SUBOP_OK) {
        return false;
    }
    auto container = unsafe::UnsafeStringVector::GetContainer(output.get());
    const auto* offsets = unsafe::UnsafeStringContainer::GetOffsets(container.get());
    if (offsets[0] != 0 || offsets[1] != 32 || offsets[2] != 32 || offsets[3] != 64 ||
        !expectValue(output.get(), 0, kAbc) || !output->IsNull(1) ||
        !expectValue(output.get(), 2, kEmpty)) {
        return false;
    }
    output->SetValue(3, "tail");
    if (!expectValue(output.get(), 0, kAbc) || !expectValue(output.get(), 2, kEmpty) ||
        !expectValue(output.get(), 3, "tail")) {
        return false;
    }

    std::unique_ptr<VarcharVector> separator(
        makeStringVector({",", ",", ","}, {false, true, false}));
    std::unique_ptr<VarcharVector> left(makeStringVector({"a", "a", ""}));
    std::unique_ptr<VarcharVector> right(makeStringVector({"b", "b", ""}));
    std::unique_ptr<VarcharVector> fused(makeStringVector({"", "", ""}));
    if (Md5ConcatWs({separator.get(), left.get(), right.get()}, 3, fused.get()) != OMNI_SUBOP_OK ||
        !expectValue(fused.get(), 0, kACommaB) || !fused->IsNull(1) ||
        !expectValue(fused.get(), 2, kComma)) {
        return false;
    }
    std::unique_ptr<VarcharVector> allNull(
        makeStringVector({"", "", ""}, {true, true, true}));
    std::unique_ptr<VarcharVector> tooSmall(makeStringVector({"", ""}));
    return Md5(allNull.get(), 3, tooSmall.get()) == OMNI_SUBOP_ERR_INVALID_ARG;
}

bool runZeroRows() {
    const bool ordinaryOk = runOrdinary(
        makeStringVector({}),
        0,
        {},
        {});
    std::stack<BaseVector*> args;
    args.push(makeStringVector({}));
    args.push(makeStringVector({}));
    const bool fusedOk = runFused(
        std::move(args),
        0,
        {},
        {});
    return ordinaryOk && fusedOk;
}

bool runContainerAndCapacityGuards() {
    std::unique_ptr<VarcharVector> vector(
        dynamic_cast<VarcharVector*>(
            VectorHelper::CreateStringVector(2)));
    if (vector == nullptr) {
        return false;
    }
    auto container =
        omniruntime::vec::unsafe::UnsafeStringVector::GetContainer(
            vector.get());
    if (container == nullptr) {
        return false;
    }

    vector->SetValue(0, "first");
    vector->SetNotNull(0);
    container->SetLastOffsetPosition(0);
    vector->SetValue(1, "second");
    vector->SetNotNull(1);
    const bool tailOk =
        std::string(vector->GetValue(0)) == "first" &&
        std::string(vector->GetValue(1)) == "second";

    vector->ResetForReuse();
    vector->SetValue(0, "third");
    vector->SetNotNull(0);
    vector->SetNull(1);
    const bool reuseOk =
        std::string(vector->GetValue(0)) == "third" &&
        vector->IsNull(1);

    int32_t overflowOffsets[2] = {
        std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::max()};
    omni::subop::omniruntime::Md5SinkContext overflowContext{
        vector.get(), container.get(), overflowOffsets, 0, 1};
    const bool overflowRejected =
        omni::subop::omniruntime::reserveMd5Hex(
            &overflowContext, 1) == nullptr;

    int32_t rowOffsets[2] = {0, 0};
    omni::subop::omniruntime::Md5SinkContext rowContext{
        vector.get(), container.get(), rowOffsets, 0, 3};
    const bool rowRejected =
        omni::subop::omniruntime::reserveMd5Hex(
            &rowContext, 1) == nullptr;
    return tailOk && reuseOk && overflowRejected && rowRejected;
}

} // namespace

int main() {
    const std::vector<const char*> failureModes{
        "core_failure",
        "commit_half_write",
        "finish_failure",
        "adapter_exception"};

    bool ok = true;
    clearInjection();
    const auto check = [&ok](const char* name, bool result) {
        std::cout << (result ? "PASS " : "FAIL ") << name << '\n';
        ok = result && ok;
    };

    check("ordinary_flat", runOrdinaryFlat());
    check("direct_adapter_offsets_and_capacity", runDirectAdapterAndOffsets());
    check("ordinary_dictionary", runOrdinaryDictionary());
    check("ordinary_const", runOrdinaryConst(false));
    check("ordinary_const_null", runOrdinaryConst(true));
    check("fused_flat", runFusedFlat());
    check(
        "fused_const_dictionary",
        runFusedConstAndDictionary());
    check("zero_rows", runZeroRows());
    check(
        "container_and_capacity_guards",
        runContainerAndCapacityGuards());

    for (const char* mode : failureModes) {
        check(
            (std::string("ordinary_") + mode).c_str(),
            runOrdinaryInjection(mode));
        check(
            (std::string("fused_") + mode).c_str(),
            runFusedInjection(mode));
    }

    if (!ok) {
        std::cerr << "MD5 SubOp runtime smoke failed\n";
        return 1;
    }
    std::cout << "MD5 SubOp runtime smoke passed: "
              << "Flat/Dictionary/Const, zero rows, sink guards, "
              << "and four failure modes\n";
    return 0;
}
