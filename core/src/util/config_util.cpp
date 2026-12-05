/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 * Description: Omni config util source file.
 */

#include <iostream>
#include <fstream>
#include <functional>
#include "config_util.h"
#include "util/omni_exception.h"

inline std::map<std::string, std::string> ConfigUtil::configMap;

namespace {
struct OmniSubOpV3Settings {
    bool aggregateEnabled = false;
    bool sumI64Enabled = false;
    bool countEnabled = false;
    bool minMaxI64Enabled = false;
    bool decimalSumEnabled = false;
    bool metricsEnabled = false;
    int32_t backendPolicy = 0;
    /* -2 unset, 0 wrap/wrap_track, 1 checked/strict_null, -1 invalid. */
    int32_t sumOverflowPolicy = -2;
    int32_t decimalOverflowPolicy = -2;
};

OmniSubOpV3Settings &OmniSubOpV3SettingsInstance()
{
    static OmniSubOpV3Settings settings;
    return settings;
}

bool IsOmniSubOpBooleanProperty(const std::string &key)
{
    return key == "omni_subop.aggregate.enabled" ||
        key == "omni_subop.sum_i64.enabled" ||
        key == "omni_subop.count.enabled" ||
        key == "omni_subop.min_max_i64.enabled" ||
        key == "omni_subop.decimal_sum.enabled" ||
        key == "omni_subop.metrics.enabled";
}

/*
 * OmniSubOp gates are fail-closed. Only the exact lowercase spellings
 * "true" and "false" are valid. In particular, malformed values must not be
 * converted to false because that could silently select the native path even
 * when checked SUM or strict-null decimal policy requires v3.
 */
void ParseOmniSubOpBooleanProperty(
    const std::string &key, const std::string &value, bool &parsed)
{
    if (value == "true") {
        parsed = true;
        return;
    }
    if (value == "false") {
        parsed = false;
        return;
    }
    throw omniruntime::exception::OmniException("OMNI_SUBOP_CONFIG_ERROR",
        "Invalid Boolean value '" + value + "' for " + key +
            "; expected lowercase 'true' or 'false'");
}

void ApplyOmniSubOpBooleanProperty(
    const std::string &key, const std::string &value)
{
    bool parsed = false;
    ParseOmniSubOpBooleanProperty(key, value, parsed);
    auto &settings = OmniSubOpV3SettingsInstance();
    if (key == "omni_subop.aggregate.enabled") {
        settings.aggregateEnabled = parsed;
    } else if (key == "omni_subop.sum_i64.enabled") {
        settings.sumI64Enabled = parsed;
    } else if (key == "omni_subop.count.enabled") {
        settings.countEnabled = parsed;
    } else if (key == "omni_subop.min_max_i64.enabled") {
        settings.minMaxI64Enabled = parsed;
    } else if (key == "omni_subop.decimal_sum.enabled") {
        settings.decimalSumEnabled = parsed;
    } else if (key == "omni_subop.metrics.enabled") {
        settings.metricsEnabled = parsed;
    }
}

void ApplyOmniSubOpPolicyProperty(const std::string &key, const std::string &value)
{
    auto &settings = OmniSubOpV3SettingsInstance();
    if (key == "omni_subop.sum_i64.overflow_policy") {
        if (value == "wrap") {
            settings.sumOverflowPolicy = 0;
        } else if (value == "checked") {
            settings.sumOverflowPolicy = 1;
        } else {
            settings.sumOverflowPolicy = -1;
        }
    } else if (key == "omni_subop.decimal_sum.overflow_policy") {
        if (value == "wrap_track") {
            settings.decimalOverflowPolicy = 0;
        } else if (value == "strict_null") {
            settings.decimalOverflowPolicy = 1;
        } else {
            settings.decimalOverflowPolicy = -1;
        }
    }
}
}

static void Trim(std::string &value)
{
    value.erase(0, value.find_first_not_of(' '));
    value.erase(value.find_last_not_of(' ') + 1);
}

static std::string GetOmniHome()
{
    auto omniHome = std::getenv("OMNI_HOME");
    if (omniHome != nullptr && omniHome[0] != '\0') {
        std::string confDir { omniHome };
        Trim(confDir);
        return confDir;
    } else {
        return "/opt";
    }
}

static std::string GetConfigFilePath()
{
    static std::string confFile = "/conf/omni.conf";
    auto omniConf = std::getenv("OMNI_CONF");
    if (omniConf != nullptr && omniConf[0] != '\0') {
        std::string confDir { omniConf };
        Trim(confDir);
        return confDir + confFile;
    }
    return GetOmniHome() + confFile;
}

static std::map<std::string, std::string> LoadConf()
{
    std::map<std::string, std::string> omniConfigMap;

    auto configFilePath = GetConfigFilePath();
    auto configFileRealPath = realpath(configFilePath.c_str(), nullptr);
    if (configFileRealPath == nullptr) {
        return omniConfigMap;
    }

    std::ifstream confInput(configFileRealPath);
    if (!confInput.is_open()) {
        free(configFileRealPath);
        return omniConfigMap;
    }

    std::string s;
    while (std::getline(confInput, s)) {
        Trim(s);
        if (s.empty() || s[0] == '#') {
            continue;
        }
        auto pos = s.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        auto key = s.substr(0, pos);
        auto value = s.substr(pos + 1);
        Trim(key);
        Trim(value);

        omniConfigMap[key] = value;
    }
    confInput.close();
    free(configFileRealPath);
    return omniConfigMap;
}

Properties ConfigUtil::CreateProperties()
{
    // first, load omni.conf
    configMap = LoadConf();

    // second, set properties
    static Properties tmpProperties;
    SetProperties(tmpProperties);

    return tmpProperties;
}

void ConfigUtil::SetProperties(Properties &tmpProperties)
{
    // set the property policy using omni.conf
    tmpProperties.SetPolicy(InitializePolicy());

    // set the property enableBatchExprEvaluate
    bool isEnableBatchExprEvaluate = false;
    GetProperty<bool>("enableBatchExprEvaluate", isEnableBatchExprEvaluate);
    tmpProperties.SetEnableBatchExprEvaluate(isEnableBatchExprEvaluate);

    const char *const booleanKeys[] = {
        "omni_subop.aggregate.enabled",
        "omni_subop.sum_i64.enabled",
        "omni_subop.count.enabled",
        "omni_subop.min_max_i64.enabled",
        "omni_subop.decimal_sum.enabled",
        "omni_subop.metrics.enabled"};
    for (const char *key : booleanKeys) {
        const auto iter = configMap.find(key);
        if (iter != configMap.end()) {
            ApplyOmniSubOpBooleanProperty(key, iter->second);
        }
    }
    std::string overflowPolicy;
    if (GetProperty<std::string &>(
            "omni_subop.sum_i64.overflow_policy", overflowPolicy)) {
        ApplyOmniSubOpPolicyProperty(
            "omni_subop.sum_i64.overflow_policy", overflowPolicy);
    }
    if (GetProperty<std::string &>(
            "omni_subop.decimal_sum.overflow_policy", overflowPolicy)) {
        ApplyOmniSubOpPolicyProperty(
            "omni_subop.decimal_sum.overflow_policy", overflowPolicy);
    }
    std::string backend;
    if (GetProperty<std::string &>("omni_subop.backend", backend)) {
        if (backend == "auto") {
            OmniSubOpV3SettingsInstance().backendPolicy = 0;
        } else if (backend == "scalar") {
            OmniSubOpV3SettingsInstance().backendPolicy = 1;
        } else if (backend == "sve") {
            OmniSubOpV3SettingsInstance().backendPolicy = 2;
        } else if (backend == "neon") {
            OmniSubOpV3SettingsInstance().backendPolicy = 3;
        } else if (backend == "avx2") {
            OmniSubOpV3SettingsInstance().backendPolicy = 4;
        } else if (backend == "avx512") {
            OmniSubOpV3SettingsInstance().backendPolicy = 5;
        } else {
            OmniSubOpV3SettingsInstance().backendPolicy = -1;
        }
    }

    // set the property hiveUdfPath
    std::string hiveUdfPropertyFilePath;
    auto ret = GetProperty<std::string &>("hiveUdfPropertyFilePath", hiveUdfPropertyFilePath);
    if (ret) {
        if (hiveUdfPropertyFilePath[0] == '.') {
            hiveUdfPropertyFilePath = GetOmniHome() + "/" + hiveUdfPropertyFilePath;
        }
        auto realPathRes = realpath(hiveUdfPropertyFilePath.c_str(), nullptr);
        if (realPathRes != nullptr) {
            tmpProperties.SetHiveUdfPropertyFilePath(realPathRes);
            free(realPathRes);
        }
    }
}

static void Convert(const std::string &value, bool &property)
{
    if (value == "true") {
        property = true;
    } else {
        property = false;
    }
}

static void Convert(const std::string &value, std::string &property)
{
    property = value;
}

template <typename T> bool ConfigUtil::GetProperty(const char *key, T &value)
{
    const auto &iter = configMap.find(key);
    if (iter == configMap.end()) {
        return false;
    }
    Convert(iter->second, value);
    return true;
}

bool ConfigUtil::IsEnableBatchExprEvaluate()
{
    return g_properties.IsEnableBatchExprEvaluate();
}

std::string &ConfigUtil::GetHiveUdfPropertyFilePath()
{
    return g_properties.GetHiveUdfPropertyFilePath();
}

void ConfigUtil::SetEnableBatchExprEvaluate(bool isEnable)
{
    g_properties.SetEnableBatchExprEvaluate(isEnable);
}

void ConfigUtil::SetRoundingRule(RoundingRule rule)
{
    g_properties.GetPolicy()->SetRoundingRule(rule);
}

void ConfigUtil::SetIsComplexTypeWithCodegen(IsComplexTypeWithCodegen isEnable)
{
    g_properties.GetPolicy()->SetIsComplexTypeWithCodegen(isEnable);
}

RoundingRule ConfigUtil::GetRoundingRule()
{
    return g_properties.GetPolicy()->GetRoundingRule();
}

void ConfigUtil::SetCheckReScaleRule(CheckReScaleRule rule)
{
    g_properties.GetPolicy()->SetCheckReScaleRule(rule);
}

CheckReScaleRule ConfigUtil::GetCheckReScaleRule()
{
    return g_properties.GetPolicy()->GetCheckReScaleRule();
}

IsComplexTypeWithCodegen ConfigUtil::GetIsComplexTypeWithCodegen()
{
    return g_properties.GetPolicy()->GetIsComplexTypeWithCodegen();
}

void ConfigUtil::SetEmptySearchStrReplaceRule(EmptySearchStrReplaceRule rule)
{
    g_properties.GetPolicy()->SetEmptySearchStrReplaceRule(rule);
}

EmptySearchStrReplaceRule ConfigUtil::GetEmptySearchStrReplaceRule()
{
    return g_properties.GetPolicy()->GetEmptySearchStrReplaceRule();
}

void ConfigUtil::SetCastDecimalToDoubleRule(CastDecimalToDoubleRule rule)
{
    g_properties.GetPolicy()->SetCastDecimalToDoubleRule(rule);
}

CastDecimalToDoubleRule ConfigUtil::GetCastDecimalToDoubleRule()
{
    return g_properties.GetPolicy()->GetCastDecimalToDoubleRule();
}

void ConfigUtil::SetNegativeStartIndexOutOfBoundsRule(NegativeStartIndexOutOfBoundsRule rule)
{
    g_properties.GetPolicy()->SetNegativeStartIndexOutOfBoundsRule(rule);
}

NegativeStartIndexOutOfBoundsRule ConfigUtil::GetNegativeStartIndexOutOfBoundsRule()
{
    return g_properties.GetPolicy()->GetNegativeStartIndexOutOfBoundsRule();
}

void ConfigUtil::SetZeroStartIndexSupportRule(ZeroStartIndexSupportRule rule)
{
    g_properties.GetPolicy()->SetZeroStartIndexSupportRule(rule);
}

ZeroStartIndexSupportRule ConfigUtil::GetZeroStartIndexSupportRule()
{
    return g_properties.GetPolicy()->GetZeroStartIndexSupportRule();
}

void ConfigUtil::SetSupportContainerVecRule(SupportContainerVecRule rule)
{
    g_properties.GetPolicy()->SetSupportContainerVecRule(rule);
}

SupportContainerVecRule ConfigUtil::GetSupportContainerVecRule()
{
    return g_properties.GetPolicy()->GetSupportContainerVecRule();
}

AggHashTableRule ConfigUtil::GetAggHashTableRule()
{
    return g_properties.GetPolicy()->GetAggHashTableRule();
}

void ConfigUtil::SetAggHashTableRule(AggHashTableRule rule)
{
    g_properties.GetPolicy()->SetAggHashTableRule(rule);
}

void ConfigUtil::SetStringToDateFormatRule(StringToDateFormatRule rule)
{
    g_properties.GetPolicy()->SetStringToDateFormatRule(rule);
}

StringToDateFormatRule ConfigUtil::GetStringToDateFormatRule()
{
    return g_properties.GetPolicy()->GetStringToDateFormatRule();
}

void ConfigUtil::SetSupportDecimalPrecisionImprovementRule(SupportDecimalPrecisionImprovementRule rule)
{
    g_properties.GetPolicy()->SetSupportDecimalPrecisionImprovementRule(rule);
}

SupportDecimalPrecisionImprovementRule ConfigUtil::GetSupportDecimalPrecisionImprovementRule()
{
    return g_properties.GetPolicy()->GetSupportDecimalPrecisionImprovementRule();
}

Policy *ConfigUtil::GetPolicy()
{
    return g_properties.GetPolicy();
}

bool ConfigUtil::IsOmniSubOpAggregateV3Enabled()
{
    return OmniSubOpV3SettingsInstance().aggregateEnabled;
}

bool ConfigUtil::IsOmniSubOpSumI64V3Enabled()
{
    return OmniSubOpV3SettingsInstance().sumI64Enabled;
}

bool ConfigUtil::IsOmniSubOpCountV3Enabled()
{
    return OmniSubOpV3SettingsInstance().countEnabled;
}

bool ConfigUtil::IsOmniSubOpMinMaxI64V3Enabled()
{
    return OmniSubOpV3SettingsInstance().minMaxI64Enabled;
}

bool ConfigUtil::IsOmniSubOpDecimalSumV3Enabled()
{
    return OmniSubOpV3SettingsInstance().decimalSumEnabled;
}

int32_t ConfigUtil::GetOmniSubOpV3BackendPolicy()
{
    return OmniSubOpV3SettingsInstance().backendPolicy;
}

bool ConfigUtil::IsOmniSubOpV3MetricsEnabled()
{
    return OmniSubOpV3SettingsInstance().metricsEnabled;
}

int32_t ConfigUtil::GetOmniSubOpSumOverflowPolicy()
{
    return OmniSubOpV3SettingsInstance().sumOverflowPolicy;
}

int32_t ConfigUtil::GetOmniSubOpDecimalOverflowPolicy()
{
    return OmniSubOpV3SettingsInstance().decimalOverflowPolicy;
}

void ConfigUtil::SetOmniSubOpAggregateV3Enabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().aggregateEnabled = enabled;
}

void ConfigUtil::SetOmniSubOpSumI64V3Enabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().sumI64Enabled = enabled;
}

void ConfigUtil::SetOmniSubOpCountV3Enabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().countEnabled = enabled;
}

void ConfigUtil::SetOmniSubOpMinMaxI64V3Enabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().minMaxI64Enabled = enabled;
}

void ConfigUtil::SetOmniSubOpDecimalSumV3Enabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().decimalSumEnabled = enabled;
}

void ConfigUtil::SetOmniSubOpV3BackendPolicy(int32_t backend)
{
    OmniSubOpV3SettingsInstance().backendPolicy = backend;
}

void ConfigUtil::SetOmniSubOpV3MetricsEnabled(bool enabled)
{
    OmniSubOpV3SettingsInstance().metricsEnabled = enabled;
}

void ConfigUtil::SetOmniSubOpSumCheckedPolicy(bool checked)
{
    OmniSubOpV3SettingsInstance().sumOverflowPolicy = checked ? 1 : 0;
}

void ConfigUtil::SetConfigPropertyForTest(
    const std::string &key, const std::string &value)
{
    if (IsOmniSubOpBooleanProperty(key)) {
        // Parse before mutating configMap so an invalid test input leaves the
        // effective configuration unchanged.
        ApplyOmniSubOpBooleanProperty(key, value);
    }
    configMap[key] = value;
    if (!IsOmniSubOpBooleanProperty(key)) {
        ApplyOmniSubOpPolicyProperty(key, value);
    }
}

void ConfigUtil::ResetOmniSubOpPolicyConfigForTest()
{
    auto &settings = OmniSubOpV3SettingsInstance();
    settings.sumOverflowPolicy = -2;
    settings.decimalOverflowPolicy = -2;
}

Policy *ConfigUtil::InitializePolicy()
{
    static Policy policy;
    std::map<const char *, std::function<void(Policy *, std::string) >> initFunctionMap = { { "RoundingRule",
        InitRoundingRule },
        { "CheckReScaleRule", InitCheckReScaleRule },
        { "IsComplexTypeWithCodegen", InitIsComplexTypeWithCodegen },
        { "EmptySearchStrReplaceRule", InitEmptySearchStrReplaceRule },
        { "CastDecimalToDoubleRule", InitCastDecimalToDoubleRule },
        { "NegativeStartIndexOutOfBoundsRule", InitNegativeStartIndexOutOfBoundsRule },
        { "ZeroStartIndexSupportRule", InitZeroStartIndexSupportRule},
        { "SupportContainerVecRule", InitSupportContainerVecRule },
        { "StringToDateFormatRule", InitStringToDateFormatRule },
        { "StringToDecimalRule", InitStringToDecimalRule },
        { "SupportDecimalPrecisionImprovementRule", InitSupportDecimalPrecisionImprovementRule },
        { "AggHashTableRule", InitAggHashTableRule }};
    std::string ruleValueStr;
    for (const auto &item : initFunctionMap) {
        const char *ruleKeyStr = item.first;
        if (GetProperty<std::string &>(ruleKeyStr, ruleValueStr)) {
            auto initFunc = item.second;
            initFunc(&policy, ruleValueStr);
        }
    }
    return &policy;
}

void ConfigUtil::InitRoundingRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "DOWN") {
        policy->SetRoundingRule(RoundingRule::DOWN);
    } else if (ruleValueStr == "HALF_UP") {
        policy->SetRoundingRule(RoundingRule::HALF_UP);
    }
}

void ConfigUtil::InitCheckReScaleRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "CHECK_RESCALE") {
        policy->SetCheckReScaleRule(CheckReScaleRule::CHECK_RESCALE);
    } else if (ruleValueStr == "NOT_CHECK_RESCALE") {
        policy->SetCheckReScaleRule(CheckReScaleRule::NOT_CHECK_RESCALE);
    }
}

void ConfigUtil::InitIsComplexTypeWithCodegen(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "TRUE") {
        policy->SetIsComplexTypeWithCodegen(IsComplexTypeWithCodegen::TRUE);
    } else if (ruleValueStr == "FALSE") {
        policy->SetIsComplexTypeWithCodegen(IsComplexTypeWithCodegen::FALSE);
    }
}

void ConfigUtil::InitEmptySearchStrReplaceRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "NOT_REPLACE") {
        policy->SetEmptySearchStrReplaceRule(EmptySearchStrReplaceRule::NOT_REPLACE);
    } else if (ruleValueStr == "REPLACE") {
        policy->SetEmptySearchStrReplaceRule(EmptySearchStrReplaceRule::REPLACE);
    }
}

void ConfigUtil::InitCastDecimalToDoubleRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "CONVERT_WITH_STRING") {
        policy->SetCastDecimalToDoubleRule(CastDecimalToDoubleRule::CONVERT_WITH_STRING);
    } else if (ruleValueStr == "CAST") {
        policy->SetCastDecimalToDoubleRule(CastDecimalToDoubleRule::CAST);
    }
}

void ConfigUtil::InitNegativeStartIndexOutOfBoundsRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "INTERCEPT_FROM_BEYOND") {
        policy->SetNegativeStartIndexOutOfBoundsRule(NegativeStartIndexOutOfBoundsRule::INTERCEPT_FROM_BEYOND);
    } else if (ruleValueStr == "EMPTY_STRING") {
        policy->SetNegativeStartIndexOutOfBoundsRule(NegativeStartIndexOutOfBoundsRule::EMPTY_STRING);
    }
}

void ConfigUtil::InitZeroStartIndexSupportRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "IS_SUPPORT") {
        policy->SetZeroStartIndexSupportRule(ZeroStartIndexSupportRule::IS_SUPPORT);
    } else if (ruleValueStr == "IS_NOT_SUPPORT") {
        policy->SetZeroStartIndexSupportRule(ZeroStartIndexSupportRule::IS_NOT_SUPPORT);
    }
}

void ConfigUtil::InitSupportContainerVecRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "NOT_SUPPORT") {
        policy->SetSupportContainerVecRule(SupportContainerVecRule::NOT_SUPPORT);
    } else if (ruleValueStr == "SUPPORT") {
        policy->SetSupportContainerVecRule(SupportContainerVecRule::SUPPORT);
    }
}

void ConfigUtil::InitStringToDateFormatRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "ALLOW_REDUCED_PRECISION") {
        policy->SetStringToDateFormatRule(StringToDateFormatRule::ALLOW_REDUCED_PRECISION);
    } else if (ruleValueStr == "NOT_ALLOW_REDUCED_PRECISION") {
        policy->SetStringToDateFormatRule(StringToDateFormatRule::NOT_ALLOW_REDUCED_PRECISION);
    }
}

void ConfigUtil::InitSupportDecimalPrecisionImprovementRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "IS_SUPPORT") {
        policy->SetSupportDecimalPrecisionImprovementRule(SupportDecimalPrecisionImprovementRule::IS_SUPPORT);
    } else if (ruleValueStr == "IS_NOT_SUPPORT") {
        policy->SetSupportDecimalPrecisionImprovementRule(SupportDecimalPrecisionImprovementRule::IS_NOT_SUPPORT);
    }
}

void ConfigUtil::InitAggHashTableRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "ARRAY") {
        policy->SetAggHashTableRule(AggHashTableRule::ARRAY);
    } else if (ruleValueStr == "NORMAL") {
        policy->SetAggHashTableRule(AggHashTableRule::NORMAL);
    }
}

void ConfigUtil::InitStringToDecimalRule(Policy *policy, const std::string &ruleValueStr)
{
    if (ruleValueStr == "OVERFLOW_AS_ROUND_UP") {
        policy->SetStringToDecimalRule(StringToDecimalRule::OVERFLOW_AS_ROUND_UP);
    } else if (ruleValueStr == "OVERFLOW_AS_NULL") {
        policy->SetStringToDecimalRule(StringToDecimalRule::OVERFLOW_AS_NULL);
    }
}
