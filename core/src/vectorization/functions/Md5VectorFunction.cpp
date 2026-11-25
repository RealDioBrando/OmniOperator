/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * The ISA-L multi-buffer implementation moved to OmniSubOperator. The
 * OmniOperator ON wrapper is implemented in Md5SubOpFunction.cpp. OFF builds
 * register the existing scalar helper and do not compile an inline optimized
 * vector core here.
 */

#include "vectorization/functions/Md5VectorFunction.h"
