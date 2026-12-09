/*
 * SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "dtype.h"
#include "py.h"

#include <cstdint>
#include <memory>


struct NativeLaunchSite;

struct NativeLaunchConfig {
    void* stream;
    int64_t grid[3];
    int64_t block[3];
    int64_t cluster[3];
    int64_t preferred_cluster[3];
    int32_t has_cluster;
    int32_t has_preferred_cluster;
    int32_t cooperative;
    int32_t programmatic_dependent_launch;
};

Result<NativeLaunchSite*> native_launch_site_create(
        PyObject* dispatcher,
        PyObject* const* pyargs,
        Py_ssize_t num_pyargs,
        PyObject* host_constant_args);
void native_launch_site_destroy(NativeLaunchSite* site);
int32_t native_launch_site_launch(
        NativeLaunchSite* site,
        const NativeLaunchConfig& config,
        void** argument_addresses);


// Kinds of constant values that are allowed as kernel arguments.
#define FOREACH_CONSTANT_KIND(X) \
    X(Bool) \
    X(Int) \
    X(Float) \
    X(None_) \
    X(String) \
    X(Enum) \
    X(NativeDType) \
    X(ForeignDType)

#define CONSTANT_KIND_ENTRY(name) name,

enum class ConstantKind : uint8_t {
    FOREACH_CONSTANT_KIND(CONSTANT_KIND_ENTRY)
};

std::optional<ConstantKind> classify_constant(PyObject* obj, bool kernel_arg);

bool is_torch_tensor_subtype(PyTypeObject* ty);

// `out_shape_and_strides` receives `ndim` dims followed by `ndim` strides (in elements)
Status read_torch_tensor_layout(PyObject* tensor, DType* out_dtype, uint32_t* out_ndim,
                                std::unique_ptr<int64_t[]>* out_shape_and_strides);

Status tile_kernel_init(PyObject* m);
