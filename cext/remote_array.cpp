// SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "remote_array.h"

#include "tile_kernel.h"
#include "value.h"


static PyObject* g_rendezvous_pyunicode;
static PyObject* g_multicast_ptr_pyunicode;
static PyObject* g_storage_offset_pyunicode;
static PyObject* g_element_size_pyunicode;
static PyObject* g_untyped_storage_pyunicode;

static bool is_multicast_array_dtype(DType dtype) {
    for (DType d : {k_int32, k_uint32, k_int64, k_uint64, k_float32, k_float64})
        if (dtype == d) return true;
    return false;
}

static Result<size_t> call_size_method(PyObject* obj, PyObject* name) {
    PyPtr ret = steal(PyObject_CallMethodNoArgs(obj, name));
    if (!ret) return ErrorRaised;
    size_t value = pylong_as<size_t>(ret);
    if (PyErr_Occurred()) return ErrorRaised;
    return value;
}

static PyObject* multicast_array_from_torch_symmetric_memory(PyObject*, PyObject* args) {
    PyObject* tensor;
    PyObject* group;
    if (!PyArg_ParseTuple(args, "OO:_multicast_array_from_torch_symmetric_memory",
                &tensor, &group))
        return nullptr;
    if (!is_torch_tensor_subtype(Py_TYPE(tensor))) {
        raise(PyExc_TypeError, "tensor must be a torch.Tensor, got ", Py_TYPE(tensor)->tp_name);
        return nullptr;
    }
    if (!PyUnicode_Check(group)) {
        raise(PyExc_TypeError, "group must be a str, got ", Py_TYPE(group)->tp_name);
        return nullptr;
    }
    DType dtype;
    uint32_t ndim;
    std::unique_ptr<int64_t[]> shape_and_strides;
    if (!read_torch_tensor_layout(tensor, &dtype, &ndim, &shape_and_strides)) return nullptr;
    if (!is_multicast_array_dtype(dtype)) {
        raise(PyExc_TypeError, "Unsupported multicast array dtype ", dtype);
        return nullptr;
    }

    static LazyImporter symm_mem_importer;
    PyObject* symm_mem = symm_mem_importer.get("torch.distributed._symmetric_memory");
    if (!symm_mem) return nullptr;
    // A cached lookup for an already rendezvoused tensor; the first rendezvous is collective.
    PyPtr handle = steal(PyObject_CallMethodObjArgs(symm_mem, g_rendezvous_pyunicode,
                                                     tensor, group, nullptr));
    if (!handle) return nullptr;
    if (handle.get() == Py_None) {
        raise(PyExc_ValueError,
              "tensor must be allocated with torch.distributed._symmetric_memory.empty()");
        return nullptr;
    }

    PyPtr py_multicast_ptr = getattr(handle, g_multicast_ptr_pyunicode);
    if (!py_multicast_ptr) return nullptr;
    uintptr_t multicast_ptr = pylong_as<uintptr_t>(py_multicast_ptr);
    if (PyErr_Occurred()) return nullptr;
    if (!multicast_ptr) {
        raise(PyExc_ValueError, "tensor's symmetric memory has no multicast object");
        return nullptr;
    }
    // multicast_ptr maps the start of the tensor's storage.
    Result<size_t> storage_offset = call_size_method(tensor, g_storage_offset_pyunicode);
    if (!storage_offset.is_ok()) return nullptr;
    Result<size_t> element_size = call_size_method(tensor, g_element_size_pyunicode);
    if (!element_size.is_ok()) return nullptr;
    if (*element_size * 8 != basic_dtype_bitwidth(dtype)) {
        raise(PyExc_ValueError, "tensor's element size (", *element_size,
              " bytes) does not match dtype ", dtype);
        return nullptr;
    }
    PyPtr storage = steal(PyObject_CallMethodNoArgs(tensor, g_untyped_storage_pyunicode));
    if (!storage) return nullptr;
    void* base_pointer = reinterpret_cast<void*>(
            multicast_ptr + *storage_offset * *element_size);

    RefPtr<MulticastArray> ret = array_concrete_new<MulticastArray>(
            // The index dtype set on the array object is ignored by the launcher.
            k_int32,
            ArrayBase::Concrete{
                .base_pointer = base_pointer,
                .shape_and_strides = std::move(shape_and_strides),
                .dtype = dtype,
                .ndim = ndim,
            },
            // The storage owns the allocation, and the handle owns the multicast mapping.
            MulticastArray::ExtraData{
                .strong_refs = {std::move(storage), std::move(handle)},
            });
    if (!ret) return nullptr;
    return reinterpret_cast<PyObject*>(ret.release());
}

static PyMethodDef functions[] = {
    {"_multicast_array_from_torch_symmetric_memory",
     multicast_array_from_torch_symmetric_memory, METH_VARARGS, nullptr},
    {}
};

Status remote_array_init(PyObject* m) {
    INIT_STRING_IDENT(rendezvous);
    INIT_STRING_IDENT(multicast_ptr);
    INIT_STRING_IDENT(storage_offset);
    INIT_STRING_IDENT(element_size);
    INIT_STRING_IDENT(untyped_storage);
    if (PyModule_AddFunctions(m, functions) < 0)
        return ErrorRaised;
    return OK;
}
