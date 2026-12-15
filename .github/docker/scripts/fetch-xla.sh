#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

set -e

OUT=$1
REV=$2

URL=https://github.com/openxla/xla/archive/${REV}.tar.gz
mkdir -p ${OUT}
curl -fL ${URL} | tar -xz -C ${OUT} --strip-components=1 "xla-$REV/xla/ffi"
