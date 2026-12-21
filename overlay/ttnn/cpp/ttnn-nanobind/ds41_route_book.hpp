// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::tensor {

void bind_ds41_route_book(nanobind::module_& mod);

}  // namespace ttnn::tensor
