// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pytensor.hpp"
#include "ds41_route_book.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/impl/context/context_types.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_page_mapping.hpp>
#include <umd/device/cluster.hpp>
#include <umd/device/chip/chip.hpp>
#include <umd/device/pcie/pci_device.hpp>
#include <umd/device/chip_helpers/sysmem_manager.hpp>
#include <umd/device/chip_helpers/sysmem_buffer.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "tools/profiler/op_profiler.hpp"
#include "ttnn-nanobind/bfloat_dtype_traits.hpp"
#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn-nanobind/ttnn_dtype_traits.hpp"
#include "ttnn/common/queue_id.hpp"
#include "ttnn/core.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/trace.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/storage.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_impl.hpp"
#include "ttnn/tensor/py_to_tt_tensor.hpp"

#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/graph/graph_serialization.hpp"
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/span.hpp>
#include <ttnn/tensor/to_string.hpp>

#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/distributed.hpp>

#include <tracy/Tracy.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>

using namespace tt::tt_metal;

namespace ttnn::tensor {
namespace CMAKE_UNIQUE_NAMESPACE {
namespace {

#ifdef DEBUG

void log_external_operation(const operation::ExternalOperation& operation, const std::vector<Tensor>& input_tensors) {
    log_debug(tt::LogOp, "Launching External Operation: \"{}\"", operation.get_type_name());

    auto attributes = operation.attributes();
    if (not attributes.empty()) {
        log_debug(tt::LogOp, "Attributes:");
        for ([[maybe_unused]] auto&& [name, value] : attributes) {
            log_debug(tt::LogOp, "\t{} = {}", name, value);
        }
    }

    log_debug(tt::LogOp, "Input std::vector<Tensor>:");
    for (auto index = 0; index < input_tensors.size(); index++) {
        [[maybe_unused]] const auto& tensor = input_tensors[index];
        log_debug(tt::LogOp, "\t{}: {}", index, tensor);
    }

    log_debug(tt::LogOp, "");
}
#else

void log_external_operation(
    const operation::ExternalOperation& /*operation*/, const std::vector<Tensor>& /*input_tensors*/) {}

#endif

template <typename... Ts>
Shape ndarray_shape_to_ttnn(const nb::ndarray<Ts...>& arr) {
    // nb shape uses 64 bit whereas ttnn uses 32 bit shape sizes, so convert explicitly
    Shape::Container shp;
    shp.reserve(arr.ndim());
    for (size_t i = 0; i < arr.ndim(); ++i) {
        shp.emplace_back(static_cast<Shape::coord_type>(arr.shape(i)));
    }

    return Shape{std::move(shp)};
}

template <typename T>
std::vector<size_t> ttnn_shape_to_ndarray(const T& arr) {
    // nb shape uses 64 bit whereas ttnn uses 32 bit shape sizes, so convert explicitly
    // int64_t
    std::vector<size_t> shp;
    shp.reserve(arr.size());
    for (auto dim : arr) {
        shp.emplace_back(static_cast<size_t>(dim));
    }

    return shp;
}

// Preprocess the python tensor, optionally performing dtype conversion.
// May need to create a handle and hold onto it here?
struct PreprocessedPyTensor {
    nb::ndarray<nb::array_api> contiguous_py_tensor;
    DataType data_type = DataType::INVALID;
};

PreprocessedPyTensor parse_py_tensor(nb::ndarray<nb::array_api> py_tensor, std::optional<DataType> optional_data_type) {
    auto py_tensor_dtype = py_tensor.dtype();
    // handle bool types by changing them to uint8
    // TODO: add proper handling for bool types as a DataType
    if (py_tensor_dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool)) {
        py_tensor_dtype.code = static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
        py_tensor_dtype.bits = 8;
        py_tensor_dtype.lanes = 1;
    }

    DataType data_type = optional_data_type.value_or(get_ttnn_datatype_from_dtype(py_tensor_dtype));

    nb::detail::ndarray_config config(decltype(py_tensor)::Config{});
    config.dtype = get_dtype_from_ttnn_datatype(data_type);
    config.order = nb::c_contig::value;  // force row-major contiguous
    config.device_type = nb::device::cpu::value;

    TT_FATAL(
        data_type != DataType::INVALID || py_tensor.is_valid(),
        "parse_py_tensor: DataType::INVALID!.\n\t"
        "py_tensor: dtype.code: {}, dtype.bits: {}\n\t"
        "optional_data_type::has_value: {}, value: {}\n\t"
        "data_type: dtype.code: {}, dtype.bits: {}\n\t",
        py_tensor.dtype().code,
        py_tensor.dtype().bits,
        optional_data_type.has_value(),
        optional_data_type.value_or(DataType::INVALID),
        config.dtype.code,
        config.dtype.bits);

    nb::detail::ndarray_handle* converted_tensor_handle = nanobind::detail::ndarray_import(
        py_tensor.cast(nb::rv_policy::automatic).ptr(), &config, true /*convert*/, nullptr /*cleanup*/);

    TT_FATAL(converted_tensor_handle != nullptr, "parse_py_tensor: ndarray_import failed.");
    return {.contiguous_py_tensor = nb::ndarray<nb::array_api>(converted_tensor_handle), .data_type = data_type};
}

// Wrapper around HostBuffer that provides a row-major view of the data, handles padding / logical view, and provides
// `shape` and `data_type` information.
struct RowMajorHostBuffer {
    static RowMajorHostBuffer create_padded(HostBuffer buffer, const tt::tt_metal::TensorSpec& tensor_spec) {
        ttsl::Span<const uint32_t> shape_view = tensor_spec.padded_shape().view();
        return RowMajorHostBuffer{
            .buffer = std::move(buffer),
            .shape = std::vector<uint32_t>(shape_view.begin(), shape_view.end()),
            .data_type = tensor_spec.data_type(),
        };
    }

    static RowMajorHostBuffer create_logical(HostBuffer buffer, const tt::tt_metal::TensorSpec& tensor_spec) {
        ttsl::Span<const uint32_t> shape_view = tensor_spec.logical_shape().view();
        return RowMajorHostBuffer{
            .buffer = std::move(buffer),
            .shape = std::vector<uint32_t>(shape_view.begin(), shape_view.end()),
            .data_type = tensor_spec.data_type(),
        };
    }

    HostBuffer buffer;
    std::vector<uint32_t> shape;
    ttnn::DataType data_type = ttnn::DataType::INVALID;
};

HostBuffer unpack_block_float_tiles_to_float(const HostBuffer& buffer, const TensorSpec& tensor_spec) {
    const auto tt_dtype = tensor_spec.data_type();
    TT_FATAL(is_block_float(tt_dtype), "Expected block-float dtype, got {}", tt_dtype);

    const auto& tile = tensor_spec.tile();
    ttsl::Span<const std::uint32_t> uint32_data = host_buffer::get_as<std::uint32_t>(buffer);
    auto float_unpacked_data =
        tt_dtype == DataType::BFLOAT8_B
            ? unpack_bfp8_tiles_into_float_vec(uint32_data, /*row_major_output=*/false, /*is_exp_a=*/false, tile)
            : unpack_bfp4_tiles_into_float_vec(uint32_data, /*row_major_output=*/false, /*is_exp_a=*/false, tile);
    return HostBuffer(std::move(float_unpacked_data));
}

// Unpacks BFLOAT8_B / BFLOAT4_B tiles to float, then untilizes / strips padding to logical RM.
// Kept separate from the generic path: HostTensor::to_vector would re-unpack if the TensorSpec
// still reported a block-float dtype over a float buffer.
RowMajorHostBuffer convert_block_float_to_logical_row_major(const HostBuffer& buffer, const TensorSpec& tensor_spec) {
    // Buffer is float tiles; TensorSpec must match so to_vector only untilizes / strips padding.
    TensorSpec decode_spec(
        tensor_spec.logical_shape(),
        TensorLayout::fromPaddedShape(
            DataType::FLOAT32,
            tensor_spec.page_config(),
            MemoryConfig{},
            tensor_spec.logical_shape(),
            tensor_spec.padded_shape()));
    auto logical_data =
        HostTensor::from_buffer(unpack_block_float_tiles_to_float(buffer, tensor_spec), decode_spec)
            .to_vector<float>();
    return RowMajorHostBuffer::create_logical(HostBuffer(std::move(logical_data)), tensor_spec);
}

// Converts a TT tensor to a RowMajorHostBuffer.
//
// If `padded_output` is true, the returned buffer will be padded to the tile size.
// If `padded_output` is false, the returned buffer will be in logical view.
RowMajorHostBuffer convert_to_row_major_host_buffer(const Tensor& tt_tensor, const bool padded_output) {
    // conversion to Host storage after
    // issue #31136: to_torch with mesh_composer=None on device-sharded tensor
    if (is_device_tensor(tt_tensor)) {
        return convert_to_row_major_host_buffer(tt_tensor.cpu(), padded_output);
    }

    const auto& tensor_spec = tt_tensor.tensor_spec();

    // Performs data conversion on the concrete data type (padded untilize, or logical via to_vector).
    auto dispatch_to_concrete = [&tensor_spec, padded_output]<typename T>(HostBuffer host_buffer) {
        if (padded_output) {
            if (tensor_spec.layout() == Layout::TILE) {
                const auto& tile = tensor_spec.tile();
                auto row_major_data = convert_layout(
                    host_buffer.view_as<const T>(),
                    tensor_spec.physical_shape(),
                    TensorLayoutType::TILED_NFACES,
                    TensorLayoutType::LIN_ROW_MAJOR,
                    tile.get_tile_shape(),
                    tile.get_face_shape(),
                    tile.get_transpose_within_face(),
                    tile.get_transpose_of_faces());
                return RowMajorHostBuffer::create_padded(HostBuffer(std::move(row_major_data)), tensor_spec);
            }
            return RowMajorHostBuffer::create_padded(std::move(host_buffer), tensor_spec);
        }

        // Previous impl only copied if data needed transformation. Instead *always* copy
        // because the HostBuffer will be returned directly to the other python frameworks
        // wrapped in an ndarray
        auto logical_data =
            HostTensor::from_buffer(std::move(host_buffer), tensor_spec).to_vector<T>();
        return RowMajorHostBuffer::create_logical(HostBuffer(std::move(logical_data)), tensor_spec);
    };

    auto convert_to_logical = [&tensor_spec, &dispatch_to_concrete, padded_output](const HostBuffer& buffer) {
        const auto tt_dtype = tensor_spec.data_type();
        switch (tt_dtype) {
            case DataType::UINT8: return dispatch_to_concrete.template operator()<uint8_t>(buffer);
            case DataType::INT8: return dispatch_to_concrete.template operator()<int8_t>(buffer);
            case DataType::FP8_E4M3: TT_THROW("FP8_E4M3 single-device to_torch is not supported");
            case DataType::UINT16: return dispatch_to_concrete.template operator()<uint16_t>(buffer);
            case DataType::INT32: return dispatch_to_concrete.template operator()<int32_t>(buffer);
            case DataType::UINT32: return dispatch_to_concrete.template operator()<uint32_t>(buffer);
            case DataType::FLOAT32: return dispatch_to_concrete.template operator()<float>(buffer);
            case DataType::BFLOAT16: return dispatch_to_concrete.template operator()<bfloat16>(buffer);
            case DataType::BFLOAT8_B:
            case DataType::BFLOAT4_B: {
                if (!padded_output) {
                    return convert_block_float_to_logical_row_major(buffer, tensor_spec);
                }
                // Padded path: unpack to float tiles, then untilize without stripping pad.
                return dispatch_to_concrete.template operator()<float>(
                    unpack_block_float_tiles_to_float(buffer, tensor_spec));
            }
            case DataType::INVALID: TT_THROW("Unsupported DataType: {}", tt_dtype);
        }
        TT_THROW("Unreachable");
    };

    TT_FATAL(is_cpu_tensor(tt_tensor), "Tensor with {} cannot be converted to torch", tt_tensor.storage_type());
    const auto& storage = tt_tensor.host_storage();
    std::vector<HostBuffer> buffers;
    storage.buffer().apply([&buffers](const HostBuffer& shard) { buffers.push_back(shard); });
    TT_FATAL(
        buffers.size() == 1,
        "Can't convert a tensor distributed on {} mesh to row-major logical tensor. Supply a mesh "
        "composer "
        "to concatenate multi-device shards.",
        storage.buffer().shape());
    return convert_to_logical(buffers.front());
}

// Overload that converts a distributed tensor to a RowMajorHostBuffer.
//
// The returned buffer will be in logical view.
RowMajorHostBuffer convert_to_row_major_host_buffer(
    const Tensor& tt_tensor, const ttnn::distributed::MeshToTensor& mesh_composer) {
    auto dispatch_to_concrete = [&mesh_composer]<typename T>(const Tensor& tt_tensor) {
        auto [data, shape] = mesh_composer.compose<T>(tt_tensor);
        ttsl::Span<const uint32_t> shape_view = shape.view();
        return RowMajorHostBuffer{
            .buffer = HostBuffer(std::move(data)),
            .shape = std::vector<uint32_t>(shape_view.begin(), shape_view.end()),
            .data_type = tt_tensor.dtype(),
        };
    };

    switch (tt_tensor.dtype()) {
        case DataType::UINT8: return dispatch_to_concrete.template operator()<uint8_t>(tt_tensor);
        case DataType::INT8: return dispatch_to_concrete.template operator()<int8_t>(tt_tensor);
        case DataType::FP8_E4M3: return dispatch_to_concrete.template operator()<float8_e4m3>(tt_tensor);
        case DataType::UINT16: return dispatch_to_concrete.template operator()<uint16_t>(tt_tensor);
        case DataType::INT32: return dispatch_to_concrete.template operator()<int32_t>(tt_tensor);
        case DataType::UINT32: return dispatch_to_concrete.template operator()<uint32_t>(tt_tensor);
        case DataType::BFLOAT16: return dispatch_to_concrete.template operator()<bfloat16>(tt_tensor);
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B:
        case DataType::FLOAT32: return dispatch_to_concrete.template operator()<float>(tt_tensor);
        case DataType::INVALID: TT_THROW("Unsupported DataType: {}", tt_tensor.dtype());
    }
    TT_THROW("Unreachable");
}

template <typename Framework>
    requires requires {
        { Framework::is_framework == true };
    }
nb::ndarray<Framework> convert_tt_tensor_to_framework_tensor(RowMajorHostBuffer& row_major_host_buffer) {
    GraphTracker::instance().track_function_start(
        "tt::tt_metal::detail::convert_tt_tensor_to_framework_tensor", row_major_host_buffer);

    auto shape_vec = ttnn_shape_to_ndarray(row_major_host_buffer.shape);

    // HostBuffer usage like this is shallow copy
    HostBuffer* buffer = new HostBuffer{row_major_host_buffer.buffer};

    nb::capsule owner(buffer, [](void* p) noexcept { delete static_cast<HostBuffer*>(p); });

    nb::dlpack::dtype dt = get_dtype_from_ttnn_datatype(row_major_host_buffer.data_type);

    // ndarray constructor will make a deep copy of shape/stride, so no need to worry about ownership
    // with shape/stride pointers
    auto framework_tensor = nb::ndarray<Framework>(
        buffer->view_bytes().data(),
        shape_vec.size(),
        shape_vec.data(),
        std::move(owner),
        nullptr /*strides*/,
        dt,
        nb::device::cpu::value,
        0 /*device_id*/,
        nb::c_contig::value);

    GraphTracker::instance().track_function_end(framework_tensor);

    return framework_tensor;
}

auto parse_external_operation(
    const nb::callable& external_operation, std::optional<std::string> function_name_override = std::nullopt) {
    std::string function_name;
    if (function_name_override.has_value()) {
        function_name = function_name_override.value();
    } else {
        function_name = nb::cast<std::string>(external_operation.attr("__qualname__"));
    }

    // original impl had a bunch of no-ops. Reduce to minimum functionality.
    std::vector<Tensor> input_tensors;
    ttsl::reflection::Attributes attributes;

    auto operation = tt::tt_metal::operation::ExternalOperation{function_name, attributes};
    return std::make_tuple(operation, input_tensors);
}

HostBuffer convert_py_tensor_to_host_buffer(const nb::ndarray<nb::array_api>& py_tensor, DataType target_dtype) {
    auto to_host_buffer_impl = []<typename T>(const nb::ndarray<nb::array_api>& contiguous_py_tensor) -> HostBuffer {
        // Important: `nb::object` copying and destruction must be done while holding GIL, which nanobind ensures for a
        // thread that calls the C++ APIs. We wrap `nb::object` in `MemoryPin` so that multi-threaded C++ code only
        // increments / decrements the reference count on the memory pin; the last decrement to the pin should be
        // triggered from the nanobind caller thread, which will correctly decrement the `nb::object` reference count
        // while holding GIL.
        tt::tt_metal::MemoryPin pydata_pin(std::make_shared<nb::ndarray<nb::array_api>>(contiguous_py_tensor));
        T* typed_py_ptr = const_cast<T*>(static_cast<const T*>(contiguous_py_tensor.data()));
        return HostBuffer(ttsl::Span<T>(typed_py_ptr, contiguous_py_tensor.size()), pydata_pin);
    };

    auto to_host_buffer = [&to_host_buffer_impl,
                           &target_dtype](const nb::ndarray<nb::array_api>& contiguous_py_tensor) {
        switch (target_dtype) {
            case DataType::BFLOAT16: return to_host_buffer_impl.operator()<bfloat16>(contiguous_py_tensor);
            case DataType::FLOAT32: return to_host_buffer_impl.operator()<float>(contiguous_py_tensor);
            case DataType::UINT32: return to_host_buffer_impl.operator()<uint32_t>(contiguous_py_tensor);
            case DataType::UINT8: return to_host_buffer_impl.operator()<uint8_t>(contiguous_py_tensor);
            case DataType::UINT16: return to_host_buffer_impl.operator()<uint16_t>(contiguous_py_tensor);
            case DataType::INT32: return to_host_buffer_impl.operator()<int32_t>(contiguous_py_tensor);
            case DataType::INT8: return to_host_buffer_impl.operator()<int8_t>(contiguous_py_tensor);
            default: TT_THROW("Unsupported target DataType: {}", target_dtype);
        }
    };

    // pytensor can return invalid data type, so we need to parse the tensor to get the data type.
    auto preprocessed_py_tensor = parse_py_tensor(py_tensor, target_dtype);
    return to_host_buffer(preprocessed_py_tensor.contiguous_py_tensor);
}

}  // namespace
}  // namespace CMAKE_UNIQUE_NAMESPACE

void pytensor_module_types(nb::module_& mod) {
    // Tensor constructors that accept device and .to_device() function use keep alive call policy to communicate that
    // Device needs to outlive Tensor. This is because when tensors on device are destroyed they need to deallocate
    // their buffers via device. keep_alive increases the ref count of the Device object being passed into the
    // constructor and .to_device() function. For additional info see:
    // https://nanobind.readthedocs.io/en/latest/functions.html#lifetime-annotations
    auto pyTensor = nb::class_<Tensor>(mod, "Tensor", R"doc(

        Class constructor supports tensors of any rank.
        The constructor takes following arguments:

        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        |  Argument  |                 Description                            |       Data type           |           Valid range              | Required |
        +============+========================================================+===========================+====================================+==========+
        | data       | Data to store in TT tensor                             | List[float/int]           |                                    | Yes      |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        | shape      | Shape of TT tensor                                     | List[int]                 |                                    | Yes      |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        | data_type  | Data type of numbers in TT tensor                      | ttnn.DataType             | ttnn.DataType.BFLOAT16             | Yes      |
        |            |                                                        |                           |                                    |          |
        |            |                                                        |                           | ttnn.DataType.FLOAT32              |          |
        |            |                                                        |                           |                                    |          |
        |            |                                                        |                           | ttnn.DataType.UINT32               |          |
        |            |                                                        |                           |                                    |          |
        |            |                                                        |                           | ttnn.DataType.BFLOAT8_B            |          |
        |            |                                                        |                           |                                    |          |
        |            |                                                        |                           | ttnn.DataType.BFLOAT4_B            |          |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        | layout     | Layout of tensor data in memory                        | ttnn.Layout               | ttnn.Layout.ROW_MAJOR              | Yes      |
        |            |                                                        |                           |                                    |          |
        |            |                                                        |                           | ttnn.Layout.TILE                   |          |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        | device     | Device on which tensor will be created                 | ttnn.Device               | Host or TT accelerator device      | No       |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+
        | mem_config | Layout of tensor in TT Accelerator device memory banks | ttnn.MemoryConfig         |                                    | No       |
        +------------+--------------------------------------------------------+---------------------------+------------------------------------+----------+

    )doc");
}

// Residency transactions serialize same-layer DMA, publication and expert replay.
class NativeMoEResidency {
public:
    struct Layer { std::mutex mutex; std::unordered_set<uint16_t> physical; bool poisoned = false; };
    explicit NativeMoEResidency(size_t layers) {
        if (!layers) { throw std::invalid_argument("empty residency state"); }
        for (size_t i = 0; i < layers; ++i) { states.push_back(std::make_unique<Layer>()); }
    }
    std::mutex runner_mutex;
    Layer& at(size_t layer) { return *states.at(layer); }
    void protect(int current, int next, int locked_layer = -1) {
        // Drain publications before declaring either layer protected. Replay may
        // already hold current continuously across pending B and the next A.
        std::unique_lock<std::mutex> first, second;
        if (current >= 0 && current != locked_layer) { first = std::unique_lock(at(current).mutex); }
        if (next >= 0 && next != current && next != locked_layer) {
            second = std::unique_lock(at(next).mutex);
        }
        std::lock_guard lock(protection_mutex);
        protected_current = current;
        protected_next = next;
    }
    bool is_protected(size_t layer) {
        std::lock_guard lock(protection_mutex);
        return static_cast<int>(layer) == protected_current || static_cast<int>(layer) == protected_next;
    }
    void mutate(size_t layer, const std::function<std::vector<uint16_t>()>& callback) {
        nb::gil_scoped_release release;
        auto& state = at(layer);
        std::unique_lock lock(state.mutex);
        if (state.poisoned) { throw std::runtime_error("native residency poisoned"); }
        if (is_protected(layer)) { throw std::runtime_error("native layer protected"); }
        try {
            nb::gil_scoped_acquire acquire;
            auto physical = callback();
            for (auto expert : physical) {
                if (expert >= 384) { throw std::invalid_argument("invalid physical expert id"); }
            }
            state.physical = {physical.begin(), physical.end()};
        } catch (...) { state.poisoned = true; state.physical.clear(); throw; }
    }
    void poison(size_t layer) {
        nb::gil_scoped_release release;
        auto& state = at(layer);
        std::lock_guard lock(state.mutex);
        state.poisoned = true;
        state.physical.clear();
    }
private:
    std::vector<std::unique_ptr<Layer>> states;
    std::mutex protection_mutex;
    int protected_current = -1, protected_next = -1;
};

class NativeMoETokenRunner {
public:
    struct Step {
        size_t layer;
        MeshDevice* mesh;
        ttnn::MeshTraceId a, b;
        Tensor route, host;
        size_t count;
        std::function<void(const std::vector<uint16_t>&)> miss;
    };
    struct TraceReplay {
        MeshDevice* mesh;
        ttnn::MeshTraceId trace;
    };
    explicit NativeMoETokenRunner(std::shared_ptr<NativeMoEResidency> state) : state(std::move(state)) {}
    static void validate_pick_shapes(const Tensor& route, const Tensor& host, size_t count) {
        // This runner supports exactly one token row. Flat admission cannot decode an
        // arbitrary padded multirow tensor by reading its first logical_volume
        // elements: physical padding separates those rows.
        const auto& shape = route.logical_shape();
        if (count != 6 || route.logical_volume() != 6 || shape.rank() == 0 ||
            shape[shape.rank() - 1] != 6 || shape != host.logical_shape() ||
            route.padded_shape() != host.padded_shape()) {
            throw std::invalid_argument("prepared token picks require one matching six-expert row");
        }
    }
    void append(size_t layer, MeshDevice* mesh, ttnn::MeshTraceId a, ttnn::MeshTraceId b,
                const Tensor& route, const Tensor& host, size_t count,
                std::function<void(const std::vector<uint16_t>&)> miss) {
        std::unique_lock editing(state->runner_mutex, std::try_to_lock);
        if (!editing.owns_lock()) { throw std::runtime_error("cannot edit running prepared program"); }
        state->at(layer);
        validate_pick_shapes(route, host, count);
        if (!mesh || route.storage_type() != StorageType::DEVICE || host.storage_type() != StorageType::HOST ||
            route.layout() != Layout::ROW_MAJOR || host.layout() != Layout::ROW_MAJOR ||
            route.logical_volume() != count || host.logical_volume() != count) {
            throw std::invalid_argument("invalid prepared route/host storage, layout or shape");
        }
        // copy_to_host fences the route's root mesh queue. A matching device-id
        // subset alone cannot establish replay completion on a different root.
        if (route.device() != mesh) {
            throw std::invalid_argument("prepared route root mesh must match replay mesh");
        }
        auto mesh_ids = mesh->get_device_ids();
        for (auto id : route.device()->get_device_ids()) {
            if (std::find(mesh_ids.begin(), mesh_ids.end(), id) == mesh_ids.end()) {
                throw std::invalid_argument("prepared route does not belong to replay mesh");
            }
        }
        auto host_shard = host.host_storage().buffer().get_shard(distributed::MeshCoordinate(0, 0));
        if (!host_shard || host_shard->view_bytes().size() < count * sizeof(uint16_t)) {
            throw std::invalid_argument("invalid prepared host buffer");
        }
        if (!count || route.dtype() != DataType::UINT16 || host.dtype() != DataType::UINT16) {
            throw std::invalid_argument("prepared picks require nonempty uint16 tensors");
        }
        steps.push_back(Step{layer, mesh, a, b, route, host, count, std::move(miss)});
    }
    void append_trace(MeshDevice* mesh, ttnn::MeshTraceId trace, uint8_t cq_id = 0) {
        std::unique_lock editing(state->runner_mutex, std::try_to_lock);
        if (!editing.owns_lock()) { throw std::runtime_error("cannot edit running prepared program"); }
        if (!mesh || cq_id != 0) { throw std::invalid_argument("prepared trace requires a mesh and queue zero"); }
        if (trace_poisoned) { throw std::runtime_error("prepared trace runner poisoned"); }
        steps.emplace_back(TraceReplay{mesh, trace});
    }
    std::vector<uint64_t> trace_wall_ns() const {
        std::unique_lock reading(state->runner_mutex, std::try_to_lock);
        if (!reading.owns_lock()) { throw std::runtime_error("cannot inspect running prepared program"); }
        return last_trace_wall_ns;
    }
    void append_callback(std::function<void()> callback) {
        std::unique_lock editing(state->runner_mutex, std::try_to_lock);
        if (!editing.owns_lock()) { throw std::runtime_error("cannot edit running prepared program"); }
        steps.emplace_back(std::move(callback));
    }
    std::atomic<size_t> last_hits{0}, last_miss_callbacks{0}, last_host_callbacks{0};
    std::atomic<size_t> last_trace_replays{0}, last_trace_completions{0};
    void run(bool pipeline_b = false) {
        nb::gil_scoped_release release;
        std::unique_lock running(state->runner_mutex, std::try_to_lock);
        if (!running.owns_lock()) { throw std::runtime_error("prepared runner already running"); }
        if (trace_poisoned) { throw std::runtime_error("prepared trace runner poisoned"); }
        last_hits = last_miss_callbacks = last_host_callbacks = 0;
        last_trace_replays = last_trace_completions = 0;
        last_trace_wall_ns.clear();
        struct ClearProtection {
            NativeMoEResidency& state;
            ~ClearProtection() { state.protect(-1, -1); }
        } clear{*state};
        Step* pending = nullptr;
        std::unique_lock<std::mutex> pending_lock;
        auto drain = [&](bool fenced = false) {
            if (!pending) { return; }
            try {
                if (!fenced) { tt::tt_metal::distributed::Finish(pending->mesh->mesh_command_queue(0)); }
            } catch (...) {
                state->at(pending->layer).poisoned = true;
                pending = nullptr;
                pending_lock.unlock();
                throw;
            }
            pending = nullptr;
            pending_lock.unlock();
        };
        try {
            for (size_t index = 0; index < steps.size(); ++index) {
                auto& entry = steps[index];
                if (auto* callback = std::get_if<std::function<void()>>(&entry)) {
                    drain();
                    state->protect(-1, -1);
                    nb::gil_scoped_acquire acquire;
                    ++last_host_callbacks;
                    (*callback)();
                    continue;
                }
                if (auto* replay = std::get_if<TraceReplay>(&entry)) {
                    drain();
                    state->protect(-1, -1);
                    auto started = std::chrono::steady_clock::now();
                    try {
                        ttnn::operations::trace::execute_trace(replay->mesh, replay->trace, ttnn::QueueId{0}, false);
                        ++last_trace_replays;
                        tt::tt_metal::distributed::Finish(replay->mesh->mesh_command_queue(0));
                        ++last_trace_completions;
                        last_trace_wall_ns.push_back(static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - started).count()));
                    } catch (...) {
                        auto error = std::current_exception();
                        trace_poisoned = true;
                        try { tt::tt_metal::distributed::Finish(replay->mesh->mesh_command_queue(0)); }
                        catch (...) {}
                        std::rethrow_exception(error);
                    }
                    continue;
                }
                auto& step = std::get<Step>(entry);
                int next = -1;
                for (size_t i = index + 1; i < steps.size(); ++i) {
                    if (auto* following = std::get_if<Step>(&steps[i])) { next = following->layer; break; }
                }
                // A blocking read fences preceding B only on the same mesh/CQ.
                if (pending && pending->mesh != step.mesh) { drain(); }
                auto& residency = state->at(step.layer);
                std::unique_lock<std::mutex> lock;
                if (!(pending && pending->layer == step.layer)) {
                    if (!pending) { state->protect(step.layer, next); }
                    lock = std::unique_lock(residency.mutex);
                }
                if (residency.poisoned) { throw std::runtime_error("native residency poisoned"); }
                // The guard starts before enqueue: a failed submission may have
                // partially queued A, including reads of the protected bias.
                // Drain while the current lease is still held, even when there
                // is no previous pending B for the outer cleanup to drain.
                try {
                    ttnn::operations::trace::execute_trace(step.mesh, step.a, ttnn::QueueId{0}, false);
                    copy_to_host(step.route, step.host, true, ttnn::QueueId{0});
                } catch (...) {
                    auto error = std::current_exception();
                    try { tt::tt_metal::distributed::Finish(step.mesh->mesh_command_queue(0)); }
                    catch (...) { residency.poisoned = true; }
                    std::rethrow_exception(error);
                }
                if (pending && pending->layer == step.layer) {
                    // Same layer keeps its mutex continuously across both replays.
                    pending = nullptr;
                    lock = std::move(pending_lock);
                } else { drain(true); }
                state->protect(step.layer, next, step.layer);
                auto shard = step.host.host_storage().buffer().get_shard(distributed::MeshCoordinate(0, 0));
                if (!shard) { throw std::runtime_error("prepared host picks have no shard"); }
                auto values = shard->view_as<uint16_t>();
                if (values.size() < step.count) { throw std::runtime_error("prepared host picks too short"); }
                auto admitted = [&] {
                    if (residency.poisoned) { throw std::runtime_error("native residency poisoned"); }
                    for (size_t i = 0; i < step.count; ++i) {
                        if (values[i] >= 384) { throw std::runtime_error("invalid routed expert id before expert replay"); }
                        if (!residency.physical.contains(values[i])) { return false; }
                    }
                    return true;
                };
                if (!admitted()) {
                    std::vector<uint16_t> picks(values.begin(), values.begin() + step.count);
                    lock.unlock();
                    state->protect(-1, next == static_cast<int>(step.layer) ? -1 : next);
                    if (!step.miss) { throw std::runtime_error("physical residency miss before expert replay"); }
                    { nb::gil_scoped_acquire acquire; ++last_miss_callbacks; step.miss(picks); }
                    state->protect(step.layer, next);
                    lock.lock();
                    if (!admitted()) { throw std::runtime_error("physical residency miss before expert replay"); }
                } else { ++last_hits; }
                pending = &step;
                pending_lock = std::move(lock);
                try { ttnn::operations::trace::execute_trace(step.mesh, step.b, ttnn::QueueId{0}, !pipeline_b); }
                catch (...) { residency.poisoned = true; throw; }
                if (!pipeline_b) { drain(true); }
            }
            drain();
        } catch (...) {
            // Preserve the original failure, but never release a pending B's
            // residency lease until the queue is drained or its layer poisoned.
            auto error = std::current_exception();
            try { drain(); } catch (...) {}
            std::rethrow_exception(error);
        }
    }
private:
    std::shared_ptr<NativeMoEResidency> state;
    std::vector<std::variant<Step, TraceReplay, std::function<void()>>> steps;
    std::vector<uint64_t> last_trace_wall_ns;
    bool trace_poisoned = false;
};

using DirectPayload = nb::ndarray<nb::array_api, const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Explicit host span mapped once for reuse by prepared zero-copy transfers.
class PinnedDmaBuffer {
public:
    PinnedDmaBuffer(const PinnedDmaBuffer&) = delete;
    PinnedDmaBuffer& operator=(const PinnedDmaBuffer&) = delete;

    DirectPayload owner;
    tt::ChipId chip;
    tt::umd::TTDevice* source_device;
    std::shared_ptr<tt::umd::SysmemBuffer> mapping;

    PinnedDmaBuffer(
        tt::tt_metal::distributed::MeshDevice* mesh,
        const tt::tt_metal::distributed::MeshCoordinate& coord,
        DirectPayload payload) : owner(std::move(payload)) {
        TT_FATAL(mesh != nullptr, "Pinned DMA buffer requires a mesh");
        TT_FATAL(
            tt::tt_metal::distributed::MeshCoordinateRange(mesh->shape()).contains(coord) && mesh->is_local(coord),
            "Pinned DMA buffer requires a local coordinate");
        for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
            TT_FATAL(
                !mesh->mesh_command_queue(cq).trace_id().has_value(),
                "Pinned DMA buffers must be prepared before capture");
        }
        TT_FATAL(owner.size() > 0 && owner.size() % sizeof(uint32_t) == 0, "Pinned span must be nonempty and word sized");
        TT_FATAL(
            reinterpret_cast<uintptr_t>(owner.data()) % alignof(uint32_t) == 0,
            "Pinned span must be word aligned");
        auto* device = mesh->get_device(coord);
        TT_FATAL(device->is_initialized(), "Pinned DMA buffer requires an initialized device");
        chip = device->id();
        auto* driver = MetalContext::instance(extract_context_id(device)).get_cluster().get_driver().get();
        source_device = driver->get_tt_device(chip);
        auto* pci = source_device->get_pci_device();
        TT_FATAL(pci != nullptr, "Pinned DMA buffer requires a local PCIe device");
        const auto& dma = pci->get_dma_buffer();
        TT_FATAL(
            dma.buffer && dma.completion && dma.size,
            "PCIe DMA staging/completion buffer unavailable; refusing TLB fallback");
        mapping = driver->get_chip(chip)->get_sysmem_manager()->map_sysmem_buffer(
            const_cast<uint8_t*>(owner.data()), owner.size(), false);
    }

    void release() {
        // The caller must establish quiescence first. All prepared aliases share
        // this handle; none owns another copy of its mapping.
        mapping.reset();
    }

    bool released() const { return mapping == nullptr; }
};

// Prepared host-order DRAM regions retain allocations and mappings across writes.
class PreparedDirectRegions {
public:
    PreparedDirectRegions(const PreparedDirectRegions&) = delete;
    PreparedDirectRegions& operator=(const PreparedDirectRegions&) = delete;
    struct Run {
        tt::umd::Cluster* driver;
        tt::umd::TTDevice* device;
        tt::ChipId chip;
        tt::umd::CoreCoord core;
        uint64_t address;
        size_t payload;
        size_t offset;
        size_t size;
    };
    std::vector<Tensor> tensors;
    std::vector<DirectPayload> payloads;
    std::vector<Run> runs;
    std::vector<std::vector<Run>> groups;
    std::vector<std::shared_ptr<PinnedDmaBuffer>> source_spans;
    std::vector<std::shared_ptr<tt::umd::SysmemBuffer>> pinned;
    std::vector<std::shared_ptr<PinnedDmaBuffer>> payload_spans;
    std::vector<size_t> pinned_offsets;
    std::string mode;
    size_t bytes = 0;

    PreparedDirectRegions(std::vector<Tensor> ts, std::vector<DirectPayload> ps,
                          const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
                          const std::vector<DeviceAddr>& offsets, std::string transfer,
                          std::vector<std::shared_ptr<PinnedDmaBuffer>> supplied_pins = {}) :
        tensors(std::move(ts)), payloads(std::move(ps)), source_spans(std::move(supplied_pins)), mode(std::move(transfer)) {
        TT_FATAL(mode == "dma" || mode == "zero_copy" || mode == "tlb" || mode == "tlb_parallel",
                 "Unknown direct transfer mode");
        TT_FATAL(!tensors.empty() && tensors.size() == payloads.size() && tensors.size() == coords.size() &&
                 tensors.size() == offsets.size(), "Direct region lists must be nonempty and equal length");
        tt::tt_metal::distributed::MeshDevice* mesh = nullptr;
        for (size_t i = 0; i < tensors.size(); ++i) {
            TT_FATAL(tensors[i].storage_type() == StorageType::DEVICE, "Expected device tensor");
            const auto& mb = tensors[i].device_storage().get_mesh_buffer();
            if (!mesh) {
                mesh = mb.device();
            }
            TT_FATAL(mesh == mb.device(), "Direct regions require one mesh");
            TT_FATAL(tt::tt_metal::distributed::MeshCoordinateRange(mesh->shape()).contains(coords[i]) && mesh->is_local(coords[i]),
                     "Direct regions require local coordinates");
            TT_FATAL(mb.global_layout() == tt::tt_metal::distributed::MeshBufferLayout::REPLICATED, "Replicated buffers required");
            for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
                TT_FATAL(!mesh->mesh_command_queue(cq).trace_id().has_value(), "Direct writes cannot be prepared during capture");
            }
            auto* buffer = mb.get_device_buffer(coords[i]);
            TT_FATAL(buffer->is_allocated() && buffer->is_dram() && buffer->has_shard_spec(),
                     "Direct regions require allocated DRAM-sharded buffers");
            TT_FATAL(buffer->page_size() == buffer->aligned_page_size(), "Padded pages unsupported");
            auto page_size = buffer->page_size();
            TT_FATAL(payloads[i].size() && offsets[i] <= buffer->size() && payloads[i].size() <= buffer->size() - offsets[i],
                     "Region exceeds allocated buffer");
            TT_FATAL(offsets[i] % page_size == 0 && payloads[i].size() % page_size == 0 && page_size % 4 == 0,
                     "Direct regions require page and word alignment");
            auto* device = buffer->device();
            const auto& cluster = MetalContext::instance(extract_context_id(device)).get_cluster();
            auto* driver = cluster.get_driver().get();
            auto* tt_device = driver->get_tt_device(device->id());
            auto* pci = tt_device->get_pci_device();
            TT_FATAL(pci != nullptr, "Direct transfer requires local PCIe device");
            if (mode == "dma" || mode == "zero_copy") {
                const auto& dma = pci->get_dma_buffer();
                TT_FATAL(dma.buffer && dma.completion && dma.size, "PCIe DMA staging/completion buffer unavailable; refusing TLB fallback");
            }
            const auto& mapping = *buffer->get_buffer_page_mapping();
            size_t mapped_bytes = 0;
            const size_t start_page = offsets[i] / page_size;
            const size_t end_page = start_page + payloads[i].size() / page_size;
            for (size_t core_id = 0; core_id < mapping.all_cores.size(); ++core_id) {
                const auto& bank_ids = device->allocator()->get_bank_ids_from_logical_core(buffer->buffer_type(), mapping.all_cores[core_id]);
                TT_FATAL(bank_ids.size() == 1, "Expected exactly one DRAM bank per logical core");
                auto bank = bank_ids[0];
                const auto& soc = cluster.get_soc_desc(device->id());
                auto virtual_core = soc.get_preferred_worker_core_for_dram_view(bank, NOC::NOC_0);
                auto core = soc.get_coord_at(tt_cxy_pair(device->id(), virtual_core.x, virtual_core.y), tt::CoordSystem::TRANSLATED);
                for (const auto& core_mapping : mapping.core_page_mappings[core_id]) {
                    for (const auto& host_range : core_mapping.host_ranges) {
                        size_t first = std::max(start_page, size_t(host_range.host_page_start));
                        size_t last = std::min(end_page, size_t(host_range.host_page_start) + host_range.num_pages);
                        if (first >= last) {
                            continue;
                        }
                        size_t device_page = core_mapping.device_start_page + host_range.device_page_offset + first - host_range.host_page_start;
                        uint64_t address = buffer->address() + uint64_t(device_page) * page_size + soc.get_address_offset(bank);
                        size_t run_size = (last - first) * page_size;
                        runs.push_back(Run{driver, tt_device, device->id(), core, address, i, (first - start_page) * page_size, run_size});
                        mapped_bytes += run_size;
                    }
                }
            }
            TT_FATAL(mapped_bytes == payloads[i].size(), "Region includes unmapped/padded pages");
            bytes += mapped_bytes;
        }
        // Reject overlap before any pinning or write, including aliases of the same allocation.
        for (size_t i = 0; i < runs.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                const auto& a = runs[i];
                const auto& b = runs[j];
                TT_FATAL(
                    a.chip != b.chip || a.core != b.core || a.address >= b.address + b.size ||
                        b.address >= a.address + a.size,
                    "Direct destinations overlap");
            }
        }
        TT_FATAL(source_spans.empty() || mode == "zero_copy", "Pinned spans require zero_copy mode");
        for (const auto& span : source_spans) {
            TT_FATAL(span != nullptr, "Pinned span handle must not be null");
            TT_FATAL(!span->released(), "Pinned span has been released");
        }
        pinned.resize(payloads.size());
        payload_spans.resize(payloads.size());
        pinned_offsets.resize(payloads.size(), 0);
        if (mode == "zero_copy") {
            for (size_t i = 0; i < payloads.size(); ++i) {
                auto run = std::find_if(runs.begin(), runs.end(), [i](const Run& r) { return r.payload == i; });
                if (source_spans.empty()) {
                    auto* manager = run->driver->get_chip(run->chip)->get_sysmem_manager();
                    pinned[i] = manager->map_sysmem_buffer(
                        const_cast<uint8_t*>(payloads[i].data()), payloads[i].size(), false);
                    continue;
                }
                const auto address = reinterpret_cast<uintptr_t>(payloads[i].data());
                for (const auto& span : source_spans) {
                    const auto base = reinterpret_cast<uintptr_t>(span->owner.data());
                    if (span->chip != run->chip || span->source_device != run->device || address < base) {
                        continue;
                    }
                    const auto offset = address - base;
                    if (offset <= span->owner.size() && payloads[i].size() <= span->owner.size() - offset) {
                        TT_FATAL(offset % sizeof(uint32_t) == 0, "Pinned payload offset must be word aligned");
                        payload_spans[i] = span;
                        pinned_offsets[i] = offset;
                        break;
                    }
                }
                TT_FATAL(
                    payload_spans[i] != nullptr,
                    "Payload is not covered by a pinned span on its destination device instance");
            }
        }
        for (const auto& run : runs) {
            auto group = std::find_if(groups.begin(), groups.end(), [this, &run](const auto& g) {
                return g[0].chip == run.chip && (mode != "tlb_parallel" || g[0].core == run.core);
            });
            if (group == groups.end()) {
                groups.push_back({run});
            } else {
                group->push_back(run);
            }
        }
    }
    void validate_active_spans() const {
        for (const auto& span : source_spans) {
            TT_FATAL(!span->released(), "Pinned span has been released");
        }
    }

    void write_run(const Run& run) {
        const auto* data = payloads[run.payload].data() + run.offset;
        if (mode == "zero_copy") {
            // SysmemBuffer's zero-copy API throws if DMA is unavailable, never falls back.
            auto translated = run.driver->get_soc_descriptor(run.chip).translate_chip_coord_to_translated(run.core, tt::umd::NocId::NOC0);
            auto* mapping = payload_spans[run.payload] ? payload_spans[run.payload]->mapping.get()
                                                      : pinned[run.payload].get();
            TT_FATAL(mapping != nullptr, "Pinned span has been released");
            mapping->dma_write_to_device(
                pinned_offsets[run.payload] + run.offset, run.size, translated, run.address);
        } else if (mode == "dma") {
            // DMA availability was checked before execution; TTDevice otherwise silently falls back.
            run.driver->dma_write_to_device(data, run.size, run.chip, run.core, run.address);
        } else {
            run.driver->write_to_device(data, run.size, run.chip, run.core, run.address);
        }
    }
    void write() {
        // Reject every invalid supplied handle before the first DMA, including
        // handles not referenced by this batch's payloads.
        validate_active_spans();
        for (const auto& tensor : tensors) {
            const auto& buffer = tensor.device_storage().get_mesh_buffer();
            for (uint8_t cq = 0; cq < buffer.device()->num_hw_cqs(); ++cq) {
                TT_FATAL(!buffer.device()->mesh_command_queue(cq).trace_id().has_value(), "Direct writes cannot run during capture");
            }
        }
        if (groups.size() == 1) {
            for (const auto& run : runs) {
                write_run(run);
            }
            return;
        }
        // One worker per card; the explicit parallel-TLB experiment uses one per bank.
        // UMD serializes a card's cached WC window with wc_tlb_lock.
        std::vector<std::future<void>> pending;
        for (const auto& group : groups) {
            pending.push_back(std::async(std::launch::async, [this, group] {
                for (const auto& run : group) {
                    write_run(run);
                }
            }));
        }
        std::exception_ptr error;
        for (auto& task : pending) {
            try {
                task.get();
            } catch (...) {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
    bool verify() {
        validate_active_spans();
        for (const auto& run : runs) {
            std::vector<uint8_t> back(run.size);
            run.driver->read_from_device(back.data(), run.chip, run.core, run.address, run.size);
            if (std::memcmp(back.data(), payloads[run.payload].data() + run.offset, run.size) != 0) {
                return false;
            }
        }
        return true;
    }
};

void pytensor_module(nb::module_& mod) {
    bind_ds41_route_book(mod);
    nb::class_<PinnedDmaBuffer>(mod, "PinnedDmaBuffer")
        .def(
            "release",
            &PinnedDmaBuffer::release,
            "Unmap this handle now and invalidate all prepared aliases. Idempotent. "
            "The caller must first establish that all DMA using this handle is quiescent; "
            "release does not wait for or prove hardware completion. Never call concurrently "
            "with write or verify. Call before closing the mesh, including on preparation failure.")
        .def("info", [](const PinnedDmaBuffer& self) {
            nb::dict info;
            info["bytes"] = self.owner.size();
            info["chip"] = self.chip;
            info["released"] = self.released();
            return info;
        });
    mod.def(
        "experimental_pin_dma_buffer",
        [](tt::tt_metal::distributed::MeshDevice* mesh,
           const tt::tt_metal::distributed::MeshCoordinate& coord,
           DirectPayload bytes) { return std::make_shared<PinnedDmaBuffer>(mesh, coord, std::move(bytes)); },
        nb::arg("mesh"),
        nb::arg("coord"),
        nb::arg("bytes").noconvert(),
        nb::keep_alive<0, 1>(),
        "Pin an explicit contiguous host span for reuse on one local PCIe device before capture. "
        "The mesh must remain open and source bytes unmodified through every transfer. "
        "Call release while quiescent before closing the mesh; prepared aliases then reject further use. "
        "After transfer failure retain handles and source "
        "until hardware recovery establishes DMA quiescence; pinning does not add a completion fence.");
    mod.def("experimental_direct_dma_capabilities", [](tt::tt_metal::distributed::MeshDevice* mesh) {
        nb::list result;
        for (auto* device : mesh->get_devices()) {
            const auto& cluster = MetalContext::instance(extract_context_id(device)).get_cluster();
            auto* pci = cluster.get_driver()->get_tt_device(device->id())->get_pci_device();
            nb::dict row;
            row["chip"] = device->id();
            row["metal_arch_dma_allowed"] = device->arch() == tt::ARCH::WORMHOLE_B0 &&
                !MetalContext::instance(extract_context_id(device)).rtoptions().get_disable_dma_ops();
            row["dma_buffer_bytes"] = pci ? pci->get_dma_buffer().size : 0;
            row["dma_initialized"] = pci && pci->get_dma_buffer().buffer && pci->get_dma_buffer().completion;
            result.append(row);
        }
        return result;
    });
    nb::class_<PreparedDirectRegions>(mod, "PreparedDirectRegions")
        .def("write", &PreparedDirectRegions::write, nb::call_guard<nb::gil_scoped_release>())
        .def("verify", &PreparedDirectRegions::verify, nb::call_guard<nb::gil_scoped_release>())
        .def("info", [](const PreparedDirectRegions& self) {
            nb::dict info;
            info["bytes"] = self.bytes;
            info["runs"] = self.runs.size();
            info["mode"] = self.mode;
            nb::list destinations;
            for (const auto& run : self.runs) {
                nb::dict destination;
                destination["chip"] = run.chip;
                destination["x"] = run.core.x;
                destination["y"] = run.core.y;
                destination["address"] = run.address;
                destination["bytes"] = run.size;
                destinations.append(destination);
            }
            info["destinations"] = destinations;
            return info;
        });
    mod.def(
        "experimental_prepare_direct_regions",
        [](std::vector<Tensor> tensors,
           std::vector<DirectPayload> payloads,
           const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
           const std::vector<DeviceAddr>& offsets,
           std::string mode,
           std::vector<std::shared_ptr<PinnedDmaBuffer>> pinned_buffers) {
            return std::make_unique<PreparedDirectRegions>(
                std::move(tensors), std::move(payloads), coords, offsets, std::move(mode), std::move(pinned_buffers));
        },
        nb::arg("tensors"),
        nb::arg("payloads").noconvert(),
        nb::arg("coords"),
        nb::arg("offsets"),
        nb::arg("mode") = "dma",
        nb::arg("pinned_buffers") = std::vector<std::shared_ptr<PinnedDmaBuffer>>{},
        "Prepare synchronous direct writes into allocated DRAM-sharded tensor regions. "
        "The caller must keep the mesh open and each destination inactive in all in-flight kernels, "
        "must not deallocate tensors or mutate borrowed payloads, and must serialize writes and captures. "
        "DMA modes refuse an unavailable staging/completion buffer instead of falling back to TLB. "
        "Zero-copy pins payloads individually unless pinned_buffers is supplied; then every payload must be "
        "within a supplied span on its destination chip. Handles and source owners are retained through the "
        "prepared object's lifetime. Destroy before closing the mesh. After a failed transfer retain sources "
        "and handles until hardware recovery establishes DMA quiescence.");
    nb::class_<NativeMoEResidency>(mod, "NativeMoEResidency")
        .def(nb::init<size_t>(), nb::arg("layers"))
        .def("mutate", &NativeMoEResidency::mutate, nb::arg("layer"), nb::arg("callback"))
        .def("poison", &NativeMoEResidency::poison, nb::arg("layer"))
        .def("is_protected", &NativeMoEResidency::is_protected, nb::arg("layer"));
    nb::class_<NativeMoETokenRunner>(mod, "NativeMoETokenRunner")
        .def(nb::init<std::shared_ptr<NativeMoEResidency>>(), nb::arg("state"), nb::keep_alive<1, 2>())
        .def_static("validate_pick_shapes", &NativeMoETokenRunner::validate_pick_shapes,
                    nb::arg("route"), nb::arg("host"), nb::arg("count"))
        .def("append", &NativeMoETokenRunner::append, nb::arg("layer"), nb::arg("mesh"),
             nb::arg("a"), nb::arg("b"), nb::arg("route"), nb::arg("host"), nb::arg("count"),
             nb::arg("miss"), nb::keep_alive<1, 3>())
        .def("append_trace", &NativeMoETokenRunner::append_trace, nb::arg("mesh"), nb::arg("trace"),
             nb::arg("cq_id") = 0, nb::keep_alive<1, 2>())
        .def("append_callback", &NativeMoETokenRunner::append_callback, nb::arg("callback"))
        .def("run", &NativeMoETokenRunner::run, nb::arg("pipeline_b") = false)
        .def_prop_ro("last_trace_replays", [](const NativeMoETokenRunner& runner) { return runner.last_trace_replays.load(); })
        .def_prop_ro("last_trace_completions", [](const NativeMoETokenRunner& runner) { return runner.last_trace_completions.load(); })
        .def_prop_ro("last_trace_wall_ns", &NativeMoETokenRunner::trace_wall_ns)
        .def_prop_ro("last_hits", [](const NativeMoETokenRunner& runner) { return runner.last_hits.load(); })
        .def_prop_ro("last_miss_callbacks", [](const NativeMoETokenRunner& runner) { return runner.last_miss_callbacks.load(); })
        .def_prop_ro("last_host_callbacks", [](const NativeMoETokenRunner& runner) { return runner.last_host_callbacks.load(); });

    mod.def(
        "decorate_external_operation",
        [](const nb::callable& function, const std::optional<std::string>& function_name) -> nb::object {
            return nb::cpp_function(
                std::function([function, function_name](const nb::args& args, const nb::kwargs& kwargs) {
                    ZoneScopedN("TT_DNN_FALLBACK_OP");
                    auto [operation, input_tensors] =
                        CMAKE_UNIQUE_NAMESPACE::parse_external_operation(function, function_name);
                    GraphTracker::instance().track_function_start(operation.get_type_name(), args, kwargs);
                    CMAKE_UNIQUE_NAMESPACE::log_external_operation(operation, input_tensors);
                    auto output = function(*args, **kwargs);
                    TracyOpTTNNExternal(
                        operation, input_tensors, ttnn::CoreIDs::instance().fetch_and_increment_device_operation_id());
                    GraphTracker::instance().track_function_end(output);
                    return output;
                }));
        },
        // nb::rv_policy::move,
        nb::arg("function").noconvert(),
        nb::arg("function_name").noconvert() = nb::none(),
        R"doc(
        Decorate external operation for purposes of reporting and profiling.

            +----------+----------------------+-----------+-------------+----------+
            | Argument | Description          | Data type | Valid range | Required |
            +==========+======================+===========+=============+==========+
            | function | Fallback Operation   | Function  |             | Yes      |
            +----------+----------------------+-----------+-------------+----------+
            | args     | Packed args          | tuple     |             | No       |
            +----------+----------------------+-----------+-------------+----------+
            | kwargs   | Packed kwargs        | dict      |             | No       |
            +----------+----------------------+-----------+-------------+----------+
    )doc");

    // Helper template to add tensor constructors for different data types
    auto add_typed_constructors = []<typename T>(nb::class_<Tensor>& pyTensor, T default_pad_value) {
        // Constructor 1: Host-only (no device, no mem_config)
        pyTensor.def(
            "__init__",
            [](Tensor* t,
               std::vector<T>&& data,
               const ttsl::SmallVector<uint32_t>& shape,
               DataType data_type,
               Layout layout,
               const std::optional<Tile>& tile,
               T pad_value) {
                new (t) Tensor(Tensor::from_vector(
                    std::move(data),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape(shape), TensorLayout(data_type, PageConfig(layout, tile), MemoryConfig{})),
                    /*device=*/nullptr,
                    std::nullopt,
                    pad_value));
            },
            nb::arg("data"),
            nb::arg("shape"),
            nb::arg("data_type"),
            nb::arg("layout"),
            nb::arg("tile") = nb::none(),
            nb::arg("pad_value") = default_pad_value,
            nb::rv_policy::move,
            R"doc(
                Create a TT Tensor on host from data vector.

                +---------------+----------------------+
                | Argument      | Description          |
                +===============+======================+
                | data          | Data vector          |
                +---------------+----------------------+
                | shape         | Tensor shape         |
                +---------------+----------------------+
                | data_type     | Data type            |
                +---------------+----------------------+
                | layout        | Memory layout        |
                +---------------+----------------------+
                | tile          | Tile spec (optional) |
                +---------------+----------------------+
                | pad_value     | Pad value (optional) |
                +---------------+----------------------+

                .. code-block:: python

                    # Float tensor
                    ttnn.Tensor([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2],
                                ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR)

                    # Integer tensor
                    ttnn.Tensor([1, 2, 3, 4], [1, 1, 2, 2],
                                ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR)
            )doc");

        // Constructor 2: With optional device
        pyTensor.def(
            "__init__",
            [](Tensor* t,
               std::vector<T>&& data,
               const ttsl::SmallVector<uint32_t>& shape,
               DataType data_type,
               Layout layout,
               std::optional<MeshDevice*> device,
               const std::optional<Tile>& tile,
               T pad_value) {
                new (t) Tensor(Tensor::from_vector(
                    std::move(data),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape(shape), TensorLayout(data_type, PageConfig(layout, tile), MemoryConfig{})),
                    device.value_or(nullptr),
                    std::nullopt,
                    pad_value));
            },
            nb::keep_alive<1, 6>(),
            nb::arg("data"),
            nb::arg("shape"),
            nb::arg("data_type"),
            nb::arg("layout"),
            nb::arg("device") = nb::none(),
            nb::arg("tile") = nb::none(),
            nb::arg("pad_value") = default_pad_value,
            nb::rv_policy::move,
            R"doc(
                Create a TT Tensor on device from data vector.

                +---------------+---------------------------+
                | Argument      | Description               |
                +===============+===========================+
                | data          | Data vector               |
                +---------------+---------------------------+
                | shape         | Tensor shape              |
                +---------------+---------------------------+
                | data_type     | Data type                 |
                +---------------+---------------------------+
                | layout        | Memory layout             |
                +---------------+---------------------------+
                | device        | Device ptr (optional)     |
                +---------------+---------------------------+
                | tile          | Tile spec (optional)      |
                +---------------+---------------------------+
                | pad_value     | Pad value (optional)      |
                +---------------+---------------------------+

                .. code-block:: python

                    device = ttnn.open_device(0)
                    ttnn.Tensor([1, 2, 3, 4], [1, 1, 2, 2],
                                ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, device)
            )doc");

        // Constructor 3: With device and mem_config
        pyTensor.def(
            "__init__",
            [](Tensor* t,
               std::vector<T>&& data,
               const ttsl::SmallVector<uint32_t>& shape,
               DataType data_type,
               Layout layout,
               std::optional<MeshDevice*> device,
               const MemoryConfig& memory_config,
               const std::optional<Tile>& tile,
               T pad_value) {
                new (t) Tensor(Tensor::from_vector(
                    std::move(data),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape(shape), TensorLayout(data_type, PageConfig(layout, tile), memory_config)),
                    device.value_or(nullptr),
                    std::nullopt,
                    pad_value));
            },
            nb::keep_alive<1, 7>(),  // 1,6?
            nb::arg("data"),
            nb::arg("shape"),
            nb::arg("data_type"),
            nb::arg("layout"),
            nb::arg("device") = nb::none(),
            nb::arg("memory_config"),
            nb::arg("tile") = nb::none(),
            nb::arg("pad_value") = default_pad_value,
            nb::rv_policy::move,
            R"doc(
                Create a TT Tensor on device with specified memory config.

                +---------------+---------------------------+
                | Argument      | Description               |
                +===============+===========================+
                | data          | Data vector               |
                +---------------+---------------------------+
                | shape         | Tensor shape              |
                +---------------+---------------------------+
                | data_type     | Data type                 |
                +---------------+---------------------------+
                | layout        | Memory layout             |
                +---------------+---------------------------+
                | device        | Device ptr (optional)     |
                +---------------+---------------------------+
                | mem_config    | Memory config             |
                +---------------+---------------------------+
                | tile          | Tile spec (optional)      |
                +---------------+---------------------------+
                | pad_value     | Pad value (optional)      |
                +---------------+---------------------------+

                .. code-block:: python

                    device = ttnn.open_device(0)
                    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED)
                    ttnn.Tensor([1, 2, 3, 4], [1, 1, 2, 2],
                                ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR,
                                device, mem_config)
            )doc");
    };

    auto pyTensor = static_cast<nb::class_<Tensor>>(mod.attr("Tensor"));
    pyTensor.def(nb::init<ttnn::Tensor&>());

    // Register constructors for float and int32_t data types
    add_typed_constructors.operator()<float>(pyTensor, 0.0f);
    add_typed_constructors.operator()<int32_t>(pyTensor, 0);

    pyTensor
        .def(
            "__init__",
            [](Tensor* t,
               nb::ndarray<nb::array_api> dlpack_tensor,
               std::optional<DataType> optional_data_type,
               std::optional<MeshDevice*> device,
               std::optional<Layout> layout,
               const std::optional<MemoryConfig>& mem_config,
               const std::optional<Tile>& tile,
               std::optional<ttnn::QueueId> cq_id,
               std::optional<float> pad_value,
               const distributed::TensorToMesh* mesh_mapper,
               bool preserve_nan_values,
               bool col_tilize,
               bool enable_bfloat_opt) {
                auto py_tensor_dtype = dlpack_tensor.dtype();

                // handle bool types by changing them to uint8
                // TODO: add proper handling for bool types as a DataType
                if (py_tensor_dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool)) {
                    py_tensor_dtype.code = static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
                    py_tensor_dtype.bits = 8;
                    py_tensor_dtype.lanes = 1;
                }

                auto src_dtype = get_PyDType_from_dtype(py_tensor_dtype);
                auto dst_dtype = optional_data_type.value_or(get_ttnn_datatype_from_dtype(py_tensor_dtype));

                const bool tile_layout_by_default =
                    (dst_dtype == DataType::BFLOAT4_B || dst_dtype == DataType::BFLOAT8_B);
                auto layout_ = layout.value_or(tile_layout_by_default ? Layout::TILE : Layout::ROW_MAJOR);

                new (t) Tensor(ttnn::convert_python_tensor_to_tt_tensor(
                    CMAKE_UNIQUE_NAMESPACE::ndarray_shape_to_ttnn(dlpack_tensor),
                    dst_dtype,
                    layout_,
                    tile,
                    mem_config.value_or(MemoryConfig()),
                    src_dtype,
                    [&](DataType dtype) -> HostBuffer {
                        return CMAKE_UNIQUE_NAMESPACE::convert_py_tensor_to_host_buffer(dlpack_tensor, dtype);
                    },
                    device,
                    cq_id,
                    mesh_mapper,
                    pad_value,
                    preserve_nan_values,
                    col_tilize,
                    enable_bfloat_opt));
            },
            nb::arg("tensor").noconvert(false),
            nb::arg("data_type") = nb::none(),
            nb::arg("device") = nb::none(),
            nb::arg("layout").noconvert() = nb::none(),
            nb::arg("mem_config").noconvert() = nb::none(),
            nb::arg("tile").noconvert() = nb::none(),
            nb::arg("cq_id") = nb::none(),
            nb::arg("pad_value") = nb::none(),
            nb::arg("mesh_mapper") = nullptr,
            nb::arg("preserve_nan_values") = false,  // TODO: Remove preserve_nan_values argument after
                                                     // https://github.com/tenstorrent/tt-metal/issues/31406
            nb::arg("col_tilize") = false,
            nb::arg("enable_bfloat_opt") = false,
            nb::keep_alive<1, 4>(),  // test: matches other k_a
            nb::rv_policy::move,
            R"doc(
                +--------------+--------------------------------+
                | Argument     | Description                    |
                +==============+================================+
                | tensor       | dlpack compliant Tensor        |
                +--------------+--------------------------------+
                | data_type    | TT Tensor data type (optional) |
                +--------------+--------------------------------+
                | device       | TT device ptr (optional)       |
                +--------------+--------------------------------+
                | layout       | TT layout (optional)           |
                +--------------+--------------------------------+
                | mem_config   | TT memory_config (optional)    |
                +--------------+--------------------------------+
                | tile         | TT Tile Spec (optional)        |
                +--------------+--------------------------------+
                | cq_id        | TT Command Queue ID (optional) |
                +--------------+--------------------------------+
                | pad_value    | Padding value (optional)       |
                +--------------+--------------------------------+
                | mesh_mapper  | TT-NN Mesh Mapper (optional)    |
                +--------------+--------------------------------+
                | col_tilize   | Column-wise BFP tilize (false)  |
                +--------------+--------------------------------+

                Example of creating a TT Tensor from numpy tensor:

                .. code-block:: python

                    device = ttnn.open_device(device_id=0)
                    py_tensor = np.zeros((1, 1, 32, 32))
                    ttnn.Tensor(py_tensor, ttnn.bfloat16, device, ttnn.TILE_LAYOUT)
            )doc")
        .def_prop_ro("spec", [](const Tensor& self) { return self.tensor_spec(); })
        .def_prop_ro("shape", [](const Tensor& self) { return self.logical_shape(); })
        .def_prop_ro("padded_shape", [](const Tensor& self) { return self.padded_shape(); })
        .def_prop_ro("dtype", [](const Tensor& self) { return self.dtype(); })
        .def_prop_ro("layout", [](const Tensor& self) { return self.layout(); })
        .def_prop_ro("tile", [](const Tensor& self) { return self.tensor_spec().tile(); })
        .def(
            "deallocate",
            [](Tensor& self, bool force) { self.deallocate(force); },
            nb::arg("force") = false,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Deallocates all data of a tensor. This either deletes all host data or deallocates tensor data from device memory.
            )doc")
        .def(
            "to",
            [](const Tensor& self,
               MeshDevice* device,
               std::optional<const MemoryConfig>& mem_config,
               std::optional<ttnn::QueueId> cq_id) { return self.to_device(device, mem_config, cq_id); },
            nb::arg("device").noconvert(),
            nb::arg("mem_config").noconvert() = nb::none(),
            nb::arg("cq_id") = nb::none(),
            nb::keep_alive<0, 2>(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
            Move TT Tensor from host device to TT accelerator device.

            Only BFLOAT16 (in ROW_MAJOR or TILE layout) and BFLOAT8_B, BFLOAT4_B (in TILE layout) are supported on device.

            If ``arg1`` is not supplied, memory config from the source tensor will be used.

            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+
            | Argument  | Description                                     | Data type                  | Valid range           | Required |
            +===========+=================================================+============================+=======================+==========+
            | arg0      | MeshDevice to which tensor will be moved        | ttnn.MeshDevice            | TT accelerator device | Yes      |
            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+
            | arg1      | MemoryConfig of tensor of TT accelerator device | ttnn.MemoryConfig          |                       | No       |
            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+
            | arg2      | CQ ID of TT accelerator device to use           | uint8_t                    |                       | No       |
            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+

            .. code-block:: python

                tt_tensor = tt_tensor.to(tt_device)
        )doc")
        .def(
            "extract_shard",
            [](const Tensor& self, CoreCoord core) { return self.extract_shard(core); },
            nb::arg("core").noconvert(),
            nb::keep_alive<0, 2>(),  // orig
            // nb::keep_alive<0, 1>(), // does this work?
            R"doc(
            Move TT Tensor from host device to TT accelerator device.

            Only BFLOAT16 (in ROW_MAJOR or TILE layout) and BFLOAT8_B, BFLOAT4_B (in TILE layout) are supported on device.

            If ``arg1`` is not supplied, default ``MemoryConfig`` with ``interleaved`` set to ``True``.

            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+
            | Argument  | Description                                     | Data type                  | Valid range           | Required |
            +===========+=================================================+============================+=======================+==========+
            | arg0      | Core who's shard we want                        | ttnn.CoreCoord             | TT accelerator device | Yes      |
            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+


            .. code-block:: python

                tt_tensor = tt_tensor.to(tt_device)
        )doc")
        .def(
            "extract_shard",
            [](const Tensor& self, const uint32_t& core_id) { return self.extract_shard(core_id); },
            nb::arg("core_id").noconvert(),
            nb::keep_alive<0, 2>(),  // orig
            // nb::keep_alive<0, 1>(),
            R"doc(
            Move TT Tensor from host device to TT accelerator device.

            Only BFLOAT16 (in ROW_MAJOR or TILE layout) and BFLOAT8_B, BFLOAT4_B (in TILE layout) are supported on device.

            If ``arg1`` is not supplied, default ``MemoryConfig`` with ``interleaved`` set to ``True``.

            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+
            | Argument  | Description                                     | Data type                  | Valid range           | Required |
            +===========+=================================================+============================+=======================+==========+
            | arg0      | Core who's shard we want                        | uint32_t                   | TT accelerator device | Yes      |
            +-----------+-------------------------------------------------+----------------------------+-----------------------+----------+


            .. code-block:: python

                tt_tensor = tt_tensor.to(tt_device)
        )doc")
        .def(
            "cpu",
            [](const Tensor& self, bool blocking, std::optional<ttnn::QueueId> cq_id) {
                return self.cpu(blocking, cq_id);
            },
            nb::arg("blocking") = true,
            nb::arg("cq_id") = nb::none(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
            Move TT Tensor from TT accelerator device to host device.

            .. code-block:: python

                tt_tensor = tt_tensor.cpu()
        )doc")
        .def(
            "item",
            [](const Tensor& self) -> nb::object {
                TT_FATAL(
                    self.logical_volume() == 1,
                    "tensor.item() requires tensor to have exactly one element, but got {} elements",
                    self.logical_volume());
                auto dtype = self.dtype();
                auto get_scalar = [&]() -> std::variant<float, int32_t, uint32_t, uint16_t, uint8_t, int8_t> {
                    nb::gil_scoped_release release;
                    switch (dtype) {
                        case DataType::FLOAT32: return self.to_vector<float>()[0];
                        case DataType::BFLOAT16: return static_cast<float>(self.to_vector<bfloat16>()[0]);
                        case DataType::BFLOAT8_B:
                        case DataType::BFLOAT4_B: return self.to_vector<float>()[0];
                        case DataType::INT32: return self.to_vector<int32_t>()[0];
                        case DataType::INT8: return self.to_vector<int8_t>()[0];
                        case DataType::UINT32: return self.to_vector<uint32_t>()[0];
                        case DataType::UINT16: return self.to_vector<uint16_t>()[0];
                        case DataType::UINT8: return self.to_vector<uint8_t>()[0];
                        case DataType::FP8_E4M3: TT_THROW("FP8_E4M3 item() is not supported");
                        case DataType::INVALID: TT_THROW("Unsupported DataType");
                    }
                    TT_THROW("Unreachable");
                };
                return std::visit([](auto v) -> nb::object { return nb::cast(v); }, get_scalar());
            },
            // nb::rv_policy::copy,
            R"doc(
                 Extract the scalar value from a tensor containing exactly one element.

                 Similar to PyTorch's tensor.item(), this method returns the value of this tensor as a standard Python number.
                 This only works for tensors with one element.

                 Returns:
                     Python scalar: The scalar value contained in the tensor.

                 Raises:
                     RuntimeError: If the tensor doesn't contain exactly one element.

                 .. code-block:: python

                     # Create a tensor with one element
                     scalar_tensor = ttnn.from_torch(torch.tensor([3.14]), device=device)
                     value = scalar_tensor.item()  # Returns 3.14
             )doc")
        .def(
            "to",
            [](const Tensor& self, Layout target_layout) { return ttnn::to_layout(self, target_layout); },
            nb::arg("target_layout").noconvert(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
            Convert TT Tensor to provided memory layout. Available layouts conversions are:

            * ROW_MAJOR to TILE
            * TILE to ROW_MAJOR

            +-----------+-------------------------------------------------+----------------------------+--------------------------------+----------+
            | Argument  | Description                                     | Data type                  | Valid range                    | Required |
            +===========+=================================================+============================+================================+==========+
            | arg0      | Target memory layout                            | ttnn.Layout                | ROW_MAJOR, TILE                | Yes      |
            +-----------+-------------------------------------------------+----------------------------+--------------------------------+----------+

            .. code-block:: python

                tt_tensor = tt_tensor.to(ttnn.Layout.TILE)
        )doc")
        .def(
            "pad",
            [](const Tensor& self,
               const ttsl::SmallVector<uint32_t>& output_tensor_shape,
               const ttsl::SmallVector<uint32_t>& input_tensor_start,
               float pad_value) {
                return self.pad(ttnn::Shape(output_tensor_shape), ttnn::Shape(input_tensor_start), pad_value);
            },
            R"doc(
            Pad TT Tensor with given pad value ``arg2``.

            The input tensor must be on host and in ROW_MAJOR layout.

            Returns an output tensor that contains the input tensor at the given input tensor start indices ``arg1`` and the padded value everywhere else.

            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+
            | Argument            | Description                                          | Data type    | Valid range                                         | Required |
            +=====================+======================================================+==============+=====================================================+==========+
            | arg0                | Shape of output tensor                               | List[int[4]] |                                                     | Yes      |
            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+
            | arg1                | Start indices to place input tensor in output tensor | List[int[4]] | Values along each dim must be                       | Yes      |
            |                     |                                                      |              |                                                     |          |
            |                     |                                                      |              | <= (output_tensor_shape[i] - input_tensor_shape[i]) |          |
            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+
            | arg2                | Value to pad input tensor                            | float        |                                                     | Yes      |
            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+

            .. code-block:: python

                input_tensor_shape = [1, 1, 3, 3]
                output_tensor_shape = [1, 2, 5, 5]
                input_tensor_start = [0, 1, 1, 1]
                pad_value = 0

                inp = torch.Tensor(
                    [ 1, 2, 3,
                    4, 5, 6,
                    7, 8, 9 ]
                )
                tt_tensor = ttnn.Tensor(
                    inp.tolist(),
                    input_tensor_shape,
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                )
                tt_tensor_padded = tt_tensor.pad(output_tensor_shape, input_tensor_start, pad_value)

                print("Input tensor:")
                print(tt_tensor)
                print("\nPadded tensor:")
                print(tt_tensor_padded)

            Example output:

            .. code-block::

                Input tensor:
                [ [[[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]]] dtype=bfloat16 ]

                Padded tensor:
                [ [[[0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]],

                    [[0, 0, 0, 0, 0],
                    [0, 1, 2, 3, 0],
                    [0, 4, 5, 6, 0],
                    [0, 7, 8, 9, 0],
                    [0, 0, 0, 0, 0]]] dtype=bfloat16 ]
        )doc")
        .def(
            "unpad",
            [](const Tensor& self,
               const ttsl::SmallVector<uint32_t>& output_tensor_start,
               const ttsl::SmallVector<uint32_t>& output_tensor_end) {
                return self.unpad(ttnn::Shape(output_tensor_start), ttnn::Shape(output_tensor_end));
            },
            R"doc(
            Unpad this TT Tensor.

            This tensor must be on host and in ROW_MAJOR layout.

            Returns an output tensor from output tensor start indices ``arg0`` to output tensor end indices ``arg1`` (inclusive) of the input tensor.

            +---------------------+----------------------------------------------+--------------+-----------------------------------------------------+----------+
            | Argument            | Description                                  | Data type    | Valid range                                         | Required |
            +=====================+==============================================+==============+=====================================================+==========+
            | arg0                | Start indices of input tensor                | List[int]    | Values along each dim must be                       | Yes      |
            |                     |                                              |              |                                                     |          |
            |                     |                                              |              | < input_tensor_shape[i] and <= output_tensor_end[i] |          |
            +---------------------+----------------------------------------------+--------------+-----------------------------------------------------+----------+
            | arg1                | End indices of input tensor in output tensor | List[int]    | Values along each dim must be                       | Yes      |
            |                     |                                              |              |                                                     |          |
            |                     |                                              |              | < input_tensor_shape[i]                             |          |
            +---------------------+----------------------------------------------+--------------+-----------------------------------------------------+----------+

            .. code-block:: python

                input_tensor_shape = [1, 1, 5, 5]
                output_tensor_start = [0, 0, 1, 1]
                output_tensor_end = [0, 0, 3, 3]

                inp = torch.Tensor(
                    [ 0, 0, 0, 0, 0,
                    0, 1, 2, 3, 0,
                    0, 4, 5, 6, 0,
                    0, 7, 8, 9, 0,
                    0, 0, 0, 0, 0 ]
                )
                tt_tensor = ttnn.Tensor(
                    inp.tolist(),
                    input_tensor_shape,
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                )
                tt_tensor_unpadded = tt_tensor.unpad(output_tensor_start, output_tensor_end)

                print("Input tensor:")
                print(tt_tensor)
                print("\nUnpadded tensor:")
                print(tt_tensor_unpadded)

            Example output:

            .. code-block::

                Input tensor:
                [ [[[0, 0, 0, 0, 0],
                    [0, 1, 2, 3, 0],
                    [0, 4, 5, 6, 0],
                    [0, 7, 8, 9, 0],
                    [0, 0, 0, 0, 0]]] dtype=bfloat16 ]

                Unpadded tensor:
                [ [[[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]]] dtype=bfloat16 ]
        )doc")
        .def(
            "pad_to_tile", [](const Tensor& self, float pad_value) { return self.pad_to_tile(pad_value); }, R"doc(
            Pads TT Tensor with given pad value ``arg0``.

            The input tensor must be on host and in ROW_MAJOR layout.

            Returns an output tensor that contains the input tensor padded with the padded value in the last two dims to multiples of 32.

            Padding will be added to the right and bottom of the tensor.

            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+
            | Argument            | Description                                          | Data type    | Valid range                                         | Required |
            +=====================+======================================================+==============+=====================================================+==========+
            | arg0                | Value to pad input tensor                            | float        |                                                     | Yes      |
            +---------------------+------------------------------------------------------+--------------+-----------------------------------------------------+----------+

            .. code-block:: python

                input_tensor_shape = [1, 1, 3, 3]
                pad_value = 0

                inp = torch.Tensor(
                    [ 1, 2, 3,
                    4, 5, 6,
                    7, 8, 9 ]
                )
                tt_tensor = ttnn.Tensor(
                    inp.tolist(),
                    input_tensor_shape,
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                )
                tt_tensor_padded = tt_tensor.pad_to_tile(pad_value)

                print("Input tensor:")
                print(tt_tensor)
                print("\nPadded tensor:")
                print(tt_tensor_padded)

            Example output:

            .. code-block::

                Input tensor:
                [ [[[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]]] dtype=bfloat16 ]

                Padded tensor:
                [ [[[1, 2, 3, 0, ..., 0],
                    [4, 5, 6, 0, ..., 0],
                    [7, 8, 9, 0, ..., 0],
                    [0, 0, 0, 0, ..., 0],
                    ...,
                    [0, 0, 0, 0, ..., 0]]] dtype=bfloat16 ]
        )doc")
        .def(
            "unpad_from_tile",
            [](const Tensor& self, const ttsl::SmallVector<uint32_t>& output_tensor_shape) {
                return self.unpad_from_tile(ttnn::Shape(output_tensor_shape));
            },
            R"doc(
            Unpads TT Tensor from given input tensor ``arg0``.

            The input tensor must be on host and in ROW_MAJOR layout.

            This function expects the real data to aligned on the top left of the tensor.

            Returns an output tensor with padding removed from the right and bottom of the input tensor.

            +---------------------+----------------------------------------------+--------------+------------------------------------------------------------------------------+----------+
            | Argument            | Description                                  | Data type    | Valid range                                                                  | Required |
            +=====================+==============================================+==============+==============================================================================+==========+
            | arg0                | Shape of output tensor                       | List[int[4]] | All dims must match the input tensor dims apart from the last two dims.      | Yes      |
            |                     |                                              |              |                                                                              |          |
            |                     |                                              |              | Last two dims have the following restrictions:                               |          |
            |                     |                                              |              |                                                                              |          |
            |                     |                                              |              | input_tensor_shape[i] must be a multiple of 32                               |          |
            |                     |                                              |              |                                                                              |          |
            |                     |                                              |              | input_tensor_shape[i] - 32 < output_tensor_shape[i] <= input_tensor_shape[i] |          |
            +---------------------+----------------------------------------------+--------------+------------------------------------------------------------------------------+----------+


            .. code-block:: python

                input_tensor_shape = [1, 1, 32, 32]
                output_tensor_shape = [1, 1, 3, 3]

                inp = torch.arange(start=1.0, end=10.0).reshape(1, 1, 3, 3)
                inp = torch.nn.functional.pad(inp, [0, input_tensor_shape[3] - inp.shape[3], 0, input_tensor_shape[2] - inp.shape[2]]).reshape(-1)
                tt_tensor = ttnn.Tensor(
                    inp.tolist(),
                    input_tensor_shape,
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                )
                tt_tensor_unpadded = tt_tensor.unpad_from_tile(output_tensor_shape)

                print("Input tensor:")
                print(tt_tensor)
                print("\nUnpadded tensor:")
                print(tt_tensor_unpadded)

            Example output:

            .. code-block::

                Input tensor:
                [ [[[1, 2, 3, 0, ..., 0],
                    [4, 5, 6, 0, ..., 0],
                    [7, 8, 9, 0, ..., 0],
                    [0, 0, 0, 0, ..., 0],
                    ...,
                    [0, 0, 0, 0, ..., 0]]] dtype=bfloat16 ]

                Unpadded tensor:
                [ [[[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]]] dtype=bfloat16 ]
        )doc")
        .def(
            "__repr__", [](const Tensor& self) { return ttnn::to_string(self); }, R"doc(
            Prints the tensor as list of nested lists. Number of levels of nesting is equal to tensor rank.

            .. code-block:: python

                print(tt_tensor)

            Example output for a rank 4 TT Tensor with shape (1, 1, 32, 32):

            .. code-block::

                [ [[[0.220703, 0.839844, 0.960938, ..., 0.378906, 0.507812],
                [0.03125, 0.511719, 0.0407715, ..., 0.945312, 0.671875],
                ...
                [0.433594, 0.165039, 0.980469, ..., , 0.349609]]] dtype=bfloat16 ]

        )doc")
        .def(
            // TODO: Rename to physical_volume
            "volume",
            [](const Tensor& self) { return self.physical_volume(); },
            R"doc(
            Get the volume of the tensor.

            .. code-block:: python

                volume = tt_tensor.physical_volume()

        )doc")
        .def(
            "logical_volume",
            [](const Tensor& self) { return self.logical_volume(); },
            R"doc(
            Get the logical volume of the tensor.

            .. code-block:: python

                volume = tt_tensor.logical_volume()

        )doc")
        .def(
            "storage_type",
            [](const Tensor& self) { return self.storage_type(); },
            R"doc(
            Check if the tensor is on host

            .. code-block:: python

                storage_type = tt_tensor.storage_type()

        )doc")
        .def(
            "device",
            [](const Tensor& self) { return dynamic_cast<MeshDevice*>(self.device()); },
            R"doc(
            Get the device of the tensor.

            .. code-block:: python

                device = tt_tensor.device()

        )doc",
            nb::rv_policy::reference)
        .def(
            "devices",
            [](const Tensor& self) { return std::vector<MeshDevice*>{dynamic_cast<MeshDevice*>(self.device())}; },
            R"doc(
            Get devices tensor is mapped on to.

            .. code-block:: python

                devices = tt_tensor.devices()

        )doc",
            nb::rv_policy::reference)
        .def(
            "to_torch_with_padded_shape",
            [](const Tensor& self) -> nb::ndarray<nb::pytorch> {
                using namespace CMAKE_UNIQUE_NAMESPACE;

                auto buffer = [&] {
                    nb::gil_scoped_release release;
                    return convert_to_row_major_host_buffer(self, /*padded_output=*/true);
                }();
                return convert_tt_tensor_to_framework_tensor<nb::pytorch>(buffer);
            },
            nb::rv_policy::take_ownership,
            R"doc(
            Convert tensor to torch tensor using legacy padded shape.
            WARNING: Will be deprecated soon!

            The tensor must be on host when calling this function.

            .. code-block:: python

                data = tt_tensor.cpu().to_torch_with_padded_shape() # move TT Tensor to host and convert it to torch tensor

        )doc")
        .def(
            "to_torch",
            [](const Tensor& self, const ttnn::distributed::MeshToTensor* mesh_composer) -> nb::ndarray<nb::pytorch> {
                using namespace CMAKE_UNIQUE_NAMESPACE;
                auto buffer = [&] {
                    nb::gil_scoped_release release;
                    return mesh_composer ? convert_to_row_major_host_buffer(self, *mesh_composer)
                                         : convert_to_row_major_host_buffer(self, /*padded_output=*/false);
                }();
                return convert_tt_tensor_to_framework_tensor<nb::pytorch>(buffer);
            },
            nb::rv_policy::take_ownership,
            nb::arg("mesh_composer") = nullptr,
            R"doc(
            Convert tensor to torch tensor.

            The tensor must be on host when calling this function.

            .. code-block:: python

                data = tt_tensor.cpu().to_torch() # move TT Tensor to host and convert it to torch tensor

        )doc")
        .def(
            "to_numpy",
            [](const Tensor& self, const ttnn::distributed::MeshToTensor* mesh_composer) -> nb::ndarray<nb::numpy> {
                using namespace CMAKE_UNIQUE_NAMESPACE;

                auto buffer = [&] {
                    nb::gil_scoped_release release;
                    return mesh_composer ? convert_to_row_major_host_buffer(self, *mesh_composer)
                                         : convert_to_row_major_host_buffer(self, /*padded_output=*/false);
                }();
                return convert_tt_tensor_to_framework_tensor<nb::numpy>(buffer);
            },
            nb::rv_policy::take_ownership,
            nb::arg("mesh_composer") = nullptr,
            R"doc(
            Convert tensor to numpy tensor.

            The tensor must be on host when calling this function.

            .. code-block:: python

                data = tt_tensor.cpu().to_numpy() # move TT Tensor to host and convert it to numpy tensor

        )doc")
        .def(
            "host_buffer",
            [](Tensor& self) -> DistributedHostBuffer {
                TT_FATAL(self.storage_type() == StorageType::HOST, "Tensor must be on host to access host_buffer");
                return self.host_storage().buffer();
            },
            nb::rv_policy::reference_internal,
            R"doc(
            Get the underlying host buffer.

            The tensor must be on the cpu when calling this function.

            .. code-block:: python

                buffer = tt_tensor.cpu().host_buffer() # move TT Tensor to host and get the buffer

        )doc")
        .def(
            "buffer_address",
            [](const Tensor& self) -> uint32_t {
                TT_FATAL(is_device_tensor(self), "{} doesn't support buffer_address method", self.storage_type());
                TT_FATAL(self.is_allocated(), "Tensor is not allocated.");
                TT_FATAL(
                    !experimental::per_core_allocation::is_per_core_allocation(
                        self.mesh_buffer().device_local_config().sharding_args),
                    "Per-core allocated tensors do not have a single address. Use "
                    "experimental_per_core_buffer_address(device_coord, core) instead.");
                return self.mesh_buffer().address();
            },
            R"doc(
            Get the address of the underlying buffer.

            The tensor must be on the single device when calling this function.

            .. code-block:: python

                address = tt_tensor.buffer_address()

        )doc")
        .def(
            "device_coords",
            [](const Tensor& self) -> std::vector<tt::tt_metal::distributed::MeshCoordinate> {
                TT_FATAL(is_device_tensor(self), "{} doesn't support device_coords", self.storage_type());
                const auto coords = self.device_storage().get_coords();
                return {coords.begin(), coords.end()};
            },
            R"doc(
            The mesh coordinates this tensor's storage spans.

            One entry for a single-device tensor (whichever coordinate it was built at), and one
            per device for a mesh tensor, in row-major order. Use it to name a device when
            querying per-(device, core) state:

            .. code-block:: python

                addr = t.experimental_per_core_buffer_address(t.device_coords()[0], core)
                per_dev = [t.experimental_per_core_buffer_address(c, core) for c in t.device_coords()]

        )doc")
        .def(
            "experimental_per_core_buffer_address",
            [](const Tensor& self,
               const tt::tt_metal::distributed::MeshCoordinate& device_coord,
               const CoreCoord& core) -> uint32_t {
                TT_FATAL(
                    is_device_tensor(self),
                    "{} doesn't support experimental_per_core_buffer_address",
                    self.storage_type());
                TT_FATAL(self.is_allocated(), "Tensor is not allocated.");
                return experimental::per_core_allocation::get_per_core_address(self.mesh_buffer(), device_coord, core);
            },
            nb::arg("device_coord"),
            nb::arg("core"),
            R"doc(
            Get the per-(device, core) L1 address for a core on a specific mesh device
            (experimental per-core allocation).

            Per-core allocation gives a different address per (device, core), so this is the
            correct query for a multi-device tensor.

            .. code-block:: python

                address = tt_tensor.experimental_per_core_buffer_address(
                    ttnn.MeshCoordinate(0, 1), ttnn.CoreCoord(0, 0))

        )doc")
        .def(
            "is_per_core_allocated",
            [](const Tensor& self) -> bool {
                if (!is_device_tensor(self) || !self.is_allocated()) {
                    return false;
                }
                return experimental::per_core_allocation::is_per_core_allocation(
                    self.mesh_buffer().device_local_config().sharding_args);
            },
            R"doc(
            Returns True if this tensor was allocated with experimental per-core L1 allocation.

            Per-core allocated tensors have a different physical address per (device, core), so
            they cannot be queried with ``buffer_address()``. Use this property to branch between
            ``buffer_address()`` and ``experimental_per_core_buffer_address(device_coord, core)``.

            .. code-block:: python

                if tensor.is_per_core_allocated():
                    addr = tensor.experimental_per_core_buffer_address(tensor.device_coords()[0], core)
                else:
                    addr = tensor.buffer_address()

        )doc")
        .def(
            "buffer_page_size",
            [](const Tensor& self) -> uint32_t {
                TT_FATAL(self.is_allocated(), "Tensor is not allocated.");
                return self.mesh_buffer().page_size();
            },
            R"doc(
            Get the page size of the underlying buffer in bytes.

            For tiled tensors, this is the tile size. For row-major tensors,
            this is the stick size (width * element_size).

            The tensor must be on device.
        )doc")
        .def(
            "buffer_num_pages",
            [](const Tensor& self) -> uint32_t {
                TT_FATAL(self.is_allocated(), "Tensor is not allocated.");
                return self.mesh_buffer().num_pages();
            },
            R"doc(
            Get the number of pages in the underlying buffer.

            For tiled tensors, this is the number of tiles.
            For row-major tensors, this is the number of sticks (rows).

            The tensor must be on device.
        )doc")
        .def(
            "buffer_aligned_page_size",
            [](const Tensor& self) -> uint32_t {
                TT_FATAL(self.is_allocated(), "Tensor is not allocated.");
                auto* ref_buffer = self.mesh_buffer().get_reference_buffer();
                TT_FATAL(ref_buffer != nullptr, "Could not get reference buffer.");
                return ref_buffer->aligned_page_size();
            },
            R"doc(
            Get the aligned page size of the underlying buffer in bytes.

            This is the page size rounded up to the buffer's alignment requirement
            (e.g., DRAM alignment). Used for efficient DMA transfers.

            The tensor must be on device.
        )doc")
        .def(
            "element_size",
            [](const Tensor& self) -> uint32_t {
                return tt::datum_size(datatype_to_dataformat_converter(self.dtype()));
            },
            R"doc(
            Get the size of a single element in bytes for this tensor's data type.

            Returns:
                int: Element size in bytes (e.g., 2 for bfloat16, 4 for float32).
        )doc")
        .def(
            "buffer_unique_id",
            [](const Tensor& self) -> std::optional<size_t> {
                if (!is_device_tensor(self) || !self.is_allocated()) {
                    return std::nullopt;
                }
                auto* backing = self.device_storage().get_root_mesh_buffer().get_backing_buffer();
                if (!backing) {
                    return std::nullopt;
                }
                return backing->unique_id();
            },
            R"doc(
            Get the unique ID of this tensor's root backing device buffer, or
            None if the tensor is not on device / not allocated. Views return
            the ID of the buffer that owns their device memory. This ID matches
            the IDs reported by the unsafe-allocation tracker.
        )doc")
        .def(
            "get_layout", [](const Tensor& self) { return self.layout(); }, R"doc(
            Get memory layout of TT Tensor.

            .. code-block:: python

                layout = tt_tensor.layout()

        )doc")
        .def(
            "get_tile", [](const Tensor& self) { return self.tensor_spec().tile(); }, R"doc(
            Get tile dims of TT Tensor.

            .. code-block:: python

                tile = tt_tensor.get_tile()

        )doc")
        .def(
            "memory_config", [](const Tensor& self) { return self.memory_config(); }, R"doc(
            Get buffer type of TT Tensor.

            .. code-block:: python

                memory_config = tt_tensor.memory_config()

        )doc")
        .def(
            "is_allocated", [](const Tensor& self) { return self.is_allocated(); }, R"doc(
            Check if TT Tensor is allocated.

            .. code-block:: python

                is_sharded = tt_tensor.is_sharded()

        )doc")
        .def(
            "is_sharded", [](const Tensor& self) { return self.is_sharded(); }, R"doc(
            Check if TT Tensor is sharded.

            .. code-block:: python

                is_sharded = tt_tensor.is_sharded()

        )doc")
        .def(
            "get_dtype", [](const Tensor& self) { return self.dtype(); }, R"doc(
            Get dtype of TT Tensor.

            .. code-block:: python

                dtype = tt_tensor.dtype()
        )doc")
        .def(
            "reshape",
            [](Tensor& self, int N, int C, int H, int W) {
                return ttnn::reshape(self, ttsl::SmallVector<int>{N, C, H, W});
            },
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Reshapes TT tensor

                .. code-block:: python

                    reshaped_tensor = tt_tensor.reshape(N, C, H, W)
            )doc")
        .def(
            "reshape",
            [](Tensor& self, const ttnn::Shape& shape) -> Tensor { return ttnn::reshape(self, shape); },
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Reshapes TT tensor

                .. code-block:: python

                    reshaped_tensor = tt_tensor.reshape((4, 3, 32))
            )doc")
        .def(
            "reshape",
            [](Tensor& self, const ttsl::SmallVector<int32_t>& shape) -> Tensor { return ttnn::reshape(self, shape); },
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Reshapes TT tensor

                .. code-block:: python

                    reshaped_tensor = tt_tensor.reshape((4, -1, 32))
            )doc")
        .def(
            "to_list",
            [](Tensor& self) -> nb::object {
                using namespace ttnn::tensor_impl;
                return dispatch(self.dtype(), [&]<typename T>() -> nb::object {
                    const auto& logical_shape = self.logical_shape();
                    auto shape_vec = CMAKE_UNIQUE_NAMESPACE::ttnn_shape_to_ndarray(logical_shape);

                    auto compat_dtype = get_dtype_from_ttnn_datatype(self.dtype());

                    // convert bfloat to float32
                    if (compat_dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bfloat)) {
                        compat_dtype.code = static_cast<uint8_t>(nb::dlpack::dtype_code::Float);
                        compat_dtype.bits = 32;
                    }

                    // TODO: move to
                    auto data_vec = [&self]() {
                        if constexpr (
                            std::is_same_v<T, bfloat8_b> || std::is_same_v<T, bfloat4_b> ||
                            std::is_same_v<T, bfloat16>) {
                            return self.to_vector<float>();
                        } else if constexpr (std::is_same_v<T, float8_e4m3>) {
                            // to_vector<float>() doesn't yet handle FP8 source (see
                            // host_tensor_factory.cpp::to_vector_float). Until that gains an
                            // FP8 case, to_list() on an FP8 tensor isn't wired up. Print path
                            // (Tensor::__repr__) still works via the to_dtype float pivot in
                            // ttnn/core/tensor/tensor_impl.cpp.
                            TT_THROW("Tensor.to_list(): FP8_E4M3 is not supported");
                            return self.to_vector<float>();  // unreachable, satisfies return type
                        } else {
                            return self.to_vector<T>();
                        }
                    }();

                    auto builtin = nb::module_::import_("builtins");
                    auto arr = nb::ndarray<nb::array_api>(
                        data_vec.data(),
                        shape_vec.size(),
                        shape_vec.data(),
                        nb::find(&self),
                        nullptr,
                        compat_dtype,
                        nb::device::cpu::value,
                        0,
                        nb::c_contig::value);

                    // builtin memoryview has a tolist, so just call that.
                    return builtin.attr("memoryview")(arr.cast()).attr("tolist")();
                });
            },
            R"doc(
                Return TT tensor values as python list

                .. code-block:: python

                    py_list = tt_tensor.to_list()
            )doc")
        .def(
            "tensor_topology",
            [](const Tensor& self) { return self.tensor_topology(); },
            nb::rv_policy::reference_internal,
            R"doc(
                Get the topology of the tensor.

                .. code-block:: python

                    topology = tt_tensor.tensor_topology()
            )doc")
        .def(
            "update_tensor_topology",
            [](Tensor& self, const tt::tt_metal::TensorTopology& topology) { self.update_tensor_topology(topology); },
            nb::arg("topology"),
            R"doc(
                Update the topology of the tensor.

                .. code-block:: python

                    tt_tensor.update_tensor_topology(new_topology)
            )doc")
        .def_prop_rw(
            "tensor_id",
            [](const Tensor& self) { return self.tensor_id; },
            [](Tensor& self, std::size_t tensor_id) { self.tensor_id = tensor_id; });

    mod.def(
        "experimental_write_device_region",
        [](Tensor& tensor,
           const nb::ndarray<nb::array_api, const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>& bytes,
           const tt::tt_metal::distributed::MeshCoordinate& coord,
           DeviceAddr offset,
           uint8_t cq_id,
           bool all_devices) {
            TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "Expected a device tensor");
            const auto& buffer = tensor.device_storage().get_mesh_buffer();
            auto& queue = buffer.device()->mesh_command_queue(cq_id);
            TT_FATAL(buffer.device()->is_fast_dispatch(), "Region writes require fast dispatch");
            TT_FATAL(
                buffer.global_layout() == tt::tt_metal::distributed::MeshBufferLayout::REPLICATED,
                "Region writes require a replicated MeshBuffer (TTNN device sharding is supported)");
            TT_FATAL(
                tt::tt_metal::distributed::MeshCoordinateRange(buffer.device()->shape()).contains(coord),
                "Coordinate is outside the device mesh");
            TT_FATAL(buffer.device()->is_local(coord), "Region writes require a local device coordinate");
            TT_FATAL(bytes.size() > 0, "Region payload must not be empty");
            TT_FATAL(offset <= buffer.device_local_size(), "Region offset exceeds device buffer");
            TT_FATAL(bytes.size() <= buffer.device_local_size() - offset, "Region exceeds device buffer");
            TT_FATAL(offset % buffer.page_size() == 0, "Region offset must be page aligned");
            TT_FATAL(bytes.size() % buffer.page_size() == 0, "Region size must be page aligned");
            // Blocking completion keeps the borrowed host payload alive until DMA completes.
            queue.enqueue_write_shard_to_sub_grid(
                buffer,
                bytes.data(),
                all_devices ? tt::tt_metal::distributed::MeshCoordinateRange(buffer.device()->shape())
                            : tt::tt_metal::distributed::MeshCoordinateRange(coord),
                /*blocking=*/true,
                BufferRegion(offset, bytes.size()));
        },
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("tensor"),
        nb::arg("bytes"),
        nb::arg("coord"),
        nb::arg("offset"),
        nb::arg("cq_id") = 0,
        nb::arg("all_devices") = false,
        R"doc(Write packed, page-aligned bytes into one device shard and wait for completion.

The offset is in the device buffer's host page order, including for DRAM-sharded
buffers. The caller must keep the destination region unused by in-flight kernels.
Writes cannot be issued during trace capture. A separate command queue may be used
after capture, with ordering and synchronization managed by the caller.
With all_devices=True the same payload is submitted concurrently to all local
mesh coordinates before waiting once. Native mesh-sharded buffers are rejected;
TTNN tensors sharded across DRAM banks remain supported.
Fast dispatch is required because the slow-dispatch path uses a different source-offset contract.
The GIL is released during this call. Do not mutate the payload or any aliases,
free the destination, or close its mesh concurrently; argument owners are held
until the blocking write completes.
)doc");

    mod.def(
        "experimental_write_device_regions",
        [](const std::vector<Tensor>& tensors,
           const std::vector<nb::ndarray<nb::array_api, const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>&
               payloads,
           const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
           const std::vector<DeviceAddr>& offsets,
           uint8_t cq_id,
           bool released_wait) {
            TT_FATAL(
                tensors.size() == payloads.size() && tensors.size() == coords.size() &&
                    tensors.size() == offsets.size(),
                "Region batch lists must have equal lengths");
            TT_FATAL(!tensors.empty(), "Region batch must not be empty");
            tt::tt_metal::distributed::MeshDevice* mesh_device = nullptr;
            // Validate the entire batch before submitting any transfer. Tensor and ndarray
            // argument owners remain alive through finish; no Python API is used here.
            for (size_t i = 0; i < tensors.size(); ++i) {
                const auto& tensor = tensors[i];
                TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "Expected a device tensor");
                const auto& buffer = tensor.device_storage().get_mesh_buffer();
                if (mesh_device == nullptr) {
                    mesh_device = buffer.device();
                }
                TT_FATAL(buffer.device() == mesh_device, "Region batch requires the same MeshDevice for every tensor");
                TT_FATAL(mesh_device->is_fast_dispatch(), "Region writes require fast dispatch");
                TT_FATAL(
                    buffer.global_layout() == tt::tt_metal::distributed::MeshBufferLayout::REPLICATED,
                    "Region writes require a replicated MeshBuffer (TTNN device sharding is supported)");
                TT_FATAL(
                    tt::tt_metal::distributed::MeshCoordinateRange(mesh_device->shape()).contains(coords[i]),
                    "Coordinate is outside the device mesh");
                TT_FATAL(mesh_device->is_local(coords[i]), "Region writes require a local device coordinate");
                TT_FATAL(payloads[i].size() > 0, "Region payload must not be empty");
                TT_FATAL(offsets[i] <= buffer.device_local_size(), "Region offset exceeds device buffer");
                TT_FATAL(payloads[i].size() <= buffer.device_local_size() - offsets[i], "Region exceeds device buffer");
                TT_FATAL(buffer.page_size() > 0, "Region writes require a nonzero page size");
                TT_FATAL(offsets[i] % buffer.page_size() == 0, "Region offset must be page aligned");
                TT_FATAL(payloads[i].size() % buffer.page_size() == 0, "Region size must be page aligned");
                for (size_t j = 0; j < i; ++j) {
                    if (&tensors[j].device_storage().get_mesh_buffer() == &buffer && coords[j] == coords[i]) {
                        TT_FATAL(
                            offsets[i] >= offsets[j] + payloads[j].size() ||
                                offsets[j] >= offsets[i] + payloads[i].size(),
                            "Region batch destinations overlap");
                    }
                }
            }
            auto& queue = mesh_device->mesh_command_queue(cq_id);
            TT_FATAL(!queue.trace_id().has_value(), "Writes are not supported during trace capture");
            struct BufferWrites {
                std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buffer;
                std::vector<tt::tt_metal::distributed::ShardDataTransfer> transfers;
            };
            std::vector<BufferWrites> groups;
            for (size_t i = 0; i < tensors.size(); ++i) {
                const auto& buffer = tensors[i].device_storage().get_mesh_buffer();
                size_t group_index = 0;
                while (group_index < groups.size() && groups[group_index].buffer.get() != &buffer) {
                    ++group_index;
                }
                if (group_index == groups.size()) {
                    // Alias an owning Tensor, rather than constructing a non-owning buffer pointer.
                    auto owner = std::make_shared<Tensor>(tensors[i]);
                    auto* owned_buffer =
                        const_cast<tt::tt_metal::distributed::MeshBuffer*>(&owner->device_storage().get_mesh_buffer());
                    groups.push_back({std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>(owner, owned_buffer), {}});
                }
                tt::tt_metal::distributed::ShardDataTransfer transfer(coords[i]);
                transfer.host_data(const_cast<uint8_t*>(payloads[i].data()));
                transfer.region(BufferRegion(offsets[i], payloads[i].size()));
                groups[group_index].transfers.push_back(std::move(transfer));
            }
            auto complete = [&]() {
                if (released_wait) {
                    queue.finish_wait_released();
                } else {
                    queue.finish();
                }
            };
            try {
                for (const auto& group : groups) {
                    // One submission schedules all coordinates onto their device workers before waiting.
                    queue.enqueue_write_shards(group.buffer, group.transfers, /*blocking=*/false);
                }
            } catch (...) {
                // Drain any already submitted writes before borrowed payload owners unwind.
                complete();
                throw;
            }
            complete();
        },
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("tensors"),
        nb::arg("payloads").noconvert(),
        nb::arg("coords"),
        nb::arg("offsets"),
        nb::arg("cq_id") = 0,
        nb::arg("released_wait") = false,
        R"doc(Write distinct packed regions with one completion fence across a single mesh queue.

All lists must be nonempty and have equal lengths. All tensors must belong to the
same fast-dispatch MeshDevice and have replicated global buffers. Coordinates,
bounds and page alignment are validated for every entry before any write starts.
Destination regions must be inactive in all in-flight kernels and disjoint,
including across aliases. Same-buffer list order is preserved; ordering between
different buffers is unspecified because writes are grouped by destination buffer.
Trace capture is unsupported.

The GIL is released while writes run. Payload array owners and tensor arguments
remain alive until completion, but callers must not mutate any payload array or
its aliases, free destinations, or close the mesh concurrently with this call.

released_wait is off by default and then this calls finish(). When it is true,
the completion sleep drops the mesh API mutex and still updates queue ownership.
)doc");

    mod.def(
        "experimental_to_single_device",
        [](const Tensor& host_tensor,
           tt::tt_metal::distributed::MeshDevice* mesh_device,
           const tt::tt_metal::distributed::MeshCoordinate& coord,
           const MemoryConfig& mem_config) -> Tensor {
            TT_FATAL(
                host_tensor.storage_type() == StorageType::HOST, "experimental_to_single_device expects a host tensor");

            auto tensor_spec = tt::tt_metal::TensorSpec(
                host_tensor.logical_shape(),
                TensorLayout(host_tensor.dtype(), host_tensor.tensor_spec().page_config(), mem_config));

            TT_FATAL(
                experimental::per_core_allocation::is_per_core_allocation(tensor_spec.compute_buffer_sharding_args()),
                "experimental_to_single_device requires per-core allocation sharding config");

            auto mesh_buffer = experimental::per_core_allocation::create_on_single_device(
                tt::tt_metal::distributed::ReplicatedBufferConfig{
                    .size = tensor_spec.compute_packed_buffer_size_bytes()},
                tt::tt_metal::distributed::DeviceLocalBufferConfig{
                    .page_size = tensor_spec.compute_page_size_bytes(),
                    .buffer_type = mem_config.buffer_type(),
                    .sharding_args = tensor_spec.compute_buffer_sharding_args(),
                },
                mesh_device,
                coord);

            const auto& host_storage = host_tensor.host_storage();
            TT_FATAL(
                host_storage.buffer().shape() == tt::tt_metal::distributed::MeshShape(1, 1),
                "experimental_to_single_device expects a single-shard host tensor, got shape ({}, {})",
                host_storage.buffer().shape()[0],
                host_storage.buffer().shape()[1]);
            auto host_buffer = host_storage.buffer().get_shard(tt::tt_metal::distributed::MeshCoordinate(0, 0));
            TT_FATAL(host_buffer.has_value(), "Host tensor has no data");
            TT_FATAL(
                host_buffer->view_bytes().size() == tensor_spec.compute_packed_buffer_size_bytes(),
                "Host data size ({}) does not match expected packed buffer size ({})",
                host_buffer->view_bytes().size(),
                tensor_spec.compute_packed_buffer_size_bytes());

            tt::tt_metal::distributed::ShardDataTransfer transfer{coord};
            transfer.host_data(host_buffer->view_bytes().data());
            transfer.region(BufferRegion(0, host_buffer->view_bytes().size()));

            mesh_device->mesh_command_queue().enqueue_write_shards(mesh_buffer, {transfer}, /*blocking=*/true);

            tt::tt_metal::TensorTopology topology(
                tt::tt_metal::distributed::MeshShape(1, 1),
                {tt::tt_metal::distributed::MeshMapperConfig::Replicate{}},
                {coord});
            DeviceStorage device_storage(
                mesh_tensor_from_buffer_with_topology(std::move(*mesh_buffer), tensor_spec, std::move(topology)),
                {coord});
            return Tensor(std::move(device_storage));
        },
        nb::arg("host_tensor"),
        nb::arg("mesh_device"),
        nb::arg("coord"),
        nb::arg("memory_config"),
        R"doc(
        Write a host tensor to a single device within a mesh (experimental per-core allocation).
        Allocates on the target device's own allocator and writes data.
    )doc");

    mod.def(
        "get_optimal_worker_cores_for_sharded_tensor",
        &ttnn::get_optimal_worker_cores_for_sharded_tensor,
        nb::arg("tensor"),
        nb::arg("noc") = tt::tt_metal::NOC::RISCV_0_default,
        R"doc(
            Returns the optimal worker cores on which to launch programs and kernels for a sharded tensor.
            These are the worker cores that will allow the program to maximize its use of shard data locality and reduce NoC traffic.

            For L1-sharded tensors, returns the cores that hold shards in shard-orientation order.
            For DRAM-sharded tensors, returns the optimal Tensix worker core for each DRAM bank
            (in shard-orientation order) that holds shards.

            Args:
                tensor: A sharded device tensor (legacy 2D or ND sharded).
                noc: Which NOC to use for optimal DRAM to worker core mapping (relevant only for DRAM-sharded tensors, default NOC_0).

            Returns:
                List of worker CoreCoords in shard-orientation order.

            Example:
                >>> cores = ttnn.get_optimal_worker_cores_for_sharded_tensor(sharded_tensor)
                >>> # cores will have a list of CoreCoords in shard-orientation order. These are the optimal worker cores on which programs/kernels can be launched for the sharded tensor.
        )doc");
}

}  // namespace ttnn::tensor
