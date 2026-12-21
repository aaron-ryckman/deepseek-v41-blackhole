// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ds41_route_book.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace ttnn::tensor {
namespace {

struct ParsedRoutes {
    std::vector<std::vector<std::vector<std::optional<int32_t>>>> layers;
};

struct ParsedMaps {
    std::vector<std::vector<int32_t>> resident;
    std::vector<std::unordered_set<int32_t>> members;
};

int32_t require_i32(nb::handle value) {
    if (value.is_none()) {
        throw std::runtime_error("route book requires an int32");
    }
    if (PyBool_Check(value.ptr())) {
        throw std::runtime_error("route book rejects bool");
    }
    if (!PyLong_Check(value.ptr())) {
        throw std::runtime_error("route book requires an int32");
    }
    int overflow = 0;
    const long number = PyLong_AsLongAndOverflow(value.ptr(), &overflow);
    if (overflow != 0 || number < std::numeric_limits<int32_t>::min() ||
        number > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("route book requires an int32");
    }
    return static_cast<int32_t>(number);
}

bool is_sequence(nb::handle value) {
    return nb::isinstance<nb::sequence>(value) && !nb::isinstance<nb::str>(value) && !nb::isinstance<nb::bytes>(value);
}

nb::object sequence_item(nb::handle seq, std::size_t index) {
    PyObject* item = PySequence_GetItem(seq.ptr(), static_cast<Py_ssize_t>(index));
    if (item == nullptr) {
        PyErr_Clear();
        throw std::runtime_error("route book sequence item is missing");
    }
    return nb::steal<nb::object>(item);
}

std::optional<int32_t> parse_pick(nb::handle value) {
    if (value.is_none()) {
        return std::nullopt;
    }
    return require_i32(value);
}

ParsedRoutes parse_routes(nb::handle routes, const char* name) {
    if (!is_sequence(routes)) {
        throw std::runtime_error(std::string("route book ") + name + " must be a sequence");
    }
    ParsedRoutes parsed;
    const std::size_t layer_count = nb::len(routes);
    parsed.layers.reserve(layer_count);
    for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
        nb::object layer = sequence_item(routes, layer_index);
        if (!is_sequence(layer)) {
            throw std::runtime_error(std::string("route book ") + name + " layer must be a sequence");
        }
        const std::size_t row_count = nb::len(layer);
        std::vector<std::vector<std::optional<int32_t>>> rows;
        rows.reserve(row_count);
        for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
            nb::object row = sequence_item(layer, row_index);
            if (!is_sequence(row)) {
                throw std::runtime_error(std::string("route book ") + name + " row must be a sequence");
            }
            const std::size_t pick_count = nb::len(row);
            std::vector<std::optional<int32_t>> picks;
            picks.reserve(pick_count);
            for (std::size_t pick_index = 0; pick_index < pick_count; ++pick_index) {
                picks.push_back(parse_pick(sequence_item(row, pick_index)));
            }
            rows.push_back(std::move(picks));
        }
        parsed.layers.push_back(std::move(rows));
    }
    return parsed;
}

ParsedMaps parse_maps(nb::handle maps) {
    if (!is_sequence(maps)) {
        throw std::runtime_error("route book maps must be a sequence");
    }
    ParsedMaps parsed;
    const std::size_t layer_count = nb::len(maps);
    parsed.resident.reserve(layer_count);
    parsed.members.reserve(layer_count);
    for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
        nb::object layer = sequence_item(maps, layer_index);
        if (!is_sequence(layer)) {
            throw std::runtime_error("route book map layer must be a sequence");
        }
        const std::size_t owner_count = nb::len(layer);
        std::vector<int32_t> resident;
        for (std::size_t owner_index = 0; owner_index < owner_count; ++owner_index) {
            nb::object owner = sequence_item(layer, owner_index);
            if (!is_sequence(owner)) {
                throw std::runtime_error("route book map owner must be a sequence");
            }
            const std::size_t expert_count = nb::len(owner);
            for (std::size_t expert_index = 0; expert_index < expert_count; ++expert_index) {
                nb::object expert = sequence_item(owner, expert_index);
                if (expert.is_none()) {
                    continue;
                }
                resident.push_back(require_i32(expert));
            }
        }
        std::sort(resident.begin(), resident.end());
        resident.erase(std::unique(resident.begin(), resident.end()), resident.end());
        parsed.members.emplace_back(resident.begin(), resident.end());
        parsed.resident.push_back(std::move(resident));
    }
    return parsed;
}

void require_same_layers(std::size_t rows, std::size_t maps, const char* name) {
    if (rows != maps) {
        throw std::runtime_error(std::string("route book ") + name + " layer count differs");
    }
}

struct Fault {
    int32_t layer = 0;
    int32_t row = 0;
    std::optional<int32_t> expert;
};

struct Booked {
    std::vector<std::vector<std::vector<int32_t>>> selected;
    std::vector<Fault> faults;
};

std::vector<int32_t> book_row(
    const std::vector<std::optional<int32_t>>& picks,
    const std::vector<int32_t>& resident,
    const std::unordered_set<int32_t>& members) {
    bool all_resident = true;
    for (const auto& pick : picks) {
        if (!pick.has_value() || members.find(*pick) == members.end()) {
            all_resident = false;
            break;
        }
    }
    std::vector<int32_t> fixed;
    fixed.reserve(picks.size());
    if (all_resident) {
        for (const auto& pick : picks) {
            fixed.push_back(*pick);
        }
        return fixed;
    }
    std::unordered_set<int32_t> original;
    original.reserve(picks.size());
    for (const auto& pick : picks) {
        if (pick.has_value()) {
            original.insert(*pick);
        }
    }
    std::vector<int32_t> spares;
    spares.reserve(resident.size());
    for (int32_t expert : resident) {
        if (original.find(expert) == original.end()) {
            spares.push_back(expert);
        }
    }
    std::size_t spare_index = 0;
    for (const auto& pick : picks) {
        if (pick.has_value() && members.find(*pick) != members.end()) {
            fixed.push_back(*pick);
            continue;
        }
        if (spare_index >= spares.size()) {
            throw std::runtime_error("route book exhausted spares");
        }
        fixed.push_back(spares[spare_index]);
        spare_index += 1;
    }
    return fixed;
}

Booked book_parsed(const ParsedRoutes& rows, const ParsedMaps& maps, const ParsedRoutes* faults) {
    require_same_layers(rows.layers.size(), maps.resident.size(), "rows");
    if (faults != nullptr) {
        require_same_layers(faults->layers.size(), maps.resident.size(), "fault rows");
    }
    Booked booked;
    booked.selected.reserve(rows.layers.size());
    for (std::size_t layer = 0; layer < rows.layers.size(); ++layer) {
        std::vector<std::vector<int32_t>> fixed_rows;
        fixed_rows.reserve(rows.layers[layer].size());
        for (const auto& picks : rows.layers[layer]) {
            fixed_rows.push_back(book_row(picks, maps.resident[layer], maps.members[layer]));
        }
        booked.selected.push_back(std::move(fixed_rows));
    }
    if (faults != nullptr) {
        for (std::size_t layer = 0; layer < faults->layers.size(); ++layer) {
            const auto& members = maps.members[layer];
            const auto& fault_rows = faults->layers[layer];
            for (std::size_t row = 0; row < fault_rows.size(); ++row) {
                for (const auto& pick : fault_rows[row]) {
                    if (!pick.has_value() || members.find(*pick) == members.end()) {
                        if (layer > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) ||
                            row > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
                            throw std::runtime_error("route book row index exceeds int32");
                        }
                        booked.faults.push_back(
                            Fault{static_cast<int32_t>(layer), static_cast<int32_t>(row), pick});
                    }
                }
            }
        }
    }
    return booked;
}

nb::tuple to_python(const Booked& booked) {
    nb::list selected;
    for (const auto& layer : booked.selected) {
        nb::list rows;
        for (const auto& picks : layer) {
            nb::list row;
            for (int32_t expert : picks) {
                row.append(expert);
            }
            rows.append(std::move(row));
        }
        selected.append(std::move(rows));
    }
    nb::list faults;
    for (const auto& fault : booked.faults) {
        if (fault.expert.has_value()) {
            faults.append(nb::make_tuple(fault.layer, fault.row, *fault.expert));
        } else {
            faults.append(nb::make_tuple(fault.layer, fault.row, nb::none()));
        }
    }
    return nb::make_tuple(std::move(selected), std::move(faults));
}

}  // namespace

void bind_ds41_route_book(nb::module_& mod) {
    mod.def(
        "experimental_book_resident_routes",
        [](nb::object rows, nb::object maps, nb::object fault_rows) {
            ParsedRoutes parsed_rows = parse_routes(rows, "rows");
            ParsedMaps parsed_maps = parse_maps(maps);
            std::optional<ParsedRoutes> parsed_faults;
            if (!fault_rows.is_none()) {
                parsed_faults = parse_routes(fault_rows, "fault rows");
            }
            Booked booked;
            {
                nb::gil_scoped_release release;
                booked = book_parsed(parsed_rows, parsed_maps, parsed_faults ? &*parsed_faults : nullptr);
            }
            return to_python(booked);
        },
        nb::arg("rows"),
        nb::arg("maps"),
        nb::arg("fault_rows") = nb::none(),
        "Book resident stand-ins in ascending spare order and list missing picks.");
}

}  // namespace ttnn::tensor
