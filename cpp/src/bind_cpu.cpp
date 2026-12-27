// CPU-only module: lets CI check C++/Python parity without CUDA.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pcb_aoi/geometry.hpp"

namespace py = pybind11;
using Row = std::tuple<int, float, float, float, float, float>;

PYBIND11_MODULE(pcb_aoi_cpu, m) {
    m.def("tile_grid", &pcb_aoi::tile_grid, py::arg("width"), py::arg("height"), py::arg("tile") = 640,
          py::arg("overlap") = 0.2);
    m.def(
        "nms_ios",
        [](const std::vector<Row>& rows, float ios, float iou) {
            std::vector<pcb_aoi::Detection> in;
            for (const auto& [c, s, x1, y1, x2, y2] : rows) in.push_back({c, s, x1, y1, x2, y2});
            std::vector<Row> out;
            for (const auto& d : pcb_aoi::nms_ios(in, ios, iou))
                out.emplace_back(d.class_id, d.score, d.x1, d.y1, d.x2, d.y2);
            return out;
        },
        py::arg("rows"), py::arg("ios_threshold") = 0.5f, py::arg("iou_threshold") = 0.5f);
}
