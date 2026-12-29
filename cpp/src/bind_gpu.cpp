#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pcb_aoi/pipeline.hpp"

namespace py = pybind11;
using Image = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

namespace {

py::tuple predict(pcb_aoi::Pipeline& self, const std::vector<Image>& images,
                  const std::vector<float>& conf, const std::vector<float>& ios, bool profile) {
    std::vector<pcb_aoi::ImageView> views;
    for (const auto& im : images) {
        if (im.ndim() != 3 || im.shape(2) != 3) throw py::value_error("Expected an HxWx3 uint8 image");
        views.push_back({im.data(), static_cast<int>(im.shape(1)), static_cast<int>(im.shape(0))});
    }
    pcb_aoi::StageTimes t;
    std::vector<std::vector<pcb_aoi::Detection>> results;
    {
        py::gil_scoped_release nogil;  // the event loop and decode threads keep running
        results = self.predict(views, conf, ios, &t, profile);
    }
    py::list out;
    for (const auto& dets : results) {
        py::array_t<float> arr({static_cast<py::ssize_t>(dets.size()), py::ssize_t{6}});
        auto a = arr.mutable_unchecked<2>();
        for (size_t i = 0; i < dets.size(); ++i) {
            const auto& d = dets[i];
            const float row[] = {d.x1, d.y1, d.x2, d.y2, d.score, static_cast<float>(d.class_id)};
            for (int k = 0; k < 6; ++k) a(i, k) = row[k];
        }
        out.append(std::move(arr));
    }
    py::dict times;
    times["prepare"] = t.prepare;
    times["h2d"] = t.h2d;
    times["gpu_pre"] = t.gpu_pre;
    times["infer"] = t.infer;
    times["filter"] = t.filter;
    times["d2h"] = t.d2h;
    times["post"] = t.post;
    times["enqueue"] = t.enqueue;
    times["total"] = t.total;
    return py::make_tuple(out, times);
}

}  // namespace

PYBIND11_MODULE(pcb_aoi_cpp, m) {
    py::class_<pcb_aoi::Pipeline>(m, "Pipeline")
        .def(py::init<const std::string&, int, double>(), py::arg("engine_path"), py::arg("tile") = 640,
             py::arg("overlap") = 0.2)
        .def("predict", &predict, py::arg("images"), py::arg("conf"), py::arg("ios"),
             py::arg("profile") = false,
             "Returns ([Nx6 float32 array of x1,y1,x2,y2,score,class per image], stage times in ms).")
        .def_property_readonly("max_batch", &pcb_aoi::Pipeline::max_batch)
        .def_property_readonly("device_bytes", &pcb_aoi::Pipeline::device_bytes);
}
