#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "csv_segmentation.h"

namespace py = pybind11;

PYBIND11_MODULE(_segmentation_core, m)
{
    m.doc() = "Python bindings for trajectory segmentation";

    py::enum_<CriterionType>(m, "CriterionType")
        .value("MINIMUM_HOPS", CriterionType::MinimumHops)
        .value("MAXIMUM_HOPS", CriterionType::MaximumHops)
        .value("MINIMUM_DURATION", CriterionType::MinimumDuration)
        .value("SPEED", CriterionType::Speed)
        .value("SPEED_WITH_OUTLIERS", CriterionType::SpeedWithOutliers)
        .value("TURNING_ANGLE", CriterionType::TurningAngle)
        .value(
            "TURNING_ANGLE_WITH_OUTLIERS",
            CriterionType::TurningAngleWithOutliers
        )
        .value("HEADING", CriterionType::Heading)
        .value(
            "HEADING_WITH_OUTLIERS",
            CriterionType::HeadingWithOutliers
        )
        .value("HEADING_WITH_OUTLIER_FRACTION", CriterionType::HeadingWithOutlierFraction)
        .value("DISK", CriterionType::Disk)
        .value("CONJUNCTION", CriterionType::Conjunction)
        .value("DISJUNCTION", CriterionType::Disjunction)
        .value("NEGATION", CriterionType::Negation);

    py::class_<CriterionConfig>(m, "CriterionConfig")
        // Kein py::init<>(), da "type" sonst uninitialisiert wäre.
        .def_property_readonly(
            "type",
            [](const CriterionConfig &config)
            {
                return config.type;
            }
        )
        .def_property_readonly(
            "threshold",
            [](const CriterionConfig &config)
            {
                return config.threshold;
            }
        )
        .def_property_readonly(
            "outlier_count",
            [](const CriterionConfig &config)
            {
                return config.outlierCount;
            }
        )
        .def_property_readonly(
            "children",
            [](const CriterionConfig &config)
            {
                return config.children;
            }
        )

        .def_static(
            "minimum_hops",
            &CriterionConfig::minimumHops,
            py::arg("hops")
        )
        .def_static(
            "maximum_hops",
            &CriterionConfig::maximumHops,
            py::arg("hops")
        )
        .def_static(
            "minimum_duration",
            &CriterionConfig::minimumDuration,
            py::arg("seconds")
        )
        .def_static(
            "speed",
            &CriterionConfig::speed,
            py::arg("metres_per_second")
        )
        .def_static(
            "speed_with_outliers",
            &CriterionConfig::speedWithOutliers,
            py::arg("metres_per_second"),
            py::arg("outliers")
        )
        .def_static(
            "turning_angle",
            &CriterionConfig::turningAngle,
            py::arg("degrees")
        )
        .def_static(
            "turning_angle_with_outliers",
            &CriterionConfig::turningAngleWithOutliers,
            py::arg("degrees"),
            py::arg("outliers")
        )
        .def_static(
            "heading",
            &CriterionConfig::heading,
            py::arg("degrees")
        )
        .def_static(
            "heading_with_outliers",
            &CriterionConfig::headingWithOutliers,
            py::arg("degrees"),
            py::arg("outliers")
        )
        .def_static("heading_with_outlier_fraction",
            &CriterionConfig::headingWithOutlierFraction, py::arg("degrees"), py::arg("fraction"))
        .def_readonly("outlier_fraction", &CriterionConfig::outlierFraction)
        .def_static(
            "disk",
            &CriterionConfig::disk,
            py::arg("radius_metres")
        )
        .def_static(
            "all_of",
            &CriterionConfig::allOf,
            py::arg("criteria")
        )
        .def_static(
            "any_of",
            &CriterionConfig::anyOf,
            py::arg("criteria")
        )
        .def_static(
            "negate",
            &CriterionConfig::negate,
            py::arg("criterion")
        );

    py::enum_<SegmentPreference>(m, "SegmentPreference")
        .value("LONGEST", SegmentPreference::Longest)
        .value("SHORTEST", SegmentPreference::Shortest);

    py::class_<SegmentationRule>(m, "SegmentationRule")
        .def(
            py::init(
                [](std::string label,
                   CriterionConfig criterion,
                   SegmentPreference preference)
                {
                    return SegmentationRule{
                        std::move(label),
                        std::move(criterion),
                        preference
                    };
                }
            ),
            py::arg("label"),
            py::arg("criterion"),
            py::arg("preference") = SegmentPreference::Longest
        )
        .def_readwrite("label", &SegmentationRule::label)
        .def_readwrite("criterion", &SegmentationRule::criterion)
        .def_readwrite("preference", &SegmentationRule::preference);

    py::class_<CsvAnnotationOptions>(m, "CsvAnnotationOptions")
        .def(py::init<>())
        .def_readwrite(
            "output_path",
            &CsvAnnotationOptions::outputPath
        )
        .def_readwrite(
            "id_column",
            &CsvAnnotationOptions::idColumn
        )
        .def_readwrite(
            "timestamp_column",
            &CsvAnnotationOptions::timestampColumn
        )
        .def_readwrite(
            "x_column",
            &CsvAnnotationOptions::xColumn
        )
        .def_readwrite(
            "y_column",
            &CsvAnnotationOptions::yColumn
        )
        .def_readwrite(
            "output_column",
            &CsvAnnotationOptions::outputColumn
        )
        .def_readwrite(
            "observation_variance",
            &CsvAnnotationOptions::observationVariance
        );

    m.def(
        "annotate_trajectory_csv",
        &annotateTrajectoryCsv,
        py::arg("study_path"),
        py::arg("rules"),
        py::arg("options") = CsvAnnotationOptions{},
        R"doc(
Annotate a trajectory CSV using the given segmentation rules.

Each trajectory ID is segmented independently.

Returns
-------
str
    Path to the generated annotated CSV.
)doc",
        // Die C++-Berechnung benötigt Python nicht.
        py::call_guard<py::gil_scoped_release>()
    );
}
