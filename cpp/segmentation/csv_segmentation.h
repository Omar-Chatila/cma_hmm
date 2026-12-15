#ifndef CSV_SEGMENTATION_H
#define CSV_SEGMENTATION_H

#include <cstddef>
#include <string>
#include <vector>

enum class CriterionType
{
    MinimumHops,
    MaximumHops,
    MinimumDuration,
    Speed,
    SpeedWithOutliers,
    TurningAngle,
    TurningAngleWithOutliers,
    Heading,
    HeadingWithOutliers,
    HeadingWithOutlierFraction,
    Disk,
    Conjunction,
    Disjunction,
    Negation
};

struct CriterionConfig
{
    CriterionType type;
    double threshold = 0.0;
    unsigned int outlierCount = 0;
    std::vector<CriterionConfig> children;
    double outlierFraction = 0.0;

    static CriterionConfig minimumHops(unsigned int hops);
    static CriterionConfig maximumHops(unsigned int hops);
    static CriterionConfig minimumDuration(double seconds);
    static CriterionConfig speed(double metresPerSecond);
    static CriterionConfig speedWithOutliers(double metresPerSecond,
                                             unsigned int outliers);
    static CriterionConfig turningAngle(double degrees);
    static CriterionConfig turningAngleWithOutliers(double degrees,
                                                    unsigned int outliers);
    static CriterionConfig heading(double degrees);
    static CriterionConfig headingWithOutliers(double degrees,
                                               unsigned int outliers);
    static CriterionConfig headingWithOutlierFraction(double degrees, double fraction);
    static CriterionConfig disk(double radiusMetres);
    static CriterionConfig allOf(std::vector<CriterionConfig> criteria);
    static CriterionConfig anyOf(std::vector<CriterionConfig> criteria);
    static CriterionConfig negate(CriterionConfig criterion);
};

enum class SegmentPreference
{
    Longest,
    Shortest
};

struct SegmentationRule
{
    std::string label;
    CriterionConfig criterion;
    SegmentPreference preference = SegmentPreference::Longest;
};

struct CsvAnnotationOptions
{
    // Empty outputPath creates <input_stem>_segmented.csv beside the input.
    std::string outputPath;
    // Empty idColumn auto-detects id/individual identifier variants.
    std::string idColumn;
    std::string timestampColumn = "timestamp";
    std::string xColumn = "utm_x";
    std::string yColumn = "utm_y";
    std::string outputColumn = "segmentation";
    double observationVariance = 25.0;
};

// Simple high-level entry point: pass the study and rules, receive the path to
// the annotated CSV. Each trajectory ID is segmented independently.
std::string annotateTrajectoryCsv(
    const std::string &studyPath,
    const std::vector<SegmentationRule> &rules,
    const CsvAnnotationOptions &options = CsvAnnotationOptions());

#endif
