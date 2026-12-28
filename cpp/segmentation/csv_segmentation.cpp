#include "csv_segmentation.h"

#include "brownian_criterion.h"
#include "inw_monotone_crit.h"
#include "outw_monotone_crit.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace
{

using CsvRow = std::vector<std::string>;

class CombinedCriterion : public Criterion
{
public:
    enum class Operation { conjunction, disjunction };

    explicit CombinedCriterion(Operation operation) : operation_(operation) {}

    void add(std::unique_ptr<Criterion> criterion)
    {
        clauses_.push_back(std::move(criterion));
    }

    StartStop getStartStop(const Trajectory *trajectory) override
    {
        StartStop result = clauses_.front()->getStartStop(trajectory);
        for (std::size_t i = 1; i < clauses_.size(); ++i)
        {
            StartStop clause = clauses_[i]->getStartStop(trajectory);
            result = operation_ == Operation::conjunction
                ? Conjunction(result, clause)
                : Disjunction(result, clause);
        }
        return result;
    }

private:
    Operation operation_;
    std::vector<std::unique_ptr<Criterion>> clauses_;
};

class OwnedNegationCriterion : public Criterion
{
public:
    explicit OwnedNegationCriterion(std::unique_ptr<Criterion> criterion)
        : criterion_(std::move(criterion)) {}

    StartStop getStartStop(const Trajectory *trajectory) override
    {
        StartStop original = criterion_->getStartStop(trajectory);
        return Negation(original);
    }

private:
    std::unique_ptr<Criterion> criterion_;
};

// Exact finite expansion of the paper's Section 2 fraction criterion.
// This reference implementation scans candidate segments in O(n^2 log n),
// rather than claiming the paper's O(n log n) bound for stable criteria.
// Headings are forward edges [start,end); the fraction denominator counts fixes.
class FractionalHeadingCriterion : public Criterion
{
    double width_, fraction_;
    struct RangeMax {
        int n;
        std::vector<int> maximum, lazy;
        explicit RangeMax(int size) : n(size), maximum(4*size), lazy(4*size) {}
        void add(int left, int right, int node, int low, int high) {
            if (right < low || high < left) return;
            if (left <= low && high <= right) { ++maximum[node]; ++lazy[node]; return; }
            int mid = (low+high)/2;
            add(left,right,2*node,low,mid); add(left,right,2*node+1,mid+1,high);
            maximum[node] = lazy[node] + std::max(maximum[2*node], maximum[2*node+1]);
        }
        void add(int left, int right) { if (left <= right) add(left,right,1,0,n-1); }
        int top() const { return maximum[1]; }
    };
public:
    FractionalHeadingCriterion(double width, double fraction) : width_(width), fraction_(fraction) {
        if (!std::isfinite(fraction) || fraction < 0 || fraction >= 1)
            throw std::runtime_error("Heading outlier fraction must be finite and in [0,1)");
    }
    StartStop getStartStop(const Trajectory *trajectory) override {
        int n = trajectory->getSize();
        std::vector<double> heading(n-1), angles;
        for (int i=0; i<n-1; ++i) {
            Vec2 d = trajectory->getLocation(i+1) - trajectory->getLocation(i);
            heading[i] = d.length2() == 0 ? std::numeric_limits<double>::quiet_NaN()
                                         : std::atan2(d.y(),d.x());
            if (std::isfinite(heading[i])) {
                if (heading[i] < 0) heading[i] += 2*M_PI;
                angles.push_back(heading[i]);
            }
        }
        std::sort(angles.begin(),angles.end());
        angles.erase(std::unique(angles.begin(),angles.end()),angles.end());
        // Candidate circular arcs start at an observed heading. Inserting a
        // sample increments all arcs containing it, including duplicate samples.
        std::vector<std::vector<std::pair<int,int>>> ranges(n-1);
        auto appendRange = [&](int i, double lo, double hi) {
            int left = std::lower_bound(angles.begin(),angles.end(),lo-1e-12)-angles.begin();
            int right = std::upper_bound(angles.begin(),angles.end(),hi+1e-12)-angles.begin()-1;
            if (left<=right) ranges[i].push_back({left,right});
        };
        for (int i=0; i<n-1; ++i) if (std::isfinite(heading[i])) {
            double lo = heading[i]-width_;
            if (width_ >= 2*M_PI) ranges[i].push_back({0,static_cast<int>(angles.size())-1});
            else if (lo >= 0) appendRange(i,lo,heading[i]);
            else { appendRange(i,0,heading[i]); appendRange(i,lo+2*M_PI,2*M_PI); }
        }
        StartStop result; result.m.resize(n);
        for (int end=1; end<n; ++end) {
            RangeMax tree(std::max(1,static_cast<int>(angles.size())));
            std::vector<bool> valid(end,false);
            int finiteCount = 0;
            for (int start=end-1; start>=0; --start) {
                if (std::isfinite(heading[start])) ++finiteCount;
                for (auto range : ranges[start]) tree.add(range.first,range.second);
                int allowed = static_cast<int>(std::floor(fraction_*(end-start+1)+1e-12));
                // Zero-length steps have no heading, as in the native wrapped
                // range criterion, and do not become artificial direction outliers.
                valid[start] = (finiteCount-tree.top()) <= allowed;
            }
            for (int start=0; start<end;) {
                if (!valid[start]) { ++start; continue; }
                int left=start;
                while (start+1<end && valid[start+1]) ++start;
                result.m[end].push_back({left,start}); ++start;
            }
        }
        return result;
    }
};

double checkedThreshold(const CriterionConfig &config)
{
    if (!std::isfinite(config.threshold) || config.threshold < 0.0)
        throw std::runtime_error("Criterion thresholds must be finite and non-negative");
    return config.threshold;
}

unsigned int checkedHops(const CriterionConfig &config)
{
    const double hops = checkedThreshold(config);
    if (std::floor(hops) != hops ||
        hops > static_cast<double>(std::numeric_limits<unsigned int>::max()))
        throw std::runtime_error("Hop criteria require a non-negative integer");
    return static_cast<unsigned int>(hops);
}

double radians(double degrees)
{
    return degrees * M_PI / 180.0;
}

std::unique_ptr<Criterion> buildCriterion(const CriterionConfig &config)
{
    switch (config.type)
    {
    case CriterionType::MinimumHops:
        return std::make_unique<Min_Hops_Criterion>(checkedHops(config));
    case CriterionType::MaximumHops:
        return std::make_unique<Max_Hops_Criterion>(checkedHops(config));
    case CriterionType::MinimumDuration:
        return std::make_unique<Min_Time_Criterion>(checkedThreshold(config));
    case CriterionType::Speed:
        return std::make_unique<SpeedCriterion>(checkedThreshold(config));
    case CriterionType::SpeedWithOutliers:
        return std::make_unique<SpeedCriterionOutliers>(
            checkedThreshold(config), static_cast<int>(config.outlierCount));
    case CriterionType::TurningAngle:
        return std::make_unique<TurningAngleCriterion>(
            radians(checkedThreshold(config)));
    case CriterionType::TurningAngleWithOutliers:
        return std::make_unique<TurningAngleCriterionOutliers>(
            radians(checkedThreshold(config)), config.outlierCount);
    case CriterionType::Heading:
        return std::make_unique<HeadingCriterion>(
            radians(checkedThreshold(config)));
    case CriterionType::HeadingWithOutliers:
        return std::make_unique<HeadingCriterionOutliers>(
            radians(checkedThreshold(config)), config.outlierCount);
    case CriterionType::HeadingWithOutlierFraction:
        return std::make_unique<FractionalHeadingCriterion>(
            radians(checkedThreshold(config)), config.outlierFraction);
    case CriterionType::Disk:
        return std::make_unique<Disk_Criterion>(checkedThreshold(config));
    case CriterionType::Conjunction:
    case CriterionType::Disjunction:
    {
        if (config.children.size() < 2)
            throw std::runtime_error("Conjunction and disjunction need at least two children");
        auto combined = std::make_unique<CombinedCriterion>(
            config.type == CriterionType::Conjunction
                ? CombinedCriterion::Operation::conjunction
                : CombinedCriterion::Operation::disjunction);
        for (const CriterionConfig &child : config.children)
            combined->add(buildCriterion(child));
        return combined;
    }
    case CriterionType::Negation:
        if (config.children.size() != 1)
            throw std::runtime_error("Negation needs exactly one child");
        return std::make_unique<OwnedNegationCriterion>(
            buildCriterion(config.children.front()));
    }
    throw std::runtime_error("Unknown criterion type");
}

std::string outputPathFor(const std::string &studyPath,
                          const CsvAnnotationOptions &options)
{
    if (!options.outputPath.empty())
        return options.outputPath;
    std::filesystem::path path(studyPath);
    path.replace_filename(path.stem().string() + "_segmented.csv");
    return path.string();
}

std::vector<CsvRow> readCsv(const std::string &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Could not open input CSV: " + path);

    std::vector<CsvRow> rows;
    CsvRow row;
    std::string field;
    bool quoted = false;
    char character;
    while (input.get(character))
    {
        if (quoted)
        {
            if (character == '"')
            {
                if (input.peek() == '"')
                {
                    input.get(character);
                    field.push_back('"');
                }
                else
                    quoted = false;
            }
            else
                field.push_back(character);
        }
        else if (character == '"' && field.empty())
            quoted = true;
        else if (character == ',')
        {
            row.push_back(std::move(field));
            field.clear();
        }
        else if (character == '\n')
        {
            if (!field.empty() && field.back() == '\r')
                field.pop_back();
            row.push_back(std::move(field));
            field.clear();
            rows.push_back(std::move(row));
            row.clear();
        }
        else
            field.push_back(character);
    }
    if (quoted)
        throw std::runtime_error("Unterminated quoted field in input CSV: " + path);
    if (!field.empty() || !row.empty())
    {
        row.push_back(std::move(field));
        rows.push_back(std::move(row));
    }
    if (rows.empty())
        throw std::runtime_error("Input CSV is empty: " + path);
    if (rows.front().front().size() >= 3 &&
        static_cast<unsigned char>(rows.front().front()[0]) == 0xEF &&
        static_cast<unsigned char>(rows.front().front()[1]) == 0xBB &&
        static_cast<unsigned char>(rows.front().front()[2]) == 0xBF)
        rows.front().front().erase(0, 3);
    return rows;
}

void writeField(std::ostream &output, const std::string &field)
{
    if (field.find_first_of(",\"\r\n") == std::string::npos)
    {
        output << field;
        return;
    }
    output << '"';
    for (char character : field)
    {
        if (character == '"')
            output << '"';
        output << character;
    }
    output << '"';
}

void writeCsv(const std::string &path, const std::vector<CsvRow> &rows)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("Could not open output CSV: " + path);
    for (const CsvRow &row : rows)
    {
        for (std::size_t column = 0; column < row.size(); ++column)
        {
            if (column != 0)
                output << ',';
            writeField(output, row[column]);
        }
        output << '\n';
    }
    if (!output)
        throw std::runtime_error("Failed while writing output CSV: " + path);
}

std::size_t requiredColumn(const std::unordered_map<std::string, std::size_t> &columns,
                           const std::string &name)
{
    const auto found = columns.find(name);
    if (found == columns.end())
        throw std::runtime_error("Required CSV column is missing: " + name);
    return found->second;
}

std::size_t idColumn(const std::unordered_map<std::string, std::size_t> &columns,
                     const CsvAnnotationOptions &options)
{
    if (!options.idColumn.empty())
        return requiredColumn(columns, options.idColumn);
    for (const char *candidate :
         {"id", "individual_local_identifier", "individual-local-identifier"})
    {
        const auto found = columns.find(candidate);
        if (found != columns.end())
            return found->second;
    }
    throw std::runtime_error(
        "Could not auto-detect a trajectory ID column; expected "
        "'id', 'individual_local_identifier', or "
        "'individual-local-identifier'");
}

double parseFiniteDouble(const std::string &text, bool &valid)
{
    char *end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    while (end != nullptr && std::isspace(static_cast<unsigned char>(*end)))
        ++end;
    valid = end != text.c_str() && end != nullptr && *end == '\0' &&
            std::isfinite(value);
    return value;
}

// Howard Hinnant's civil-date conversion, with 1970-01-01 as day zero.
std::int64_t daysFromCivil(int year, unsigned month, unsigned day)
{
    year -= month <= 2;
    const int era = (year >= 0 ? year : year - 399) / 400;
    const unsigned yearOfEra = static_cast<unsigned>(year - era * 400);
    const unsigned adjustedMonth = month > 2 ? month - 3 : month + 9;
    const unsigned dayOfYear = (153 * adjustedMonth + 2) / 5 + day - 1;
    const unsigned dayOfEra =
        yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
    return static_cast<std::int64_t>(era) * 146097 + dayOfEra - 719468;
}

double parseTimestamp(const std::string &text, bool &valid)
{
    bool numeric = false;
    const double numericValue = parseFiniteDouble(text, numeric);
    if (numeric)
    {
        valid = true;
        return numericValue;
    }

    if (text.size() < 19 || text[4] != '-' || text[7] != '-' ||
        (text[10] != ' ' && text[10] != 'T') || text[13] != ':' ||
        text[16] != ':')
    {
        valid = false;
        return 0.0;
    }
    bool yearValid = false, monthValid = false, dayValid = false;
    bool hourValid = false, minuteValid = false, secondValid = false;
    const double yearValue = parseFiniteDouble(text.substr(0, 4), yearValid);
    const double monthValue = parseFiniteDouble(text.substr(5, 2), monthValid);
    const double dayValue = parseFiniteDouble(text.substr(8, 2), dayValid);
    const double hourValue = parseFiniteDouble(text.substr(11, 2), hourValid);
    const double minuteValue = parseFiniteDouble(text.substr(14, 2), minuteValid);
    const double second = parseFiniteDouble(text.substr(17), secondValid);
    const int year = static_cast<int>(yearValue);
    const unsigned month = static_cast<unsigned>(monthValue);
    const unsigned day = static_cast<unsigned>(dayValue);
    const unsigned hour = static_cast<unsigned>(hourValue);
    const unsigned minute = static_cast<unsigned>(minuteValue);
    valid = yearValid && monthValid && dayValid && hourValid && minuteValid &&
            secondValid && std::floor(yearValue) == yearValue &&
            std::floor(monthValue) == monthValue &&
            std::floor(dayValue) == dayValue &&
            std::floor(hourValue) == hourValue &&
            std::floor(minuteValue) == minuteValue && month >= 1 &&
            month <= 12 && day >= 1 && day <= 31 && hour <= 23 &&
            minute <= 59 && second >= 0.0 && second < 61.0;
    if (!valid)
        return 0.0;
    return static_cast<double>(daysFromCivil(year, month, day) * 86400) +
           hour * 3600.0 + minute * 60.0 + second;
}

struct PointRow
{
    std::size_t rowIndex;
    std::vector<std::size_t> duplicateRowIndices;
    double time;
    double x;
    double y;
};

void segmentOneTrajectory(
    std::vector<CsvRow> &rows,
    std::vector<PointRow> points,
    const std::vector<std::unique_ptr<Criterion>> &criteria,
    const std::vector<SegmentationRule> &rules,
    double observationVariance)
{
    std::stable_sort(points.begin(), points.end(),
                        [](const PointRow &left, const PointRow &right) {
                            return left.time < right.time;
                        });

    // Trajectory ignores duplicate times. Use the first fix for computation,
    // then copy its label to the other original rows at that timestamp.
    std::vector<PointRow> uniquePoints;
    uniquePoints.reserve(points.size());
    for (PointRow &point : points)
    {
        if (!uniquePoints.empty() && uniquePoints.back().time == point.time)
            uniquePoints.back().duplicateRowIndices.push_back(point.rowIndex);
        else
            uniquePoints.push_back(std::move(point));
    }
    points = std::move(uniquePoints);

    if (points.size() < 3)
        return;

    Trajectory trajectory;
    const double baseTime = points.front().time;
    for (const PointRow &point : points)
    {
        trajectory.addLocationTime(LocationTime(
            Vec2(point.y, point.x), Vec2(point.x, point.y),
            point.time - baseTime, observationVariance));
    }

    std::vector<std::pair<StartStop, bool>> startStops;
    startStops.reserve(criteria.size());
    for (std::size_t i = 0; i < criteria.size(); ++i)
        startStops.push_back(
            {criteria[i]->getStartStop(&trajectory),
             rules[i].preference == SegmentPreference::Longest});

    std::unique_ptr<CriterionSegmentation> segmentation(
        getSegmentation(&trajectory, startStops));
    int segmentIndex = 0;
    for (std::size_t pointIndex = 0; pointIndex < points.size(); ++pointIndex)
    {
        while (segmentIndex + 1 < segmentation->getSize() &&
               static_cast<int>(pointIndex) >=
                   segmentation->getStartIndex(segmentIndex + 1))
            ++segmentIndex;
        const int state = segmentation->getState(segmentIndex);
        const std::string label =
            state > 0 && static_cast<std::size_t>(state) <= rules.size()
                ? rules[static_cast<std::size_t>(state - 1)].label
                : "unclassified";
        const std::string value = std::to_string(segmentIndex + 1) + ":" + label;
        rows[points[pointIndex].rowIndex].back() = value;
        for (std::size_t duplicateRow : points[pointIndex].duplicateRowIndices)
            rows[duplicateRow].back() = value;
    }
}

} // namespace

CriterionConfig CriterionConfig::minimumHops(unsigned int hops)
{
    return {CriterionType::MinimumHops, static_cast<double>(hops), 0, {}};
}

CriterionConfig CriterionConfig::maximumHops(unsigned int hops)
{
    return {CriterionType::MaximumHops, static_cast<double>(hops), 0, {}};
}

CriterionConfig CriterionConfig::minimumDuration(double seconds)
{
    return {CriterionType::MinimumDuration, seconds, 0, {}};
}

CriterionConfig CriterionConfig::speed(double metresPerSecond)
{
    return {CriterionType::Speed, metresPerSecond, 0, {}};
}

CriterionConfig CriterionConfig::speedWithOutliers(
    double metresPerSecond, unsigned int outliers)
{
    return {CriterionType::SpeedWithOutliers, metresPerSecond, outliers, {}};
}

CriterionConfig CriterionConfig::turningAngle(double degrees)
{
    return {CriterionType::TurningAngle, degrees, 0, {}};
}

CriterionConfig CriterionConfig::turningAngleWithOutliers(
    double degrees, unsigned int outliers)
{
    return {CriterionType::TurningAngleWithOutliers, degrees, outliers, {}};
}

CriterionConfig CriterionConfig::heading(double degrees)
{
    return {CriterionType::Heading, degrees, 0, {}};
}

CriterionConfig CriterionConfig::headingWithOutliers(
    double degrees, unsigned int outliers)
{
    return {CriterionType::HeadingWithOutliers, degrees, outliers, {}};
}

CriterionConfig CriterionConfig::headingWithOutlierFraction(double degrees, double fraction)
{
    CriterionConfig result{CriterionType::HeadingWithOutlierFraction, degrees, 0, {}};
    result.outlierFraction = fraction;
    return result;
}

CriterionConfig CriterionConfig::disk(double radiusMetres)
{
    return {CriterionType::Disk, radiusMetres, 0, {}};
}

CriterionConfig CriterionConfig::allOf(std::vector<CriterionConfig> criteria)
{
    return {CriterionType::Conjunction, 0.0, 0, std::move(criteria)};
}

CriterionConfig CriterionConfig::anyOf(std::vector<CriterionConfig> criteria)
{
    return {CriterionType::Disjunction, 0.0, 0, std::move(criteria)};
}

CriterionConfig CriterionConfig::negate(CriterionConfig criterion)
{
    std::vector<CriterionConfig> child;
    child.push_back(std::move(criterion));
    return {CriterionType::Negation, 0.0, 0, std::move(child)};
}

std::string annotateTrajectoryCsv(
    const std::string &studyPath,
    const std::vector<SegmentationRule> &rules,
    const CsvAnnotationOptions &options)
{
    if (rules.empty())
        throw std::runtime_error("At least one segmentation criterion is required");
    if (options.observationVariance < 0.0 ||
        !std::isfinite(options.observationVariance))
        throw std::runtime_error("observationVariance must be finite and non-negative");

    std::vector<std::unique_ptr<Criterion>> criteria;
    criteria.reserve(rules.size());
    for (const SegmentationRule &rule : rules)
    {
        if (rule.label.empty())
            throw std::runtime_error("Criterion labels cannot be empty");
        criteria.push_back(buildCriterion(rule.criterion));
    }

    std::vector<CsvRow> rows = readCsv(studyPath);
    const std::size_t originalColumns = rows.front().size();
    std::unordered_map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < originalColumns; ++i)
    {
        if (!columns.emplace(rows.front()[i], i).second)
            throw std::runtime_error("Duplicate CSV column: " + rows.front()[i]);
    }
    if (columns.count(options.outputColumn) != 0)
        throw std::runtime_error("Output column already exists: " + options.outputColumn);

    const std::size_t id = idColumn(columns, options);
    const std::size_t timestamp = requiredColumn(columns, options.timestampColumn);
    const std::size_t x = requiredColumn(columns, options.xColumn);
    const std::size_t y = requiredColumn(columns, options.yColumn);

    rows.front().push_back(options.outputColumn);
    std::map<std::string, std::vector<PointRow>> trajectories;
    const std::string outputPath = outputPathFor(studyPath, options);
    for (std::size_t rowIndex = 1; rowIndex < rows.size(); ++rowIndex)
    {
        CsvRow &row = rows[rowIndex];
        if (row.size() != originalColumns)
            throw std::runtime_error("CSV row " + std::to_string(rowIndex + 1) +
                                     " has " + std::to_string(row.size()) +
                                     " fields; expected " +
                                     std::to_string(originalColumns));
        bool timeValid = false, xValid = false, yValid = false;
        const double parsedTime = parseTimestamp(row[timestamp], timeValid);
        const double parsedX = parseFiniteDouble(row[x], xValid);
        const double parsedY = parseFiniteDouble(row[y], yValid);
        row.push_back("");
        if (row[id].empty() || !timeValid || !xValid || !yValid)
            continue;
        trajectories[row[id]].push_back(
            {rowIndex, {}, parsedTime, parsedX, parsedY});
    }

    for (auto &entry : trajectories)
        segmentOneTrajectory(rows, std::move(entry.second), criteria, rules,
                             options.observationVariance);
    writeCsv(outputPath, rows);
    return outputPath;
}
