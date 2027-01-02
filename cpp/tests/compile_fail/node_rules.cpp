#include <tapeout/node_rules.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace rules_bad {

using tapeout::ConstOut;
using tapeout::EphemeralOut;
using tapeout::EventIn;
using tapeout::EventOut;
using tapeout::In;
using tapeout::ListIn;
using tapeout::Out;
using tapeout::Param;
using tapeout::Shape;
using tapeout::Vector;

struct MissingMethodsAlias {
    static void compute(In<double, "x">);
};

struct BadMethodsAlias {
    static void compute(In<double, "x">);
    using tapeout_methods = int;
};

struct MissingNodeTrait {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MissingNodeTrait, compute)>;
};

struct pass {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, pass, compute)>;
};

struct ThrowingDtor {
    int count = 0;
    ~ThrowingDtor() noexcept(false) {}
    void compute();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ThrowingDtor, compute)>;
};

struct DeletedDtor {
    int count = 0;
    ~DeletedDtor() = delete;
    void compute();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DeletedDtor, compute)>;
};

template <double Factor>
struct BadNttpProbe {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadNttpProbe, compute)>;
};

struct BadNttpStruct {
    int count;
};

template <BadNttpStruct Cfg>
struct UsesBadNttpStruct {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UsesBadNttpStruct, compute)>;
};

struct NttpBase {
    std::int64_t a;
};
struct DerivedNttpStruct : NttpBase {};

template <DerivedNttpStruct Cfg>
struct UsesDerivedNttpStruct {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UsesDerivedNttpStruct, compute)>;
};

struct EmptyNttpStruct {};

template <EmptyNttpStruct Cfg>
struct UsesEmptyNttpStruct {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UsesEmptyNttpStruct, compute)>;
};

template <double Gain>
struct NttpPortCollision {
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, NttpPortCollision, compute)>;
};

struct NoMethods {
    using tapeout_methods = tapeout::methods<>;
};

struct MultipleInits {
    static MultipleInits init();
    using Init = TAPEOUT_METHOD(init, MultipleInits, init);
    using tapeout_methods = tapeout::methods<Init, Init>;
};

struct MultipleComputes {
    static void compute();
    using Compute = TAPEOUT_METHOD(compute, MultipleComputes, compute);
    using tapeout_methods = tapeout::methods<Compute, Compute>;
};

struct CleanupOnly {
    int x = 0;
    void cleanup() noexcept;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(cleanup, CleanupOnly, cleanup)>;
};

struct MultipleCleanups {
    int x = 0;
    void compute();
    void a() noexcept;
    void b() noexcept;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MultipleCleanups, compute),
                                             TAPEOUT_METHOD(cleanup, MultipleCleanups, a),
                                             TAPEOUT_METHOD(cleanup, MultipleCleanups, b)>;
};

struct NotValueInitializable {
    explicit NotValueInitializable(double initial) : total(initial) {}
    double total;
    void on_input(EventIn<double, "input">, Out<double, "output">);
    using OnInput = TAPEOUT_METHOD(event, NotValueInitializable, on_input);
    // Initialization fails before cross-method duplicate checks.
    using tapeout_methods = tapeout::methods<OnInput, OnInput>;
};

struct NotMethodTag {
    using tapeout_methods = tapeout::methods<int>;
};

struct RvalueQualifiedMethod {
    double gain;
    void compute(In<double, "x">) &&;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, RvalueQualifiedMethod, compute)>;
};

struct OtherNode {
    double gain;
    void step(In<double, "x">);
    static void static_step(In<double, "x">);
};

struct ForeignMethod {
    double gain;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, OtherNode, step)>;
};

struct ForeignStatic {
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, OtherNode, static_step)>;
};

struct MethodBase {
    double count;
    void compute();
};

struct InheritedReceiver : MethodBase {
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, InheritedReceiver, compute)>;
};

struct OperatorMethod {
    double gain;
    void operator[](In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, OperatorMethod, operator[])>;
};

struct StatelessNonStatic {
    void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, StatelessNonStatic, compute)>;
};

struct CleanupWithPort {
    double total;
    void compute();
    void cleanup(Out<double, "total">) noexcept;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CleanupWithPort, compute),
                                             TAPEOUT_METHOD(cleanup, CleanupWithPort, cleanup)>;
};

struct CleanupThrows {
    int count;
    void compute();
    void cleanup();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CleanupThrows, compute),
                                             TAPEOUT_METHOD(cleanup, CleanupThrows, cleanup)>;
};

struct NonPortArg {
    static void compute(double);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, NonPortArg, compute)>;
};

struct PortByRef {
    static void compute(In<double, "x">&);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, PortByRef, compute)>;
};

struct KeywordPort {
    static void compute(In<double, "from">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, KeywordPort, compute)>;
};

struct DuplicatePortName {
    static void compute(In<double, "x">, Out<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DuplicatePortName, compute)>;
};

struct BadInitReturn {
    static void init();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, BadInitReturn, init)>;
};

struct MultipleParams {
    static MultipleParams init(Param<double, "a">, Param<double, "b">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, MultipleParams, init)>;
};

struct BadComputeReturn {
    static int compute();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadComputeReturn, compute)>;
};

struct ParamOutsideInit {
    static void compute(Param<double, "gain">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ParamOutsideInit, compute)>;
};

struct ConstOutInCompute {
    static void compute(ConstOut<double, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ConstOutInCompute, compute)>;
};

struct ConstOutStateful {
    double state;
    static constexpr ConstOutStateful init(ConstOut<double, "output"> out) {
        out.set(1.0);
        return {1.0};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutStateful, init)>;
};

struct ConstOutWithParam {
    static constexpr ConstOutWithParam init(Param<double, "k">, ConstOut<double, "output">) { return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutWithParam, init)>;
};

struct ConstOutMixedWrites {
    static constexpr ConstOutMixedWrites init(ConstOut<double, "a">, Out<double, "b">) { return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutMixedWrites, init)>;
};

struct ConstOutWithCompute {
    static constexpr ConstOutWithCompute init(ConstOut<double, "output">) { return {}; }
    static void compute(In<double, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutWithCompute, init),
                                             TAPEOUT_METHOD(compute, ConstOutWithCompute, compute)>;
};

struct EventWithoutEventIn {
    static void on_tick(Out<double, "value">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, EventWithoutEventIn, on_tick)>;
};

struct ComputeWithEventIn {
    static void compute(EventIn<double, "tick">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ComputeWithEventIn, compute)>;
};

struct InitWithEventIn {
    static InitWithEventIn init(EventIn<double, "tick">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, InitWithEventIn, init)>;
};

struct MethodListedTwice {
    static void on_tick(EventIn<double, "tick">);
    using OnTick = TAPEOUT_METHOD(event, MethodListedTwice, on_tick);
    using tapeout_methods = tapeout::methods<OnTick, OnTick>;
};

struct MethodNameReused {
    using Set = EventIn<double, "set">;
    using Reset = EventIn<double, "reset">;
    static void on(Set);
    static void on(Reset);
    using tapeout_methods = tapeout::methods<TAPEOUT_OVERLOAD(event, MethodNameReused, on, void (*)(Set)),
                                             TAPEOUT_OVERLOAD(event, MethodNameReused, on, void (*)(Reset))>;
};

struct EventNameReused {
    static void on_a(EventIn<double, "tick">);
    static void on_b(EventIn<double, "tick">);
    using tapeout_methods =
        tapeout::methods<TAPEOUT_METHOD(event, EventNameReused, on_a), TAPEOUT_METHOD(event, EventNameReused, on_b)>;
};

struct ParamNameReused {
    static ParamNameReused init(Param<double, "k">);
    static void compute(In<double, "k">);
    using tapeout_methods =
        tapeout::methods<TAPEOUT_METHOD(init, ParamNameReused, init), TAPEOUT_METHOD(compute, ParamNameReused, compute)>;
};

struct PortValueTypeConflict {
    static void on_a(EventIn<double, "a">, Out<double, "v">);
    static void on_b(EventIn<double, "b">, Out<float, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, PortValueTypeConflict, on_a),
                                             TAPEOUT_METHOD(event, PortValueTypeConflict, on_b)>;
};

struct PortAccessConflict {
    static PortAccessConflict init(Out<double, "v">);
    static void compute(In<double, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, PortAccessConflict, init),
                                             TAPEOUT_METHOD(compute, PortAccessConflict, compute)>;
};

struct ListLengthConflict {
    static ListLengthConflict init(ListIn<double, "xs", 3>);
    static void compute(ListIn<double, "xs", 4>);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ListLengthConflict, init),
                                             TAPEOUT_METHOD(compute, ListLengthConflict, compute)>;
};

struct EphemeralTwoWriters {
    static void on_a(EventIn<double, "a">, EphemeralOut<double, "v">);
    static void on_b(EventIn<double, "b">, EphemeralOut<double, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, EphemeralTwoWriters, on_a),
                                             TAPEOUT_METHOD(event, EphemeralTwoWriters, on_b)>;
};

// Param type violations
struct UnsupportedParam {
    static UnsupportedParam init(Param<int, "steps">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, UnsupportedParam, init)>;
};

using PairAlias = std::pair<double, double>;
struct ParamPairAlias {
    static ParamPairAlias init(Param<PairAlias, "pair">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamPairAlias, init)>;
};

struct RefParamStruct {
    double& gain;
};
struct ParamReference {
    static ParamReference init(Param<RefParamStruct, "gain">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamReference, init)>;
};

struct ParamBase {
    double gain;
};
struct DerivedParam : ParamBase {};
struct ParamWithBase {
    static ParamWithBase init(Param<DerivedParam, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamWithBase, init)>;
};

struct EmptyParamStruct {};
struct ParamNoFields {
    static ParamNoFields init(Param<EmptyParamStruct, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamNoFields, init)>;
};

struct BadFieldParamStruct {
    double initial;
    int steps;
};
struct ParamFieldNotScalar {
    static ParamFieldNotScalar init(Param<BadFieldParamStruct, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamFieldNotScalar, init)>;
};

struct def {
    double gain;
};
struct KeywordParamStruct {
    static KeywordParamStruct init(Param<def, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, KeywordParamStruct, init)>;
};

struct KeywordFieldParamStruct {
    double from;
};
struct KeywordParamField {
    static KeywordParamField init(Param<KeywordFieldParamStruct, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, KeywordParamField, init)>;
};

struct ParamOptionalTop {
    static ParamOptionalTop init(Param<std::optional<double>, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamOptionalTop, init)>;
};

struct NestedOptParam {
    std::optional<std::optional<double>> x;
};
struct ParamOptionalNested {
    static ParamOptionalNested init(Param<NestedOptParam, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamOptionalNested, init)>;
};

struct EmptyArrParam {
    std::array<double, 0> xs;
};
struct ParamEmptyArray {
    static ParamEmptyArray init(Param<EmptyArrParam, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamEmptyArray, init)>;
};

struct RecursiveParam {
    std::vector<RecursiveParam> children;
};
struct ParamRecursive {
    static ParamRecursive init(Param<RecursiveParam, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ParamRecursive, init)>;
};

struct UntypedParam {
    double gain;
};
struct MissingParamTrait {
    static MissingParamTrait init(Param<UntypedParam, "cfg">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, MissingParamTrait, init)>;
};

// Value type violations
struct TaggedBadField {
    std::string_view tag;
    double value;
};
struct HasFieldsNotValue {
    static void compute(Out<TaggedBadField, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, HasFieldsNotValue, compute)>;
};

struct HasUnitField {
    double x;
    tapeout::Unit u;
};
struct ValueEmptyField {
    static void compute(Out<HasUnitField, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ValueEmptyField, compute)>;
};

struct KeywordValueFieldStruct {
    double from;
};
struct ValueKeywordField {
    static void compute(Out<KeywordValueFieldStruct, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ValueKeywordField, compute)>;
};

struct KeywordNamedValue {
    double x;
};
struct ValueKeywordName {
    static void compute(Out<KeywordNamedValue, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ValueKeywordName, compute)>;
};

struct NonIdentNamedValue {
    double x;
};
struct ValueNonIdentName {
    static void compute(Out<NonIdentNamedValue, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ValueNonIdentName, compute)>;
};

namespace bid {
struct Price {
    double value;
};
}  // namespace bid

namespace ask {
struct Price {
    double value;
};
}  // namespace ask

struct DuplicateValueName {
    static void on_bid(EventIn<double, "bid_p">, Out<bid::Price, "bid">);
    static void on_ask(EventIn<double, "ask_p">, Out<ask::Price, "ask">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, DuplicateValueName, on_bid),
                                             TAPEOUT_METHOD(event, DuplicateValueName, on_ask)>;
};

struct NonAsciiFieldValue {
    double café;
};
struct ValueFieldNotIdentifier {
    static void compute(Out<NonAsciiFieldValue, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ValueFieldNotIdentifier, compute)>;
};

struct FieldNamedF64 {
    double x;
};
struct DuplicateValueNameWithField {
    static void compute(Out<FieldNamedF64, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DuplicateValueNameWithField, compute)>;
};

struct UntypedValue {
    double x;
};
struct MissingValueTrait {
    static void compute(Out<UntypedValue, "v">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MissingValueTrait, compute)>;
};

// Shape violations
struct ShapeMissingList {
    static void compute(Out<Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShapeMissingList, compute)>;
    using tapeout_shapes = Shape<"y", "nodes.size">;
};

struct ShapeInvalidEntry {
    static void compute(Out<Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShapeInvalidEntry, compute)>;
    using tapeout_shapes = tapeout::shapes<int>;
};

struct ShapeDuplicate {
    static void compute(Out<Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShapeDuplicate, compute)>;
    using tapeout_shapes = tapeout::shapes<Shape<"y", "nodes.first">, Shape<"y", "nodes.second">>;
};

struct ShapeNotOutput {
    static void compute(In<Vector<double>, "samples">, Out<Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShapeNotOutput, compute)>;
    using tapeout_shapes = tapeout::shapes<Shape<"samples", "nodes.like_x">>;
};

struct ShapeBadPath {
    static void compute(Out<Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShapeBadPath, compute)>;
    using tapeout_shapes = tapeout::shapes<Shape<"y", "nodes.class.size">>;
};

template <class T>
struct SimpleDoubleSpec {
    static T invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(T& v) noexcept { v = invalid(); }
    static bool is_valid(const T& v) noexcept { return !std::isnan(v.x); }
};

}  // namespace rules_bad

template <>
struct tapeout::ValueSpec<rules_bad::TaggedBadField> {
    static rules_bad::TaggedBadField invalid() noexcept { return {"", std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(rules_bad::TaggedBadField& v) noexcept { v.value = std::numeric_limits<double>::quiet_NaN(); }
    static bool is_valid(const rules_bad::TaggedBadField& v) noexcept { return !std::isnan(v.value); }
};

template <>
struct tapeout::ValueSpec<rules_bad::HasUnitField> {
    static rules_bad::HasUnitField invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN(), {}}; }
    static void invalidate(rules_bad::HasUnitField& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_bad::HasUnitField& v) noexcept { return !std::isnan(v.x); }
};

template <>
struct tapeout::ValueSpec<rules_bad::KeywordValueFieldStruct> {
    static rules_bad::KeywordValueFieldStruct invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(rules_bad::KeywordValueFieldStruct& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_bad::KeywordValueFieldStruct& v) noexcept { return !std::isnan(v.from); }
};

template <>
struct tapeout::ValueSpec<rules_bad::KeywordNamedValue> : rules_bad::SimpleDoubleSpec<rules_bad::KeywordNamedValue> {
    static constexpr std::string_view name = "class";
};

template <>
struct tapeout::ValueSpec<rules_bad::NonIdentNamedValue> : rules_bad::SimpleDoubleSpec<rules_bad::NonIdentNamedValue> {
    static constexpr std::string_view name = "Sample<2>";
};

template <>
struct tapeout::ValueSpec<rules_bad::bid::Price> {
    static rules_bad::bid::Price invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(rules_bad::bid::Price& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_bad::bid::Price& v) noexcept { return !std::isnan(v.value); }
};

template <>
struct tapeout::ValueSpec<rules_bad::ask::Price> {
    static rules_bad::ask::Price invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(rules_bad::ask::Price& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_bad::ask::Price& v) noexcept { return !std::isnan(v.value); }
};

template <>
struct tapeout::ValueSpec<rules_bad::NonAsciiFieldValue> {
    static rules_bad::NonAsciiFieldValue invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(rules_bad::NonAsciiFieldValue& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_bad::NonAsciiFieldValue& v) noexcept { return !std::isnan(v.café); }
};

template <>
struct tapeout::ValueSpec<rules_bad::FieldNamedF64> : rules_bad::SimpleDoubleSpec<rules_bad::FieldNamedF64> {
    static constexpr std::string_view name = "F64";
};

template <>
struct tapeout::ValueSpec<rules_bad::UntypedValue> : rules_bad::SimpleDoubleSpec<rules_bad::UntypedValue> {};

TAPEOUT_TYPE(rules_bad::MissingMethodsAlias, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::BadMethodsAlias, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::pass, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ThrowingDtor, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::DeletedDtor, "node_rules.cpp");
TAPEOUT_TEMPLATE(rules_bad::BadNttpProbe, "node_rules.cpp",
                 tapeout::Nttp<double, "factor", 1.0, std::numeric_limits<double>::infinity()>);
TAPEOUT_TYPE(rules_bad::BadNttpStruct, "node_rules.cpp");
TAPEOUT_TEMPLATE(rules_bad::UsesBadNttpStruct, "node_rules.cpp",
                 tapeout::Nttp<rules_bad::BadNttpStruct, "cfg">);
TAPEOUT_TYPE(rules_bad::DerivedNttpStruct, "node_rules.cpp");
TAPEOUT_TEMPLATE(rules_bad::UsesDerivedNttpStruct, "node_rules.cpp",
                 tapeout::Nttp<rules_bad::DerivedNttpStruct, "cfg">);
TAPEOUT_TYPE(rules_bad::EmptyNttpStruct, "node_rules.cpp");
TAPEOUT_TEMPLATE(rules_bad::UsesEmptyNttpStruct, "node_rules.cpp",
                 tapeout::Nttp<rules_bad::EmptyNttpStruct, "cfg">);
TAPEOUT_TEMPLATE(rules_bad::NttpPortCollision, "node_rules.cpp", tapeout::Nttp<double, "x">);
TAPEOUT_TYPE(rules_bad::NoMethods, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MultipleInits, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MultipleComputes, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::CleanupOnly, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MultipleCleanups, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NotValueInitializable, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NotMethodTag, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::RvalueQualifiedMethod, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ForeignMethod, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ForeignStatic, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::InheritedReceiver, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::OperatorMethod, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::StatelessNonStatic, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::CleanupWithPort, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::CleanupThrows, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NonPortArg, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::PortByRef, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordPort, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::DuplicatePortName, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::BadInitReturn, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MultipleParams, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::BadComputeReturn, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamOutsideInit, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ConstOutInCompute, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ConstOutStateful, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ConstOutWithParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ConstOutMixedWrites, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ConstOutWithCompute, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::EventWithoutEventIn, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ComputeWithEventIn, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::InitWithEventIn, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MethodListedTwice, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MethodNameReused, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::EventNameReused, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamNameReused, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::PortValueTypeConflict, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::PortAccessConflict, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ListLengthConflict, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::EphemeralTwoWriters, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::UnsupportedParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::PairAlias, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamPairAlias, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamReference, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::DerivedParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamWithBase, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::EmptyParamStruct, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamNoFields, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::BadFieldParamStruct, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamFieldNotScalar, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::def, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordParamStruct, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordFieldParamStruct, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordParamField, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamOptionalTop, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NestedOptParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamOptionalNested, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::EmptyArrParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamEmptyArray, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::RecursiveParam, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ParamRecursive, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MissingParamTrait, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::TaggedBadField, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::TaggedBadField, tag),
             TAPEOUT_FIELD(rules_bad::TaggedBadField, value));
TAPEOUT_TYPE(rules_bad::HasFieldsNotValue, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::HasUnitField, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::HasUnitField, x),
             TAPEOUT_FIELD(rules_bad::HasUnitField, u));
TAPEOUT_TYPE(rules_bad::ValueEmptyField, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordValueFieldStruct, "node_rules.cpp",
             TAPEOUT_FIELD(rules_bad::KeywordValueFieldStruct, from));
TAPEOUT_TYPE(rules_bad::ValueKeywordField, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::KeywordNamedValue, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::KeywordNamedValue, x));
TAPEOUT_TYPE(rules_bad::ValueKeywordName, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NonIdentNamedValue, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::NonIdentNamedValue, x));
TAPEOUT_TYPE(rules_bad::ValueNonIdentName, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::bid::Price, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::bid::Price, value));
TAPEOUT_TYPE(rules_bad::ask::Price, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::ask::Price, value));
TAPEOUT_TYPE(rules_bad::DuplicateValueName, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::NonAsciiFieldValue, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::NonAsciiFieldValue, café));
TAPEOUT_TYPE(rules_bad::ValueFieldNotIdentifier, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::FieldNamedF64, "node_rules.cpp", TAPEOUT_FIELD(rules_bad::FieldNamedF64, x));
TAPEOUT_TYPE(rules_bad::DuplicateValueNameWithField, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::MissingValueTrait, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ShapeMissingList, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ShapeInvalidEntry, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ShapeDuplicate, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ShapeNotOutput, "node_rules.cpp");
TAPEOUT_TYPE(rules_bad::ShapeBadPath, "node_rules.cpp");

namespace rules_bad {

// Instantiating ListIn must check its element even when the method never reads it.
// expected-error@*:* {{tapeout: an empty value type carries no data and can only be an event payload}}
void empty_element(ListIn<tapeout::Unit, "xs">) {}
// expected-error@*:* {{tapeout: a port value type needs a ValueSpec specialization}}
void const_element(ListIn<const double, "xs">) {}

void check_rules() {
    // expected-error@*:* {{tapeout: a node declares using tapeout_methods = tapeout::methods<...>}}
    (void)tapeout::check_node<MissingMethodsAlias>();
    // expected-error@*:* {{tapeout: a node declares using tapeout_methods = tapeout::methods<...>}}
    (void)tapeout::check_node<BadMethodsAlias>();
    // expected-error@*:* {{tapeout: declare the public spelling and header with TAPEOUT_TYPE}}
    (void)tapeout::check_node<MissingNodeTrait>();
    // expected-error@*:* {{tapeout: node short names, port names and param field names are not Python keywords}}
    (void)tapeout::check_node<pass>();
    // expected-error@*:* {{tapeout: a node type is destructible without throwing}}
    (void)tapeout::check_node<ThrowingDtor>();
    // expected-error@*:* {{tapeout: a node type is destructible without throwing}}
    (void)tapeout::check_node<DeletedDtor>();

    // expected-error@*:* {{tapeout: NTTP floating-point probes must be finite}}
    (void)tapeout::check_node<BadNttpProbe<1.0>>();
    // expected-error@*:* {{tapeout: every field of an NTTP struct must be a supported NTTP scalar}}
    (void)tapeout::check_node<UsesBadNttpStruct<BadNttpStruct{}>>();
    // expected-error@*:* {{tapeout: NTTP structs cannot have bases}}
    (void)tapeout::check_node<UsesDerivedNttpStruct<DerivedNttpStruct{}>>();
    // expected-error@*:* {{tapeout: an NTTP struct has at least one field}}
    (void)tapeout::check_node<UsesEmptyNttpStruct<EmptyNttpStruct{}>>();
    // expected-error@*:* {{tapeout: NTTP parameter names must not collide with port names}}
    (void)tapeout::check_node<NttpPortCollision<1.0>>();

    // expected-error@*:* {{tapeout: a node lists at least one method in tapeout_methods other than cleanup}}
    (void)tapeout::check_node<NoMethods>();
    // expected-error@*:* {{tapeout: a node has at most one init}}
    (void)tapeout::check_node<MultipleInits>();
    // expected-error@*:* {{tapeout: a node has at most one compute}}
    (void)tapeout::check_node<MultipleComputes>();
    // expected-error@*:* {{tapeout: a node lists at least one method in tapeout_methods other than cleanup}}
    (void)tapeout::check_node<CleanupOnly>();
    // expected-error@*:* {{tapeout: a node has at most one cleanup}}
    (void)tapeout::check_node<MultipleCleanups>();
    // expected-error@*:* {{tapeout: a node without init is value-initializable}}
    (void)tapeout::check_node<NotValueInitializable>();
    // expected-error@*:* {{tapeout: list a member with TAPEOUT_METHOD or TAPEOUT_OVERLOAD}}
    (void)tapeout::check_node<NotMethodTag>();
    // expected-error@*:* {{tapeout: a method cannot be &&-qualified or variadic}}
    (void)tapeout::check_node<RvalueQualifiedMethod>();
    // expected-error@*:* {{tapeout: every method in tapeout_methods is a member function of the node}}
    (void)tapeout::check_node<ForeignMethod>();
    // expected-error@*:* {{tapeout: every method in tapeout_methods is a member function of the node}}
    (void)tapeout::check_node<ForeignStatic>();
    // expected-error@*:* {{tapeout: every method in tapeout_methods is a member function of the node}}
    (void)tapeout::check_node<InheritedReceiver>();
    // expected-error@*:* {{tapeout: a method name is an ASCII identifier}}
    (void)tapeout::check_node<OperatorMethod>();
    // expected-error@*:* {{tapeout: a node without state (an empty struct) has only static methods}}
    (void)tapeout::check_node<StatelessNonStatic>();
    // expected-error@*:* {{tapeout: cleanup is a void member function without ports}}
    (void)tapeout::check_node<CleanupWithPort>();
    // expected-error@*:* {{tapeout: cleanup is noexcept}}
    (void)tapeout::check_node<CleanupThrows>();

    // expected-error@*:* {{tapeout: every method argument must be an In, ListIn, Out, EphemeralOut, ConstOut, EventIn, EventOut or Param passed by value}}
    (void)tapeout::check_node<NonPortArg>();
    // expected-error@*:* {{tapeout: every method argument must be an In, ListIn, Out, EphemeralOut, ConstOut, EventIn, EventOut or Param passed by value}}
    (void)tapeout::check_node<PortByRef>();
    // expected-error@*:* {{tapeout: node short names, port names and param field names are not Python keywords}}
    (void)tapeout::check_node<KeywordPort>();
    // expected-error@*:* {{tapeout: port names are unique within a method}}
    (void)tapeout::check_node<DuplicatePortName>();
    // expected-error@*:* {{tapeout: init is a static member function returning the node type}}
    (void)tapeout::check_node<BadInitReturn>();
    // expected-error@*:* {{tapeout: init takes at most one Param}}
    (void)tapeout::check_node<MultipleParams>();
    // expected-error@*:* {{tapeout: compute and event return void}}
    (void)tapeout::check_node<BadComputeReturn>();
    // expected-error@*:* {{tapeout: Param appears only in init}}
    (void)tapeout::check_node<ParamOutsideInit>();
    // expected-error@*:* {{tapeout: ConstOut appears only in init}}
    (void)tapeout::check_node<ConstOutInCompute>();
    // expected-error@*:* {{tapeout: ConstOut requires a stateless node}}
    (void)tapeout::check_node<ConstOutStateful>();
    // expected-error@*:* {{tapeout: init with ConstOut takes no read ports}}
    (void)tapeout::check_node<ConstOutWithParam>();
    // expected-error@*:* {{tapeout: init with ConstOut cannot mix mutable and immutable outputs}}
    (void)tapeout::check_node<ConstOutMixedWrites>();
    // expected-error@*:* {{tapeout: a node with ConstOut lists only init in tapeout_methods}}
    (void)tapeout::check_node<ConstOutWithCompute>();
    // expected-error@*:* {{tapeout: an event method takes exactly one EventIn}}
    (void)tapeout::check_node<EventWithoutEventIn>();
    // expected-error@*:* {{tapeout: init and compute take no EventIn}}
    (void)tapeout::check_node<ComputeWithEventIn>();
    // expected-error@*:* {{tapeout: init and compute take no EventIn}}
    (void)tapeout::check_node<InitWithEventIn>();

    // expected-error@*:* {{tapeout: a method is listed once in tapeout_methods}}
    (void)tapeout::check_node<MethodListedTwice>();
    // expected-error@*:* {{tapeout: listed methods have distinct names}}
    (void)tapeout::check_node<MethodNameReused>();
    // expected-error@*:* {{tapeout: two event methods must have different EventIn names}}
    (void)tapeout::check_node<EventNameReused>();
    // expected-error@*:* {{tapeout: the Param port's name is not used by a port of another method}}
    (void)tapeout::check_node<ParamNameReused>();
    // expected-error@*:* {{tapeout: a port name has one access, kind, value type, list length and ephemeral setting across the node's methods}}
    (void)tapeout::check_node<PortValueTypeConflict>();
    // expected-error@*:* {{tapeout: a port name has one access, kind, value type, list length and ephemeral setting across the node's methods}}
    (void)tapeout::check_node<PortAccessConflict>();
    // expected-error@*:* {{tapeout: a port name has one access, kind, value type, list length and ephemeral setting across the node's methods}}
    (void)tapeout::check_node<ListLengthConflict>();
    // expected-error@*:* {{tapeout: an EphemeralOut port has one writer; use Out for a port with several writers}}
    (void)tapeout::check_node<EphemeralTwoWriters>();

    // expected-error@*:* {{tapeout: unsupported runtime parameter type}}
    (void)tapeout::check_node<UnsupportedParam>();
    // expected-error@*:* {{tapeout: unsupported runtime parameter type}}
    (void)tapeout::check_node<ParamPairAlias>();
    // expected-error@*:* {{tapeout: unsupported runtime parameter type}}
    (void)tapeout::check_node<ParamReference>();
    // expected-error@*:* {{tapeout: unsupported runtime parameter type}}
    (void)tapeout::detail::check_param_type<double&>();
    // expected-error@*:* {{tapeout: parameter structs cannot have bases}}
    (void)tapeout::check_node<ParamWithBase>();
    // expected-error@*:* {{tapeout: a param struct has at least one field}}
    (void)tapeout::check_node<ParamNoFields>();
    // expected-error@*:* {{tapeout: unsupported runtime parameter type}}
    // expected-error@*:* {{tapeout: every field of a parameter struct must be a parameter type}}
    (void)tapeout::check_node<ParamFieldNotScalar>();
    // expected-error@*:* {{tapeout: a param struct's short name is not a Python keyword}}
    (void)tapeout::check_node<KeywordParamStruct>();
    // expected-error@*:* {{tapeout: node short names, port names and param field names are not Python keywords}}
    (void)tapeout::check_node<KeywordParamField>();
    // expected-error@*:* {{tapeout: a Param cannot be std::optional; put the optional value in a struct field}}
    (void)tapeout::check_node<ParamOptionalTop>();
    // expected-error@*:* {{tapeout: nested optional parameters cannot distinguish two nulls}}
    (void)tapeout::check_node<ParamOptionalNested>();
    // expected-error@*:* {{tapeout: a parameter array must have at least one element}}
    (void)tapeout::check_node<ParamEmptyArray>();
    // expected-error@*:* {{tapeout: recursive parameter structs are not supported}}
    // expected-error@*:* {{tapeout: every field of a parameter struct must be a parameter type}}
    (void)tapeout::check_node<ParamRecursive>();
    // expected-error@*:* {{tapeout: declare the public spelling and header with TAPEOUT_TYPE}}
    (void)tapeout::check_node<MissingParamTrait>();

    // expected-error@*:* {{tapeout: a structured value requires a class aggregate with at least one field, each of a value type}}
    (void)tapeout::check_node<HasFieldsNotValue>();
    // expected-error@*:* {{tapeout: an empty value type carries no data and is not a field of a struct value type}}
    (void)tapeout::check_node<ValueEmptyField>();
    // expected-error@*:* {{tapeout: field names of a struct value type are not Python keywords}}
    (void)tapeout::check_node<ValueKeywordField>();
    // expected-error@*:* {{tapeout: a value type name is an ASCII identifier and not a Python keyword}}
    (void)tapeout::check_node<ValueKeywordName>();
    // expected-error@*:* {{tapeout: a value type name is an ASCII identifier and not a Python keyword}}
    (void)tapeout::check_node<ValueNonIdentName>();
    // expected-error@*:* {{tapeout: two distinct C++ value types in one node have the same value name}}
    (void)tapeout::check_node<DuplicateValueName>();
    // expected-error@*:* {{tapeout: every field of a struct value type is named by an ASCII identifier}}
    (void)tapeout::check_node<ValueFieldNotIdentifier>();
    // expected-error@*:* {{tapeout: two distinct C++ value types in one node have the same value name}}
    (void)tapeout::check_node<DuplicateValueNameWithField>();
    // expected-error@*:* {{tapeout: declare the public spelling and header with TAPEOUT_TYPE}}
    (void)tapeout::check_node<MissingValueTrait>();

    // expected-error@*:* {{tapeout: declare tapeout_shapes as tapeout::shapes<...>}}
    (void)tapeout::check_node<ShapeMissingList>();
    // expected-error@*:* {{tapeout: each entry in tapeout_shapes must be a tapeout::Shape}}
    (void)tapeout::check_node<ShapeInvalidEntry>();
    // expected-error@*:* {{tapeout: each tensor output has at most one Shape}}
    (void)tapeout::check_node<ShapeDuplicate>();
    // expected-error@*:* {{tapeout: Shape must name a tensor output of the node}}
    (void)tapeout::check_node<ShapeNotOutput>();
    // expected-error@*:* {{tapeout: Shape requires a dotted Python function path}}
    (void)tapeout::check_node<ShapeBadPath>();
}

}  // namespace rules_bad
