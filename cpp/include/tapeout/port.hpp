#pragma once

#include <tapeout/name.hpp>
#include <tapeout/tensor.hpp>
#include <tapeout/value.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tapeout {

namespace detail {

template <FixedString Name>
consteval bool check_port_name() {
    constexpr std::size_t length = sizeof(Name.data) - 1;
    static_assert(Name.data[length] == '\0', "tapeout: a port name must end in a null character");
    if constexpr (Name.data[length] == '\0') {
        static_assert(is_identifier(std::string_view{Name.data, length}),
                      "tapeout: every port name is an ASCII identifier");
    }
    return true;
}

template <class T>
inline constexpr bool pass_by_value_v = false;
template <ValueType T>
inline constexpr bool pass_by_value_v<T> = Value<T>::pass_by_value;

template <class T>
inline constexpr bool ephemeral_value_v = std::is_trivially_default_constructible_v<T> &&
    std::is_trivially_copyable_v<T> && std::is_trivially_copy_assignable_v<T>;

template <class T>
inline constexpr bool always_loadable_v = false;
template <ValueType T>
inline constexpr bool always_loadable_v<T> = Value<T>::always_loadable;

// Generated calls must pass addressable board storage. A const bit-field would bind through a temporary.
template <class T>
class ReadPort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

    using Storage = std::conditional_t<pass_by_value_v<T>, T, const T&>;

public:
    template <class U>
        requires std::same_as<std::remove_const_t<U>, T>
    explicit ReadPort(U& storage) noexcept : value_(storage) {}
    ReadPort(const T&&) = delete;
    ReadPort(const ReadPort&) = default;
    ReadPort& operator=(const ReadPort&) = delete;

    bool is_valid() const noexcept { return Value<T>::is_valid(value_); }
    const T* valid_ref() const & noexcept { return is_valid() ? __builtin_addressof(value_) : nullptr; }
    const T* valid_ref() const && requires pass_by_value_v<T> = delete;
    std::optional<T> valid_copy() const
        requires std::is_copy_constructible_v<T>
    {
        if (is_valid()) {
            return std::optional<T>(std::in_place, value_);
        }
        return std::nullopt;
    }
    const T& get() const & noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }
    const T& get() const && requires pass_by_value_v<T> = delete;
    const T& operator*() const & noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }
    const T& operator*() const && requires pass_by_value_v<T> = delete;

private:
    Storage value_;
};

template <class T>
class WritePort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    template <std::same_as<T> U>
    constexpr explicit WritePort(U& storage) noexcept : value_(storage) {}
    constexpr WritePort(const WritePort&) = default;
    WritePort& operator=(const WritePort&) = delete;

    constexpr void set(const T& v) noexcept(std::is_nothrow_copy_assignable_v<T>)
        requires std::is_copy_assignable_v<T>
    {
        value_ = v;
    }
    constexpr T& operator*() noexcept { return value_; }
    constexpr void invalidate() noexcept { Value<T>::invalidate(value_); }

private:
    T& value_;
};

template <std::size_t Rank>
struct ListTensor {
    std::uint32_t offset;
    std::uint32_t dims[Rank];
};

template <class T>
struct TensorTraits {
    using element = T;
    using list_entry = std::uint32_t;
};

template <class T, std::size_t N>
struct TensorTraits<Vector<T, N>> {
    using element = T;
    using read_view = Vector<const T, N>;
    using list_entry = ListTensor<1>;
    static constexpr std::array extents{N};
    static constexpr bool matrix = false;
};

template <class T, std::size_t R, std::size_t C>
struct TensorTraits<Matrix<T, R, C>> {
    using element = T;
    using read_view = Matrix<const T, R, C>;
    using list_entry = ListTensor<2>;
    static constexpr std::array extents{R, C};
    static constexpr bool matrix = true;
};

template <class V>
concept Tensor = requires { typename TensorTraits<V>::read_view; };

template <class Arg, class Port>
concept FixedTensorArgument = Tensor<Arg> && Tensor<Port> &&
    std::same_as<typename TensorTraits<Arg>::element, typename TensorTraits<Port>::element> &&
    (TensorTraits<Arg>::matrix == TensorTraits<Port>::matrix) &&
    std::constructible_from<Arg, typename TensorTraits<Arg>::element*>;

template <class Arg, class Port>
consteval bool tensor_size_matches() {
    constexpr auto& sizes = TensorTraits<Arg>::extents;
    constexpr auto& declared = TensorTraits<Port>::extents;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (declared[i] != std::dynamic_extent && declared[i] != sizes[i]) return false;
    }
    return true;
}

template <class Arg, class Port>
concept FixedTensorFor = FixedTensorArgument<Arg, Port> && (!std::same_as<Arg, Port>) &&
    tensor_size_matches<Arg, Port>();

template <Tensor V, bool Read>
class TensorPort {
    using T = typename TensorTraits<V>::element;
    static_assert(!std::is_const_v<T>, "tapeout: declare tensor ports without const on the element type");
    static_assert(!std::is_empty_v<T>, "tapeout: a tensor port cannot have an empty element type");
    static_assert(ValueType<T>, "tapeout: a tensor element type needs a ValueSpec specialization");

    using Element = std::conditional_t<Read, const T, T>;
    using View = std::conditional_t<Read, typename TensorTraits<V>::read_view, V>;
    static constexpr bool matrix = TensorTraits<V>::matrix;
    static constexpr bool accessible = !Read || always_loadable_v<T>;

    template <class U>
    static constexpr bool valid_storage = std::same_as<U, T> || (Read && std::same_as<U, const T>);

    static const T* valid_address(const T& value) noexcept {
        return Value<T>::is_valid(value) ? __builtin_addressof(value) : nullptr;
    }

    View view_;

    template <Tensor, bool>
    friend class TensorPort;

protected:
    template <FixedTensorFor<V> U>
    constexpr explicit TensorPort(const TensorPort<U, Read>& arg) noexcept
        : view_([&] {
            auto* data = arg.view_.data();
            if constexpr (!matrix) return View{data, arg.size()};
            else if constexpr (TensorTraits<V>::extents[0] != std::dynamic_extent) return View{data, arg.cols()};
            else if constexpr (TensorTraits<V>::extents[1] != std::dynamic_extent) return View{data, arg.rows()};
            else return View{data, arg.rows(), arg.cols()};
        }()) {}

public:
    template <class U>
        requires (valid_storage<U> && std::constructible_from<View, U*>)
    constexpr explicit TensorPort(U* data) noexcept : view_(data) {}
    template <class U>
        requires (valid_storage<U> && std::constructible_from<View, U*, std::size_t>)
    constexpr explicit TensorPort(U* data, std::size_t size) noexcept : view_(data, size) {}
    template <class U>
        requires (valid_storage<U> && std::constructible_from<View, U*, std::size_t, std::size_t>)
    constexpr explicit TensorPort(U* data, std::size_t rows, std::size_t cols) noexcept : view_(data, rows, cols) {}
    constexpr TensorPort(const TensorPort&) = default;
    TensorPort& operator=(const TensorPort&) = delete;

    constexpr std::size_t size() const noexcept { return view_.size(); }
    constexpr std::size_t rows() const noexcept requires matrix { return view_.rows(); }
    constexpr std::size_t cols() const noexcept requires matrix { return view_.cols(); }
    constexpr Element* data() const noexcept requires accessible { return view_.data(); }
    constexpr auto span() const noexcept requires accessible { return view_.span(); }
    constexpr Element& operator[](std::size_t i) const noexcept requires (!matrix && accessible) {
        return view_[i];
    }
    constexpr Element& operator()(std::size_t r, std::size_t c) const noexcept requires (matrix && accessible) {
        return view_(r, c);
    }
    constexpr auto row(std::size_t r) const noexcept requires (matrix && accessible) { return view_.row(r); }
    constexpr auto col(std::size_t c) const noexcept requires (matrix && accessible) { return view_.col(c); }

    const T* valid_ref(std::size_t i) const noexcept requires (Read && !matrix) {
        return valid_address(view_[i]);
    }
    const T* valid_ref(std::size_t r, std::size_t c) const noexcept requires (Read && matrix) {
        return valid_address(view_(r, c));
    }
    bool is_valid(std::size_t i) const noexcept requires (Read && !matrix) { return valid_ref(i) != nullptr; }
    bool is_valid(std::size_t r, std::size_t c) const noexcept requires (Read && matrix) {
        return valid_ref(r, c) != nullptr;
    }
    constexpr void invalidate() const noexcept requires (!Read) {
        for (T& value : view_.span()) Value<T>::invalidate(value);
    }
};

template <Tensor V>
class ReadPort<V> : public TensorPort<V, true> {
public:
    using TensorPort<V, true>::TensorPort;
};

template <Tensor V>
class WritePort<V> : public TensorPort<V, false> {
public:
    using TensorPort<V, false>::TensorPort;
};

template <class T>
class EventOutPort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

public:
    template <std::same_as<T> U, std::same_as<bool> B>
    explicit EventOutPort(U& payload, B& trigger) noexcept : payload_(payload), trigger_(trigger) {}
    EventOutPort(const EventOutPort&) = default;
    EventOutPort& operator=(const EventOutPort&) = delete;

    T& operator*() noexcept { return payload_; }
    void trigger() noexcept { trigger_ = true; }

private:
    T& payload_;
    bool& trigger_;
};

template <Tensor V>
class EventOutPort<V> : public TensorPort<V, false> {
    using Base = TensorPort<V, false>;

    template <class>
    friend class EventOutPort;

protected:
    template <FixedTensorFor<V> U>
    constexpr explicit EventOutPort(const EventOutPort<U>& arg) noexcept : Base(arg), trigger_(arg.trigger_) {}

public:
    template <class U, std::same_as<bool> B>
    constexpr explicit EventOutPort(U* data, B& trigger) noexcept
        requires std::constructible_from<Base, U*> : Base(data), trigger_(trigger) {}
    template <class U, std::same_as<bool> B>
    constexpr explicit EventOutPort(U* data, std::size_t size, B& trigger) noexcept
        requires std::constructible_from<Base, U*, std::size_t> : Base(data, size), trigger_(trigger) {}
    template <class U, std::same_as<bool> B>
    constexpr explicit EventOutPort(U* data, std::size_t rows, std::size_t cols, B& trigger) noexcept
        requires std::constructible_from<Base, U*, std::size_t, std::size_t>
        : Base(data, rows, cols), trigger_(trigger) {}

    constexpr void trigger() noexcept { trigger_ = true; }

private:
    bool& trigger_;
};

template <class T>
class ParamPort {
    static_assert(!Tensor<T>, "tapeout: Param does not support tensors");

public:
    template <std::same_as<T> U>
    constexpr explicit ParamPort(const U& value) : value_(value) {}

    constexpr const T& operator*() const & noexcept { return value_; }
    const T& operator*() const && = delete;
    constexpr const T* operator->() const & noexcept { return __builtin_addressof(value_); }
    const T* operator->() const && = delete;

private:
    T value_;
};

}  // namespace detail

template <class T, detail::FixedString Name>
class In : public detail::ReadPort<T> {
    static_assert(detail::check_port_name<Name>());
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ReadPort<T>::ReadPort;

    template <detail::FixedTensorFor<T> U>
    constexpr In(const In<U, Name>& arg) noexcept : detail::ReadPort<T>(arg) {}
};

// The table holds byte offsets from the board and, for tensors, every member's full shape.
// Like an In, the list and its members are borrowed only for the duration of the call.
template <class T, detail::FixedString Name, std::size_t N = std::dynamic_extent>
class ListIn {
    using Member = In<T, Name>;
    static_assert(sizeof(Member) > 0);
    using Traits = detail::TensorTraits<T>;
    using Element = typename Traits::element;
    using Entry = typename Traits::list_entry;

    const void* base_;
    std::span<const Entry, N> table_;

    template <class, detail::FixedString, std::size_t>
    friend class ListIn;

    const Entry& entry(std::size_t i) const noexcept {
        assert(i < size());
        return table_[i];
    }

    const Element* address(std::uint32_t offset) const noexcept {
        auto* bytes = static_cast<const std::byte*>(base_) + offset;
        return std::launder(reinterpret_cast<const Element*>(bytes));
    }

    struct Iterator {
        using value_type = Member;
        using difference_type = std::ptrdiff_t;

        const ListIn* list;
        std::size_t i;

        Member operator*() const noexcept { return (*list)[i]; }
        Iterator& operator++() noexcept { ++i; return *this; }
        Iterator operator++(int) noexcept { return {list, i++}; }
        bool operator==(const Iterator&) const = default;
    };

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};

    constexpr explicit ListIn(const void* base, std::span<const Entry, N> table) noexcept
        requires (N != std::dynamic_extent) : base_(base), table_(table) {
        assert(base != nullptr || N == 0);
    }
    template <std::size_t M>
        requires (N == std::dynamic_extent && M != std::dynamic_extent)
    constexpr ListIn(const ListIn<T, Name, M>& arg) noexcept : base_(arg.base_), table_(arg.table_) {}
    constexpr ListIn(const ListIn&) = default;
    ListIn& operator=(const ListIn&) = delete;

    constexpr std::size_t size() const noexcept { return table_.size(); }
    constexpr bool empty() const noexcept { return table_.empty(); }

    const T& operator[](std::size_t i) const noexcept requires (!detail::Tensor<T> && detail::always_loadable_v<T>) {
        return *address(entry(i));
    }
    const T* valid_ref(std::size_t i) const noexcept requires (!detail::Tensor<T>) {
        const T* value = address(entry(i));
        return Value<T>::is_valid(*value) ? value : nullptr;
    }
    bool is_valid(std::size_t i) const noexcept requires (!detail::Tensor<T>) { return valid_ref(i) != nullptr; }
    std::optional<T> valid_copy(std::size_t i) const requires (!detail::Tensor<T> && std::is_copy_constructible_v<T>) {
        if (const T* value = valid_ref(i)) return std::optional<T>(std::in_place, *value);
        return std::nullopt;
    }

    Member operator[](std::size_t i) const noexcept requires detail::Tensor<T> {
        const auto& member = entry(i);
        const auto* data = address(member.offset);
        if constexpr (std::constructible_from<Member, const Element*>) {
            return Member{data};
        } else if constexpr (!Traits::matrix || Traits::extents[1] != std::dynamic_extent) {
            return Member{data, member.dims[0]};
        } else if constexpr (Traits::extents[0] != std::dynamic_extent) {
            return Member{data, member.dims[1]};
        } else {
            return Member{data, member.dims[0], member.dims[1]};
        }
    }
    Iterator begin() const noexcept requires detail::Tensor<T> { return {this, 0}; }
    Iterator end() const noexcept requires detail::Tensor<T> { return {this, size()}; }
};

template <class T, detail::FixedString Name>
class Out : public detail::WritePort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::WritePort<T>::WritePort;

    template <detail::FixedTensorFor<T> U>
    constexpr Out(const Out<U, Name>& arg) noexcept : detail::WritePort<T>(arg) {}
};

// Storage may be uninitialized. Every invocation that returns normally must set, emplace or invalidate
// the entire output exactly once. Never read prior contents or retain a port or storage reference.
template <class T, detail::FixedString Name>
class
#if __has_cpp_attribute(clang::trivial_abi)
    [[clang::trivial_abi]]
#endif
    EphemeralOut {
    static_assert(detail::check_port_name<Name>());
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");
    static_assert(detail::ephemeral_value_v<T>,
                  "tapeout: EphemeralOut requires trivial default construction, copying and assignment; use Out otherwise");

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    template <std::same_as<T> U>
    explicit EphemeralOut(U& storage) noexcept : ptr_(__builtin_addressof(storage)) {}
    EphemeralOut(const EphemeralOut&) = delete;
    EphemeralOut& operator=(const EphemeralOut&) = delete;
#ifndef NDEBUG
    ~EphemeralOut() {
        assert((ptr_ == nullptr || std::uncaught_exceptions() > 0) && "EphemeralOut must be set or invalidated");
    }
#endif

    void set(const T& v) noexcept { write(v); }
    void invalidate() noexcept { write(Value<T>::invalid()); }

    template <class... Args>
        requires std::constructible_from<T, Args...>
    T& emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        return write(T(std::forward<Args>(args)...));
    }

private:
    // Deleting every copy and move constructor would force indirect passing even with trivial_abi.
    EphemeralOut(EphemeralOut&&) = default;

    T& write(const T& value) noexcept {
        assert(ptr_ != nullptr && "EphemeralOut is written once per call");
        return *std::exchange(ptr_, nullptr) = value;
    }

    T* ptr_;
};

// Storage starts uninitialized. Never read an element before writing it.
// Write every element or call invalidate() before returning.
template <detail::Tensor V, detail::FixedString Name>
class EphemeralOut<V, Name> : public detail::WritePort<V> {
    static_assert(detail::check_port_name<Name>());
    using T = typename detail::TensorTraits<V>::element;
    static_assert(std::is_const_v<T> || detail::ephemeral_value_v<T>,
                  "tapeout: EphemeralOut tensor elements require trivial default construction, copying and assignment");

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::WritePort<V>::WritePort;

    template <detail::FixedTensorFor<V> U>
    constexpr EphemeralOut(const EphemeralOut<U, Name>& arg) noexcept : detail::WritePort<V>(arg) {}

    constexpr void invalidate() const noexcept {
        // In-place invalidation can leave fields of an uninitialized element unwritten.
        const T invalid = Value<T>::invalid();
        for (T& element : this->span()) element = invalid;
    }
};

template <class T, detail::FixedString Name>
class EventIn : public detail::ReadPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ReadPort<T>::ReadPort;

    template <detail::FixedTensorFor<T> U>
    constexpr EventIn(const EventIn<U, Name>& arg) noexcept : detail::ReadPort<T>(arg) {}
};

template <class T, detail::FixedString Name>
class EventOut : public detail::EventOutPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::EventOutPort<T>::EventOutPort;

    template <detail::FixedTensorFor<T> U>
    constexpr EventOut(const EventOut<U, Name>& arg) noexcept : detail::EventOutPort<T>(arg) {}
};

template <class T, detail::FixedString Name>
class Param : public detail::ParamPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ParamPort<T>::ParamPort;
};

// Immutable compile-time output written by a stateless init taking no read ports.
// Both Value<T>::invalid() and the init(...) call must be constant-evaluable; registered nodes
// are verified in consteval and generated boards evaluate init into inline constexpr storage.
template <class T, detail::FixedString Name>
class ConstOut : public detail::WritePort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::WritePort<T>::WritePort;
};

template <detail::Tensor T, detail::FixedString Name>
class ConstOut<T, Name> {
    static_assert(!detail::Tensor<T>, "tapeout: ConstOut does not support tensors");
};

}  // namespace tapeout
