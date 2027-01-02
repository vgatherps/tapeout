#pragma once

#include <tapeout/detail/port_traits.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace tapeout::detail::program {

struct Memory {
    std::byte* base;
    bool* flags;
    std::uint64_t* ran;
    std::uint64_t* ran_summary;
};

struct Arg {
    std::uint32_t offset, flag_or_count;
    std::uint32_t dims[2]{};
    const void* list = nullptr;
};

struct Index {
    std::uint32_t row, col;
};

struct Call {
    void (*invoke)(const Memory&, const Call&, const Arg*, Index);
    std::uint32_t state, first;
    std::int32_t ran;
    std::uint32_t shape[2]{};
    std::uint32_t members = 1;
};

struct Copy {
    void (*invoke)(std::byte*, const Copy&);
    std::uint32_t source, target, count, source_step, target_step;
};

struct Step {
    enum Kind : std::uint32_t { call, copy, guard } kind;
    std::uint32_t index, end;
};

struct Clear {
    std::uint32_t first, count;
};

struct Group {
    int index;
    std::span<const Step> steps;
    std::span<const Clear> clears;

    void clear(bool* flags) const noexcept {
        for (auto range : clears) std::fill_n(flags + range.first, range.count, false);
    }
};

template <class T>
T* object(std::byte* address) {
    return std::launder(reinterpret_cast<T*>(address));
}

template <bool Mapped, class P>
P port(const Memory& memory, const Arg& arg, Index at) {
    using Info = port_traits<P>;
    using T = typename Info::value;
    if constexpr (requires { Info::length; }) {
        using Entry = typename TensorTraits<T>::list_entry;
        return P{memory.base, std::span<const Entry, Info::length>{static_cast<const Entry*>(arg.list), arg.dims[0]}};
    } else {
        using Element = typename Info::element;
        auto* address = memory.base + arg.offset;
        if constexpr (Info::ephemeral) {
            // Start the scratch array once. Board values must survive a throw partway through a map.
            if (arg.flag_or_count && !at.row && !at.col) ::new (address) Element[arg.flag_or_count];
        }
        auto* data = object<Element>(address);
        if constexpr (Info::kind == PortKind::event_tensor) {
            return tensor_port<P, T>(data, arg.dims, memory.flags[arg.flag_or_count]);
        } else if constexpr (Tensor<T>) {
            return tensor_port<P, T>(data, arg.dims);
        } else if constexpr (Info::kind == PortKind::event) {
            return P{*data, memory.flags[arg.flag_or_count]};
        } else {
            if constexpr (Mapped) data += at.row * arg.dims[0] + at.col * arg.dims[1];
            return P{*data};
        }
    }
}

template <bool Mapped, class Tag, class... P>
void call(const Memory& memory, const Call& op, const Arg* args, Index at) {
    auto invoke = [&]<std::size_t... I>(Index index, std::index_sequence<I...>) {
        if constexpr (std::is_member_function_pointer_v<decltype(Tag::pointer)>) {
            auto* node = object<typename Tag::owner>(memory.base + op.state);
            if constexpr (Mapped) node += index.col * op.shape[0] + index.row;
            (node->*Tag::pointer)(port<Mapped, P>(memory, args[op.first + I], index)...);
        } else {
            (void)Tag::pointer(port<Mapped, P>(memory, args[op.first + I], index)...);
        }
    };
    if constexpr (Mapped) {
        if (op.members == 1) {
            for (std::uint32_t col = 0; col < op.shape[1]; ++col)
                for (std::uint32_t row = 0; row < op.shape[0]; ++row)
                    invoke({row, col}, std::index_sequence_for<P...>{});
            return;
        }
    }
    invoke(at, std::index_sequence_for<P...>{});
}

template <class Node, std::size_t Index, bool Mapped>
constexpr auto thunk() {
    using Tag = std::tuple_element_t<Index, typename methods_tuple<typename Node::tapeout_methods>::type>;
    return []<class... P>(PortList<P...>) { return &call<Mapped, Tag, P...>; }(ports_of<Tag>{});
}

template <class T>
void copy(std::byte* base, const Copy& op) {
    auto* src = base + op.source;
    auto* dst = base + op.target;
    if (!op.source_step) {
        std::copy_n(object<const T>(src), op.count, object<T>(dst));
    } else {
        // Projected fields are not an array of T. Both steps are in bytes.
        for (std::size_t i = 0; i < op.count; ++i) {
            *object<T>(dst + i * op.target_step) = *object<const T>(src + i * op.source_step);
        }
    }
}

inline void run(const Memory& memory, std::span<const Step> steps, const Call* calls,
                const Arg* args, const Copy* copies) {
    for (std::size_t i = 0; i < steps.size();) {
        const auto& step = steps[i++];
        switch (step.kind) {
        case Step::guard:
            if (!memory.flags[step.index]) i = step.end;
            break;
        case Step::copy:
            copies[step.index].invoke(memory.base, copies[step.index]);
            break;
        case Step::call: {
            const auto& op = calls[step.index];
            if (op.ran >= 0) {
                const auto word = op.ran / 64;
                memory.ran_summary[word / 64] |= std::uint64_t{1} << (word % 64);
                memory.ran[word] |= std::uint64_t{1} << (op.ran % 64);
            }
            if (op.members == 1) {
                op.invoke(memory, op, args, {});
            } else {
                // map_expr admits only stateless compute methods, with no cleanup.
                for (std::uint32_t col = 0; col < op.shape[1]; ++col)
                    for (std::uint32_t row = 0; row < op.shape[0]; ++row)
                        for (const auto& member : std::span(&op, op.members))
                            member.invoke(memory, member, args, {row, col});
            }
            break;
        }
        }
    }
}

}  // namespace tapeout::detail::program
