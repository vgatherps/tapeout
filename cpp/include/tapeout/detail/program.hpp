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

struct Call {
    void (*invoke)(const Memory&, const Call&, const Arg*);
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

template <class P>
P port(const Memory& memory, const Arg& arg) {
    using Info = port_traits<P>;
    using T = typename Info::value;
    auto* address = memory.base + arg.offset;
    if constexpr (Info::ephemeral) {
        // Only scratch changes type. A board value must survive a throw before the write.
        if (arg.flag_or_count) return P{*::new (address) T};
    }
    if constexpr (Info::kind == PortKind::event) {
        return P{*object<T>(address), memory.flags[arg.flag_or_count]};
    } else {
        return P{*object<T>(address)};
    }
}

template <class Tag, class... P>
void call(const Memory& memory, const Call& op, const Arg* args) {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (std::is_member_function_pointer_v<decltype(Tag::pointer)>) {
            auto* node = object<typename Tag::owner>(memory.base + op.state);
            (node->*Tag::pointer)(port<P>(memory, args[op.first + I])...);
        } else {
            (void)Tag::pointer(port<P>(memory, args[op.first + I])...);
        }
    }(std::index_sequence_for<P...>{});
}

template <class Node, std::size_t Index>
constexpr auto thunk() {
    using Tag = std::tuple_element_t<Index, typename methods_tuple<typename Node::tapeout_methods>::type>;
    return []<class... P>(PortList<P...>) { return &call<Tag, P...>; }(ports_of<Tag>{});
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
            op.invoke(memory, op, args);
            break;
        }
        }
    }
}

}  // namespace tapeout::detail::program
