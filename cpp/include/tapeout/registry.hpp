#pragma once

#include <tapeout/describe.hpp>
#ifdef TAPEOUT_INTERPRETER
#include <tapeout/detail/interpret.hpp>
#endif

#include <iosfwd>
#include <span>
#include <string>
#include <vector>

namespace tapeout {

using DescribeFn = NodeDesc (*)();

void add_entry(DescribeFn describe);

// A node library is a static library. The linker drops Register objects from a static archive unless the archive
// is linked whole, so the dump program links it with $<LINK_LIBRARY:WHOLE_ARCHIVE,library>.
template <class N>
struct Register {
    Register() {
#ifdef TAPEOUT_INTERPRETER
        static_assert(!CppType<N>::is_template, "tapeout: use RegisterInstance for a template instance");
        detail::interp::add_node<N>();
#else
        add_entry(&tapeout::describe<N>);
#endif
    }
    Register(const Register&) = delete;
    Register& operator=(const Register&) = delete;
};

template <template <auto...> class Template>
struct RegisterFamily {
    RegisterFamily() {
#ifdef TAPEOUT_INTERPRETER
        detail::interp::add_family<Template>();
#else
        add_entry(&tapeout::describe_family<Template>);
#endif
    }
    RegisterFamily(const RegisterFamily&) = delete;
    RegisterFamily& operator=(const RegisterFamily&) = delete;
};

template <class N>
struct RegisterInstance {
    static_assert(CppType<N>::is_template,
                  "tapeout: RegisterInstance takes an instance of a TAPEOUT_TEMPLATE node; use Register");
    RegisterInstance() {
#ifdef TAPEOUT_INTERPRETER
        detail::interp::add_node<N>();
#endif
    }
    RegisterInstance(const RegisterInstance&) = delete;
    RegisterInstance& operator=(const RegisterInstance&) = delete;
};

struct RegistryResult {
    std::string json;
    std::string error;
};

RegistryResult registry_json(std::span<const NodeDesc> nodes);

std::vector<NodeDesc> registered_nodes();

int dump_registry(std::ostream& out, std::ostream& err);

}  // namespace tapeout
