#pragma once

#include <tapeout/describe.hpp>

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
    Register() { add_entry(&tapeout::describe<N>); }
    Register(const Register&) = delete;
    Register& operator=(const Register&) = delete;
};

template <template <auto...> class Template>
struct RegisterFamily {
    RegisterFamily() { add_entry(&tapeout::describe_family<Template>); }
    RegisterFamily(const RegisterFamily&) = delete;
    RegisterFamily& operator=(const RegisterFamily&) = delete;
};

struct RegistryResult {
    std::string json;
    std::string error;
};

RegistryResult registry_json(std::span<const NodeDesc> nodes);

std::vector<NodeDesc> registered_nodes();

int dump_registry(std::ostream& out, std::ostream& err);

}  // namespace tapeout
