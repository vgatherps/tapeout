#pragma once

#include <tapeout/describe.hpp>

#include <iosfwd>
#include <span>
#include <string>
#include <vector>

namespace tapeout {

struct Entry {
    NodeDesc (*describe)();
    Entry* next;
};

void add_entry(Entry& entry) noexcept;

// A node library is a static library. The linker drops Register objects from a static archive unless the archive
// is linked whole, so the dump program links it with $<LINK_LIBRARY:WHOLE_ARCHIVE,library>.
template <class N>
struct Register {
    Entry entry;
    Register() : entry{&tapeout::describe<N>, nullptr} { add_entry(entry); }
    Register(const Register&) = delete;
    Register& operator=(const Register&) = delete;
};

struct RegistryResult {
    std::string json;
    std::string error;
};

RegistryResult registry_json(std::span<const NodeDesc> nodes);

std::vector<NodeDesc> registered_nodes();

int dump_registry(std::ostream& out, std::ostream& err);

}  // namespace tapeout
