# Execution and storage

[Bind the board](BINDINGS.md) before calling [`plan_storage`](storage.py). Pass validated runtime plans, the physical reads, writes and trigger IDs of each call (`None` for a synthetic marker), and the logical type of each non-escaping output overwritten on every call. Exclude conditional `EventOut` payloads: a call can return without firing. Construction has separate temporaries.

Start each nonempty entry at chunk 0. After its calls, follow `next` unless `event` is present and false, in which case follow `skip`. A missing target returns. Every real writer of a trigger must precede its first test; the flag must remain stable after that.

An output stays on the board if distinct calls write it or any read can run without an earlier write in that entry. The same writer can appear in several entries. A trigger can have several writers; firing guarantees only the conditions common to all of them.

For each `off_board` output, look up its `OutputRef` in the entry's read-only slots. A missing key means a chunk local, including dead results. The mixed and type-grouped maps cover the same outputs. Choose the smaller layout using the target compiler's sizes and alignment.

[`test_storage.py`](../../../tests/emit/test_storage.py) compares the continuations and both storage choices with a direct interpreter of the original schedules.
