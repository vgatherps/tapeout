# Execution and storage

Start with [`plan_storage`](storage.py). Pass validated runtime plans, the physical reads, writes and trigger IDs of each call (`None` for a synthetic marker), and the logical type of each non-escaping complete-overwrite output. Construction has separate temporaries.

Start each nonempty entry at chunk 0. After its calls, follow `next` unless `event` is present and false, in which case follow `skip`. A missing target returns. Every real writer of a trigger must precede its first test; the flag must remain stable after that.

An output outside `off_board` needs persistent storage across updates. For other outputs, look up `(call, output)` in the entry's slots. A missing key means a chunk local, including dead results. The mixed and type-grouped maps describe the same uses. Choose the smaller layout using the target compiler's sizes and alignment.

[`test_storage.py`](../../../tests/emit/test_storage.py) compares the continuations and both storage choices with a direct interpreter of the original schedules.
