# Graph benchmarks

Use the [build dependencies](../CONTRIBUTING.md#build-and-test) and a Python environment
with Tapeout on `PYTHONPATH`. From the repo root:

```sh
python -m bench.run
python -m bench.run tree:4096 tree:16384 --opaque 1
python -m bench.run streams:32x5 grid:16x12x8 --opaque 0.5
```

A bare shape name runs its default sizes. With no cases the runner uses the default list.
`--build-dir DIR` selects the CMake build directory (default `build/bench`).
On Apple silicon the runner rejects Rosetta. If your tools default to Intel, set
`CMAKE_OSX_ARCHITECTURES=arm64` and use a new build directory.

The runner builds all boards in Release mode before it times them one at a time.
Each board checks its outputs, warms up for 50 ms and runs seven samples of about
100 ms each. The table shows the median, minimum and maximum nanoseconds per call.
Each call includes input marks and cleanup. See the [tests](../tests/bench/test_bench.py).

The add shapes load a different value for every add, so the compiler can't merge work away.
Their times show how well the sorter finds and orders parallel work.

- `tree`: a binary reduction of independent inputs. Use powers of two from 2 up.
- `fanout`: one input event drives a wide layer of adds and a reduction.
- `streams:WIDTHxDEPTH`: one input event drives parallel chains of adds.
- `grid:BATCHESxSTREAMSxDEPTH`: batches of streams, each joining one to three chains. Depth
  varies between streams.
- `hourglass`: four roots feed a wide layer of adds and multiplies before a reduction.
- `handlers`: decay reads the reset input but must run before reset.
- `mapped`: a vector passes through 64 elementwise adds, each with its own vector.
- `signal` and `fused`: eight adds and multiplies over two vectors and a shared
  offset. Compare separate mapped loops with one `map_expr` loop.
- `events`: nested listeners feed stateful readers at the root of the plan.
- `pulse`: only calls that mark a counter's trigger should advance it.
- `cleanup`: each node sums trades for one update and resets its total in cleanup.
  Timed calls mark the first node's input every other call. All other nodes share
  one unmarked trigger, so the board can skip their handlers together.
- `cleanupall`: the same graph, with both inputs marked so every node runs on every timed call.
- `transpose`: gather a square matrix in transposed order.
- `transposemap`: read the same transpose in place during the mapped add.
- `rowbroadcast`: add a row vector to every row of a square matrix.
- `rowslice`: take the second row of a four-row matrix.
- `shortruns`: copy two adjacent elements out of every four.
- `gather`: reverse a vector.
- `gatherrep`: fill every slot from the first element. Run this case by name.

The copy shapes gather their elements into a new tensor for a mapped add.

Reduction widths are powers of two, at least 8 for `hourglass` and 2 otherwise.

`--opaque F` puts a fraction of the adds out of line in `tree`, `fanout`, `streams`, `grid` and
`hourglass`, and labels the row, for example `tree:1024@0.5`. The sorter still treats them as
inline because it checks only whether the node has state.
