# Graph benchmarks

Use the [build dependencies](../CONTRIBUTING.md#build-and-test) and a Python environment
with Tapeout on `PYTHONPATH`. From the repo root:

```sh
python -m bench.run
python -m bench.run tree:4096 tree:16384 --opaque 1
```

A bare shape name runs its default sizes. With no cases the runner uses the default list.
`--build-dir DIR` selects the CMake build directory (default `build/bench`).
On Apple silicon the runner rejects Rosetta. If your tools default to Intel, set
`CMAKE_OSX_ARCHITECTURES=arm64` and use a new build directory.

The runner builds all boards in Release mode before it times them one at a time.
Each board checks its outputs, warms up for 50 ms and runs seven samples of about
100 ms each. The table shows the median, minimum and maximum nanoseconds per call.
Each call includes input marks and cleanup. See the [tests](../tests/bench/test_bench.py).

- `tree`: a binary reduction of independent inputs. Use powers of two from 2 up.

`--opaque F` puts a fraction of the adds in `tree` out of line and labels the row, for example
`tree:1024@0.5`. The sorter still treats them as inline because it checks only whether the
node has state. Breadboard's cleanup shape is
absent because native Tapeout boards reject cleanup methods.
