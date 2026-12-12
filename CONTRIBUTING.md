# Contributing

## Build and test

Needs CMake 3.24 or newer, Ninja, a C++20 Clang (Apple clang 17 and LLVM 21 are the tested ones), and three
libraries installed where CMake can find them: Boost 1.84 or newer (only the header-only Boost.PFR is used),
nlohmann_json, and doctest. With Homebrew: `brew install boost nlohmann-json doctest`.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Add `-DTAPEOUT_SANITIZE=ON` to the configure line to build the tests with AddressSanitizer and
UndefinedBehaviorSanitizer.

## Pull requests are small and stacked

One pull request does one thing and builds and passes its tests on its own. Work that needs several steps is a
stack: a chain of branches where each pull request is based on the branch below it and the bottom one is based on
`master`.

Branch names: `<stack>/<NN>-<topic>`, for example `nodedef/03-reflection`. `NN` is the position in the stack.

One-time setup in your clone, so that one rebase moves every branch of a stack:

```
git config rebase.updateRefs true
```

Opening a stack:

```
git push -u origin nodedef/02-value-types nodedef/03-reflection
gh pr create --base master                 --head nodedef/02-value-types
gh pr create --base nodedef/02-value-types --head nodedef/03-reflection
```

Every pull request description starts with the stack, bottom first, with the current one marked.

Changing a pull request in the middle of a stack: commit the change on its branch, then from the top branch of the
stack run `git rebase <changed-branch>`. With `rebase.updateRefs` every branch above moves with it. Push all moved
branches with `git push --force-with-lease origin <branches>`.

Merging: bottom first. When the bottom pull request merges and its branch is deleted, GitHub retargets the next one
to `master`. Rebase the rest of the stack onto `master` and push before merging the next.
