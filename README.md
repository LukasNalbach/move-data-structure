# move-data-structure

This repository contains a C++ implementation of the move data structure [1] with the balancing of [2]. The move data
structure stores a function on the positions [0, n) that maps whole intervals of positions to other intervals (a
disjoint interval sequence). A move query computes the image of a position in O(1) time.

- `move_data_structure<enc, mode>` is built in parallel from the pairs of the interval sequence.
- A move query takes a position and the index of the input interval that contains it. It returns the image of the
  position and the index of the input interval that contains the image.
- `enc` is the encoding of the intervals. It is `CACHE_LINES` (default) or `ELIAS_FANO`. `ELIAS_FANO` stores the
  starting positions Elias-Fano coded and is smaller.
- `mode` is `UNI` (default) or `BI`. `BI` also supports move queries on the inverse function and can only be used with
  `CACHE_LINES`.
- The data structure can store up to 5 extra rows. A row contains one value of a given bit width per input interval.

## Build

Requirements: a C++20 compiler (GCC 13 or later, Clang 18 or later), CMake 3.21 or later and OpenMP.

```shell
git clone https://github.com/LukasNalbach/move-data-structure.git
cd move-data-structure
cmake -B build
cmake --build build -j
```

`cmake` downloads the submodule [string-utils](https://github.com/LukasNalbach/string-utils). Its
[README](https://github.com/LukasNalbach/string-utils#options-and-environment-variables) describes the general options
and environment variables, e.g. `MOVE_DATA_STRUCTURE_MARCH_NATIVE`. The tests are written to `build/tests/` if
`MOVE_DATA_STRUCTURE_BUILD_TESTS` is switched on (default: `OFF`).

## C++ usage

Add move-data-structure to a CMake project and link the target `move_data_structure`:

```cmake
add_subdirectory(move-data-structure/ EXCLUDE_FROM_ALL)
target_link_libraries(<target> PRIVATE move_data_structure)
```

The construction parameters (`mds_params`) are:

- the number of threads
- the balancing parameter `a` (at least 2, default: 8)
- whether the construction is logged

### Building from pairs and move queries

```cpp
#include <move_data_structure/move_data_structure.hpp>

int main()
{
    // I = (0,1), (1,0) with n = 2 (swaps the positions 0 and 1)
    move_data_structure mds(make_mds_pairs({ { 0, 1 }, { 1, 0 } }, 2), 2);
    // 2 2
    std::cout << mds.num_intervals() << " " << mds.max_value() << std::endl;

    // move queries on a pair (position, index of its input interval)
    auto ix = mds.move(std::pair<uint64_t, uint64_t>{ 0, 0 });
    std::cout << ix.first << "," << ix.second << std::endl; // 1,1
    uint64_t i = 1, x = 1;
    mds.move(i, x);
    std::cout << i << "," << x << std::endl; // 0,0

    // a sequence that is not 2-balanced: the output interval [0, 4) contains
    // 4 = 2a starting positions; the balancing splits the input interval
    // [4, 8) into [4, 6) and [6, 8), i.e., adds the pair (6, 2)
    move_data_structure balanced(
        make_mds_pairs({ { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 }, { 4, 0 } }, 8),
        8, { .num_threads = 1, .a = 2 });
    for (uint64_t y = 0; y < balanced.num_intervals(); y++)
        std::cout << "(" << balanced.p(y) << "," << balanced.q(y) << ") ";
    std::cout << std::endl; // (0,4) (1,5) (2,6) (3,7) (4,0) (6,2)

    // the fields of an input interval: its length, idx(x) (the input interval
    // containing q(x)), offs(x) = q(x) - p(idx(x))
    // 2 2 0
    std::cout << balanced.len(5) << " " << balanced.idx(5) << " "
              << balanced.offs(5) << std::endl;

    // the input interval of a position and the offset in it (binary search),
    // then a move query
    auto [x7, o7] = balanced.interval_and_offset(7);
    std::cout << x7 << "," << o7 << std::endl; // 5,1
    uint64_t j = 7;
    balanced.move(j, x7);
    std::cout << j << "," << x7 << std::endl; // 3,3
}
```

### Encodings, the inverse and extra rows

```cpp
#include <move_data_structure/move_data_structure.hpp>

int main()
{
    std::vector<std::pair<uint64_t, uint64_t>> pairs =
        { { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 }, { 4, 0 } };

    // ELIAS_FANO: move takes and returns positions, move_offset the offset in the
    // input interval
    move_data_structure<ELIAS_FANO> mds_ef(make_mds_pairs(pairs, 8), 8,
        { .a = 2, .input_interval_queries = true });
    std::cout << mds_ef.input_interval_at(7) << std::endl; // 5
    uint64_t i = 7, x = 5;
    mds_ef.move(i, x);
    std::cout << i << "," << x << std::endl; // 3,3
    uint64_t o = 1; // position 7 = p(5) + 1
    x = 5;
    mds_ef.move_offset(o, x);
    std::cout << mds_ef.pos(x, o) << "," << x << std::endl; // 3,3

    // the two parts of a move query: start_move fetches the data that finish_move reads
    // into the cache, and other move queries can be performed in between
    o = 1;
    x = 5;
    mds_ef.start_move(o, x);
    std::cout << mds_ef.finish_move(o, x) << "," << x << std::endl; // 3,3

    // BI: move queries on the inverse function with the index y of the output
    // interval of a position
    move_data_structure<CACHE_LINES, BI> mds_bi(make_mds_pairs(pairs, 8), 8,
        { .a = 2 });
    i = 3;
    uint64_t y = mds_bi.output_interval_of(i, 3);
    mds_bi.move_inv(i, y);
    std::cout << i << " " << mds_bi.p_inv(y) << std::endl; // 7 7

    // one extra row of 3 bits per input interval
    move_data_structure mds_rows(make_mds_pairs(pairs, 8), 8, { .a = 2 },
        { 3 });
    for (uint64_t z = 0; z < mds_rows.num_intervals(); z++)
        mds_rows.set_row<0>(z, z + 1);
    // 6 3
    std::cout << mds_rows.row<0>(5) << " " << int(mds_rows.row_width<0>())
              << std::endl;
}
```

### Storing and loading

```cpp
#include <filesystem>
#include <move_data_structure/move_data_structure.hpp>

int main()
{
    move_data_structure mds(make_mds_pairs({ { 0, 1 }, { 1, 0 } }, 2), 2);

    std::ofstream out("mds.bin");
    mds.serialize(out); // or: mds >> out;
    out.close();

    move_data_structure loaded;
    std::ifstream in("mds.bin");
    // the number of extra rows (read from the file with CACHE_LINES)
    loaded.load(in, 0);
    in.close();
    // 2 1
    std::cout << loaded.num_intervals() << " " << loaded.q(0) << std::endl;

    std::filesystem::remove("mds.bin");
}
```

## Tests

```shell
cmake -B build -DMOVE_DATA_STRUCTURE_BUILD_TESTS=ON
cmake --build build
build/tests/test-move-data-structure
```

The tests check the functions with random inputs. These environment variables control them:

- `MOVE_DATA_STRUCTURE_TEST_SECONDS`: the maximum time per function in seconds (default: 10)
- `MOVE_DATA_STRUCTURE_TEST_ITERATIONS`: the maximum number of inputs per function (default: 1000)
- `MOVE_DATA_STRUCTURE_TEST_SEED`: the seed of the inputs. A failed test prints its seed; run the test with this seed to
  repeat its inputs.

## References

[1] Takaaki Nishimoto and Yasuo Tabei. Optimal-time queries on bwt-runs compressed indexes.
In 48th International Colloquium on Automata, Languages, and Programming (ICALP), 2021. ([paper](https://arxiv.org/abs/2006.05104))

[2] Nico Bertram, Johannes Fischer and Lukas Nalbach. Move-r: Optimizing the r-index.
In Symposium on Experimental Algorithms (SEA), 2024. ([paper](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2024.1))

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE). The submodules in [external/](external/) have
their own licenses.
