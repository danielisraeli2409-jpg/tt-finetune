SFPI: Tenstorrent SFPU programming interface
============================================

Version: 7.71.0

Built from:

| Directory          | Branch                | Tag-Ref                       | Hash         | Git-Repo |
| ---------          | ------                | -------                       | ----         | -------- |
| .                  |                       | 7.71.0                        | 09c17d1bd82f | https://github.com/tenstorrent/sfpi |
| ./binutils         | main                  | 2.44-42-g9b9e5a1a             | 9b9e5a1adafd | https://github.com/tenstorrent/sfpi-binutils.git |
| ./gcc              |                       |                               | 83d1476846b5 | https://github.com/tenstorrent/sfpi-gcc.git |
| ./newlib           |                       |                               | 5e5e51f1dc56 | https://github.com/tenstorrent-forks/newlib-cygwin-mirror |

### Reporting a Bug

**For any issues with this software please file an issue at
`https://github.com/tenstorrent/tt-metal`, and mark it with an `sfpi`
label. Do not try to file a report in this repo.**

If you are reporting when using `tt-metal`, please follow the following
procedure to obtain a reproducible test case:

* Enable some logging:
```
export TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1 TT_METAL_KERNEL_MAP=1 
export TT_METAL_LOGGER_LEVEL=info TT_METAL_LOGGER_TYPES=BuildKernels,LLRuntime 
export TT_METAL_LOGGER_FILE=$(pwd)/logger.log
```

* Run your program or test, capturing the output: `pytest ... |& tee bug.log`
* Copy the log files: `cp logger.log bug.log ~/.cache/tt-metal-cache`
* Create a tarball of `tt-metal-cache`: `tar czf bug.tgz -C ~/.cache tt-metal-cache`
* Attach that tarball to your bug report.
* Please describe what the bug is (in excrutiating detail).

If you're doing something different, add `-save-temps=obj
-fdump-tree-all -fdump-rtl-all` to the compilation line.  Tar up the
intermediate files so-produed and record the command line you used.

In either case, also determine the version of the compiler you are using:
```
path/to/install/sfpi/compiler/bin/riscv-tt-elf-g++ --version
```

**Remember, I am unlikely to be familiar with your problem domain. I do
not have your header files. It's probably difficult, if not impossible,
to reproduce your development environment.**

