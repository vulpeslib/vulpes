# Debugging

## ASan
In debugging you should always use ASan.

For ASan and LeakSanitizer configuration, including MPI compatibility and leak suppressions, see [Compile options](../compile-options/index.md).

**WARNING:** Even if ASan isn’t reporting an error, it doesn’t mean the program is bug-free—it may simply be that its runtime modifications are inadvertently covering up a problem caused by **undefined behavior**.

## GDB
Assertion errors may be cryptic. To find where the assertion failed you can recover the backtrace using the GDB debugger as follows:
```
gdb <exec>
run
bt
```

## Petsc
```
-info -malloc_view -malloc_debug
```