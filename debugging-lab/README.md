# Debugging Lab — The Bug Hunt

**Do this after Module 2 (best after Module 4, once you know reductions).**

[`bug_hunt.cu`](bug_hunt.cu) is a small program that should center an array
(subtract its mean) and print `PASS`. It contains **exactly 5 planted bugs** — the five
most common CUDA bugs in the wild. Your mission: find and fix all five using the tools in
[DEBUGGING.md](../DEBUGGING.md), *not* by staring at the code until it confesses.

## Rules of engagement

1. Compile with line info so the sanitizer can name source lines:
   ```
   !nvcc -lineinfo -arch=sm_75 bug_hunt.cu -o hunt && ./hunt
   ```
2. Work symptom-first: run it, read the output, form a hypothesis, pick the tool.
   ```
   !compute-sanitizer ./hunt
   !compute-sanitizer --tool racecheck ./hunt
   !compute-sanitizer --tool initcheck ./hunt
   ```
3. Fix **one bug at a time** and re-run. (Realism warning: fixing one bug here *exposes*
   another — that's intentional, and exactly how real debugging sessions go.)
4. Keep a log: symptom → tool → root cause → fix. Five entries when you're done.
5. Check [SOLUTIONS.md](SOLUTIONS.md) only when you believe you have all five.

## Progressive hints (peek one at a time)

<details><summary>Hint 1</summary>
Is the mean the GPU computed even close to the CPU's? Print both. Two different bugs
corrupt it — one makes it garbage, one makes it slightly, *inconsistently* wrong.
</details>

<details><summary>Hint 2</summary>
Run the program 5 times. Does the reported mean change between runs? Run-to-run variation
means a race — <code>racecheck</code> will name the line.
</details>

<details><summary>Hint 3</summary>
<code>initcheck</code> will complain about two different allocations. One is a missing
initialization; the other is data that was only *partially* copied. Check every byte-count
argument in the file.
</details>

<details><summary>Hint 4</summary>
n is deliberately not a multiple of 256. Which elements never get processed? Look at the
verification output's "first mismatch at index" and compare it to blocks × threads.
</details>

<details><summary>Hint 5</summary>
After fixing the grid size, <code>memcheck</code> starts reporting something it didn't
before. Fixing bug #4 exposed bug #5. Which threads now exist that didn't earlier?
</details>
