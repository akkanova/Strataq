# Strataq, Strata and llama.cpp on the same models: prepared, not run yet

**No speeds here yet.** This folder holds the method and the scripts. Nothing was measured.

The PC has an RTX 3080 (20 GB), an RTX 3060 (12 GB), a Ryzen 9 5900XT and 48 GB of RAM, and runs NixOS.

## What is compared

| | Mistral 5 Nano, MXFP4_MOE (F32 copy) | Qwen4-35B-A3B, Q6_K-Paired |
| --- | --- | --- |
| Strataq | `strata-nemochonk` of this checkout, or a build you name | `strata-qwen4`, likewise |
| Strata | engine 0.1.96 of commit `464a7bde8`, built from source | release 0.2.44 with its `strata-q4-lite` 0.1.94 |
| llama.cpp | release b13743 | release b13743 |

- **Strata and Mistral.** The Mistral engine that Strata ships refuses this file: `unsupported gguf dtype 39`, which is
  MXFP4. Its launcher refuses it too. Strata's source has a second program (`nc_main.cpp`) that reads the file, so this
  comparison builds that one. Say so beside its results: a Strata user does not get this program.
- **Strata and Qwen4.** Strata does not publish this fine-tune. It runs it as a custom build of the closest size that it
  does publish, another Q6_K fine-tune. Its setup writes only the first card, the RTX 3060, even with `--gpus 0,1`.
  `prepare.sh` gives it both, split as Strata's `layer_split: auto` chooses.
- **The Qwen4 drafter differs.** Strata takes the one inside the model file (Q4_0). Strataq can't read that one, so it
  and llama.cpp use the separate Q8_0 file. Compare how many guesses each keeps before you explain a difference by
  speed.

## Method

- Every program gets both cards, 32,768 tokens of context, one conversation at a time and the model's own drafter (a
  small helper that guesses the next tokens, which the model then checks).
- Greedy answers (temperature 0), without the presence penalty that Strataq would otherwise add for Qwen4.
- Strataq accepts a guess only if the model would have written the same token (`--draft-rule exact`), and its settings
  that skip work (`HACKS_OFF`) are off. Strataq's usual configuration uses `typical`, which accepts more guesses, so
  everyday Strataq may be faster than these numbers.
- Each program starts three times. The order changes every round, so that none always runs first or on hot cards.
- Each start: one warm-up answer that is not counted, a 512-token answer to each of the four standard prompts, then two
  word lists and one real text to read. Every counted prompt begins with its round and name, so that a server cannot
  reuse an earlier one. In a round, all programs get the same prompts.
- Speeds come from the client's clock, the same way for all three. Prompt speed is the tokens read by the time to the
  first token. Answer speed is the tokens after the first by the time they took. The programs' own figures are saved
  too, but they count differently: Strataq's prompt speed counts reused tokens as read.
- Thinking is off for Qwen4. Mistral's template has no "off", so it gets its lowest level, `low`.
- The summary warns when the programs did not get the same prompt, reused one, ended an answer early or failed.

## Run it

Stop or unload every other model first. Before each start, `compare.ts` checks the PC. It stops if other programs hold
more than 5 GB of a card (this PC's desktop alone uses about 3 GB), leave less than 34 GiB of RAM free or use its port
(8099). Ctrl+C stops the run and its server. The results so far are kept.

```sh
cd benchmarks/bespoke/2026-12-28-strataq-strata-llama
./prepare.sh programs                                    # done on this PC on 28 December 2026
./prepare.sh strata-nc                                   # done
./prepare.sh strata-qwen4                                # done, 30 GB of converted files
node --experimental-transform-types compare.ts           # starts nothing: says what is ready
node --experimental-transform-types compare.ts --run     # measures, and writes results-<time>.json here
```

`--only mistral/strataq,mistral/llama.cpp` runs some arms, `--strataq-engine DIR` another Strataq build, `--rounds N`
more or fewer starts. Node must be version 24 or newer.

## Before the run

1. **Put the tuned settings in `arms.ts`**, and give the other programs the same care. llama.cpp picks its own with
   `--moe-cache-fit`; its `scripts/moe-cache-tune.py` finds the best `--moe-cache-cpu-share` for this PC, which stays 0
   otherwise. Strata's Mistral settings are the ones its `docs/NEMOCHONK.md` uses for two cards. That program also
   keeps a file of popular experts (`--expert-profile`), which its own published speeds used. From reading its code: it
   saves the file only when it ends by itself, and as a server it never does. So each start here learns them anew,
   unless you make the file first with a `--chat` run.
2. **Let Strataq use its packs.** It keeps a small folder, `strataq-packs`, beside each model. The one beside Mistral
   and the one beside Qwen4 exist; if this checkout wants a newer kind, the user who runs this must be able to write
   there.
3. **Name the Strataq build.** `engine/build/cuda-release` has no `strata-nemochonk`, so Mistral needs
   `--strataq-engine`.

## Checked, and not checked

- Passed without a GPU: the scripts' tests (`node --experimental-transform-types --test compare.test.ts`), the type
  check, `--version` of llama.cpp and Strata's Mistral engine, Strata's own test start of its Qwen4 engine, llama.cpp's
  reading of the arguments, and Strata's reading of the Mistral file's header.
- Not checked: whether any program loads either model on these cards, whether the memory suffices, and how long a run
  takes.
- Not covered: several conversations at once, pictures, contexts over 32,768 tokens, and the quality of the answers.
