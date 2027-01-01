# Muse Glimmer 1.5: Strataq and Basalt-Ampere, 31 December 2026

[Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) is another engine that grew out of Strata, tuned for RTX 30
series cards. Without its drafter it writes as fast as Strataq. It reads prompts 3 to 4.5 times as fast. With its
drafter, which Strataq does not have for this model, it also writes 1.8 to 2.4 times as fast on one card, and a JSON
list 16 times as fast.

The PC has an RTX 3080 (20 GB, PCIe 4.0 x16), an RTX 3060 (12 GB, PCIe 3.0 x4), a Ryzen 9 5900XT and 48 GB of RAM at
2133 MT/s, and runs NixOS. Averages of two rounds in one start, in tokens per second.

| | Chat | JSON list | Essay | Read 1,600-1,900 | Read 6,200-6,300 | Read 11,700-12,100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080 alone:** Strataq | 35.0 | 33.0 | 34.7 | 564 | 506 | 461 |
| Basalt without its drafter | 33.7 | 33.1 | 33.5 | 1,864 | 2,041 | 2,070 |
| Basalt with its drafter | 84.0 | 537 | 63.6 | 1,964 | 2,042 | 2,108 |
| **Both cards:** Strataq | 34.5 | 33.4 | 34.0 | 548 | 481 | 442 |
| Basalt without its drafter | 33.3 | 31.7 | 31.8 | 1,723 | 1,854 | 1,896 |
| Basalt with its drafter | 68.0 | 302 | 52.3 | 1,621 | 1,719 | 1,763 |

Strataq read more slowly the longer the prompt was, and Basalt did not. The cause was Strataq's attention. The next
commit moved it to tensor cores, and the RTX 3080 alone then read the three sizes at 760, 834 and 845. With two more
changes that evening it read them at 1,454, 1,619 and 1,591
([what they were](../../../engine/src/models/glimmer/README.md)).

## What to keep in mind

- **The files differ.** Both are 4-bit versions of nokeep's Muse-Glimmer-1.5-30B-Unbound: `INT4-Q4_K` (GGUF) for Strataq
  and `NVFP4` for Basalt. The quality of the answers was not compared.
- **Basalt's drafter on the RTX 3080 alone needed less context:** 16,384 tokens instead of 32,768, int8 instead of FP16
  for the conversation's memory, and 200 MiB kept free. Otherwise it did not fit.
- **One start each.** The two rounds differed by up to 10%.
- **The CPU's boost was off** (3.3 GHz), because the PC had crashed under load that day. The RTX 3080 ran at its
  limit of 320 W and reached 84 °C.

## Run it

Strataq was 2539b5979, with `--max-context 32768 --concurrent 1 --vram-reserve-mib 1024`, and both cards with the
automatic split. Basalt was v0.11.0-ampere.4, with `--max-context 32768 --kv fp16 --spec 0`, or `--spec 16` with the
drafter, and `--gpu 1` or `--gpu 1,0 --gpu-mode split`. The script is the one of
[29 December](../2026-12-29-strataq-basalt/README.md):

```sh
cd benchmarks/bespoke/2026-12-29-strataq-basalt
node --experimental-transform-types run.ts --config glimmer.json --out /tmp/speed --read 1600,6400,12600
```

For Basalt, start its server first and add `--url http://127.0.0.1:8090`. `WORK` and `CHECKOUT` stand for this PC's
folders in `results.json`.
