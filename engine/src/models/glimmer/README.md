# src/models/glimmer/

The engine of Muse Glimmer 1.5 30B (GGUF architecture `muse-glimmer`). Headers: `engine/include/strata/models/glimmer/`.

- `model.hpp` loads the weights of some or all layers on one GPU and runs them with the steps in `kernels/`. The GPUs
  must hold all of the model's weights together.
- `paged_model.hpp` plugs the model into the shared paged engine, with a `Model` for each card of a layer split;
  `strata-glimmer` (`engine/src/program/glimmer_main.cpp`) is the program. It has no drafter so far.

The cards of a split take turns, so it gives room, not speed. `--layer-split auto` gives the fastest card the layers
that fit there, and moves some to the others before a request whose conversation needs their room
(`PagedEngine::fit_cut`). `engine/tests/glimmer/split_compare.cpp` checks with a real model that a split gives the same
scores.

A picture's rows from the picture reader take the place of the embeddings of its `<|patch|>` tokens, and are normalized
like them.

The model is *dense*: it has no experts, so every token reads all of its weights, and the engine's pools hold
conversations only. One pass takes the tokens of several conversations, since a pass costs about the same for a few
tokens as for one.

A prompt is read in pieces of up to 2048 tokens. On NVIDIA cards with the tensor cores for it, `attend_prompt` (in
`kernels/cuda/attend_prompt.cu`) lets eight tokens share the reading of their cells; `attend` does a token at a time.
The matrix products of a prompt are in 8 bits on those cards (`prefill::I8Gemm`; the setting `prompt-i8`), else in FP16.
`engine/tests/glimmer/prompt_bench.cpp` shows where the time goes: on an RTX 3080, 74% of it is the products.

What made prompts faster on an RTX 3080 (a piece at token 8192, tokens per second): 449 at first, 961 with
`attend_prompt` and pieces of 2048 instead of 512, 1,344 once `Gemm::native` cut the weights into slices of a multiple
of 64 rows, and 1,667 to 1,714 with 8-bit products. On that card 8-bit products did 1.35 times as many sums a second
as FP16, not twice. Over the 34 questions of score-texts.ts, 8 bits scored -0.0055 +- 0.0040 against FP16 (lower is
better): going on with a text -0.0147 +- 0.0066, repeating a part of it 0.0037 +- 0.0033.

Every layer keeps the keys and values of all tokens (52 KiB a token), although three of four layers read only the last
2048. So a conversation can go back to any token without restore points.

The answers to compare with are llama.cpp's (`src/models/muse-glimmer.cpp` at the pin in
`engine/third_party/llama.cpp.commit`). `engine/tests/nemochonk/reference_dump.cpp` writes llama.cpp's values after each
layer, and `engine/tests/glimmer/layer_compare.cpp` gives each layer of this engine the same input and compares the
output.
