# src/models/nemochonk/

The engine of Mistral 5 Nano, whose open weights Mistral names NemoChonk-Nano-95B (GGUF architecture `nemochonk`).
Headers: `engine/include/strata/models/nemochonk/`.

- `model.hpp` runs the model, or a range of its layers, on one GPU, with the weights that `weights.hpp` loads and the
  steps in `kernels/`.
- `src/models/nemochonk/drafter.cpp` is `Model`'s part that guesses tokens with the model's drafter, a second GGUF
  file (`mtp-....gguf`) of one layer. It uses the model's own embeddings and head.
- The routed experts read the residual from before the layer's mixer. So `Model` routes first, and others compute the
  experts that the GPU lacks while it runs the mixer and the shared expert: the CPU those in RAM (`cpu_experts.hpp`),
  another GPU those that its pool holds (`lent_experts.hpp`). A prompt's experts in RAM are copied to the GPU instead
  (`prefill::StagedReluExperts`).
- `paged_model.hpp` plugs the model into the shared paged engine; `strata-nemochonk`
  (`engine/src/program/nemochonk_main.cpp`) is the program. `--layer-split auto` uses every GPU the program sees: the
  last one runs all layers and the others lend it experts. `--layer-split N` has the second GPU run the layers from N
  on.
- The app's picture reader (`strata-vision`) turns a picture into rows, one for each `[IMG]` token of the prompt. The
  model reads them in place of those tokens' embeddings (`PictureRows`), and so does the drafter.

Most layers are recurrent: they keep a fixed state that each token changes (31.7 MB a conversation), not a row a token.
So a conversation cannot go back to any token, only to a restore point, a copy of that state in RAM
(`Part::keep_point` in `paged_model.cpp`).

The answers to compare with are llama.cpp's (`src/models/nemochonk.cpp` at the pin in
`engine/third_party/llama.cpp.commit`). `engine/tests/nemochonk/` does it: `reference_dump.cpp` writes llama.cpp's
values after each layer, and `layer_compare.cpp` gives each layer of this engine the same input and compares the output.
Two more tools there need no real model: `make_synthetic_model.cpp` writes one of random weights to measure speed with,
and `split_compare.cpp` checks that several GPUs compute what one does, and that a token's embedding gives the same
scores when it arrives as a picture's row.
