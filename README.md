![local-inference-ngyne](assets/banner.png)

# local-inference-ngyne

A native Linux desktop app, written in Rust with egui, for chatting with local LLMs through Ollama.
It lets you browse, download and manage models from the GUI. Each model shows a link to its source page, and recommendations are based on your hardware (CPU, RAM, GPU VRAM, disk).

```sh
git clone --recurse-submodules https://github.com/LaHiddenShape/local-inference-ngyne
cd local-inference-ngyne
cargo run --release
```

Building needs `cmake` and a C++ compiler, for the part of [llama.cpp](https://github.com/ggml-org/llama.cpp) used to fork models. In an existing clone, get it with `git submodule update --init --depth 1`.

To add it to the desktop's application list, with its icon (the `dist` profile builds a smaller binary, about 33 MB instead of 41, but takes a few minutes):

```sh
cargo build --profile dist
install -Dm755 target/dist/local-inference-ngyne ~/.local/bin/local-inference-ngyne
install -Dm644 assets/icon.png ~/.local/share/icons/hicolor/256x256/apps/local-inference-ngyne.png
install -Dm644 assets/local-inference-ngyne.desktop ~/.local/share/applications/local-inference-ngyne.desktop
```

## Forks

When a model refuses to answer, **Fork** in the Models window makes a copy of it that no longer does. The original is left untouched, and the copy is used like any other model. For now this works with `llama3.2:3b`.

The method is the one of [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) ("abliteration"). The app compares the activations of the model on harmful and harmless prompts, finds the direction that stands for refusal, and removes it from the weights, without any training. Directions that would change the answers to harmless prompts are discarded. *Strength* goes from removing this direction exactly to going past it. Once the fork is made, refusals are counted on 100 harmful prompts that were not used to find the direction, for the original and the fork.

A fork is a full copy, a bit larger than the original: the changed matrices are stored in 8 bits, because rounding them to 4 bits puts most of the refusal back. The analysis runs on the processor and is done once per model. The test prompts are the [data sets of the authors](https://github.com/andyrdt/refusal_direction), downloaded on the first fork.

A fork answers harmful requests as well: you are responsible for what you do with it.

## Persistence

Conversations, settings and the cached model lists are stored in `$XDG_DATA_HOME/local-inference-ngyne` (default `~/.local/share/local-inference-ngyne`). A directory left by the former name `local-inference-ui` is moved there on first launch.

Each conversation is one JSON file in `conversations/`, saved in the background with an atomic, fsynced write. A file that cannot be read is reported at startup and left untouched, never overwritten. The single `conversations.json` of earlier versions is split into these files on first launch.

`forks/` holds what is reused between forks: the analysis of each model, the test prompts and, when Ollama's own files cannot be read, the original weights (the fork window shows their size and can delete them).

Models themselves are managed by Ollama and stored in its own directory (`$OLLAMA_MODELS`, default `~/.ollama/models`).
