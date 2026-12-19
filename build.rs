//! Builds the CPU part of llama.cpp (a git submodule) and the small C++ layer
//! over it, used to analyze and fork models. Chatting still goes through Ollama.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/engine.cpp");
    println!("cargo:rerun-if-changed=vendor/llama.cpp/CMakeLists.txt");
    let llama = Path::new("vendor/llama.cpp");
    if !llama.join("CMakeLists.txt").exists() {
        panic!("vendor/llama.cpp is empty: run `git submodule update --init --depth 1`");
    }
    // always optimized: an unoptimized build would be hundreds of times slower.
    // GGML_NATIVE tunes it for this machine's processor.
    let out = cmake::Config::new(llama)
        .profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_NATIVE", "ON")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_CCACHE", "OFF")
        .define("LLAMA_BUILD_COMMON", "OFF")
        .define("LLAMA_BUILD_TESTS", "OFF")
        .define("LLAMA_BUILD_TOOLS", "OFF")
        .define("LLAMA_BUILD_EXAMPLES", "OFF")
        .define("LLAMA_BUILD_SERVER", "OFF")
        .define("LLAMA_BUILD_APP", "OFF")
        .define("LLAMA_OPENSSL", "OFF")
        .build_target("llama")
        .build();
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .file("native/engine.cpp")
        .include(llama.join("include"))
        .include(llama.join("ggml/include"))
        .compile("fork_engine");
    for dir in ["src", "ggml/src"] {
        println!("cargo:rustc-link-search=native={}", out.join("build").join(dir).display());
    }
    // dependents first
    for lib in ["llama", "ggml", "ggml-cpu", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
}
