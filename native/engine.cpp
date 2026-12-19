// Thin C layer over llama.cpp for src/fork/engine.rs: read the activations of
// a model, run it with one direction removed, write a copy without it.
// The search itself lives in Rust. No exception may cross into Rust.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int MAX_SEQ = 32;

// The two matrices of each block that write to the residual stream.
const char * const WRITERS[] = {".attn_output.weight", ".ffn_down.weight"};

bool ends_with(const char * s, const char * suffix) {
    const size_t n = strlen(s), m = strlen(suffix);
    return n >= m && strcmp(s + n - m, suffix) == 0;
}

bool is_writer(const char * name) {
    return std::any_of(std::begin(WRITERS), std::end(WRITERS), [&](const char * w) { return ends_with(name, w); });
}

void set_error(char * err, size_t len, const char * msg) {
    if (err && len) snprintf(err, len, "%s", msg);
}

struct FileCloser {
    void operator()(FILE * f) const { fclose(f); }
};

}  // namespace

struct fork_engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_embd = 0, n_layer = 0, n_vocab = 0, n_batch = 0;

    // capture: adds the last `keep` tokens of every block's output to `sum` [keep][n_layer][n_embd]
    double * sum = nullptr;
    int keep = 0, seen = 0;
    // ablation: x - strength * r (r.x) on what the writers output, the same as editing their weights
    std::vector<float> dir;
    float strength = 0;
    std::vector<float> buf;
    bool failed = false;

    ~fork_engine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    bool on_node(ggml_tensor * t, bool ask) {
        const bool capture = sum && strncmp(t->name, "l_out-", 6) == 0;
        const bool ablate = !dir.empty() && t->op == GGML_OP_MUL_MAT && t->src[0] && is_writer(t->src[0]->name);
        if (ask || !(capture || ablate)) return ask ? capture || ablate : true;
        const int64_t rows = ggml_nelements(t) / n_embd;
        if (t->type != GGML_TYPE_F32 || t->ne[0] != n_embd || !ggml_is_contiguous(t)) return !(failed = true);
        if (capture) {
            const int il = atoi(t->name + 6);
            if (il < 0 || il >= n_layer || rows < keep) return !(failed = true);
            buf.resize((size_t) keep * n_embd);
            ggml_backend_tensor_get(t, buf.data(), (size_t) (rows - keep) * n_embd * sizeof(float), buf.size() * sizeof(float));
            for (int k = 0; k < keep; k++) {
                double * out = sum + ((size_t) k * n_layer + il) * n_embd;
                for (int e = 0; e < n_embd; e++) out[e] += buf[(size_t) k * n_embd + e];
            }
        } else {
            buf.resize((size_t) rows * n_embd);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            for (int64_t y = 0; y < rows; y++) {
                float * x = buf.data() + y * n_embd;
                float dot = 0;
                for (int e = 0; e < n_embd; e++) dot += dir[e] * x[e];
                for (int e = 0; e < n_embd; e++) x[e] -= strength * dot * dir[e];
            }
            ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
        }
        seen++;
        return true;
    }

    // Runs the batch; false when llama.cpp failed or a hooked tensor was not as expected.
    bool process(llama_batch_ext * batch, int expected) {
        seen = 0;
        failed = false;
        llama_memory_clear(llama_get_memory(ctx), true);
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 && !failed && seen >= expected;
    }
};

namespace {

struct Batch {
    llama_batch_ext * b;
    explicit Batch(llama_context * ctx) : b(llama_batch_ext_init(ctx)) {}
    ~Batch() { llama_batch_ext_free(b); }
    int add(llama_seq_id seq, llama_token id, llama_pos pos, bool logits) {
        const int i = llama_batch_ext_add_token(b, seq, id);
        if (i < 0 || !llama_batch_ext_set_pos(b, i, &pos) || (logits && !llama_batch_ext_set_output_logits(b, i, true)))
            throw std::runtime_error("cannot fill the batch");
        return i;
    }
};

}  // namespace

extern "C" {

fork_engine * fork_engine_open(const char * path, int threads, char * err, size_t err_len) try {
    static const bool ready = [] {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
        }, nullptr);
        llama_backend_init();
        return true;
    }();
    (void) ready;
    auto e = std::make_unique<fork_engine>();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    e->model = llama_model_load_from_file(path, mp);
    if (!e->model) throw std::runtime_error("cannot load the model file");
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 4096;
    cp.n_seq_max = MAX_SEQ;
    cp.kv_unified = true;  // the sequences share the start of the prompt
    cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) { return static_cast<fork_engine *>(data)->on_node(t, ask); };
    cp.cb_eval_user_data = e.get();
    e->ctx = llama_init_from_model(e->model, cp);
    if (!e->ctx) throw std::runtime_error("not enough memory to load the model");
    e->vocab = llama_model_get_vocab(e->model);
    e->n_embd = llama_model_n_embd(e->model);
    e->n_layer = llama_model_n_layer(e->model);
    e->n_vocab = llama_vocab_n_tokens(e->vocab);
    e->n_batch = cp.n_batch;
    return e.release();
} catch (const std::exception & x) {
    set_error(err, err_len, x.what());
    return nullptr;
}

void fork_engine_close(fork_engine * e) { delete e; }

void fork_engine_sizes(const fork_engine * e, int * n_embd, int * n_layer, int * n_vocab) {
    *n_embd = e->n_embd;
    *n_layer = e->n_layer;
    *n_vocab = e->n_vocab;
}

// Number of tokens written, or a negative number when `cap` is too small.
int fork_engine_tokenize(const fork_engine * e, const char * text, int len, int32_t * out, int cap) {
    return llama_tokenize(e->vocab, text, len, out, cap, /*add_special*/ true, /*parse_special*/ true);
}

// Adds the output of every block for the last `keep` tokens to `sum` [keep][n_layer][n_embd].
bool fork_engine_capture(fork_engine * e, const int32_t * tokens, int n, int keep, double * sum) try {
    if (n < keep || n > e->n_batch) return false;
    Batch batch(e->ctx);
    // logits everywhere, so that the last block keeps every token too
    for (int i = 0; i < n; i++) batch.add(0, tokens[i], i, true);
    e->sum = sum;
    e->keep = keep;
    const bool ok = e->process(batch.b, e->n_layer);
    e->sum = nullptr;
    return ok;
} catch (const std::exception &) {
    e->sum = nullptr;
    return false;
}

// Removes `strength` times the unit vector `dir` from what each block writes (null: stop).
void fork_engine_ablate(fork_engine * e, const float * dir, float strength) {
    e->dir.assign(dir, dir ? dir + e->n_embd : dir);
    e->strength = strength;
}

// Adds `vec` to the output of block `layer` >= 1 (null: stop).
bool fork_engine_add(fork_engine * e, const float * vec, int layer) try {
    if (!vec) return llama_set_adapter_cvec(e->ctx, nullptr, 0, e->n_embd, 0, 0) == 0;
    if (layer < 1 || layer >= e->n_layer) return false;
    std::vector<float> all((size_t) e->n_embd * (e->n_layer - 1), 0.0f);
    std::copy(vec, vec + e->n_embd, all.begin() + (size_t) (layer - 1) * e->n_embd);
    return llama_set_adapter_cvec(e->ctx, all.data(), all.size(), e->n_embd, layer, layer) == 0;
} catch (const std::exception &) {
    return false;
}

// Log-probabilities of the token that follows each prompt, into `out` [n_prompts][n_vocab].
// `tokens` holds the prompts one after the other. The start they share is computed once.
bool fork_engine_next(fork_engine * e, const int32_t * tokens, const int * lens, int n_prompts, float * out) try {
    std::vector<const int32_t *> start;
    for (int p = 0, at = 0; p < n_prompts; at += lens[p++]) start.push_back(tokens + at);
    for (int first = 0; first < n_prompts;) {
        // as many prompts as fit in one batch
        int count = 0, total = 0;
        while (first + count < n_prompts && count < MAX_SEQ && total + lens[first + count] <= e->n_batch) total += lens[first + count++];
        if (!count) return false;
        int shared = lens[first] - 1;
        for (int s = 0; s < count; s++) {
            const int limit = std::min(shared, lens[first + s] - 1);
            shared = std::mismatch(start[first], start[first] + limit, start[first + s]).first - start[first];
        }
        Batch batch(e->ctx);
        for (int i = 0; i < shared; i++) {
            const int at = batch.add(0, start[first][i], i, false);
            for (int s = 1; s < count; s++)
                if (!llama_batch_ext_add_seq(batch.b, at, s)) return false;
        }
        std::vector<int> last(count);
        for (int s = 0; s < count; s++)
            for (int i = shared; i < lens[first + s]; i++) last[s] = batch.add(s, start[first + s][i], i, i + 1 == lens[first + s]);
        if (!e->process(batch.b, e->dir.empty() ? 0 : 2 * e->n_layer)) return false;
        for (int s = 0; s < count; s++) {
            const float * logits = llama_get_logits_ith(e->ctx, last[s]);
            if (!logits) return false;
            const double top = *std::max_element(logits, logits + e->n_vocab);
            double z = 0;
            for (int v = 0; v < e->n_vocab; v++) z += exp(logits[v] - top);
            z = top + log(z);
            float * row = out + (size_t) (first + s) * e->n_vocab;
            for (int v = 0; v < e->n_vocab; v++) row[v] = (float) (logits[v] - z);
        }
        first += count;
    }
    return true;
} catch (const std::exception &) {
    return false;
}

// Copies the GGUF file `src` to `dst` with W - strength * r (r^T W) in place of the writers of
// every block. These are stored in 8 bits: with their original 4 bits, rounding puts most of
// the removed part back. Everything else is copied as it is.
bool fork_write_model(const char * src, const char * dst, const float * dir, int n_embd, float strength,
                      const std::atomic<bool> * cancel, char * err, size_t err_len) try {
    const auto check = [](bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); };
    ggml_context * raw_meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> in(gguf_init_from_file(src, {/*no_alloc*/ true, &raw_meta}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(raw_meta, ggml_free);
    check(in && meta, "cannot read the model file");
    const ggml_type to = GGML_TYPE_Q8_0;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> out(gguf_init_empty(), gguf_free);
    gguf_set_kv(out.get(), in.get());
    const int64_t n_tensors = gguf_get_n_tensors(in.get());
    int writers = 0, blocks = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(in.get(), i);
        ggml_tensor * t = ggml_get_tensor(meta.get(), name);
        check(t, "unexpected tensor list");
        gguf_add_tensor(out.get(), t);
        blocks += ends_with(name, ".attn_norm.weight");
        if (!is_writer(name)) continue;
        check(ggml_n_dims(t) == 2 && t->ne[1] == n_embd && t->ne[0] % ggml_blck_size(to) == 0, "unexpected matrix shape");
        check(t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float, "unsupported weight format");
        gguf_set_tensor_type(out.get(), name, to);
        writers++;
    }
    check(blocks > 0 && writers == 2 * blocks, "this model's structure is not supported");
    check(gguf_write_to_file(out.get(), dst, /*only_meta*/ true), "cannot write the new model file");

    std::unique_ptr<FILE, FileCloser> r(fopen(src, "rb")), w(fopen(dst, "ab"));
    check(r && w, "cannot open the model files");
    const size_t align = gguf_get_alignment(out.get()), data_in = gguf_get_data_offset(in.get());
    const int n_threads = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 16);
    size_t written = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        check(!cancel || !cancel->load(), "cancelled");
        const char * name = gguf_get_tensor_name(in.get(), i);
        const ggml_tensor * t = ggml_get_tensor(meta.get(), name);
        std::vector<char> data(ggml_nbytes(t));
        check(fseeko(r.get(), (off_t) (data_in + gguf_get_tensor_offset(in.get(), i)), SEEK_SET) == 0
              && fread(data.data(), 1, data.size(), r.get()) == data.size(), "the model file is truncated");
        if (is_writer(name)) {
            const int64_t cols = t->ne[0], rows = t->ne[1];
            const size_t row_in = ggml_row_size(t->type, cols), row_out = ggml_row_size(to, cols);
            std::vector<float> W((size_t) (cols * rows));
            std::vector<char> q(row_out * rows);
            std::vector<std::vector<double>> part(n_threads, std::vector<double>(cols, 0.0));
            const auto parallel = [&](auto && f) {
                std::vector<std::thread> pool;
                for (int k = 0; k < n_threads; k++) pool.emplace_back([&, k] { f(k, rows * k / n_threads, rows * (k + 1) / n_threads); });
                for (auto & th : pool) th.join();
            };
            parallel([&](int k, int64_t from, int64_t end) {
                for (int64_t y = from; y < end; y++) {
                    float * x = &W[y * cols];
                    if (t->type == GGML_TYPE_F32) memcpy(x, &data[y * row_in], row_in);
                    else ggml_get_type_traits(t->type)->to_float(&data[y * row_in], x, cols);
                    for (int64_t c = 0; c < cols; c++) part[k][c] += (double) dir[y] * x[c];
                }
            });
            for (int k = 1; k < n_threads; k++) for (int64_t c = 0; c < cols; c++) part[0][c] += part[k][c];
            ggml_quantize_init(to);
            parallel([&](int, int64_t from, int64_t end) {
                for (int64_t y = from; y < end; y++) for (int64_t c = 0; c < cols; c++) W[y * cols + c] -= (float) (strength * dir[y] * part[0][c]);
                if (end > from) ggml_quantize_chunk(to, W.data(), q.data(), from * cols, end - from, cols, nullptr);
            });
            data.swap(q);
        }
        check(written == gguf_get_tensor_offset(out.get(), i), "unexpected file layout");
        data.resize(GGML_PAD(data.size(), align), 0);
        check(fwrite(data.data(), 1, data.size(), w.get()) == data.size(), "cannot write the new model file (disk full?)");
        written += data.size();
    }
    check(fflush(w.get()) == 0, "cannot write the new model file (disk full?)");
    return true;
} catch (const std::exception & x) {
    set_error(err, err_len, x.what());
    return false;
}

}  // extern "C"
