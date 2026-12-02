// Research helper: compare complete teacher-forced logits without writing raw rows to disk.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr llama_token visual_first = 131075;
static constexpr llama_token visual_end = 327635;

static bool visual(llama_token token) {
    return token >= visual_first && token < visual_end;
}

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct metrics {
    double kld = 0.0;
    size_t same = 0;
    size_t count = 0;
};

static void evaluate(const char * path, bool tensor, const std::vector<llama_token> & tokens,
                     int32_t batch_size, size_t count, std::vector<float> & reference, metrics & result) {
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name(tensor ? "CUDA0" : "CUDA1"),
                                   tensor ? ggml_backend_dev_by_name("CUDA1") : nullptr, nullptr};
    require(devices[0] && (!tensor || devices[1]), "missing CUDA device");
    float split[] = {1.0f, 1.0f};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 999;
    mp.split_mode = tensor ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_NONE;
    mp.tensor_split = tensor ? split : nullptr;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    require(bool(model), "model load failed");
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab >= visual_end, "incomplete vocabulary");
    if (!tensor) {
        reference.resize(size_t(vocab) * count);
    } else {
        require(reference.size() == size_t(vocab) * count, "reference logits have different vocabulary");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = 6144;
    cp.n_batch = batch_size;
    cp.n_ubatch = batch_size;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    require(bool(ctx), "context init failed");
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(bool(batch), "batch init failed");

    std::vector<const float *> rows;
    rows.reserve(batch_size);
    std::vector<int32_t> outputs;
    outputs.reserve(batch_size);
    size_t seen = 0;
    // Ask for logits only at predictors of visual codes; no logits from or for the final frame token.
    for (size_t start = 0; start < tokens.size() && seen < count; start += batch_size) {
        llama_batch_ext_clear(batch.get());
        outputs.clear();
        for (size_t i = start; i < std::min(tokens.size(), start + batch_size); ++i) {
            const int32_t j = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(j >= 0, "invalid token or batch");
            const llama_pos pos = i;
            require(llama_batch_ext_set_pos(batch.get(), j, &pos), "position rejected");
            if (i + 1 < tokens.size() && visual(tokens[i + 1]) && seen + outputs.size() < count) {
                require(llama_batch_ext_set_output_logits(batch.get(), j, true), "logits flag rejected");
                outputs.push_back(j);
            }
        }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
        rows.clear();
        for (const auto j : outputs) {
            const float * row = llama_get_logits_ith(ctx.get(), j);
            require(row != nullptr, "missing logits row");
            rows.push_back(row);
        }
        if (!tensor) {
            for (const float * row : rows) {
                std::copy_n(row, vocab, reference.data() + seen * vocab);
                ++seen;
            }
            continue;
        }

        double kld = 0.0;
        size_t same = 0;
        int bad = 0;
        #pragma omp parallel for num_threads(4) reduction(+: kld, same) reduction(|: bad) if(rows.size() > 1)
        for (size_t j = 0; j < rows.size(); ++j) {
            const float * a = reference.data() + (seen + j) * vocab;
            const float * b = rows[j];
            const auto ia = std::max_element(a, a + vocab) - a;
            const auto ib = std::max_element(b, b + vocab) - b;
            same += ia == ib;
            double sum_a = 0.0, sum_b = 0.0, diff = 0.0;
            for (int32_t k = 0; k < vocab; ++k) {
                const double la = double(a[k]) - a[ia], lb = double(b[k]) - b[ib];
                const double p = std::exp(la);
                sum_a += p;
                sum_b += std::exp(lb);
                diff += p * (la - lb);
            }
            const double avg = diff / sum_a + std::log(sum_b / sum_a);
            bad |= !std::isfinite(avg);
            kld += avg;
        }
        require(!bad, "non-finite logits/divergence");
        result.same += same;
        result.kld += kld;
        seen += rows.size();
    }
    require(seen == count, "visual logits count did not match fixture");
    result.count = count;
}

int main(int argc, char ** argv) try {
    require(argc >= 5, "usage: nemotron-parity MODEL BATCH_SIZE VISUAL_LIMIT(0=all) FIXTURE.ids ...");
    const int32_t batch_size = std::stoi(argv[2]);
    const size_t limit = std::stoull(argv[3]);
    require(batch_size > 0 && batch_size <= 6144, "batch size outside context");
    ggml_backend_load_all();
    llama_backend_init();

    std::vector<float> reference; // reused between images; at most one full image of float32 logits
    metrics total;
    for (int arg = 4; arg < argc; ++arg) {
        std::ifstream fixture(argv[arg]);
        require(bool(fixture), "could not open fixture");
        std::vector<llama_token> tokens;
        for (llama_token token; fixture >> token;) {
            tokens.push_back(token);
        }
        require(fixture.eof() && !tokens.empty() && tokens.back() == 131073 && tokens.size() <= 6144, "invalid fixture");
        size_t count = std::count_if(tokens.begin(), tokens.end(), visual);
        if (limit != 0) {
            count = std::min(count, limit);
        }
        require(count > 0, "fixture contains no visual codes");
        metrics r;
        evaluate(argv[1], false, tokens, batch_size, count, reference, r);
        evaluate(argv[1], true, tokens, batch_size, count, reference, r);
        const double kld = r.kld / count;
        const double top1 = double(r.same) / count;
        std::printf("%s\t%zu\t%.8f\t%.4f%%\n", argv[arg], count, kld, 100.0 * top1);
        std::fflush(stdout);
        total.kld += r.kld;
        total.same += r.same;
        total.count += r.count;
    }
    const double mean_kld = total.kld / total.count;
    const double agreement = double(total.same) / total.count;
    std::printf("TOTAL\t%zu\t%.8f\t%.4f%%\n", total.count, mean_kld, 100.0 * agreement);
    llama_backend_free();
    return mean_kld <= 0.010 && agreement >= 0.85 ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
}
