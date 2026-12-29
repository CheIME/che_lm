// Zhiyi C++ engine harness for sentence benchmark.
//
// Reads cases.json (the same frozen Nova-eval cases as the Python runners), runs the engine's
// DecoderComposer::compose_lm on each sentence (no context, full pinyin slots, beam 8 + LM
// re-rank), and writes predictions.jsonl in the same schema as the Python runners.
//
//   zhiyi_eval_harness --model-dir <dir> --cases <cases.json> --out <predictions.jsonl>
//                       [--gpu <DirectML adapter index, -1 = CPU>] [--threads 4] [--limit N]
//
// Per-sentence latency is wall-clock around compose_lm (steady_clock). The harness prints a
// JSON line to stderr every 200 sentences with progress.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "laya/decoder_composer.h"
#include "laya/reranker.h"

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

struct Case {
  std::string id;
  std::string domain;
  std::string sentence;
  std::vector<std::string> syllables;
};

std::vector<Case> load_cases(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open cases: " + path);
  json j;
  in >> j;
  std::vector<Case> out;
  for (const auto& c : j.at("cases")) {
    Case k;
    k.id = c.at("case_id").get<std::string>();
    k.domain = c.at("domain").get<std::string>();
    k.sentence = c.at("sentence").get<std::string>();
    for (const auto& s : c.at("syllables")) k.syllables.push_back(s.get<std::string>());
    out.push_back(std::move(k));
  }
  return out;
}

// Escape a string for JSON (UTF-8 passthrough; escape ", \ and control chars).
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (unsigned char ch : s) {
    switch (ch) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", ch);
          o += buf;
        } else {
          o += static_cast<char>(ch);
        }
    }
  }
  o += '"';
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, cases_path, out_path;
  int gpu = -1;
  int threads = 4;
  long limit = 0;
  size_t beam = 8, count = 8;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--cases") cases_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--gpu") gpu = std::stoi(next());
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--limit") limit = std::stol(next());
    else if (a == "--beam") beam = std::stoul(next());
    else if (a == "--count") count = std::stoul(next());
    else { std::cerr << "unknown arg: " << a << "\n"; return 2; }
  }
  if (model_dir.empty() || cases_path.empty() || out_path.empty()) {
    std::cerr << "usage: zhiyi_eval_harness --model-dir DIR --cases FILE --out FILE [--gpu N] [--threads N] [--limit N]\n";
    return 2;
  }

  auto cases = load_cases(cases_path);
  if (limit > 0 && static_cast<long>(cases.size()) > limit) cases.resize(static_cast<size_t>(limit));

  const auto t_load0 = Clock::now();
  laya::RerankerOptions opt;
  opt.model_dir = model_dir;
  // The one graph (laya.feather.onnx) is found by kOneGraphFiles in model_dir; onnx_file is the
  // legacy default. Pick the first that exists so both 1222 and 1225 dirs work.
  for (size_t i = 0; i < laya::kOneGraphFileCount; ++i) {
    std::ifstream probe(model_dir + "/" + laya::kOneGraphFiles[i], std::ios::binary);
    if (probe) { opt.onnx_file = laya::kOneGraphFiles[i]; break; }
  }
  opt.intra_threads = threads;
  opt.gpu_device = gpu;
  // RerankerOptions: on the card the one graph's fused attention is wrong; keep the whole graph.
  opt.context_cache = (gpu < 0);
  opt.cache_dir = "";  // load as is; do not write a prepacked copy
  laya::Reranker model(opt);
  laya::DecoderComposer composer(model, model_dir);
  const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();

  laya::ComposeSearchOptions so;
  so.beam = beam;
  so.count = count;

  // Warm-up (ORT lazy init / DirectML shader compile), not timed.
  {
    std::vector<laya::Unit> u;
    for (const char* s : {"qu", "gong", "yuan"}) u.push_back(laya::Unit{'f', s, {}, 0});
    auto in = composer.sequence("", u);
    (void)composer.compose_lm("", in, so, laya::kComposeLmWeightSimplified);
  }
  std::cerr << "{\"loaded_ms\":" << load_ms << ",\"onnx\":\"" << opt.onnx_file << "\",\"gpu\":" << gpu
            << ",\"n\":" << cases.size() << "}\n";

  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    std::cerr << "cannot write " << out_path << "\n";
    return 1;
  }
  size_t done = 0, failed = 0;
  const auto t_all0 = Clock::now();
  for (const auto& c : cases) {
    std::vector<laya::Unit> units;
    units.reserve(c.syllables.size());
    for (const auto& s : c.syllables) units.push_back(laya::Unit{'f', s, {}, 0});
    const auto t0 = Clock::now();
    std::string text;
    std::string reason;
    bool ok = false;
    try {
      auto in = composer.sequence("", units);
      auto rows = composer.compose_lm("", in, so, laya::kComposeLmWeightSimplified);
      if (rows.empty()) {
        reason = "empty_compose";
      } else {
        text = rows.front().text;
        ok = true;
      }
    } catch (const std::exception& e) {
      reason = std::string("exception:") + e.what();
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    out << "{\"case_id\":" << jstr(c.id) << ",\"domain\":" << jstr(c.domain)
        << ",\"gold\":" << jstr(c.sentence) << ",\"pred\":" << jstr(text) << ",\"ok\":" << (ok ? "true" : "false")
        << ",\"reason\":" << jstr(reason) << ",\"latency_ms\":" << ms << "}\n";
    if (!ok) ++failed;
    if (++done % 200 == 0 || done == cases.size()) {
      const double el = std::chrono::duration<double>(Clock::now() - t_all0).count();
      std::cerr << "{\"progress\":" << done << ",\"of\":" << cases.size() << ",\"failed\":" << failed
                << ",\"elapsed_s\":" << el << "}\n";
    }
  }
  out.close();
  std::cerr << "{\"done\":" << done << ",\"failed\":" << failed << "}\n";
  return 0;
}
