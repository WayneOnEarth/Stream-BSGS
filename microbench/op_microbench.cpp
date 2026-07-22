// ============================================================================
// op_microbench.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================
// Note: section/proposition/theorem numbers referenced in comments below
// follow an earlier working draft; see the published paper for final numbering.

// op_microbench.cpp -- K-poly Operation Benchmark + Theorem 2 Evaluator
//
// Measures:
//   t_mul(K):  asymmetric multiplication (K-1)-poly x 2-poly -> K-poly
//   R_k:       relinearization (k+2)-poly -> 2-poly
//   Size(K):   ciphertext serialized size for K-poly
//
// Then automatically evaluates the marginal profitability condition
// (Theorem 2) for each transition H(k) -> H(k+1).
//
// Usage:
//   ./op_microbench [options]
//     --scheme   BFV|BGV|CKKS        (default: BFV)
//     --N        <ring dimension>     (default: 32768)
//     --ptmod    <plaintext modulus>   (default: 65537, ignored for CKKS)
//     --depth    <multiplicative depth>(default: 17)
//     --maxK     <max poly count>     (default: 10)
//     --runs     <timing runs>        (default: 10)
//     --warmup   <warmup runs>        (default: 1)
//     --csv      <output CSV path>    (default: micro_results.csv)

#include "openfhe.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <random>

using namespace lbcrypto;
using namespace std;
using Clock = chrono::steady_clock;

// =====================================================================
// Command-line argument parsing
// =====================================================================
struct Config {
    string scheme   = "BFV";
    uint32_t N      = 32768;
    int64_t  ptmod  = 65537;
    uint32_t depth  = 17;
    int      maxK   = 10;
    int      runs   = 10;
    int      warmup = 1;
    string   csvPath = "micro_results.csv";
    // CKKS-specific
    uint32_t scalingModSize = 50;
    uint32_t firstModSize   = 60;
};

Config parseArgs(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--scheme" && i + 1 < argc)  cfg.scheme = argv[++i];
        else if (arg == "--N" && i + 1 < argc)  cfg.N = atoi(argv[++i]);
        else if (arg == "--ptmod" && i + 1 < argc) cfg.ptmod = atoll(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc) cfg.depth = atoi(argv[++i]);
        else if (arg == "--maxK" && i + 1 < argc) cfg.maxK = atoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc) cfg.runs = atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) cfg.warmup = atoi(argv[++i]);
        else if (arg == "--csv" && i + 1 < argc) cfg.csvPath = argv[++i];
        else if (arg == "--scalingModSize" && i + 1 < argc) cfg.scalingModSize = atoi(argv[++i]);
        else if (arg == "--firstModSize" && i + 1 < argc) cfg.firstModSize = atoi(argv[++i]);
    }
    return cfg;
}

// =====================================================================
// Median of a sorted vector (more robust than mean for small samples)
// =====================================================================
double median(vector<double>& v) {
    sort(v.begin(), v.end());
    size_t n = v.size();
    if (n == 0) return 0.0;
    if (n % 2 == 0) return (v[n / 2 - 1] + v[n / 2]) / 2.0;
    return v[n / 2];
}

double mean(const vector<double>& v) {
    if (v.empty()) return 0.0;
    return accumulate(v.begin(), v.end(), 0.0) / v.size();
}

// =====================================================================
// Estimate ciphertext size in MB
// =====================================================================
double estimateSizeMB(const Ciphertext<DCRTPoly>& ct) {
    const auto& elems = ct->GetElements();
    if (elems.empty()) return 0.0;
    size_t numLimbs = elems[0].GetNumOfElements();
    size_t ringDim  = elems[0].GetRingDimension();
    size_t numPolys = elems.size();
    double bytes = (double)numPolys * numLimbs * ringDim * 8;
    return bytes / (1024.0 * 1024.0);
}

// =====================================================================
// main
// =====================================================================
int main(int argc, char* argv[])
{
    Config cfg = parseArgs(argc, argv);

    int maxRelinDeg = cfg.maxK - 1;

    cout << "================================================================\n"
         << "  MicroBenchmark: K-poly Operation Timing + Theorem 2 Evaluation\n"
         << "================================================================\n"
         << "  Scheme:     " << cfg.scheme << "\n"
         << "  N:          " << cfg.N << "\n";
    if (cfg.scheme != "CKKS")
        cout << "  ptmod:      " << cfg.ptmod << "\n";
    cout << "  Depth:      " << cfg.depth << "\n"
         << "  MaxK:       " << cfg.maxK << "\n"
         << "  MaxRelinDeg:" << maxRelinDeg << "\n"
         << "  Runs:       " << cfg.runs << " (warmup: " << cfg.warmup << ")\n"
         << "  CSV output: " << cfg.csvPath << "\n"
         << "================================================================\n\n";

    // ---- CryptoContext setup ----
    CryptoContext<DCRTPoly> cc;

    if (cfg.scheme == "BFV") {
        CCParams<CryptoContextBFVRNS> par;
        par.SetPlaintextModulus(cfg.ptmod);
        par.SetRingDim(cfg.N);
        par.SetMultiplicativeDepth(cfg.depth);
        par.SetMaxRelinSkDeg(maxRelinDeg);
        par.SetSecurityLevel(HEStd_NotSet);
        cc = GenCryptoContext(par);
    } else if (cfg.scheme == "BGV") {
        CCParams<CryptoContextBGVRNS> par;
        par.SetPlaintextModulus(cfg.ptmod);
        par.SetRingDim(cfg.N);
        par.SetMultiplicativeDepth(cfg.depth);
        par.SetMaxRelinSkDeg(maxRelinDeg);
        par.SetSecurityLevel(HEStd_NotSet);
        cc = GenCryptoContext(par);
    } else if (cfg.scheme == "CKKS") {
        CCParams<CryptoContextCKKSRNS> par;
        par.SetRingDim(cfg.N);
        par.SetMultiplicativeDepth(cfg.depth);
        par.SetScalingModSize(cfg.scalingModSize);
        par.SetFirstModSize(cfg.firstModSize);
        par.SetMaxRelinSkDeg(maxRelinDeg);
        par.SetSecurityLevel(HEStd_NotSet);
        cc = GenCryptoContext(par);
    } else {
        cerr << "Unknown scheme: " << cfg.scheme << endl;
        return 1;
    }

    cc->Enable(PKE);
    cc->Enable(LEVELEDSHE);

    cout << "CryptoContext generated.\n";

    // ---- Key generation ----
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);
    cout << "Keys generated (MaxRelinSkDeg=" << maxRelinDeg << ").\n\n";

    // ---- Create base 2-poly ciphertexts ----
    Ciphertext<DCRTPoly> ctBase;
    Ciphertext<DCRTPoly> ctChain;

    if (cfg.scheme == "CKKS") {
        vector<double> v1(cfg.N / 2, 1.0), v2(cfg.N / 2, 2.0);
        ctBase  = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(v1));
        ctChain = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(v2));
    } else {
        mt19937 rng(42);
        uniform_int_distribution<int64_t> dist(1, 100);
        vector<int64_t> v1(cfg.N), v2(cfg.N);
        for (uint32_t i = 0; i < cfg.N; i++) { v1[i] = dist(rng); v2[i] = dist(rng); }
        ctBase  = cc->Encrypt(kp.publicKey, cc->MakePackedPlaintext(v1));
        ctChain = cc->Encrypt(kp.publicKey, cc->MakePackedPlaintext(v2));
    }

    cout << "Base ciphertexts encrypted (" << ctBase->GetElements().size()
         << "-poly each).\n";

    // ---- Build K-poly ciphertexts by chaining EvalMultNoRelin ----
    vector<Ciphertext<DCRTPoly>> ctPoly(cfg.maxK + 1);
    ctPoly[2] = ctChain;

    cout << "Building K-poly ciphertexts: " << flush;
    for (int K = 3; K <= cfg.maxK; K++) {
        ctPoly[K] = cc->EvalMultNoRelin(ctPoly[K - 1], ctBase);
        size_t actualPoly = ctPoly[K]->GetElements().size();
        cout << K << "(" << actualPoly << ") " << flush;
        if ((int)actualPoly != K) {
            cerr << "\nWARNING: Expected " << K << "-poly but got "
                 << actualPoly << "-poly at K=" << K << endl;
        }
    }
    cout << "done.\n\n";

    // ---- Measurement storage ----
    struct MulResult {
        int K;
        double time_s;
        double marginal;
    };
    struct RelinResult {
        int K;
        int k;
        double time_s;
        double marginal;
    };
    struct SizeResult {
        int K;
        double sizeMB;
        double perElemMB;
    };

    vector<MulResult>   mulResults;
    vector<RelinResult> relinResults;
    vector<SizeResult>  sizeResults;

    // ---- Measure t_mul(K) for K = 3..maxK ----
    cout << "=== Measuring t_mul(K): (K-1)-poly x 2-poly -> K-poly ===\n";
    for (int K = 3; K <= cfg.maxK; K++) {
        vector<double> times;
        for (int w = 0; w < cfg.warmup; w++) {
            auto tmp = cc->EvalMultNoRelin(ctPoly[K - 1], ctBase);
            (void)tmp;
        }
        for (int r = 0; r < cfg.runs; r++) {
            auto t1 = Clock::now();
            auto result = cc->EvalMultNoRelin(ctPoly[K - 1], ctBase);
            auto t2 = Clock::now();
            (void)result;
            times.push_back(chrono::duration<double>(t2 - t1).count());
        }
        double avg = mean(times);
        double delta = (K > 3 && !mulResults.empty()) ?
                       avg - mulResults.back().time_s : 0.0;
        mulResults.push_back({K, avg, delta});
        cout << "  t_mul(" << setw(2) << K << ") = " << fixed << setprecision(4)
             << avg << " s";
        if (K > 3) cout << "   D_mul = " << showpos << setprecision(4) << delta
                        << noshowpos;
        cout << endl;
    }

    // ---- Measure R_k = t_relin(K -> 2) for K = 3..maxK ----
    cout << "\n=== Measuring R_k = t_relin(K -> 2) ===\n";
    for (int K = 3; K <= cfg.maxK; K++) {
        int k = K - 2;
        vector<double> times;
        for (int w = 0; w < cfg.warmup; w++) {
            auto tmp = cc->Relinearize(ctPoly[K]);
            (void)tmp;
        }
        for (int r = 0; r < cfg.runs; r++) {
            auto t1 = Clock::now();
            auto result = cc->Relinearize(ctPoly[K]);
            auto t2 = Clock::now();
            (void)result;
            times.push_back(chrono::duration<double>(t2 - t1).count());
        }
        double avg = mean(times);
        double delta = (K > 3 && !relinResults.empty()) ?
                       avg - relinResults.back().time_s : 0.0;
        relinResults.push_back({K, k, avg, delta});
        cout << "  R_" << k << " = relin(" << setw(2) << K << " -> 2) = "
             << fixed << setprecision(4) << avg << " s";
        if (K > 3) cout << "   D_relin = " << setprecision(4) << delta;
        cout << endl;
    }

    // ---- Measure ciphertext size ----
    cout << "\n=== Ciphertext Size ===\n";
    for (int K = 2; K <= cfg.maxK; K++) {
        double sz = estimateSizeMB(ctPoly[K]);
        double perElem = sz / K;
        sizeResults.push_back({K, sz, perElem});
        cout << "  " << setw(2) << K << "-poly: " << fixed << setprecision(2)
             << sz << " MB  (" << setprecision(2) << perElem << " MB/elem)\n";
    }

    // ---- Cost asymmetry ----
    if (mulResults.size() >= 2 && relinResults.size() >= 2) {
        double avgDeltaMul = 0.0, avgDeltaRelin = 0.0;
        int countMul = 0, countRelin = 0;
        for (size_t i = 1; i < mulResults.size(); i++) {
            avgDeltaMul += mulResults[i].marginal;
            countMul++;
        }
        for (size_t i = 1; i < relinResults.size(); i++) {
            avgDeltaRelin += relinResults[i].marginal;
            countRelin++;
        }
        if (countMul > 0) avgDeltaMul /= countMul;
        if (countRelin > 0) avgDeltaRelin /= countRelin;
        double ratio = (avgDeltaMul > 0) ? avgDeltaRelin / avgDeltaMul : 0;
        cout << "\n=== Cost Asymmetry ===\n"
             << "  Avg D_mul   = " << fixed << setprecision(4) << avgDeltaMul << " s\n"
             << "  Avg D_relin = " << fixed << setprecision(4) << avgDeltaRelin << " s\n"
             << "  Ratio D_relin / D_mul ~= " << setprecision(1) << ratio << "x\n";
    }

    // ---- Theorem 2 evaluation ----
    cout << "\n================================================================\n"
         << "  Theorem 2: Marginal Profitability Condition\n"
         << "  H(k)->H(k+1) profitable iff: 2R_k - R_{k+1} > t_mul(k+3) - t_mul(3)\n"
         << "================================================================\n\n";

    double tmul3 = mulResults[0].time_s;

    cout << setw(14) << "Transition"
         << setw(12) << "LHS"
         << setw(12) << "RHS"
         << setw(12) << "LHS-RHS"
         << setw(12) << "Prediction" << "\n";
    cout << string(62, '-') << "\n";

    struct ProfResult {
        int k;
        double LHS, RHS;
        bool profitable;
    };
    vector<ProfResult> profResults;

    for (size_t i = 0; i + 1 < relinResults.size(); i++) {
        int k = relinResults[i].k;
        double Rk   = relinResults[i].time_s;
        double Rk1  = relinResults[i + 1].time_s;
        double tmulK3 = mulResults[k].time_s;

        double LHS = 2.0 * Rk - Rk1;
        double RHS = tmulK3 - tmul3;
        bool profitable = (LHS > RHS);

        cout << "  k=" << k << " -> " << k + 1
             << setw(10) << fixed << setprecision(4) << LHS
             << setw(12) << RHS
             << setw(12) << (LHS - RHS)
             << setw(12) << (profitable ? "FASTER [Y]" : "SLOWER [N]") << "\n";

        profResults.push_back({k, LHS, RHS, profitable});
    }

    // ---- Determine optimal strategy ----
    cout << "\n=== Optimal Strategy Recommendation ===\n";
    int kmax_candidate = 1;
    for (auto& pr : profResults) {
        if (pr.k == 1 && !pr.profitable) {
            cout << "  k=1 barrier detected: H(1)->H(2) is UNPROFITABLE.\n";
        }
        if (pr.k >= 2 && pr.profitable) {
            kmax_candidate = pr.k + 1;
        }
    }

    bool allUnprofitable = true;
    for (auto& pr : profResults) {
        if (pr.profitable) { allUnprofitable = false; break; }
    }

    if (allUnprofitable) {
        cout << "  Case (b): All transitions unprofitable.\n"
             << "  -> Optimal strategy: H(1) (traditional 3-poly lazy relin).\n"
             << "  -> Lazy relin beyond 3-poly is NOT beneficial in this setting.\n";
    } else {
        cout << "  Case (a): Cost asymmetry holds. Transitions profitable for k >= 2.\n"
             << "  -> Deploy H(k_max) where k_max is the noise-imposed maximum.\n"
             << "  -> Based on benchmarked K range, H(" << kmax_candidate
             << ") is profitable (max " << kmax_candidate + 2 << "-poly).\n"
             << "  -> Determine k_max experimentally (noise ceiling) and use H(k_max).\n";
    }

    // ---- Linear relin cost model fit (BFV-specific) ----
    if (cfg.scheme == "BFV" && relinResults.size() >= 2) {
        double sumK = 0, sumR = 0, sumKK = 0, sumKR = 0;
        for (auto& rr : relinResults) {
            sumK += rr.k; sumR += rr.time_s;
            sumKK += rr.k * rr.k; sumKR += rr.k * rr.time_s;
        }
        (void)sumK; (void)sumR;
        double delta_r = sumKR / sumKK;
        cout << "\n=== BFV Linear Relin Cost Model ===\n"
             << "  Fitted: R_k ~= " << fixed << setprecision(4) << delta_r
             << " * k  (d_r = " << setprecision(4) << delta_r << " s/poly-element)\n";

        cout << "  Simplified condition: d_r*(k-1) > t_mul(k+3) - t_mul(3)\n";
        for (size_t i = 0; i < profResults.size(); i++) {
            int k = profResults[i].k;
            double lhsSimp = delta_r * (k - 1);
            double rhsSimp = profResults[i].RHS;
            cout << "    k=" << k << ": " << setprecision(4) << lhsSimp
                 << (lhsSimp > rhsSimp ? " > " : " <= ")
                 << rhsSimp << (lhsSimp > rhsSimp ? " [Y]" : " [N]") << "\n";
        }
    }

    // ---- Write CSV ----
    {
        ofstream ofs(cfg.csvPath);
        if (!ofs.is_open()) {
            cerr << "Cannot open CSV file: " << cfg.csvPath << endl;
        } else {
            ofs << "# MicroBenchmark results\n"
                << "# Scheme=" << cfg.scheme << " N=" << cfg.N;
            if (cfg.scheme != "CKKS") ofs << " ptmod=" << cfg.ptmod;
            ofs << " depth=" << cfg.depth << " runs=" << cfg.runs << "\n\n";

            ofs << "type,K,time_s,marginal_s\n";
            for (auto& mr : mulResults) {
                ofs << "mul," << mr.K << "," << fixed << setprecision(6)
                    << mr.time_s << "," << mr.marginal << "\n";
            }
            ofs << "\n";

            ofs << "type,K,k,time_s,marginal_s\n";
            for (auto& rr : relinResults) {
                ofs << "relin," << rr.K << "," << rr.k << ","
                    << fixed << setprecision(6) << rr.time_s << ","
                    << rr.marginal << "\n";
            }
            ofs << "\n";

            ofs << "type,K,size_MB,per_elem_MB\n";
            for (auto& sr : sizeResults) {
                ofs << "size," << sr.K << "," << fixed << setprecision(2)
                    << sr.sizeMB << "," << sr.perElemMB << "\n";
            }
            ofs << "\n";

            ofs << "type,k,LHS,RHS,profitable\n";
            for (auto& pr : profResults) {
                ofs << "theorem2," << pr.k << "," << fixed << setprecision(6)
                    << pr.LHS << "," << pr.RHS << ","
                    << (pr.profitable ? 1 : 0) << "\n";
            }

            cout << "\nCSV written to: " << cfg.csvPath << endl;
        }
    }

    cout << "\nMicroBenchmark complete.\n";
    return 0;
}