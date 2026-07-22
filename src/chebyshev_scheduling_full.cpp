// ============================================================================
// chebyshev_scheduling_full.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================
// Note: section/proposition/theorem numbers referenced in comments below
// follow an earlier working draft; see the published paper for final numbering.

// chebyshev_scheduling_full.cpp
// ============================================================================
// CKKS Chebyshev Combination Benchmark with FULL Relinearization (d=k)
//   Companion to ChebyshevCombinationBench.cpp (which uses d=1 partial relin)
// ============================================================================
//
// Purpose:
//   Validate prediction (P2) from Section 3.5 in the CKKS Chebyshev
//   combination context: under full relinearization depth d=k, the
//   transition H(1) -> H(2) is unprofitable (the "k=1 barrier"), while
//   the same transition becomes profitable under d=1 partial relin (P3).
//
//   Together with the partial-relin data from ChebyshevCombinationBench.cpp,
//   this benchmark shows that the k=1 barrier is an artifact of the
//   suboptimal full-reduction strategy, consistent with Proposition 2.
//
// Key difference from the partial-relin benchmark:
//   - At level >= switchLevel (Phase 2), this benchmark calls
//     cc->Relinearize(right), which reduces right all the way to 2-poly
//     using the full eval key vector (d=k, full reduction).
//   - The partial-relin version instead calls PartialRelinearizeInPlace,
//     which reduces by one component only (d=1).
//   - All other parameters, pipeline, and correctness-checking logic are
//     kept identical so that the two CSV outputs can be directly merged.
//
// Expected outcome under d=k (CKKS Chebyshev, power-of-2 structure):
//   - H(1) faster than H(0)                                        (P1)
//   - H(2) SLOWER than H(1)  <-- the k=1 barrier                   (P2)
//   - H(kmax) may or may not be the global minimum, depending on
//     how the marginal profitability condition evaluates at the
//     specific CKKS parameters used here.
//
// Isolation model:
//   Each invocation runs exactly ONE switchLevel to avoid cross-run
//   pollution. Use a bash loop to scan switchLevels.
//
// Usage:
//   ./chebyshev_scheduling_full --switchLevel 0
//   ./chebyshev_scheduling_full --switchLevel 4 --logS 6
//
// Recommended scan (Linux):
//   for logS in 3 4 5 6 7 8; do
//     for sw in 0 1 2 3 4; do
//       ./chebyshev_scheduling_full --logS $logS --switchLevel $sw
//     done
//   done
// ============================================================================

#include "openfhe.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <random>

#ifdef __linux__
#include <malloc.h>
#endif

using namespace lbcrypto;
using namespace std;
using Clock = chrono::steady_clock;

// ============================================================================
// GeneralizedEvalAdd: handles CKKS FIXEDAUTO nsd/level mismatch via
// AdjustLevelsAndDepthInPlace. IDENTICAL to the partial-relin benchmark,
// so that any timing difference between the two benchmarks is attributable
// solely to the relinearization depth (d=k vs d=1), not to the add path.
// ============================================================================
Ciphertext<DCRTPoly> GeneralizedEvalAdd(
    const CryptoContext<DCRTPoly>& cc,
    ConstCiphertext<DCRTPoly> ct1,
    ConstCiphertext<DCRTPoly> ct2)
{
    size_t size1 = ct1->GetElements().size();
    size_t size2 = ct2->GetElements().size();

    if (size1 == size2)
        return cc->EvalAdd(ct1, ct2);

    auto c1 = ct1->Clone();
    auto c2 = ct2->Clone();
    cc->GetScheme()->AdjustLevelsAndDepthInPlace(c1, c2);

    bool swap = (c1->GetElements().size() < c2->GetElements().size());
    auto result   = swap ? c2->Clone() : c1->Clone();
    auto ct_small = swap ? c1 : c2;

    auto& resElems = result->GetElements();
    Format targetFormat = resElems[0].GetFormat();

    auto smallCopy = ct_small->Clone();
    auto& smallElems = smallCopy->GetElements();
    for (auto& elem : smallElems) elem.SetFormat(targetFormat);
    for (size_t i = 0; i < smallElems.size(); i++)
        resElems[i] += smallElems[i];

    result->SetNoiseScaleDeg(c1->GetNoiseScaleDeg());
    result->SetLevel(c1->GetLevel());
    return result;
}

// ============================================================================
struct TreeResult {
    Ciphertext<DCRTPoly> ct;
    int relinCount;
    size_t maxPoly;
};

// ============================================================================
// TreeReduceHybrid with FULL relinearization (d=k) at Phase 2.
// When relin is triggered, cc->Relinearize reduces the K-poly ciphertext
// all the way to 2-poly using the full eval key vector, consuming (K-2)
// key-switch steps in one call. This is the strategy analyzed in the
// "worst-case d=k" branch of Section 3 and is precisely what Proposition 2
// proves to be suboptimal.
// ============================================================================
TreeResult TreeReduceHybrid(
    const CryptoContext<DCRTPoly>& cc,
    vector<Ciphertext<DCRTPoly>>& nodes,
    const vector<Ciphertext<DCRTPoly>>& giantPowers,
    int level, int switchLevel, int maxAllowedPoly,
    int& relinCount, size_t& maxPoly)
{
    for (auto& nd : nodes)
        maxPoly = max(maxPoly, nd->GetElements().size());

    if (nodes.size() == 1) {
        if (nodes[0]->GetElements().size() > 2) {
            nodes[0] = cc->Relinearize(nodes[0]);
            relinCount++;
        }
        return {nodes[0], relinCount, maxPoly};
    }

    vector<Ciphertext<DCRTPoly>> newNodes;
    int numPairs = nodes.size() / 2;

    for (int i = 0; i < numPairs; i++) {
        auto left  = nodes[2 * i];
        auto right = nodes[2 * i + 1];

        if (switchLevel == 0) {
            // H(0) = Non-lazy baseline: EvalMult internally does mul + full relin
            auto rightMul = cc->EvalMult(right, giantPowers[level]);
            relinCount++;
            newNodes.push_back(GeneralizedEvalAdd(cc, left, rightMul));
        } else {
            size_t rp = right->GetElements().size();
            bool policyRelin = (level >= switchLevel) && (rp > 2);
            bool safetyRelin = ((int)rp + 1 > maxAllowedPoly) && (rp > 2);

            if (policyRelin || safetyRelin) {
                // d = k: full reduction to 2-poly via the native relinearize path
                right = cc->Relinearize(right);
                relinCount++;
            }

            auto rightMul = cc->EvalMultNoRelin(right, giantPowers[level]);
            newNodes.push_back(GeneralizedEvalAdd(cc, left, rightMul));
        }
    }

    if (nodes.size() % 2 == 1)
        newNodes.push_back(nodes.back());

    return TreeReduceHybrid(cc, newNodes, giantPowers, level + 1,
                            switchLevel, maxAllowedPoly, relinCount, maxPoly);
}

// ============================================================================
// Plaintext reference (same as partial-relin benchmark):
// combined = left + right * giantPower[level]
// ============================================================================
vector<double> plaintextTreeReduceDbl(
    vector<vector<double>>& nodes,
    const vector<vector<double>>& giantPowers,
    int level, size_t slotCount)
{
    if (nodes.size() == 1) return nodes[0];
    vector<vector<double>> newNodes;
    int numPairs = nodes.size() / 2;
    for (int i = 0; i < numPairs; i++) {
        auto& left = nodes[2*i]; auto& right = nodes[2*i+1];
        vector<double> combined(slotCount);
        for (size_t s = 0; s < slotCount; s++)
            combined[s] = left[s] + right[s] * giantPowers[level][s];
        newNodes.push_back(std::move(combined));
    }
    if (nodes.size() % 2 == 1) newNodes.push_back(nodes.back());
    return plaintextTreeReduceDbl(newNodes, giantPowers, level + 1, slotCount);
}

// ============================================================================
// Peak memory estimation (MB). Under Proposition 1, poly-count propagation
// is identical between d=k and d=1, so this formula matches both benchmarks.
// ============================================================================
double estimatePeakMem(int s, int H, int sw, int maxPoly, double mbPerPoly) {
    double peakMem = s * 2 * mbPerPoly;
    int poly = 2;
    for (int l = 0; l < H; l++) {
        int nodes = s / (1 << (l + 1));
        if (sw == 0) {
            poly = 2;
        } else {
            bool pr = (l >= sw) && (poly > 2);
            bool sr = (poly + 1 > maxPoly) && (poly > 2);
            poly = (pr || sr) ? 3 : poly + 1;
        }
        peakMem = max(peakMem, nodes * poly * mbPerPoly);
    }
    return peakMem;
}

// ============================================================================
struct Config {
    int logS = 5;                   // s = 2^logS leaves
    int switchLevel = 1;            // single switchLevel per invocation
    uint32_t N = 65536;             // match partial-relin benchmark
    uint32_t depth = 20;            // match partial-relin benchmark
    int maxPoly = 6;                // CKKS safe ceiling
    uint32_t scalingModSize = 59;   // match partial-relin benchmark
    uint32_t firstModSize = 60;     // match partial-relin benchmark
    string csvPath = "chebyshev_combination_fullrelin_results.csv";
};

Config parseArgs(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if      (arg == "--logS"         && i+1 < argc) cfg.logS           = atoi(argv[++i]);
        else if (arg == "--switchLevel"  && i+1 < argc) cfg.switchLevel    = atoi(argv[++i]);
        else if (arg == "--N"            && i+1 < argc) cfg.N              = atoi(argv[++i]);
        else if (arg == "--depth"        && i+1 < argc) cfg.depth          = atoi(argv[++i]);
        else if (arg == "--maxPoly"      && i+1 < argc) cfg.maxPoly        = atoi(argv[++i]);
        else if (arg == "--scalModSize"  && i+1 < argc) cfg.scalingModSize = atoi(argv[++i]);
        else if (arg == "--firstModSize" && i+1 < argc) cfg.firstModSize   = atoi(argv[++i]);
        else if (arg == "--csv"          && i+1 < argc) cfg.csvPath        = argv[++i];
    }
    return cfg;
}

// ============================================================================
int main(int argc, char* argv[])
{
    Config cfg = parseArgs(argc, argv);
    int s = 1 << cfg.logS;
    int H = cfg.logS;
    int maxRelinDeg = cfg.maxPoly - 1;
    int maxSw = cfg.maxPoly - 2;
    int sw = cfg.switchLevel;

    if (cfg.logS < 1) {
        cerr << "logS must be >= 1\n"; return 1;
    }
    if (sw < 0 || sw > maxSw) {
        cerr << "switchLevel must be in [0, " << maxSw << "]\n"; return 1;
    }
    if ((int)cfg.depth < H + 2) {
        cerr << "depth (" << cfg.depth << ") too small for logS=" << H
             << "; need at least " << H + 2 << "\n"; return 1;
    }

    string label;
    if      (sw == 0)      label = "H(0)=NonLazy";
    else if (sw == 1)      label = "H(1)=Original";
    else if (sw == maxSw)  label = "H(" + to_string(maxSw) + ")=MaxLazy";
    else                   label = "H(" + to_string(sw) + ")";

    cout << "================================================================\n"
         << "  CKKS Chebyshev Combination Benchmark [FULL RELIN d=k] : " << label << "\n"
         << "================================================================\n"
         << "  Relinearization depth: d = k (full reduction to 2-poly)\n"
         << "    Used to verify k=1 barrier (prediction P2)\n"
         << "  Semantic setting: power-of-2 regular structure\n"
         << "    s = " << s << " leaf ciphertexts (baby-step sub-polynomials)\n"
         << "    H = " << H << " giant-step levels (T_k, T_2k, ..., T_{2^"<<(H-1)<<"k})\n"
         << "    Equivalent Chebyshev degree ~ k * " << s << "\n"
         << "  CKKS parameters:\n"
         << "    N              = " << cfg.N << "\n"
         << "    depth          = " << cfg.depth << "\n"
         << "    scalingModSize = " << cfg.scalingModSize << " bits\n"
         << "    firstModSize   = " << cfg.firstModSize << " bits\n"
         << "    scalingTech    = FIXEDAUTO\n"
         << "    securityLevel  = HEStd_NotSet (benchmark mode)\n"
         << "  Algorithm parameters:\n"
         << "    maxPoly        = " << cfg.maxPoly
         << " (maxRelinSkDeg = " << maxRelinDeg << ")\n"
         << "    switchLevel    = " << sw << "\n"
         << "================================================================\n\n";

    // -------- Build CKKS context (identical to partial-relin benchmark) --------
    CCParams<CryptoContextCKKSRNS> par;
    par.SetRingDim(cfg.N);
    par.SetMultiplicativeDepth(cfg.depth);
    par.SetMaxRelinSkDeg(maxRelinDeg);
    par.SetSecurityLevel(HEStd_NotSet);
    par.SetScalingModSize(cfg.scalingModSize);
    par.SetFirstModSize(cfg.firstModSize);
    par.SetScalingTechnique(FIXEDAUTO);
    auto cc = GenCryptoContext(par);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    cout << "Generating keys..." << flush;
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);
    cout << " done.\n";

    size_t slotCount = cfg.N / 2;
    mt19937 rng(12345);
    uniform_real_distribution<double> distD(-0.9, 0.9);

    // -------- Encrypt leaves and giant powers (all fresh, level=0) --------
    cout << "Encrypting " << s << " leaves + " << H << " giant powers..." << flush;
    vector<vector<double>> leafDbls(s), giantDbls(H);
    vector<Ciphertext<DCRTPoly>> leafCts(s), giantCts(H);

    for (int i = 0; i < s; i++) {
        leafDbls[i].resize(slotCount);
        for (size_t j = 0; j < slotCount; j++) leafDbls[i][j] = distD(rng);
        leafCts[i] = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(leafDbls[i]));
    }
    for (int i = 0; i < H; i++) {
        giantDbls[i].resize(slotCount);
        for (size_t j = 0; j < slotCount; j++) giantDbls[i][j] = distD(rng);
        giantCts[i] = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(giantDbls[i]));
    }
    cout << " done.\n";

    double ctSize2 = 0;
    {
        const auto& e = leafCts[0]->GetElements();
        ctSize2 = 2.0 * e[0].GetNumOfElements() * e[0].GetRingDimension() * 8
                  / (1024.0 * 1024.0);
    }
    double mbPerPoly = ctSize2 / 2.0;
    cout << "  ciphertext size: " << fixed << setprecision(2) << ctSize2
         << " MB (" << mbPerPoly << " MB per poly element)\n\n";

    // -------- Release transient heap from setup phase --------
#ifdef __linux__
    malloc_trim(0);
#endif

    // -------- Run tree reduction --------
    cout << ">>> " << label << " <<<\n";
    int relinCount = 0;
    size_t maxPoly = 0;

    auto t1 = Clock::now();
    auto tres = TreeReduceHybrid(cc, leafCts, giantCts, 0, sw, cfg.maxPoly,
                                 relinCount, maxPoly);
    auto t2 = Clock::now();
    double treeTime = chrono::duration<double>(t2 - t1).count();

    double peakMem = estimatePeakMem(s, H, sw, cfg.maxPoly, mbPerPoly);

    // -------- Correctness verification --------
    Plaintext pt;
    cc->Decrypt(kp.secretKey, tres.ct, &pt);
    size_t checkSlots = min(slotCount, (size_t)16);
    pt->SetLength(checkSlots);
    auto dec = pt->GetCKKSPackedValue();

    auto leafCopy = leafDbls;
    auto exp = plaintextTreeReduceDbl(leafCopy, giantDbls, 0, slotCount);

    bool correct = true;
    double maxAbsErr = 0;
    for (size_t i = 0; i < checkSlots; i++) {
        double d = dec[i].real();
        double e = exp[i];
        double err = abs(d - e);
        maxAbsErr = max(maxAbsErr, err);
        double rel = (abs(e) > 1e-15) ? err / abs(e) : err;
        if (rel > 0.01) {
            correct = false;
            if (i < 4)
                cout << "  Mismatch slot " << i << ": " << d << " vs " << e << "\n";
        }
    }

    // -------- Report --------
    double precBits = (maxAbsErr > 0) ? -log2(maxAbsErr) : 999;
    cout << "\n============================================================\n"
         << "  " << label << "  [d=k full relin, s=" << s << ", N=" << cfg.N << "]\n"
         << "  Tree time:    " << fixed << setprecision(4) << treeTime << " s\n"
         << "  Relins:       " << tres.relinCount << " (all full)\n"
         << "  MaxPoly:      " << tres.maxPoly << "-poly\n"
         << "  PeakMem:      " << setprecision(1) << peakMem << " MB\n"
         << "  Correct:      " << (correct ? "[OK]" : "[ERROR]") << "\n"
         << "  MaxAbsErr:    " << scientific << setprecision(3) << maxAbsErr
         << "  (~" << fixed << setprecision(1) << precBits << " bits)\n"
         << "============================================================\n";

    // -------- Append to CSV (same schema as partial-relin CSV) --------
    // Under d=k, all relins are full reductions; partialRelins is always 0.
    {
        bool writeHeader = true;
        {
            ifstream chk(cfg.csvPath);
            if (chk.good()) {
                chk.seekg(0, ios::end);
                writeHeader = (chk.tellg() == 0);
            }
        }
        ofstream ofs(cfg.csvPath, ios::app);
        if (ofs.is_open()) {
            if (writeHeader) {
                ofs << "N,s,logS,depth,scalMod,firstMod,maxPoly,"
                    << "switchLevel,label,treeTime_s,totalRelins,"
                    << "partialRelins,fullRelins,maxPolyActual,correct,"
                    << "maxAbsErr,precBits\n";
            }
            ofs << cfg.N << "," << s << "," << cfg.logS << ","
                << cfg.depth << "," << cfg.scalingModSize << ","
                << cfg.firstModSize << "," << cfg.maxPoly << ","
                << sw << "," << label << ","
                << fixed << setprecision(6) << treeTime << ","
                << tres.relinCount << ",0," << tres.relinCount << ","
                << tres.maxPoly << ","
                << (correct ? 1 : 0) << ","
                << scientific << setprecision(6) << maxAbsErr << ","
                << fixed << setprecision(2) << precBits << "\n";
        }
        cout << "\nResults appended to: " << cfg.csvPath << "\n";
    }

    cout << "\nRecommended scan:\n"
         << "  for logS in 3 4 5 6 7 8; do\n"
         << "    for sw in 0 1 2 3 4; do\n"
         << "      ./" << argv[0] << " --logS $logS --switchLevel $sw\n"
         << "    done\n"
         << "  done\n";

    return 0;
}