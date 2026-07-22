// ============================================================================
// stream_bsgs_bgv.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================

// stream_bsgs_bgv.cpp -- Streaming Stack-Fused Tree-BSGS Polynomial Evaluation
//
// BGV benchmark for Stream-BSGS vs baseline Tree-BSGS with Partial Relin.
//
// KEY ALGORITHMIC CHANGE (SAME AS CKKS VERSION):
//   Standard Tree-BSGS materializes ALL s leaf ciphertexts first (Phase 3),
//   then tree-reduces them (Phase 4). Peak working set = O(b + s) ciphertexts.
//
//   Streaming Stack-Fused Tree-BSGS (Stream-BSGS) streams each leaf into a
//   pending stack immediately after generation, folding as deep as possible
//   using the parallel-prefix / binomial-heap pattern. At any time the stack
//   contains at most log2(s)+1 entries. Peak working set drops to
//     O(b + log s) ciphertexts.
//
// IMPORTANT: The inner leaf-generation loop uses the EXACT same calling
// conventions as the baseline (MakePackedPlaintext + EvalMult + EvalAdd).
// No implementation hygiene is applied so that any measured speedup comes
// purely from the algorithmic restructuring.
//
// Partial lazy relinearization (Contribution 1 of the paper) is preserved
// exactly: the H(switchLevel) with d=1 strategy is applied inside PushAndFold.
//
// Optional: set env var STREAM_BSGS_RSS_LOG=path/to/file to sample VmRSS every 100 ms.
//
// Usage:
//   ./stream_bsgs_bgv --logDeg 15 --mode both
//   STREAM_BSGS_RSS_LOG=rss_d15_bgv.txt ./stream_bsgs_bgv --logDeg 15 --mode both
//
// Port of streamBFV.cpp for BGV. Key difference from BFV:
//   - CCParams<CryptoContextBGVRNS> (BGV has explicit modulus switching)
//   - GeneralizedEvalAdd includes AdjustLevelsAndDepthInPlace (BGV has levels)
//   - Otherwise identical: MakePackedPlaintext<int64_t>, modular verification

#include "openfhe.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <random>
#include <atomic>
#include <thread>
#include <cstdlib>
#include <cstdio>
#include <cassert>
#include <cstdint>

using namespace lbcrypto;
using namespace std;
using Clock = chrono::steady_clock;

// =====================================================================
// PartialRelinearizeInPlace: K-poly -> (K-1)-poly  (K >= 4)
// =====================================================================
void PartialRelinearizeInPlace(
    const CryptoContext<DCRTPoly>& cc,
    Ciphertext<DCRTPoly>& ct)
{
    auto& cv = ct->GetElements();
    size_t K = cv.size();
    if (K <= 3) return;

    auto keyTag = ct->GetKeyTag();
    const auto& ekVec = cc->GetEvalMultKeyVector(keyTag);
    auto savedNSD = ct->GetNoiseScaleDeg();

    std::vector<DCRTPoly> middle;
    middle.reserve(K - 3);
    for (size_t i = 2; i < K - 1; i++)
        middle.push_back(std::move(cv[i]));

    cv[2] = std::move(cv[K - 1]);
    cv.resize(3);

    std::vector<EvalKey<DCRTPoly>> customEk = { ekVec[K - 3] };
    cc->GetScheme()->RelinearizeInPlace(ct, customEk);

    auto& cv2 = ct->GetElements();
    for (auto& m : middle)
        cv2.push_back(std::move(m));

    ct->SetNoiseScaleDeg(savedNSD);
}

// =====================================================================
// GeneralizedEvalAdd: handles mismatched poly counts with
// format unification (addresses OpenFHE issue #1147).
//
// BGV version: unlike BFV, BGV has explicit levels. We attempt
// AdjustLevelsAndDepthInPlace; if unsupported, we proceed without
// it (tree-reduction pairs should be at matching levels in practice).
// =====================================================================

// MatchLevelByMultOne: push ct to targetLevel by EvalMult(ct, ct_one).
// Each call: tensor product → relin → modswitch → level+1.
// Plaintext preserved (ct × 1 = ct). Cost: ~13ms per level on BGV N=32768.
void MatchLevelByMultOne(const CryptoContext<DCRTPoly>& cc,
                         Ciphertext<DCRTPoly>& ct,
                         const Ciphertext<DCRTPoly>& ct_one,
                         usint targetLevel) {
    while (ct->GetLevel() < targetLevel)
        ct = cc->EvalMult(ct, ct_one);
}

Ciphertext<DCRTPoly> GeneralizedEvalAdd(
    const CryptoContext<DCRTPoly>& cc,
    ConstCiphertext<DCRTPoly> ct1,
    ConstCiphertext<DCRTPoly> ct2)
{
    size_t size1 = ct1->GetElements().size();
    size_t size2 = ct2->GetElements().size();

    if (size1 == size2)
        return cc->EvalAdd(ct1, ct2);

    // Different poly counts: manual element-wise add.
    auto c1 = ct1->Clone();
    auto c2 = ct2->Clone();

    // Try level adjustment (works for BGV/CKKS, throws for BFV)
    try { cc->GetScheme()->AdjustLevelsAndDepthInPlace(c1, c2); }
    catch (...) { /* BFV or unsupported: proceed without adjustment */ }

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

// =====================================================================
// RelinStats
// =====================================================================
struct RelinStats {
    int relinCount = 0;
    int partialRelinCount = 0;
    int fullRelinCount = 0;
    size_t maxPoly = 0;

    RelinStats& operator+=(const RelinStats& o) {
        relinCount += o.relinCount;
        partialRelinCount += o.partialRelinCount;
        fullRelinCount += o.fullRelinCount;
        maxPoly = max(maxPoly, o.maxPoly);
        return *this;
    }
};

// =====================================================================
// TreeReduceHybrid: H(switchLevel) with d=1 partial relin
// =====================================================================
Ciphertext<DCRTPoly> TreeReduceHybrid(
    const CryptoContext<DCRTPoly>& cc,
    vector<Ciphertext<DCRTPoly>>& nodes,
    const vector<Ciphertext<DCRTPoly>>& giantPowers,
    int level, int switchLevel, int maxAllowedPoly,
    RelinStats& stats)
{
    // Iterative, in-place tree reduction.  At each level, each combined value
    // is written back into the lower half of 'nodes' while the consumed pair
    // is released immediately.  This keeps the peak live-ciphertext count
    // tight (= O(s + log s)) instead of accumulating one 'newNodes' vector
    // per recursion frame, which the previous recursive version did.
    while (nodes.size() > 1) {
        for (auto& nd : nodes)
            if (nd) stats.maxPoly = max(stats.maxPoly, nd->GetElements().size());

        int numNodes = (int)nodes.size();
        int numPairs = numNodes / 2;

        for (int i = 0; i < numPairs; i++) {
            auto left  = nodes[2 * i];
            auto right = nodes[2 * i + 1];

            Ciphertext<DCRTPoly> combined;
            if (switchLevel == 0) {
                auto rightMul = cc->EvalMult(right, giantPowers[level]);
                stats.relinCount++;
                stats.fullRelinCount++;
                combined = GeneralizedEvalAdd(cc, left, rightMul);
            } else {
                size_t rp = right->GetElements().size();
                bool policyRelin = (level >= switchLevel) && (rp > 2);
                bool safetyRelin = ((int)rp + 1 > maxAllowedPoly) && (rp > 2);

                if (policyRelin || safetyRelin) {
                    if (rp == 3) {
                        right = cc->Relinearize(right);
                        stats.fullRelinCount++;
                    } else {
                        PartialRelinearizeInPlace(cc, right);
                        stats.partialRelinCount++;
                    }
                    stats.relinCount++;
                }

                auto rightMul = cc->EvalMultNoRelin(right, giantPowers[level]);
                combined = GeneralizedEvalAdd(cc, left, rightMul);
            }

            // Release the consumed pair immediately.  For i == 0, nodes[0]
            // (== nodes[2*i]) is overwritten by the assignment below; for
            // i > 0 we reset it explicitly so its underlying ciphertext is
            // freed once the local 'left'/'right' shared_ptrs go out of scope.
            if (i > 0) nodes[2 * i].reset();
            nodes[2 * i + 1].reset();
            nodes[i] = std::move(combined);
        }

        // Carry forward an unpaired tail element if numNodes was odd.
        if (numNodes % 2 == 1) {
            nodes[numPairs] = std::move(nodes[numNodes - 1]);
            nodes.resize(numPairs + 1);
        } else {
            nodes.resize(numPairs);
        }

        level++;
    }

    // Root relinearization.
    while (nodes[0]->GetElements().size() > 2) {
        size_t K = nodes[0]->GetElements().size();
        if (K == 3) {
            nodes[0] = cc->Relinearize(nodes[0]);
            stats.relinCount++;
            stats.fullRelinCount++;
        } else {
            PartialRelinearizeInPlace(cc, nodes[0]);
            stats.relinCount++;
            stats.partialRelinCount++;
        }
    }
    stats.maxPoly = max(stats.maxPoly, nodes[0]->GetElements().size());
    return nodes[0];
}

// =====================================================================
// Plaintext polynomial evaluation (BGV: modular integer arithmetic)
// =====================================================================
int64_t evalPolyPlainMod(const vector<int64_t>& coeffs, int64_t x, int d,
                         int64_t t)
{
    int64_t acc = 0;
    for (int i = d; i >= 0; i--) {
        acc = (acc * x + coeffs[i]) % t;
        if (acc < 0) acc += t;
    }
    return acc;
}

// =====================================================================
// EvalResult
// =====================================================================
struct EvalResult {
    Ciphertext<DCRTPoly> ct;
    double babyTime, giantTime, coeffTime, treeTime, totalTime;
    RelinStats stats;
    int k, s, H, switchLevel;
    bool correct;
    string label;
};

// =====================================================================
// Background RSS sampler (same as CKKS version)
// =====================================================================
class RssSampler {
    atomic<bool> running{false};
    thread th;
    string path;
    Clock::time_point t0;
public:
    void StartIfEnabled() {
        const char* p = std::getenv("STREAM_BSGS_RSS_LOG");
        if (!p || !*p) return;
        path = p;
        running = true;
        t0 = Clock::now();
        th = thread([this]{
            ofstream out(path);
            out << "# t_sec VmRSS_kB VmPeak_kB\n";
            while (running.load()) {
                ifstream st("/proc/self/status");
                if (st.good()) {
                    string line;
                    long rss = -1, peak = -1;
                    while (getline(st, line)) {
                        if (line.rfind("VmRSS:", 0) == 0)
                            sscanf(line.c_str(), "VmRSS: %ld", &rss);
                        else if (line.rfind("VmPeak:", 0) == 0)
                            sscanf(line.c_str(), "VmPeak: %ld", &peak);
                    }
                    double dt = chrono::duration<double>(
                                    Clock::now() - t0).count();
                    out << fixed << setprecision(3) << dt << " "
                        << rss << " " << peak << "\n";
                    out.flush();
                }
                this_thread::sleep_for(chrono::milliseconds(100));
            }
        });
        cout << "[RssSampler] logging to " << path << "\n";
    }
    void Stop() {
        if (!running.load()) return;
        running = false;
        if (th.joinable()) th.join();
    }
    ~RssSampler() { Stop(); }
};

// =====================================================================
//  BASELINE: Tree-BSGS with Partial Relin (BGV)
// =====================================================================
EvalResult RunOriginalBSGS(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct_x,
    const Ciphertext<DCRTPoly>& ct_one,
    const vector<int64_t>& coeffs,
    int D, int d,
    int switchLevel,
    int maxPoly,
    uint32_t N)
{
    EvalResult res;
    int Dlow = D / 2;
    int Dhi = D - Dlow;
    int k = 1 << Dlow;
    int s = 1 << Dhi;
    int H = Dhi;

    res.k = k; res.s = s; res.H = H; res.switchLevel = switchLevel;
    {
        ostringstream lbl;
        lbl << "Orig_H(" << switchLevel << ")";
        res.label = lbl.str();
    }

    auto tTotal0 = Clock::now();

    // Phase 1: Baby-step
    cout << "[Phase 1] Baby-step: " << k << " powers ..." << endl;
    auto t1 = Clock::now();
    vector<Ciphertext<DCRTPoly>> xpow(k + 1);
    xpow[0] = ct_one;
    xpow[1] = ct_x;
    for (int i = 2; i <= k; i++) {
        if (i % 2 == 0)
            xpow[i] = cc->EvalMult(xpow[i/2], xpow[i/2]);
        else
            xpow[i] = cc->EvalMult(xpow[i/2], xpow[(i+1)/2]);
        if (i % 50 == 0 || i == k)
            cout << "    powers: " << i << " / " << k << "\r" << flush;
    }
    if (k > 50) cout << string(50, ' ') << "\r" << flush;
    auto t2 = Clock::now();
    res.babyTime = chrono::duration<double>(t2 - t1).count();
    cout << "  Baby-step time: " << res.babyTime << " s\n";

    auto ct_z = xpow[k];

    // Phase 2: Giant-step
    cout << "[Phase 2] Giant-step: " << H << " levels ..." << endl;
    auto t3 = Clock::now();
    vector<Ciphertext<DCRTPoly>> gpow(H);
    gpow[0] = ct_z;
    for (int l = 1; l < H; l++)
        gpow[l] = cc->EvalMult(gpow[l - 1], gpow[l - 1]);
    auto t4 = Clock::now();
    res.giantTime = chrono::duration<double>(t4 - t3).count();
    cout << "  Giant-step time: " << res.giantTime << " s\n";

    // Phase 3: Coefficient combination (flat materialization)
    size_t slots = cc->GetEncodingParams()->GetBatchSize(); if (slots == 0) slots = N;
    cout << "[Phase 3] Coeff combination: " << s << " x " << k << " ..." << endl;
    auto t5 = Clock::now();
    vector<Ciphertext<DCRTPoly>> leafCts(s);
    for (int j = 0; j < s; j++) {
        int base = j * k;
        int64_t a0 = (base <= d) ? coeffs[base] : 0;
        leafCts[j] = cc->EvalMult(ct_one,
                        cc->MakePackedPlaintext(vector<int64_t>(slots, a0)));
        for (int i = 1; i < k; i++) {
            int idx = base + i;
            if (idx > d) break;
            if (coeffs[idx] == 0) continue;
            auto term = cc->EvalMult(xpow[i],
                cc->MakePackedPlaintext(vector<int64_t>(slots, coeffs[idx])));
            leafCts[j] = cc->EvalAdd(leafCts[j], term);
        }
        if ((j + 1) % 20 == 0 || j == s - 1)
            cout << "    segment " << (j + 1) << " / " << s << "\r" << flush;
    }
    auto t6 = Clock::now();
    res.coeffTime = chrono::duration<double>(t6 - t5).count();
    cout << string(50, ' ') << "\r"
         << "  Coeff combination time: " << res.coeffTime << " s\n";

    xpow.clear();
    xpow.shrink_to_fit();

    // Phase 4: Tree reduction
    cout << "[Phase 4] Tree reduction ..." << endl;
    auto t7 = Clock::now();
    res.ct = TreeReduceHybrid(cc, leafCts, gpow, 0, switchLevel, maxPoly, res.stats);
    auto t8 = Clock::now();
    res.treeTime = chrono::duration<double>(t8 - t7).count();

    auto tTotal1 = Clock::now();
    res.totalTime = chrono::duration<double>(tTotal1 - tTotal0).count();

    cout << "  Tree reduction time: " << res.treeTime << " s"
         << "  (relins=" << res.stats.relinCount
         << " partial=" << res.stats.partialRelinCount
         << " full=" << res.stats.fullRelinCount
         << " maxPoly=" << res.stats.maxPoly << ")\n";

    return res;
}

// =====================================================================
//  StackEntry + PushAndFold (exactly as CKKS version)
// =====================================================================
struct StackEntry {
    int level;
    Ciphertext<DCRTPoly> ct;
};

static void PushAndFold(
    const CryptoContext<DCRTPoly>& cc,
    vector<StackEntry>& stack,
    Ciphertext<DCRTPoly> newLeaf,
    const vector<Ciphertext<DCRTPoly>>& giantPowers,
    int switchLevel,
    int maxAllowedPoly,
    RelinStats& stats)
{
    Ciphertext<DCRTPoly> current = newLeaf;
    int curLevel = 0;

    stats.maxPoly = max(stats.maxPoly, current->GetElements().size());

    while (!stack.empty() && stack.back().level == curLevel) {
        auto left = stack.back().ct;
        stack.pop_back();

        if (switchLevel == 0) {
            auto rightMul = cc->EvalMult(current, giantPowers[curLevel]);
            stats.relinCount++;
            stats.fullRelinCount++;
            current = GeneralizedEvalAdd(cc, left, rightMul);
        } else {
            size_t rp = current->GetElements().size();
            bool policyRelin = (curLevel >= switchLevel) && (rp > 2);
            bool safetyRelin = ((int)rp + 1 > maxAllowedPoly) && (rp > 2);

            if (policyRelin || safetyRelin) {
                if (rp == 3) {
                    current = cc->Relinearize(current);
                    stats.fullRelinCount++;
                } else {
                    PartialRelinearizeInPlace(cc, current);
                    stats.partialRelinCount++;
                }
                stats.relinCount++;
            }

            auto rightMul = cc->EvalMultNoRelin(current, giantPowers[curLevel]);
            current = GeneralizedEvalAdd(cc, left, rightMul);
        }

        stats.maxPoly = max(stats.maxPoly, current->GetElements().size());
        curLevel++;
    }

    stack.push_back({curLevel, std::move(current)});
}

// =====================================================================
//  RunStreamingBSGS: fused P3+P4 (BGV)
// =====================================================================
EvalResult RunStreamingBSGS(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct_x,
    const Ciphertext<DCRTPoly>& ct_one,
    const vector<int64_t>& coeffs,
    int D, int d,
    int switchLevel,
    int maxPoly,
    uint32_t N,
    bool deepMatch = false,
    bool bHalved = false)
{
    EvalResult res;
    // Balanced split by default; --bHalved halves the baby-step size
    // (log b -> log b - 1): the further memory/time tradeoff of Sec. 4.3.
    int Dlow = bHalved ? (D / 2 - 1) : (D / 2);
    int Dhi = D - Dlow;
    int k = 1 << Dlow;
    int s = 1 << Dhi;
    int H = Dhi;

    res.k = k; res.s = s; res.H = H; res.switchLevel = switchLevel;
    {
        ostringstream lbl;
        lbl << "Stream_H(" << switchLevel << ")";
        if (bHalved) lbl << "_bhalf";
        if (deepMatch) lbl << "_deep";
        res.label = lbl.str();
    }

    auto tTotal0 = Clock::now();

    // Phase 1: Baby-step
    cout << "[Phase 1] Baby-step: " << k << " powers ..." << endl;
    auto t1 = Clock::now();
    vector<Ciphertext<DCRTPoly>> xpow(k + 1);
    xpow[0] = ct_one;
    xpow[1] = ct_x;
    for (int i = 2; i <= k; i++) {
        if (i % 2 == 0)
            xpow[i] = cc->EvalMult(xpow[i/2], xpow[i/2]);
        else
            xpow[i] = cc->EvalMult(xpow[i/2], xpow[(i+1)/2]);
        if (i % 50 == 0 || i == k)
            cout << "    powers: " << i << " / " << k << "\r" << flush;
    }
    if (k > 50) cout << string(50, ' ') << "\r" << flush;
    auto t2 = Clock::now();
    res.babyTime = chrono::duration<double>(t2 - t1).count();
    cout << "  Baby-step time: " << res.babyTime << " s\n";

    auto ct_z = xpow[k];

    // Phase 2: Giant-step
    cout << "[Phase 2] Giant-step: " << H << " levels ..." << endl;
    auto t3 = Clock::now();
    vector<Ciphertext<DCRTPoly>> gpow(H);
    gpow[0] = ct_z;
    for (int l = 1; l < H; l++)
        gpow[l] = cc->EvalMult(gpow[l - 1], gpow[l - 1]);
    auto t4 = Clock::now();
    res.giantTime = chrono::duration<double>(t4 - t3).count();
    cout << "  Giant-step time: " << res.giantTime << " s\n";

    // ---- Optional: BGV level-depth pre-matching ----
    // Push all baby powers to the level of xpow[k] (= ct_z).
    // This makes every subsequent scalar mult (pt × ct) operate on fewer
    // RNS primes, reducing per-NTT-multiply cost. Orthogonal to streaming.
    double deepMatchTime = 0;
    if (deepMatch) {
        auto tdm0 = Clock::now();
        usint targetLevel = ct_z->GetLevel();
        cout << "[DeepMatch] Pushing " << k << " baby powers to level "
             << targetLevel << " ..." << flush;
        // xpow[0] = ct_one also needs matching for constant-term generation
        for (int i = 0; i <= k; i++) {
            MatchLevelByMultOne(cc, xpow[i], ct_one, targetLevel);
        }
        auto tdm1 = Clock::now();
        deepMatchTime = chrono::duration<double>(tdm1 - tdm0).count();
        cout << " done (" << fixed << setprecision(2)
             << deepMatchTime << " s, "
             << "per_elem now " << xpow[1]->GetElements()[0].GetNumOfElements()
             << " primes)\n";
    }

    // Fused Phase 3 + Phase 4: stream leaves into pending stack
    size_t slots = cc->GetEncodingParams()->GetBatchSize(); if (slots == 0) slots = N;
    cout << "[Streaming] Fused leaf-gen + tree-fold: " << s
         << " leaves, max stack depth " << (H + 1) << " ..." << endl;
    auto t5 = Clock::now();

    vector<StackEntry> pending;
    pending.reserve(H + 2);
    RelinStats stats;
    size_t observedMaxStack = 0;

    for (int j = 0; j < s; j++) {
        int base = j * k;

        // Generate leaf j (EXACT same API calls as RunOriginalBSGS)
        int64_t a0 = (base <= d) ? coeffs[base] : 0;
        Ciphertext<DCRTPoly> leaf = cc->EvalMult(ct_one,
            cc->MakePackedPlaintext(vector<int64_t>(slots, a0)));

        for (int i = 1; i < k; i++) {
            int idx = base + i;
            if (idx > d) break;
            if (coeffs[idx] == 0) continue;
            auto term = cc->EvalMult(xpow[i],
                cc->MakePackedPlaintext(vector<int64_t>(slots, coeffs[idx])));
            leaf = cc->EvalAdd(leaf, term);
        }

        // Stream the leaf into the pending stack
        PushAndFold(cc, pending, std::move(leaf), gpow, switchLevel, maxPoly, stats);
        observedMaxStack = max(observedMaxStack, pending.size());

        if ((j + 1) % 20 == 0 || j == s - 1)
            cout << "    leaf " << (j + 1) << " / " << s
                 << "  stackDepth=" << pending.size() << "\r" << flush;
    }
    cout << string(70, ' ') << "\r";

    xpow.clear();
    xpow.shrink_to_fit();

    if (pending.size() != 1 || pending[0].level != H) {
        cerr << "[Stream] INTERNAL ERROR: stack ended with "
             << pending.size() << " entries, top level="
             << (pending.empty() ? -1 : pending.back().level)
             << " (expected 1 entry at level " << H << ")\n";
    }

    auto root = pending[0].ct;
    pending.clear();

    // Final root relinearization step by step (d=1)
    while (root->GetElements().size() > 2) {
        size_t K = root->GetElements().size();
        if (K == 3) {
            root = cc->Relinearize(root);
            stats.fullRelinCount++;
        } else {
            PartialRelinearizeInPlace(cc, root);
            stats.partialRelinCount++;
        }
        stats.relinCount++;
    }

    auto t6 = Clock::now();
    res.coeffTime = chrono::duration<double>(t6 - t5).count();
    res.treeTime = 0.0;

    auto tTotal1 = Clock::now();
    res.totalTime = chrono::duration<double>(tTotal1 - tTotal0).count();

    cout << "  Streaming fused time (P3+P4): "
         << fixed << setprecision(2) << res.coeffTime << " s"
         << "  (relins=" << stats.relinCount
         << " partial=" << stats.partialRelinCount
         << " full=" << stats.fullRelinCount
         << " maxPoly=" << stats.maxPoly
         << " peakStack=" << observedMaxStack << ")\n";
    if (deepMatch)
        cout << "  DeepMatch overhead: " << deepMatchTime << " s\n";

    res.ct = root;
    res.stats = stats;
    return res;
}

// =====================================================================
//  main()
// =====================================================================
int main(int argc, char** argv)
{
    int D = 0;
    string mode = "both";
    int origSwitchLevel = -1;
    int streamSwitchLevel = -1;
    uint32_t N = 32768;
    uint32_t depth = 17;
    int maxPoly = 8;
    bool bHalved = false;
    int64_t t = 65537;
    string csvPath = "streaming_bsgs_results_bgv.csv";
    bool deepMatch = false;

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if      (arg == "--logDeg" && i+1 < argc)        D = atoi(argv[++i]);
        else if (arg == "--mode" && i+1 < argc)          mode = argv[++i];
        else if (arg == "--switchLevel" && i+1 < argc)   origSwitchLevel = atoi(argv[++i]);
        else if (arg == "--streamSwitch" && i+1 < argc)  streamSwitchLevel = atoi(argv[++i]);
        else if (arg == "--csv" && i+1 < argc)           csvPath = argv[++i];
        else if (arg == "--N" && i+1 < argc)             N = atoi(argv[++i]);
        else if (arg == "--depth" && i+1 < argc)         depth = atoi(argv[++i]);
        else if (arg == "--maxPoly" && i+1 < argc)       maxPoly = atoi(argv[++i]);
        else if (arg == "--bHalved")                     bHalved = true;
        else if (arg == "--t" && i+1 < argc)             t = atoll(argv[++i]);
        else if (arg == "--deepMatch")                   deepMatch = true;
    }

    if (D == 0) {
        cout << "Enter D (polynomial degree = 2^D - 1, range 6..17): ";
        cin >> D;
    }

    // Auto-bump depth for D=17 (noise budget requirement per paper Section 5.1)
    if (D >= 17 && depth < 19) {
        cout << "Note: D=" << D << " requires depth>=19; bumping depth from "
             << depth << " to 19.\n";
        depth = 19;
    }

    int kmax = maxPoly - 2;
    if (origSwitchLevel   < 0) origSwitchLevel   = kmax;
    if (streamSwitchLevel < 0) streamSwitchLevel = kmax;

    int d = (1 << D) - 1;
    int maxRelinDeg = maxPoly - 1;

    cout << "\n================================================================\n"
         << "  Streaming Stack-Fused Tree-BSGS Benchmark (BGV)\n"
         << "================================================================\n"
         << "  D=" << D << "  degree=" << d << "\n"
         << "  mode=" << mode << "\n"
         << "  origSwitchLevel=" << origSwitchLevel
         << "  streamSwitchLevel=" << streamSwitchLevel << "\n"
         << "  BGV  N=" << N << "  t=" << t << "  depth=" << depth << "\n"
         << "  maxPoly=" << maxPoly << "  maxRelinDeg=" << maxRelinDeg
         << "  deepMatch=" << (deepMatch ? "ON" : "off") << "\n"
         << "================================================================\n\n";

    RssSampler sampler;
    sampler.StartIfEnabled();

    // -------------------- FHE setup --------------------
    cout << "Setting up BGV context..." << flush;
    CCParams<CryptoContextBGVRNS> par;
    par.SetRingDim(N);
    par.SetPlaintextModulus(t);
    par.SetMultiplicativeDepth(depth);
    par.SetMaxRelinSkDeg(maxRelinDeg);
    par.SetSecurityLevel(HEStd_NotSet);
    auto cc = GenCryptoContext(par);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);
    cout << " done.\n";

    // -------------------- Random polynomial & input --------------------
    mt19937 rng(42);
    uniform_int_distribution<int64_t> coeffDist(0, t - 1);
    uniform_int_distribution<int64_t> inputDist(0, 100);   // small input ints

    vector<int64_t> coeffs(d + 1);
    for (auto& c : coeffs) c = coeffDist(rng);

    size_t slots = cc->GetEncodingParams()->GetBatchSize(); if (slots == 0) slots = N;
    vector<int64_t> xVals(slots);
    for (auto& v : xVals) v = inputDist(rng);

    cout << "Encrypting..." << flush;
    auto ct_x = cc->Encrypt(kp.publicKey, cc->MakePackedPlaintext(xVals));
    auto ct_one = cc->Encrypt(kp.publicKey,
                              cc->MakePackedPlaintext(vector<int64_t>(slots, 1)));
    cout << " done.\n\n";

    // -------------------- Verification expected values --------------------
    size_t checkSlots = min(slots, (size_t)16);
    vector<int64_t> expected(checkSlots);
    for (size_t i = 0; i < checkSlots; i++)
        expected[i] = evalPolyPlainMod(coeffs, xVals[i], d, t);

    auto verifyResult = [&](const Ciphertext<DCRTPoly>& ct, const string& label) -> bool {
        cout << "Verifying " << label << " ..." << flush;
        Plaintext pt;
        cc->Decrypt(kp.secretKey, ct, &pt);
        pt->SetLength(checkSlots);
        auto dec = pt->GetPackedValue();
        bool correct = true;
        for (size_t i = 0; i < checkSlots; i++) {
            int64_t got = dec[i] % t;
            if (got < 0) got += t;
            if (got != expected[i]) {
                correct = false;
                if (i < 4)
                    cout << "\n  Mismatch slot " << i
                         << ": got=" << got << " exp=" << expected[i];
            }
        }
        cout << (correct ? " [OK]" : " [ERROR]") << "\n";
        return correct;
    };

    // -------------------- Run selected modes --------------------
    EvalResult origResult, streamResult;
    bool ranOrig = false, ranStream = false;

    if (mode == "original" || mode == "both") {
        cout << "\n--- Running BASELINE Tree-BSGS + Partial Relin ---\n";
        origResult = RunOriginalBSGS(cc, ct_x, ct_one, coeffs,
                                     D, d, origSwitchLevel, maxPoly, N);
        origResult.correct = verifyResult(origResult.ct, "Original");
        ranOrig = true;
    }

    if (mode == "streaming" || mode == "both") {
        cout << "\n--- Running Stream-BSGS (Streaming Stack-Fused)"
             << (deepMatch ? " + DeepMatch" : "") << " ---\n";
        streamResult = RunStreamingBSGS(cc, ct_x, ct_one, coeffs,
                                        D, d, streamSwitchLevel, maxPoly, N,
                                        deepMatch, bHalved);
        streamResult.correct = verifyResult(streamResult.ct, "Streaming");
        ranStream = true;
    }

    // Cross-verify streaming vs original
    if (ranOrig && ranStream) {
        Plaintext p1, p2;
        cc->Decrypt(kp.secretKey, origResult.ct, &p1);
        cc->Decrypt(kp.secretKey, streamResult.ct, &p2);
        p1->SetLength(checkSlots);
        p2->SetLength(checkSlots);
        auto v1 = p1->GetPackedValue();
        auto v2 = p2->GetPackedValue();
        bool equal = true;
        for (size_t i = 0; i < checkSlots; i++) {
            int64_t a = v1[i] % t; if (a < 0) a += t;
            int64_t b = v2[i] % t; if (b < 0) b += t;
            if (a != b) { equal = false; break; }
        }
        cout << "\n[Cross-verify] "
             << (equal ? "[OK] streaming output matches baseline exactly"
                       : "*** WARNING: streaming output differs from baseline! ***")
             << "\n";
    }

    // -------------------- Results summary --------------------
    cout << "\n================================================================\n"
         << "  RESULTS SUMMARY  (degree " << d << ")\n"
         << "================================================================\n";

    auto printResult = [](const EvalResult& r, const string& name) {
        cout << "\n  " << name << ": " << r.label << "\n"
             << "    Phase 1 (baby-step):    " << fixed << setprecision(2) << r.babyTime << " s\n"
             << "    Phase 2 (giant-step):   " << r.giantTime << " s\n"
             << "    Phase 3 (coeff/fused):  " << r.coeffTime << " s\n"
             << "    Phase 4 (tree/0=fused): " << r.treeTime << " s\n"
             << "    --------------------------------\n"
             << "    End-to-end total:       " << r.totalTime << " s\n"
             << "    Total relins:           " << r.stats.relinCount
             << " (partial=" << r.stats.partialRelinCount
             << " full=" << r.stats.fullRelinCount << ")\n"
             << "    Max poly observed:      " << r.stats.maxPoly << "\n"
             << "    Correct:                " << (r.correct ? "OK" : "ERROR") << "\n";
    };

    if (ranOrig)   printResult(origResult,   "ORIGINAL (Tree-BSGS + PR)");
    if (ranStream) printResult(streamResult, "STREAMING (Stream-BSGS)");

    if (ranOrig && ranStream) {
        double speedup       = (origResult.totalTime - streamResult.totalTime)
                              / origResult.totalTime * 100.0;
        double phase34orig   = origResult.coeffTime + origResult.treeTime;
        double phase34stream = streamResult.coeffTime + streamResult.treeTime;
        double p34speedup    = (phase34orig - phase34stream) / phase34orig * 100.0;
        cout << "\n  --- Comparison ---\n"
             << "    End-to-end speedup:    " << showpos << fixed << setprecision(1)
             << speedup << "%" << noshowpos << "\n"
             << "    Phase 3+4 speedup:     " << showpos << p34speedup << "%" << noshowpos << "\n"
             << "    Orig  P3+P4 fraction:  "
             << fixed << setprecision(1) << (phase34orig / origResult.totalTime * 100)   << "%\n"
             << "    Stream P3+P4 fraction: "
             << (phase34stream / streamResult.totalTime * 100) << "%\n";
    }

    cout << "================================================================\n\n";

    // -------------------- CSV output --------------------
    {
        bool writeHeader = true;
        { ifstream chk(csvPath); if (chk.good()) writeHeader = false; }
        ofstream csv(csvPath, ios::app);
        if (writeHeader) {
            csv << "mode,D,degree,k,s,H,switchLevel,label,"
                << "babyTime,giantTime,coeffTime,treeTime,totalTime,"
                << "relinCount,partialRelin,fullRelin,maxPoly,correct\n";
        }
        auto writeRow = [&](const string& tag, const EvalResult& r) {
            csv << tag << "," << D << "," << d << ","
                << r.k << "," << r.s << "," << r.H << "," << r.switchLevel << ","
                << r.label << ","
                << fixed << setprecision(4)
                << r.babyTime << "," << r.giantTime << ","
                << r.coeffTime << "," << r.treeTime << "," << r.totalTime << ","
                << r.stats.relinCount << ","
                << r.stats.partialRelinCount << ","
                << r.stats.fullRelinCount << ","
                << r.stats.maxPoly << ","
                << (r.correct ? 1 : 0) << "\n";
        };
        if (ranOrig)   writeRow("original",  origResult);
        if (ranStream) writeRow("streaming", streamResult);
        csv.close();
        cout << "  Results appended to " << csvPath << "\n\n";
    }

    sampler.Stop();
    return 0;
}