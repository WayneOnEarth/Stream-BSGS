// ============================================================================
// stream_bsgs_ckks.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================

// stream_bsgs_ckks.cpp -- Streaming Stack-Fused Tree-BSGS Polynomial Evaluation
//
// CKKS benchmark for Stream-BSGS vs baseline Tree-BSGS with Partial Relin.
//
// KEY ALGORITHMIC CHANGE vs TreeBSGSPolyEvalBench / RunOriginalBSGS:
//   Standard Tree-BSGS materializes ALL s leaf ciphertexts first (Phase 3),
//   then tree-reduces them (Phase 4). Peak working set = O(b + s) ciphertexts.
//
//   Streaming Stack-Fused Tree-BSGS (Stream-BSGS) instead streams each leaf
//   into a pending stack immediately after generation, folding as deep as
//   possible using the parallel-prefix / binomial-heap pattern. At any time
//   the stack contains at most log2(s)+1 entries. Peak working set drops to
//     O(b + log s) ciphertexts.
//
// IMPORTANT: The inner leaf-generation loop uses the EXACT same calling
// conventions as RunOriginalBSGS (MakeCKKSPackedPlaintext + EvalMult +
// EvalAdd). No implementation hygiene (loop interchange, in-place FMA,
// scalar fast-path, pre-encoded plaintexts) is applied, because those would
// equally benefit the baseline. Any measured speedup therefore comes purely
// from the algorithmic restructuring (streaming fold + peak-memory reduction).
//
// Partial lazy relinearization (Contribution 1 of the paper) is preserved
// exactly: the H(switchLevel) with d=1 strategy is applied inside PushAndFold
// using the same policy as TreeReduceHybrid.
//
// Comparison modes:
//   --mode original   : Tree-BSGS with partial lazy relin (Phase 3 then Phase 4)
//   --mode streaming  : Stream-BSGS (Phase 3 and Phase 4 fused)
//   --mode both       : run both and compare (also cross-verifies correctness)
//
// Optional: set env var STREAM_BSGS_RSS_LOG=path/to/file to sample VmRSS every 100 ms
// during the run. Useful for demonstrating the "heap growth curve flattens"
// claim.
//
// Usage:
//   ./stream_bsgs_ckks --logDeg 15 --mode both
//   STREAM_BSGS_RSS_LOG=rss_d15.txt ./stream_bsgs_ckks --logDeg 15 --mode both
//
// Based on recursiveCKKS.cpp structure.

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

using namespace lbcrypto;
using namespace std;
using Clock = chrono::steady_clock;

// =====================================================================
// PartialRelinearizeInPlace: K-poly -> (K-1)-poly  (K >= 4)
//   Identical to recursiveCKKS.cpp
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
// GeneralizedEvalAdd: handles mismatched poly counts
//   Identical to recursiveCKKS.cpp
// =====================================================================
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
//   Identical to recursiveCKKS.cpp -- used by the baseline mode.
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
// Plaintext polynomial evaluation for verification
// =====================================================================
double evalPolyPlain(const vector<double>& coeffs, double x, int d)
{
    double acc = 0;
    for (int i = d; i >= 0; i--)
        acc = acc * x + coeffs[i];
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
// Optional background RSS sampler. Enabled by env var STREAM_BSGS_RSS_LOG=path.
// Writes "t_sec VmRSS_kB VmPeak_kB" lines every 100 ms. Use this to
// directly observe that Stream-BSGS keeps peak memory flat while the
// baseline grows monotonically.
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
//  BASELINE: Tree-BSGS with Partial Relin (same as RunOriginalBSGS
//  in recursiveCKKS.cpp). Included here so both modes live in the same
//  binary for in-process apples-to-apples comparison.
// =====================================================================
EvalResult RunOriginalBSGS(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct_x,
    const Ciphertext<DCRTPoly>& ct_one,
    const vector<double>& coeffs,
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
    cout << "[Phase 3] Coeff combination: " << s << " x " << k << " ..." << endl;
    auto t5 = Clock::now();
    size_t slots = N / 2;
    vector<Ciphertext<DCRTPoly>> leafCts(s);
    for (int j = 0; j < s; j++) {
        int base = j * k;
        double a0 = (base <= d) ? coeffs[base] : 0.0;
        leafCts[j] = cc->EvalMult(ct_one,
                        cc->MakeCKKSPackedPlaintext(vector<double>(slots, a0)));
        for (int i = 1; i < k; i++) {
            int idx = base + i;
            if (idx > d) break;
            if (coeffs[idx] == 0.0) continue;
            auto term = cc->EvalMult(xpow[i],
                            cc->MakeCKKSPackedPlaintext(vector<double>(slots, coeffs[idx])));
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
//  *** NEW ***  StackEntry + PushAndFold
//
//  Stack invariant: after each call, the stack holds entries in STRICTLY
//  INCREASING level order from bottom to top. At any moment the stack
//  contains at most H+1 entries, so peak working set is O(log s).
//
//  Semantics exactly mirror TreeReduceHybrid: when a pair (left, right)
//  is folded at tree level L, `left` is the earlier-index operand and
//  `right = current` is the one multiplied by giantPowers[L], with partial
//  lazy relinearization applied to `right` according to the H(switchLevel)
//  policy with d=1.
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

    // Fold as long as the top of stack sits at the same level as current.
    while (!stack.empty() && stack.back().level == curLevel) {
        auto left = stack.back().ct;
        stack.pop_back();

        // current is the RIGHT operand at this level; giantPowers[curLevel]
        // is the 2-poly multiplier.
        if (switchLevel == 0) {
            // Non-lazy baseline path (for H(0) sanity checks)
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
//  *** NEW ***  RunStreamingBSGS: Phase 3 and Phase 4 fused
//
//  The inner leaf-generation loop is IDENTICAL to RunOriginalBSGS above
//  (same plaintext encoding, same EvalMult/EvalAdd calls). The ONLY
//  difference is the surrounding structure: each leaf is streamed into
//  the pending stack immediately instead of being appended to a flat
//  vector<Ciphertext> of size s.
// =====================================================================
EvalResult RunStreamingBSGS(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct_x,
    const Ciphertext<DCRTPoly>& ct_one,
    const vector<double>& coeffs,
    int D, int d,
    int switchLevel,
    int maxPoly,
    uint32_t N,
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
        res.label = lbl.str();
    }

    auto tTotal0 = Clock::now();

    // ---- Phase 1: Baby-step ----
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

    // ---- Phase 2: Giant-step ----
    cout << "[Phase 2] Giant-step: " << H << " levels ..." << endl;
    auto t3 = Clock::now();
    vector<Ciphertext<DCRTPoly>> gpow(H);
    gpow[0] = ct_z;
    for (int l = 1; l < H; l++)
        gpow[l] = cc->EvalMult(gpow[l - 1], gpow[l - 1]);
    auto t4 = Clock::now();
    res.giantTime = chrono::duration<double>(t4 - t3).count();
    cout << "  Giant-step time: " << res.giantTime << " s\n";

    // ---- Phase 3 + Phase 4 (FUSED): stream leaves into pending stack ----
    size_t slots = N / 2;
    cout << "[Streaming] Fused leaf-gen + tree-fold: " << s
         << " leaves, max stack depth " << (H + 1) << " ..." << endl;
    auto t5 = Clock::now();

    vector<StackEntry> pending;
    pending.reserve(H + 2);
    RelinStats stats;
    size_t observedMaxStack = 0;

    for (int j = 0; j < s; j++) {
        int base = j * k;

        // ---- Generate leaf j ----  (EXACT same conventions as RunOriginalBSGS)
        double a0 = (base <= d) ? coeffs[base] : 0.0;
        Ciphertext<DCRTPoly> leaf = cc->EvalMult(ct_one,
            cc->MakeCKKSPackedPlaintext(vector<double>(slots, a0)));

        for (int i = 1; i < k; i++) {
            int idx = base + i;
            if (idx > d) break;
            if (coeffs[idx] == 0.0) continue;
            auto term = cc->EvalMult(xpow[i],
                cc->MakeCKKSPackedPlaintext(vector<double>(slots, coeffs[idx])));
            leaf = cc->EvalAdd(leaf, term);
        }

        // ---- Stream the leaf into the pending stack ----
        PushAndFold(cc, pending, std::move(leaf), gpow, switchLevel, maxPoly, stats);
        observedMaxStack = max(observedMaxStack, pending.size());

        if ((j + 1) % 20 == 0 || j == s - 1)
            cout << "    leaf " << (j + 1) << " / " << s
                 << "  stackDepth=" << pending.size() << "\r" << flush;
    }
    cout << string(70, ' ') << "\r";

    // Release the baby-power table as soon as the streaming loop ends.
    xpow.clear();
    xpow.shrink_to_fit();

    // After pushing all s = 2^H leaves, the stack must contain exactly
    // one entry at level H (the root of the balanced binary tree).
    if (pending.size() != 1 || pending[0].level != H) {
        cerr << "[Stream] INTERNAL ERROR: stack ended with "
             << pending.size() << " entries, top level="
             << (pending.empty() ? -1 : pending.back().level)
             << " (expected 1 entry at level " << H << ")\n";
    }

    auto root = pending[0].ct;
    pending.clear();

    // Final root relinearization back to 2-poly, step by step (d=1).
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

    // Report the entire fused Phase 3+4 time under coeffTime for CSV compat.
    // treeTime = 0 flags the fusion.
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
    int origSwitchLevel = -1;   // -1 = auto (maxPoly - 2)
    int streamSwitchLevel = -1;
    uint32_t N = 32768;
    uint32_t depth = 17;
    int maxPoly = 8;
    bool bHalved = false;
    string csvPath = "streaming_bsgs_results_ckks.csv";
    uint32_t scalingModSize = 50;
    uint32_t firstModSize   = 60;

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
        else if (arg == "--scalModSize" && i+1 < argc)   scalingModSize = atoi(argv[++i]);
        else if (arg == "--firstModSize" && i+1 < argc)  firstModSize = atoi(argv[++i]);
    }

    if (D == 0) {
        cout << "Enter D (polynomial degree = 2^D - 1, range 6..17): ";
        cin >> D;
    }

    // Default switch level = maxPoly - 2 (kmax, the optimal H(kmax) strategy)
    int kmax = maxPoly - 2;
    if (origSwitchLevel   < 0) origSwitchLevel   = kmax;
    if (streamSwitchLevel < 0) streamSwitchLevel = kmax;

    int d = (1 << D) - 1;
    int maxRelinDeg = maxPoly - 1;

    cout << "\n================================================================\n"
         << "  Streaming Stack-Fused Tree-BSGS Benchmark (CKKS)\n"
         << "================================================================\n"
         << "  D=" << D << "  degree=" << d << "\n"
         << "  mode=" << mode << "\n"
         << "  origSwitchLevel=" << origSwitchLevel
         << "  streamSwitchLevel=" << streamSwitchLevel << "\n"
         << "  CKKS  N=" << N << "  scalMod=" << scalingModSize
         << "  firstMod=" << firstModSize << "  depth=" << depth << "\n"
         << "  maxPoly=" << maxPoly << "  maxRelinDeg=" << maxRelinDeg
         << "  bHalved=" << (bHalved ? "on" : "off") << "\n"
         << "================================================================\n\n";

    // Optional RSS sampler
    RssSampler sampler;
    sampler.StartIfEnabled();

    // -------------------- FHE setup --------------------
    cout << "Setting up CKKS context..." << flush;
    CCParams<CryptoContextCKKSRNS> par;
    par.SetRingDim(N);
    par.SetMultiplicativeDepth(depth);
    par.SetMaxRelinSkDeg(maxRelinDeg);
    par.SetSecurityLevel(HEStd_NotSet);
    par.SetScalingModSize(scalingModSize);
    par.SetFirstModSize(firstModSize);
    par.SetScalingTechnique(FIXEDAUTO);
    auto cc = GenCryptoContext(par);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);
    cout << " done.\n";

    // -------------------- Random polynomial & input (seed=42 same as recursiveCKKS) --------------------
    mt19937 rng(42);
    uniform_real_distribution<double> coeffDist(0.0, 1.0);
    uniform_real_distribution<double> inputDist(0.1, 0.5);

    vector<double> coeffs(d + 1);
    for (auto& c : coeffs) c = coeffDist(rng);

    size_t slots = N / 2;
    vector<double> xVals(slots);
    for (auto& v : xVals) v = inputDist(rng);

    cout << "Encrypting..." << flush;
    auto ct_x = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(xVals));
    auto ct_one = cc->Encrypt(kp.publicKey,
                              cc->MakeCKKSPackedPlaintext(vector<double>(slots, 1.0)));
    cout << " done.\n\n";

    // Expected plaintext values for verification
    size_t checkSlots = min(slots, (size_t)16);
    vector<double> expected(checkSlots);
    for (size_t i = 0; i < checkSlots; i++)
        expected[i] = evalPolyPlain(coeffs, xVals[i], d);

    auto verifyResult = [&](const Ciphertext<DCRTPoly>& ct, const string& label) -> bool {
        cout << "Verifying " << label << " ..." << flush;
        Plaintext pt;
        cc->Decrypt(kp.secretKey, ct, &pt);
        pt->SetLength(checkSlots);
        auto dec = pt->GetCKKSPackedValue();
        bool correct = true;
        double maxErr = 0;
        for (size_t i = 0; i < checkSlots; i++) {
            double got = dec[i].real();
            double err = abs(got - expected[i]);
            maxErr = max(maxErr, err);
            double rel = (abs(expected[i]) > 1e-15) ? err / abs(expected[i]) : err;
            if (rel > 0.01) {
                correct = false;
                if (i < 4)
                    cout << "\n  Mismatch slot " << i
                         << ": got=" << got << " exp=" << expected[i]
                         << " relErr=" << scientific << rel;
            }
        }
        double precBits = (maxErr > 0) ? -log2(maxErr) : 999;
        cout << (correct ? " [OK]" : " [ERROR]")
             << "  maxAbsErr=" << scientific << setprecision(3) << maxErr
             << " (~" << fixed << setprecision(1) << precBits << " bits)\n";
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
        cout << "\n--- Running Stream-BSGS (Streaming Stack-Fused) ---\n";
        streamResult = RunStreamingBSGS(cc, ct_x, ct_one, coeffs,
                                        D, d, streamSwitchLevel, maxPoly, N, bHalved);
        streamResult.correct = verifyResult(streamResult.ct, "Streaming");
        ranStream = true;
    }

    // Cross-verify streaming vs original if both ran
    if (ranOrig && ranStream) {
        Plaintext p1, p2;
        cc->Decrypt(kp.secretKey, origResult.ct, &p1);
        cc->Decrypt(kp.secretKey, streamResult.ct, &p2);
        p1->SetLength(checkSlots);
        p2->SetLength(checkSlots);
        auto v1 = p1->GetCKKSPackedValue();
        auto v2 = p2->GetCKKSPackedValue();
        double maxDiff = 0;
        for (size_t i = 0; i < checkSlots; i++)
            maxDiff = max(maxDiff, abs(v1[i].real() - v2[i].real()));
        double relDiff = maxDiff / (abs(v1[0].real()) + 1e-15);
        cout << "\n[Cross-verify] max |Orig - Stream| = "
             << scientific << setprecision(3) << maxDiff
             << "  (rel=" << relDiff << ")\n";
        if (relDiff > 1e-3)
            cout << "  *** WARNING: streaming output differs from baseline! ***\n";
        else
            cout << "  [OK] streaming output matches baseline within CKKS precision\n";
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