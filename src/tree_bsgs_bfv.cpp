// ============================================================================
// tree_bsgs_bfv.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================

// tree_bsgs_bfv.cpp -- Tree-BSGS Polynomial Evaluation
//
// BFV version. Tree-BSGS algorithm:
//   1. Baby-step: compute x^1, x^2, ..., x^{k-1}      (k = 2^halfLow)
//   2. Giant-step: z = x^k, then z^{2^0}, z^{2^1}, ..., z^{2^{halfHigh-1}}
//      (only log2(s) squarings instead of s-1 getPows mults)
//   3. Coeff combination: y_j = sum_{i=0}^{k-1} a_{jk+i} * x^i
//   4. Tree reduction:
//        Level 0: pair_i = y_{2i} + y_{2i+1} * z
//        Level l: node_i = node_{2i} + node_{2i+1} * z^{2^l}
//        ... until single node remains
//
// Compared to PS (parallel-sum):
//   - Giant-step getPows saved: s-1 mults → halfHigh-1 squarings
//   - Outer combination: s-1 mults (same count, tree structure)
//   - Total ct-ct mult saving: 2^halfHigh - halfHigh
//
// Usage:
//   ./tree_bsgs_bfv --logDeg 15     # degree = 2^15 - 1 = 32767
//   ./tree_bsgs_bfv                 # interactive input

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
#include <sstream>
#include <atomic>
#include <thread>
#include <cstdlib>
#include <cstdio>
#include <cassert>

using namespace lbcrypto;
using namespace std;
using Clock = chrono::steady_clock;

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
// getPows: compute x^1, x^2, ..., x^{t-1}
// Same method as prop2.cpp: pows[k+j] = pows[k] * pows[j]
// Returns vector of size t with pows[0]=pows[1]=ct, pows[i]=ct^i
// =====================================================================
vector<Ciphertext<DCRTPoly>> getPows(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ctxt,
    int t)
{
    vector<Ciphertext<DCRTPoly>> pows = {ctxt, ctxt};  // pows[0]=pows[1]=ctxt
    int l = (int)floor(log2((double)t));

    for (int i = 0; i < l; i++) {
        int k = 1 << i;
        for (int j = 1; j <= k; j++) {
            auto tmp = cc->EvalMult(pows[k], pows[j]);
            pows.push_back(tmp);
        }
        if ((int)pows.size() % 100 == 0)
            cout << "    getPows: " << pows.size() << "\r" << flush;
    }
    // Handle remainder if 2^l < t-1
    if ((1 << l) < t - 1) {
        int k = 1 << l;
        for (int i = 1; i <= t - 1 - k; i++) {
            auto tmp = cc->EvalMult(pows[k], pows[i]);
            pows.push_back(tmp);
        }
    }
    cout << string(50, ' ') << "\r" << flush;
    return pows;
}

// =====================================================================
// Plaintext polynomial evaluation for verification
// =====================================================================
int64_t evalPolyPlain(const vector<int64_t>& coeffs, int64_t x,
                      int64_t mod, int d)
{
    int64_t acc = 0;
    for (int i = d; i >= 0; i--) {
        acc = ((__int128)acc * x + coeffs[i]) % mod;
        if (acc < 0) acc += mod;
    }
    return acc;
}

// =====================================================================
int main(int argc, char* argv[])
{
    // -------------------- Parse / Input --------------------
    int D = 0;
    uint32_t N = 32768;    //16384
    int64_t ptmod = 65537;
    uint32_t depth = 17;
    string csvPath = "tree_bsgs_results.csv";

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--logDeg" && i + 1 < argc) D = atoi(argv[++i]);
        else if (arg == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (arg == "--N" && i + 1 < argc) N = atoi(argv[++i]);
        else if (arg == "--ptmod" && i + 1 < argc) ptmod = atoll(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc) depth = atoi(argv[++i]);
    }
    if (D == 0) {
        cout << "Enter D (polynomial degree = 2^D - 1, range 4..16): ";
        cin >> D;
    }

    // Optional RSS sampler
    RssSampler sampler;
    sampler.StartIfEnabled();

    // -------------------- Derive parameters --------------------
    int d = (1 << D) - 1;              // polynomial degree
    int halfLow  = D / 2;              // baby-step exponent
    int halfHigh = D - halfLow;         // giant-step exponent
    int k = 1 << halfLow;              // baby-step size (k = 2^halfLow)
    int s = 1 << halfHigh;             // number of segments (s = 2^halfHigh)

    // Depth analysis for tree-BSGS:
    //   Baby-step powers: depth halfLow - 1 (for x^{k-1})
    //   z = x^k: depth halfLow
    //   Tree level l uses z^{2^l}: depth halfLow + l
    //   After halfHigh levels: depth halfLow + halfHigh = D
    int estDepth = halfLow + halfHigh;  // = D (tighter than PS's D+1)

    int babyMults = k - 1;             // getPows for baby-step
    int giantSquarings = halfLow;       // z = x^k by repeated squaring
    int treeZPowSquarings = halfHigh - 1;  // z^2, z^4, ..., z^{2^{halfHigh-1}}
    int treeReductionMults = s - 1;        // tree combination
    int totalCtCtMults = babyMults + giantSquarings + treeZPowSquarings + treeReductionMults;

    // Compare with PS:
    int psGiantPowMults = s - 1;       // getPows for giant (PS)
    int psOuterMults = s - 1;          // direct accumulation (PS)
    int psTotalCtCtMults = babyMults + giantSquarings + psGiantPowMults + psOuterMults;
    int saving = psTotalCtCtMults - totalCtCtMults;

    cout << "\n================================================================\n"
         << "  Tree-BSGS Polynomial Evaluation Benchmark\n"
         << "================================================================\n"
         << "  D=" << D << "  degree=" << d << "\n"
         << "  k=" << k << " (baby-step)  s=" << s << " (segments)\n"
         << "  Est. depth: " << estDepth << " / " << depth << "\n"
         << "  ct-ct mults: baby=" << babyMults
         << " + z_sqr=" << giantSquarings
         << " + tree_zpow=" << treeZPowSquarings
         << " + tree_reduce=" << treeReductionMults
         << " = " << totalCtCtMults << "\n"
         << "  (PS would use " << psTotalCtCtMults << " mults, saving " << saving << ")\n"
         << "  BFV  N=" << N << "  t=" << ptmod << "  depth=" << depth << "\n"
         << "================================================================\n\n";

    // -------------------- FHE setup --------------------
    cout << "Setting up FHE context..." << flush;
    CCParams<CryptoContextBFVRNS> par;
    par.SetPlaintextModulus(ptmod);
    par.SetRingDim(N);
    par.SetMultiplicativeDepth(depth);
    par.SetMaxRelinSkDeg(2);  // standard relin only
    par.SetSecurityLevel(HEStd_NotSet);
    auto cc = GenCryptoContext(par);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);
    cout << " done.\n";

    // -------------------- Generate random polynomial & input --------------------
    mt19937 rng(42);
    uniform_int_distribution<int64_t> coeffDist(0, ptmod - 1);
    uniform_int_distribution<int64_t> inputDist(1, 10);

    vector<int64_t> coeffs(d + 1);
    for (auto& c : coeffs) c = coeffDist(rng);

    vector<int64_t> xVals(N);
    for (auto& v : xVals) v = inputDist(rng);

    // -------------------- Encrypt --------------------
    cout << "Encrypting..." << flush;
    auto ct_x = cc->Encrypt(kp.publicKey, cc->MakePackedPlaintext(xVals));
    auto ct_zero = cc->Encrypt(kp.publicKey,
                               cc->MakePackedPlaintext(vector<int64_t>(N, 0)));
    cout << " done.\n\n";

    auto tTotal0 = Clock::now();

    // ================================================================
    //  PHASE 1: Baby-step — x^1, x^2, ..., x^{k-1}
    // ================================================================
    cout << "[Phase 1] Baby-step: x^1 .. x^" << (k - 1)
         << " (" << babyMults << " EvalMult) ..." << endl;
    auto t1 = Clock::now();
    auto xpow = getPows(cc, ct_x, k);  // xpow[0]=xpow[1]=x, xpow[i]=x^i
    auto t2 = Clock::now();
    double babyTime = chrono::duration<double>(t2 - t1).count();
    cout << "  Baby-step time: " << fixed << setprecision(2)
         << babyTime << " s\n\n";

    // ================================================================
    //  PHASE 2: Giant-step — z = x^k, then z^{2^l} for tree reduction
    //  (Only halfHigh-1 squarings instead of s-1 getPows mults)
    // ================================================================
    cout << "[Phase 2] Giant-step: z = x^" << k
         << " + tree z-powers (" << treeZPowSquarings << " squarings) ..." << endl;
    auto t3 = Clock::now();

    // z = x^k by repeated squaring
    auto ct_z = ct_x;
    for (int i = 0; i < halfLow; i++)
        ct_z = cc->EvalMult(ct_z, ct_z);

    // Tree z-powers: zTreePow[l] = z^{2^l}  for l = 0, 1, ..., halfHigh-1
    vector<Ciphertext<DCRTPoly>> zTreePow(halfHigh);
    zTreePow[0] = ct_z;  // z^{2^0} = z
    for (int l = 1; l < halfHigh; l++) {
        zTreePow[l] = cc->EvalMult(zTreePow[l - 1], zTreePow[l - 1]);
        cout << "    z^{2^" << l << "} computed\r" << flush;
    }

    auto t4 = Clock::now();
    double giantTime = chrono::duration<double>(t4 - t3).count();
    cout << string(50, ' ') << "\r"
         << "  Giant-step time: " << giantTime << " s\n\n";

    // ================================================================
    //  PHASE 3: Coefficient combination — y_j = sum a_{jk+i} * x^i
    //  (Identical to PS)
    // ================================================================
    cout << "[Phase 3] Coeff combination: " << s << " segments x "
         << k << " terms ..." << endl;
    auto t5 = Clock::now();

    vector<Ciphertext<DCRTPoly>> y(s);
    for (int j = 0; j < s; j++) {
        int base = j * k;

        // i=0 term: constant a_{jk}
        int64_t a0 = (base <= d) ? coeffs[base] : 0;
        Plaintext pt0 = cc->MakePackedPlaintext(vector<int64_t>(N, a0));
        y[j] = cc->EvalAdd(pt0, ct_zero);   // encrypt constant

        // i=1..k-1 terms: a_{jk+i} * x^i  (scalar mult)
        for (int i = 1; i < k; i++) {
            int idx = base + i;
            if (idx > d) break;
            if (coeffs[idx] == 0) continue;
            Plaintext ptc = cc->MakePackedPlaintext(
                                vector<int64_t>(N, coeffs[idx]));
            y[j] = cc->EvalAdd(y[j], cc->EvalMult(ptc, xpow[i]));
        }

        if ((j + 1) % 20 == 0 || j == s - 1)
            cout << "    segment " << (j + 1) << " / " << s << "\r" << flush;
    }
    auto t6 = Clock::now();
    double coeffTime = chrono::duration<double>(t6 - t5).count();
    cout << string(50, ' ') << "\r"
         << "  Coeff combination time: " << coeffTime << " s\n\n";

    // ================================================================
    //  PHASE 4: Tree reduction
    //  Level l: node_i = node_{2i} + node_{2i+1} * z^{2^l}
    //  halfHigh levels, total s-1 ct-ct mults
    // ================================================================
    cout << "[Phase 4] Tree reduction: " << halfHigh << " levels, "
         << treeReductionMults << " EvalMult ..." << endl;
    auto t7 = Clock::now();

    // In-place tree reduction: transfer ownership of leaves into 'nodes' so
    // 'y' is emptied immediately, and release each consumed pair as we go to
    // keep the peak working set tight at b + s + log_2 s + O(1).
    auto nodes = std::move(y);  // y is now empty; leaves only held by 'nodes'

    for (int l = 0; l < halfHigh; l++) {
        int numNodes = (int)nodes.size();
        int outCount = numNodes / 2;

        for (int i = 0; i < outCount; i++) {
            // newNode = nodes[2i] + nodes[2i+1] * z^{2^l}
            auto prod     = cc->EvalMult(nodes[2 * i + 1], zTreePow[l]);
            auto combined = cc->EvalAdd(nodes[2 * i], prod);
            // Release both inputs of this pair immediately.
            // For i == 0 the destination slot nodes[0] coincides with nodes[2*i],
            // so the std::move assignment below handles its release.
            if (i > 0) nodes[2 * i].reset();
            nodes[2 * i + 1].reset();
            nodes[i] = std::move(combined);
        }
        nodes.resize(outCount);  // drop the (now-null) tail slots

        cout << "    level " << l << ": " << numNodes << " -> "
             << outCount << " nodes  (z^{2^" << l << "})\r" << flush;
    }
    assert(nodes.size() == 1);
    auto ctResult = std::move(nodes[0]);

    auto t8 = Clock::now();
    double treeTime = chrono::duration<double>(t8 - t7).count();
    cout << string(50, ' ') << "\r"
         << "  Tree reduction time: " << treeTime << " s\n\n";

    auto tTotal1 = Clock::now();
    double totalTime = chrono::duration<double>(tTotal1 - tTotal0).count();

    // ================================================================
    //  CORRECTNESS VERIFICATION
    // ================================================================
    cout << "Verifying correctness ..." << flush;
    bool correct = true;
    size_t checkSlots = min((size_t)N, (size_t)16);
    {
        Plaintext pt;
        cc->Decrypt(kp.secretKey, ctResult, &pt);
        auto dec = pt->GetPackedValue();
        for (size_t i = 0; i < checkSlots; i++) {
            int64_t got = ((dec[i] % ptmod) + ptmod) % ptmod;
            int64_t exp = evalPolyPlain(coeffs, xVals[i], ptmod, d);
            if (got != exp) {
                correct = false;
                if (i < 4)
                    cout << "\n  Mismatch slot " << i
                         << ": got=" << got << " exp=" << exp;
            }
        }
    }
    cout << (correct ? " [OK]" : " [ERROR]") << "\n\n";

    // ================================================================
    //  RESULTS
    // ================================================================
    cout << "================================================================\n"
         << "  Tree-BSGS RESULTS [BFV]:  degree-" << d << "\n"
         << "================================================================\n"
         << "  k=" << k << "  s=" << s
         << "  depth_used=" << estDepth << "/" << depth << "\n"
         << "  Phase 1 (baby-step):     " << setprecision(2)
         << babyTime << " s  (" << babyMults << " ct-ct mults)\n"
         << "  Phase 2 (giant-step):    " << giantTime << " s  ("
         << giantSquarings << " sqr + " << treeZPowSquarings << " tree zpow)\n"
         << "  Phase 3 (coeff comb):    " << coeffTime << " s  ("
         << (long long)s * k << " scalar mults)\n"
         << "  Phase 4 (tree reduce):   " << treeTime << " s  ("
         << treeReductionMults << " ct-ct mults, " << halfHigh << " levels)\n"
         << "  ------------------------------------------------\n"
         << "  End-to-end total:        " << totalTime << " s\n"
         << "  Total ct-ct mults:       " << totalCtCtMults
         << "  (PS would use " << psTotalCtCtMults << ", saved " << saving << ")\n"
         << "  Correct:                 " << (correct ? "OK" : "ERROR") << "\n"
         << "================================================================\n";

    // ================================================================
    //  CSV OUTPUT
    // ================================================================
    {
        bool writeHeader = true;
        { ifstream chk(csvPath);
          if (chk.good()) {
              chk.seekg(0, ios::end);
              writeHeader = (chk.tellg() == 0);
          }
        }
        ofstream ofs(csvPath, ios::app);
        if (ofs.is_open()) {
            if (writeHeader)
                ofs << "D,degree,k,s,estDepth,"
                    << "babyTime_s,giantTime_s,coeffTime_s,treeTime_s,totalTime_s,"
                    << "babyMults,giantSquarings,treeZPowSquarings,treeReductionMults,"
                    << "totalCtCtMults,psTotalCtCtMults,saving,correct\n";
            ofs << D << "," << d << "," << k << "," << s << "," << estDepth << ","
                << fixed << setprecision(4)
                << babyTime << "," << giantTime << ","
                << coeffTime << "," << treeTime << "," << totalTime << ","
                << babyMults << "," << giantSquarings << ","
                << treeZPowSquarings << "," << treeReductionMults << ","
                << totalCtCtMults << "," << psTotalCtCtMults << "," << saving << ","
                << (correct ? 1 : 0) << "\n";
        }
    }

    cout << "\nBatch:\n";
    for (int dd : {8, 10, 12, 13, 14, 15, 16}) {
        int dk = (1 << dd) - 1;
        int hL = dd / 2, hH = dd - hL;
        int treeTotal = (1<<hL)-1 + hL + (hH-1) + ((1<<hH)-1);
        int psTotal = (1<<hL)-1 + hL + ((1<<hH)-1) + ((1<<hH)-1);
        cout << "  ./tree_bsgs_bfv --logDeg " << dd
             << "  # deg " << dk
             << "  k=" << (1 << hL) << " s=" << (1 << hH)
             << "  tree=" << treeTotal << " vs ps=" << psTotal
             << "  save=" << (psTotal - treeTotal) << "\n";
    }

    return 0;
}
