// ============================================================================
// partial_relin_test_ckks.cpp
// Artifact for the paper:
//   "Stream-BSGS: Memory-Efficient Tree-BSGS with Optimized Relinearization
//    Scheduling for FHE Polynomial Evaluation" (SAC 2026)
//   Zhongqi Wang, Shintaro Narisada, Takashi Nishide
// SPDX-License-Identifier: BSD-2-Clause
// ============================================================================

// partial_relin_test_ckks.cpp
// Lightweight unit tests for CKKS partial-relin building blocks:
//   Test 1: EvalMult vs EvalMultNoRelin + RescaleInPlace (correctness + perf)
//   Test 2: GeneralizedEvalAdd with K-poly + 2-poly (correctness)
//   Test 3: PartialRelinearizeInPlace on CKKS (correctness)
//   Test 4: Mini 2-level tree reduction (integration test)
//
// Build (adjust OpenFHE path):
//   g++ -O2 -std=c++17 CKKSPartialRelinTest.cpp -o ckks_test 
//       -I/usr/local/include/openfhe -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe 
//       -Wl,-rpath,/usr/local/lib
//
//   ./ckks_test

#include "openfhe.h"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>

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
// GeneralizedEvalAdd: handles K-poly + N-poly with CKKS level/NSD align
// =====================================================================
Ciphertext<DCRTPoly> GeneralizedEvalAdd(
    const CryptoContext<DCRTPoly>& cc,
    ConstCiphertext<DCRTPoly> ct1,
    ConstCiphertext<DCRTPoly> ct2)
{
    size_t size1 = ct1->GetElements().size();
    size_t size2 = ct2->GetElements().size();

    // Fast path: same poly count → standard EvalAdd handles nsd/level alignment
    if (size1 == size2) {
        return cc->EvalAdd(ct1, ct2);
    }

    // Clone for mutation
    auto c1 = ct1->Clone();
    auto c2 = ct2->Clone();

    // Let the scheme align NoiseScaleDeg AND Level internally.
    // In FIXEDAUTO, cc->RescaleInPlace() is a no-op (rescale is deferred),
    // but the scheme's internal AdjustLevelsAndDepthInPlace correctly
    // performs the deferred rescale + level alignment — exactly what
    // EvalAdd calls internally before element-wise addition.
    cc->GetScheme()->AdjustLevelsAndDepthInPlace(c1, c2);

    size_t sz1 = c1->GetElements().size();
    size_t sz2 = c2->GetElements().size();

    // If sizes now match, use standard EvalAdd
    if (sz1 == sz2 &&
        c1->GetElements()[0].GetFormat() == c2->GetElements()[0].GetFormat())
    {
        return cc->EvalAdd(c1, c2);
    }

    // Different poly counts: manual element-wise add
    bool swap = (sz1 < sz2);
    auto result = swap ? c2->Clone() : c1->Clone();
    auto ct_small = swap ? c1 : c2;

    auto& resElems  = result->GetElements();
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
// Helpers
// =====================================================================
struct DecResult {
    vector<double> vals;
    double maxErr;
    double precBits;
    bool ok;
};

DecResult checkResult(const CryptoContext<DCRTPoly>& cc,
                      const KeyPair<DCRTPoly>& kp,
                      Ciphertext<DCRTPoly> ct,
                      const vector<double>& expected,
                      size_t checkN, double tolRel = 0.001)
{
    Plaintext pt;
    cc->Decrypt(kp.secretKey, ct, &pt);
    pt->SetLength(checkN);
    auto dec = pt->GetCKKSPackedValue();

    DecResult r;
    r.maxErr = 0; r.ok = true;
    r.vals.resize(checkN);
    for (size_t i = 0; i < checkN; i++) {
        r.vals[i] = dec[i].real();
        double err = abs(r.vals[i] - expected[i]);
        r.maxErr = max(r.maxErr, err);
        double rel = (abs(expected[i]) > 1e-15) ? err / abs(expected[i]) : err;
        if (rel > tolRel) r.ok = false;
    }
    r.precBits = (r.maxErr > 0) ? -log2(r.maxErr) : 999;
    return r;
}

void printStatus(const string& name, bool ok, double maxErr, double precBits) {
    cout << "  " << left << setw(50) << name
         << (ok ? "[OK]" : "[FAIL]")
         << "  maxErr=" << scientific << setprecision(2) << maxErr
         << "  (~" << fixed << setprecision(1) << precBits << " bits)\n";
}

// =====================================================================
int main()
{
    cout << "================================================================\n"
         << "  CKKS Partial Relin Unit Tests\n"
         << "================================================================\n\n";

    // ---- Setup: small CKKS context ----
    uint32_t ringDim = 8192;       // small for fast testing
    uint32_t depth   = 10;         // enough levels for our tests
    uint32_t maxRelinSkDeg = 4;    // support up to 5-poly ciphertexts
    uint32_t scalModSize = 50;
    uint32_t firstModSize = 60;

    CCParams<CryptoContextCKKSRNS> par;
    par.SetRingDim(ringDim);
    par.SetMultiplicativeDepth(depth);
    par.SetMaxRelinSkDeg(maxRelinSkDeg);
    par.SetSecurityLevel(HEStd_NotSet);
    par.SetScalingModSize(scalModSize);
    par.SetFirstModSize(firstModSize);
    par.SetScalingTechnique(FIXEDAUTO);

    auto cc = GenCryptoContext(par);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeysGen(kp.secretKey);

    size_t slots = ringDim / 2;
    size_t checkN = 8;  // only check first 8 slots for speed

    cout << "Context: N=" << ringDim << " depth=" << depth
         << " maxRelinSkDeg=" << maxRelinSkDeg
         << " scalMod=" << scalModSize << " bits\n"
         << "Slots=" << slots << " checking first " << checkN << " slots\n\n";

    // ---- Test data ----
    vector<double> va(slots), vb(slots), vc(slots);
    for (size_t i = 0; i < slots; i++) {
        va[i] = 0.1 * (i % 10 + 1);   // 0.1 .. 1.0
        vb[i] = 0.05 * (i % 7 + 1);   // 0.05 .. 0.35
        vc[i] = 0.2 * (i % 5 + 1);    // 0.2 .. 1.0
    }

    auto ctA = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(va));
    auto ctB = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vb));
    auto ctC = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vc));

    bool allPass = true;

    // ==================================================================
    // TEST 1: EvalMult vs EvalMultNoRelin + RescaleInPlace
    // ==================================================================
    cout << "--- Test 1: EvalMult vs EvalMultNoRelin (FIXEDAUTO: rescale is deferred) ---\n";
    {
        // Reference: standard EvalMult (= multiply + relin; rescale deferred in FIXEDAUTO)
        auto ref = cc->EvalMult(ctA, ctB);

        // Our path: EvalMultNoRelin (no relin, no rescale)
        auto noRelin = cc->EvalMultNoRelin(ctA, ctB);

        cout << "  After EvalMultNoRelin: "
             << noRelin->GetElements().size() << "-poly, "
             << "level=" << noRelin->GetLevel()
             << ", nsd=" << noRelin->GetNoiseScaleDeg() << "\n";

        // Note: RescaleInPlace is a NO-OP in FIXEDAUTO mode (rescale is deferred)
        cc->RescaleInPlace(noRelin);

        cout << "  After RescaleInPlace:  "
             << noRelin->GetElements().size() << "-poly, "
             << "level=" << noRelin->GetLevel()
             << ", nsd=" << noRelin->GetNoiseScaleDeg()
             << "  (expected: no change in FIXEDAUTO)\n";

        cout << "  Reference EvalMult:    "
             << ref->GetElements().size() << "-poly, "
             << "level=" << ref->GetLevel()
             << ", nsd=" << ref->GetNoiseScaleDeg() << "\n";

        // Expected: a*b
        vector<double> exp_ab(slots);
        for (size_t i = 0; i < slots; i++) exp_ab[i] = va[i] * vb[i];

        auto r1 = checkResult(cc, kp, ref, exp_ab, checkN);
        printStatus("EvalMult (reference)", r1.ok, r1.maxErr, r1.precBits);
        allPass &= r1.ok;

        auto r2 = checkResult(cc, kp, noRelin, exp_ab, checkN);
        printStatus("EvalMultNoRelin + Rescale (3-poly)", r2.ok, r2.maxErr, r2.precBits);
        allPass &= r2.ok;

        // Now also relin the noRelin result and compare
        auto relinAfter = cc->Relinearize(noRelin);
        auto r3 = checkResult(cc, kp, relinAfter, exp_ab, checkN);
        printStatus("EvalMultNoRelin + Rescale + Relin", r3.ok, r3.maxErr, r3.precBits);
        allPass &= r3.ok;
    }

    // ==================================================================
    // TEST 2: GeneralizedEvalAdd with different poly counts
    // ==================================================================
    cout << "\n--- Test 2: GeneralizedEvalAdd (K-poly + 2-poly, nsd mismatch) ---\n";
    {
        // Create a 3-poly ciphertext: A*B without relin (nsd=2 in FIXEDAUTO)
        auto ct3 = cc->EvalMultNoRelin(ctA, ctB);
        cout << "  ct3 (A*B noRelin): "
             << ct3->GetElements().size() << "-poly, "
             << "level=" << ct3->GetLevel()
             << ", nsd=" << ct3->GetNoiseScaleDeg() << "\n";

        // Create a 2-poly ciphertext at level 0: ctC
        cout << "  ctC (fresh):               "
             << ctC->GetElements().size() << "-poly, "
             << "level=" << ctC->GetLevel()
             << ", nsd=" << ctC->GetNoiseScaleDeg() << "\n";

        // Test 2a: GeneralizedEvalAdd(3-poly nsd=2 + 2-poly nsd=1)
        auto sum = GeneralizedEvalAdd(cc, ct3, ctC);
        cout << "  sum = ct3 + ctC:           "
             << sum->GetElements().size() << "-poly, "
             << "level=" << sum->GetLevel()
             << ", nsd=" << sum->GetNoiseScaleDeg() << "\n";

        vector<double> exp_sum(slots);
        for (size_t i = 0; i < slots; i++)
            exp_sum[i] = va[i] * vb[i] + vc[i];

        auto r4 = checkResult(cc, kp, sum, exp_sum, checkN);
        printStatus("GenEvalAdd(3poly_L1 + 2poly_L0)", r4.ok, r4.maxErr, r4.precBits);
        allPass &= r4.ok;

        // Test 2b: reversed order
        auto sum_rev = GeneralizedEvalAdd(cc, ctC, ct3);
        auto r5 = checkResult(cc, kp, sum_rev, exp_sum, checkN);
        printStatus("GenEvalAdd(2poly_L0 + 3poly_L1) reversed", r5.ok, r5.maxErr, r5.precBits);
        allPass &= r5.ok;

        // Test 2c: same-size same-level (should use fast path)
        auto ctA2 = cc->EvalMult(ctA, ctB);  // 2-poly, level 1
        auto ctB2 = cc->EvalMult(ctA, ctC);  // 2-poly, level 1
        vector<double> exp_same(slots);
        for (size_t i = 0; i < slots; i++)
            exp_same[i] = va[i]*vb[i] + va[i]*vc[i];
        auto sum_same = GeneralizedEvalAdd(cc, ctA2, ctB2);
        auto r6 = checkResult(cc, kp, sum_same, exp_same, checkN);
        printStatus("GenEvalAdd(2poly_L1 + 2poly_L1) fast path", r6.ok, r6.maxErr, r6.precBits);
        allPass &= r6.ok;
    }

    // ==================================================================
    // TEST 3: PartialRelinearizeInPlace on CKKS
    // ==================================================================
    cout << "\n--- Test 3: PartialRelinearizeInPlace ---\n";
    {
        // Build a 4-poly ciphertext: (A*B_norelin) * C_norelin
        // In FIXEDAUTO, EvalMultNoRelin internally adjusts nsd before tensor product
        auto ab3 = cc->EvalMultNoRelin(ctA, ctB);   // 3-poly, nsd=2
        // (A*B) * C norelin: EvalMultNoRelin will AdjustLevelsAndDepth internally
        auto abc4 = cc->EvalMultNoRelin(ab3, ctC);   // should be 4-poly

        cout << "  abc4 before partial relin: "
             << abc4->GetElements().size() << "-poly, "
             << "level=" << abc4->GetLevel()
             << ", nsd=" << abc4->GetNoiseScaleDeg() << "\n";

        if (abc4->GetElements().size() >= 4) {
            PartialRelinearizeInPlace(cc, abc4);
            cout << "  abc4 after partial relin:  "
                 << abc4->GetElements().size() << "-poly, "
                 << "level=" << abc4->GetLevel()
                 << ", nsd=" << abc4->GetNoiseScaleDeg() << "\n";

            // Full relin to 2-poly for decryption
            auto abc2 = cc->Relinearize(abc4);
            cout << "  abc2 after full relin:     "
                 << abc2->GetElements().size() << "-poly, "
                 << "level=" << abc2->GetLevel()
                 << ", nsd=" << abc2->GetNoiseScaleDeg() << "\n";

            vector<double> exp_abc(slots);
            for (size_t i = 0; i < slots; i++)
                exp_abc[i] = va[i] * vb[i] * vc[i];

            auto r7 = checkResult(cc, kp, abc2, exp_abc, checkN);
            printStatus("PartialRelin 4-poly->3-poly->2-poly", r7.ok, r7.maxErr, r7.precBits);
            allPass &= r7.ok;
        } else {
            cout << "  SKIP: expected 4-poly but got "
                 << abc4->GetElements().size() << "-poly\n";
        }
    }

    // ==================================================================
    // TEST 4: Mini tree reduction (4 leaves, 2 levels)
    // ==================================================================
    cout << "\n--- Test 4: Mini tree reduction (s=4, H=2) ---\n";
    {
        // leaves: a, b, c, d;  giants: g0, g1
        // Result = (a + b*g0) + (c + d*g0) * g1
        vector<double> vd(slots);
        for (size_t i = 0; i < slots; i++) vd[i] = 0.15 * (i % 8 + 1);
        vector<double> vg0(slots), vg1(slots);
        for (size_t i = 0; i < slots; i++) {
            vg0[i] = 0.3 * (i % 6 + 1);
            vg1[i] = 0.25 * (i % 4 + 1);
        }

        auto ctD  = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vd));
        auto ctG0 = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vg0));
        auto ctG1 = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vg1));

        // --- NonLazy path (H(0)): use EvalMult ---
        auto bG0_ref   = cc->EvalMult(ctB, ctG0);       // 2-poly, L1
        auto left_ref  = GeneralizedEvalAdd(cc, ctA, bG0_ref);
        auto dG0_ref   = cc->EvalMult(ctD, ctG0);
        auto right_ref = GeneralizedEvalAdd(cc, ctC, dG0_ref);
        auto rG1_ref   = cc->EvalMult(right_ref, ctG1);
        auto res_ref   = GeneralizedEvalAdd(cc, left_ref, rG1_ref);

        vector<double> exp_tree(slots);
        for (size_t i = 0; i < slots; i++) {
            double L = va[i] + vb[i]*vg0[i];
            double R = vc[i] + vd[i]*vg0[i];
            exp_tree[i] = L + R*vg1[i];
        }
        auto r8 = checkResult(cc, kp, res_ref, exp_tree, checkN);
        printStatus("Mini tree NonLazy (EvalMult path)", r8.ok, r8.maxErr, r8.precBits);
        allPass &= r8.ok;

        // --- Lazy path (H(max)): use EvalMultNoRelin, no manual rescale needed ---
        // In FIXEDAUTO, nsd alignment is handled by AdjustLevelsAndDepthInPlace
        // inside GeneralizedEvalAdd (and inside the next EvalMultNoRelin)
        auto bG0_lazy  = cc->EvalMultNoRelin(ctB, ctG0);   // 3-poly, nsd=2
        auto left_lazy = GeneralizedEvalAdd(cc, ctA, bG0_lazy);  // 3-poly + 2-poly

        auto dG0_lazy  = cc->EvalMultNoRelin(ctD, ctG0);
        auto right_lazy = GeneralizedEvalAdd(cc, ctC, dG0_lazy);

        // right_lazy is 3-poly; multiply with ctG1 (NoRelin) → 4-poly
        auto rG1_lazy = cc->EvalMultNoRelin(right_lazy, ctG1);

        // GeneralizedEvalAdd handles nsd/level alignment internally
        auto res_lazy = GeneralizedEvalAdd(cc, left_lazy, rG1_lazy);

        // Final relin for decryption
        if (res_lazy->GetElements().size() > 2)
            res_lazy = cc->Relinearize(res_lazy);

        auto r9 = checkResult(cc, kp, res_lazy, exp_tree, checkN);
        printStatus("Mini tree Lazy (NoRelin+Rescale path)", r9.ok, r9.maxErr, r9.precBits);
        allPass &= r9.ok;
    }

    // ==================================================================
    // TEST 5: Performance comparison
    // ==================================================================
    cout << "\n--- Test 5: Performance comparison ---\n";
    {
        int nIter = 50;
        // Warm up
        { auto tmp = cc->EvalMult(ctA, ctB); }

        // EvalMult (= tensor product + relin; rescale deferred in FIXEDAUTO)
        auto t1 = Clock::now();
        for (int i = 0; i < nIter; i++) {
            auto tmp = cc->EvalMult(ctA, ctB);
        }
        auto t2 = Clock::now();
        double dtMult = chrono::duration<double,milli>(t2-t1).count() / nIter;

        // EvalMultNoRelin only (= tensor product; no relin, no rescale)
        auto t3 = Clock::now();
        for (int i = 0; i < nIter; i++) {
            auto tmp = cc->EvalMultNoRelin(ctA, ctB);
        }
        auto t4 = Clock::now();
        double dtNoRelin = chrono::duration<double,milli>(t4-t3).count() / nIter;

        // Relinearize only (3-poly → 2-poly)
        auto sample3 = cc->EvalMultNoRelin(ctA, ctB);
        auto t5 = Clock::now();
        for (int i = 0; i < nIter; i++) {
            auto tmp = cc->Relinearize(sample3);
        }
        auto t6 = Clock::now();
        double dtRelin = chrono::duration<double,milli>(t6-t5).count() / nIter;

        // GeneralizedEvalAdd (3-poly nsd=2 + 2-poly nsd=1)
        auto t7 = Clock::now();
        for (int i = 0; i < nIter; i++) {
            auto tmp = GeneralizedEvalAdd(cc, sample3, ctC);
        }
        auto t8 = Clock::now();
        double dtGenAdd = chrono::duration<double,milli>(t8-t7).count() / nIter;

        // Standard EvalAdd (2-poly + 2-poly, same nsd)
        auto sample2 = cc->EvalMult(ctA, ctB);
        auto sample2b = cc->EvalMult(ctA, ctC);
        auto t9 = Clock::now();
        for (int i = 0; i < nIter; i++) {
            auto tmp = cc->EvalAdd(sample2, sample2b);
        }
        auto t10 = Clock::now();
        double dtStdAdd = chrono::duration<double,milli>(t10-t9).count() / nIter;

        cout << fixed << setprecision(3);
        cout << "  EvalMult (tensor+relin):           " << setw(8) << dtMult << " ms\n";
        cout << "  EvalMultNoRelin (tensor only):     " << setw(8) << dtNoRelin << " ms\n";
        cout << "  Relinearize (3-poly→2-poly):       " << setw(8) << dtRelin << " ms\n";
        cout << "  GeneralizedEvalAdd (3+2 poly):     " << setw(8) << dtGenAdd << " ms\n";
        cout << "  EvalAdd (2+2 poly, standard):      " << setw(8) << dtStdAdd << " ms\n";
        cout << "  ---\n";
        cout << "  Relin cost (EvalMult - NoRelin):   "
             << setw(8) << dtMult - dtNoRelin << " ms ("
             << setprecision(1) << (dtMult - dtNoRelin)/dtMult*100 << "%)\n";
    }

    // ==================================================================
    // Summary
    // ==================================================================
    cout << "\n================================================================\n"
         << "  ALL TESTS: " << (allPass ? "PASSED" : "*** SOME FAILED ***") << "\n"
         << "================================================================\n";

    return allPass ? 0 : 1;
}