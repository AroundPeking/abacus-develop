#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_gw.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_abfs_perturbation.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C"
{
    void zgetrf_(const int* m, const int* n, std::complex<double>* a, const int* lda, int* ipiv, int* info);
    void zgetri_(const int* n, std::complex<double>* a, const int* lda, const int* ipiv,
                 std::complex<double>* work, const int* lwork, int* info);
    void zhegv_(const int* itype, const char* jobz, const char* uplo, const int* n,
                std::complex<double>* a, const int* lda, std::complex<double>* b, const int* ldb,
                double* w, std::complex<double>* work, const int* lwork, double* rwork, int* info);
}

using namespace ModuleRI::fe;

static std::vector<std::complex<double>> invert_dense(int n, std::vector<std::complex<double>> a)
{
    std::vector<int> ipiv(n, 0);
    int info = 0;
    zgetrf_(&n, &n, a.data(), &n, ipiv.data(), &info);
    if (info != 0) { std::fprintf(stderr, "zgetrf failed info=%d\n", info); std::exit(1); }
    std::complex<double> work_query(0.0, 0.0);
    int lwork = -1;
    zgetri_(&n, a.data(), &n, ipiv.data(), &work_query, &lwork, &info);
    lwork = std::max(1, static_cast<int>(std::ceil(work_query.real())));
    std::vector<std::complex<double>> work(lwork);
    zgetri_(&n, a.data(), &n, ipiv.data(), work.data(), &lwork, &info);
    if (info != 0) { std::fprintf(stderr, "zgetri failed info=%d\n", info); std::exit(1); }
    return a;
}

static double max_abs_diff(const std::vector<std::complex<double>>& a, const std::vector<std::complex<double>>& b)
{
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

static std::vector<std::complex<double>> matmul_ah_g_b(
    int ndof, int nL, const std::complex<double>* bL,
    const std::vector<std::complex<double>>& G,
    int nR, const std::complex<double>* bR)
{
    // out(i, j) = sum_{p,q} conj(bL(p, i)) * G(p, q) * bR(q, j), col-major
    std::vector<std::complex<double>> GB(static_cast<std::size_t>(ndof) * nR, {0.0, 0.0});
    for (int j = 0; j < nR; ++j)
        for (int q = 0; q < ndof; ++q)
            for (int p = 0; p < ndof; ++p)
                GB[p + j * ndof] += G[p + q * ndof] * bR[q + j * ndof];
    std::vector<std::complex<double>> out(static_cast<std::size_t>(nL) * nR, {0.0, 0.0});
    for (int j = 0; j < nR; ++j)
        for (int i = 0; i < nL; ++i)
            for (int p = 0; p < ndof; ++p)
                out[i + j * nL] += std::conj(bL[p + i * ndof]) * GB[p + j * ndof];
    return out;
}

int main()
{
    // FCC diamond-Si primitive cell (non-orthogonal, periodic 3D)
    const double a = 10.26;
    SternheimerFEMeshSpec spec;
    spec.a1[0] = 0.0;     spec.a1[1] = 0.5 * a; spec.a1[2] = 0.5 * a;
    spec.a2[0] = 0.5 * a; spec.a2[1] = 0.0;     spec.a2[2] = 0.5 * a;
    spec.a3[0] = 0.5 * a; spec.a3[1] = 0.5 * a; spec.a3[2] = 0.0;
    spec.n1 = spec.n2 = spec.nz = 2;
    spec.order = 2;
    spec.periodic_x = spec.periodic_y = spec.periodic_z = true;

    SternheimerFEMesh mesh(spec);
    const int ndof = mesh.ndof();
    std::printf("FCC periodic FE mesh: ndof=%d\n", ndof);

    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 4);

    // Smooth non-trivial periodic potential on an 8x8x8 grid
    SternheimerFEGridFunction vloc;
    vloc.dims[0] = vloc.dims[1] = vloc.dims[2] = 8;
    mesh.cell(vloc.cell);
    vloc.values.resize(8 * 8 * 8);
    const double pi = 3.14159265358979323846;
    for (int i2 = 0; i2 < 8; ++i2)
        for (int i1 = 0; i1 < 8; ++i1)
            for (int i0 = 0; i0 < 8; ++i0)
            {
                const double x = 2.0 * pi * i0 / 8.0;
                const double y = 2.0 * pi * i1 / 8.0;
                const double z = 2.0 * pi * i2 / 8.0;
                vloc.values[i0 + 8 * (i1 + 8 * i2)] =
                    -0.35 + 0.25 * std::cos(x) - 0.18 * std::sin(y + z) + 0.12 * std::cos(x - y);
            }

    SternheimerFEHamiltonian hamiltonian(mesh, system, &vloc, nullptr, 4);
    const double k[3] = {0.21, -0.13, 0.37};

    // Assemble exact dense H(k) and S
    std::vector<std::complex<double>> H(ndof * ndof, {0.0, 0.0});
    std::vector<std::complex<double>> S(ndof * ndof, {0.0, 0.0});
    for (int j = 0; j < ndof; ++j)
    {
        std::vector<std::complex<double>> ej(ndof, {0.0, 0.0}), hj(ndof), sj(ndof);
        ej[j] = {1.0, 0.0};
        hamiltonian.apply(k, ej, hj);
        apply_sternheimer_fe_overlap(system, ej, sj);
        for (int i = 0; i < ndof; ++i)
        {
            H[i + j * ndof] = hj[i];
            S[i + j * ndof] = sj[i];
        }
    }

    // Compute exact generalized eigenvectors of H c = eps S c to test exact-invariant control space
    std::vector<std::complex<double>> H_ev = H, S_ev = S;
    std::vector<double> evals(ndof, 0.0), rwork(3 * ndof, 0.0);
    std::complex<double> wq(0.0, 0.0);
    int itype = 1, lwork = -1, info = 0;
    char jobz = 'V', uplo = 'U';
    zhegv_(&itype, &jobz, &uplo, &ndof, H_ev.data(), &ndof, S_ev.data(), &ndof, evals.data(), &wq, &lwork, rwork.data(), &info);
    lwork = std::max(1, static_cast<int>(std::ceil(wq.real())));
    std::vector<std::complex<double>> work_ev(lwork);
    zhegv_(&itype, &jobz, &uplo, &ndof, H_ev.data(), &ndof, S_ev.data(), &ndof, evals.data(), work_ev.data(), &lwork, rwork.data(), &info);
    std::vector<std::vector<std::complex<double>>> cands(8, std::vector<std::complex<double>>(ndof));
    for (int a_idx = 0; a_idx < 8; ++a_idx)
        for (int i = 0; i < ndof; ++i)
            cands[a_idx][i] = H_ev[i + a_idx * ndof];
    const SternheimerFEGWRitzControl control = build_fe_gw_ritz_control_space(hamiltonian, k, cands);
    std::printf("Ritz control space: ncontrol=%zu, eps[0]=%.6f, eps[-1]=%.6f Ha\n",
                control.vectors.size(), control.energies_ha.front(), control.energies_ha.back());

    const double mu_ha = 0.5 * (control.energies_ha[3] + control.energies_ha[4]);
    const std::vector<double> freqs = {0.15, 0.75, 2.40};

    // Exact dense G(+-i omega)
    std::vector<std::vector<std::complex<double>>> G_exact_neg(freqs.size()), G_exact_pos(freqs.size());
    for (std::size_t m = 0; m < freqs.size(); ++m)
    {
        std::vector<std::complex<double>> Aneg(ndof * ndof), Apos(ndof * ndof);
        const std::complex<double> zneg(mu_ha, -freqs[m]);
        const std::complex<double> zpos(mu_ha, +freqs[m]);
        for (int idx = 0; idx < ndof * ndof; ++idx)
        {
            Aneg[idx] = zneg * S[idx] - H[idx];
            Apos[idx] = zpos * S[idx] - H[idx];
        }
        G_exact_neg[m] = invert_dense(ndof, Aneg);
        G_exact_pos[m] = invert_dense(ndof, Apos);
    }

    // Build 5 arbitrary test probe dual vectors bL, bR (not in span(control))
    const int nL = 5, nR = 4;
    std::vector<std::complex<double>> bL(ndof * nL), bR(ndof * nR);
    for (int j = 0; j < nL; ++j)
        for (int i = 0; i < ndof; ++i)
            bL[i + j * ndof] = {std::sin(0.17 * (i + 1) * (j + 1)), std::cos(0.29 * (i + 2) * (j + 1))};
    for (int j = 0; j < nR; ++j)
        for (int i = 0; i < ndof; ++i)
            bR[i + j * ndof] = {std::cos(0.23 * (i + 3) * (j + 1)), -std::sin(0.13 * (i + 1) * (j + 2))};

    SternheimerFESolveOptions opts;
    opts.tolerance = 1e-12;
    opts.max_iterations = 400;
    opts.jacobi_preconditioner = true;

    // TEST A: Complete basis z_s = sqrt(ndof) * e_s => exact deterministic + exact complement
    std::vector<std::complex<double>> z_complete(ndof * ndof, {0.0, 0.0});
    const double sq = std::sqrt(static_cast<double>(ndof));
    for (int i = 0; i < ndof; ++i) z_complete[i + i * ndof] = {sq, 0.0};

    const SternheimerFEGWGreenResult res_exact = solve_fe_gw_greens_function_imagfreq(
        hamiltonian, k, mu_ha, control, freqs, ndof, z_complete, opts);
    std::printf("[Test A] Complete-basis solve: converged=%d max_iter=%d max_res=%.2e\n",
                res_exact.all_converged ? 1 : 0, res_exact.max_iterations, res_exact.max_relative_residual);

    double max_err_neg = 0.0, max_err_pos = 0.0;
    for (std::size_t m = 0; m < freqs.size(); ++m)
    {
        auto ref_neg = matmul_ah_g_b(ndof, nL, bL.data(), G_exact_neg[m], nR, bR.data());
        auto ref_pos = matmul_ah_g_b(ndof, nL, bL.data(), G_exact_pos[m], nR, bR.data());
        auto got_neg = evaluate_fe_gw_greens_matrix(res_exact, static_cast<int>(m), false, nL, bL.data(), nR, bR.data());
        auto got_pos = evaluate_fe_gw_greens_matrix(res_exact, static_cast<int>(m), true,  nL, bL.data(), nR, bR.data());
        max_err_neg = std::max(max_err_neg, max_abs_diff(ref_neg, got_neg));
        max_err_pos = std::max(max_err_pos, max_abs_diff(ref_pos, got_pos));
    }
    std::printf("[Test A] max|G_fe(-iw)-G_exact| = %.3e, max|G_fe(+iw)-G_exact| = %.3e\n", max_err_neg, max_err_pos);

    // TEST B & C: Small Ns=4 random Z4 -> check exact Hermiticity and ZERO variance in control space
    auto z4 = make_fe_gw_z4_dual_samples(ndof, 4, 0, 12345ULL, 77ULL);
    const SternheimerFEGWGreenResult res_z4 = solve_fe_gw_greens_function_imagfreq(
        hamiltonian, k, mu_ha, control, freqs, 4, z4, opts);

    // Hermiticity on square probe bL == bR
    auto g_neg_sq = evaluate_fe_gw_greens_matrix(res_z4, 0, false, nL, bL.data(), nL, bL.data());
    auto g_pos_sq = evaluate_fe_gw_greens_matrix(res_z4, 0, true,  nL, bL.data(), nL, bL.data());
    double herm_err = 0.0;
    for (int i = 0; i < nL; ++i)
        for (int j = 0; j < nL; ++j)
            herm_err = std::max(herm_err, std::abs(g_pos_sq[i + j * nL] - std::conj(g_neg_sq[j + i * nL])));
    std::printf("[Test B] Exact Hermiticity |G(+iw) - G(-iw)^H| = %.3e\n", herm_err);

    // Zero-variance control variate: b_ctrl = S * F (ndof x ncontrol)
    const int nc = static_cast<int>(control.vectors.size());
    std::vector<std::complex<double>> b_ctrl(ndof * nc);
    for (int a_idx = 0; a_idx < nc; ++a_idx)
    {
        std::vector<std::complex<double>> sf(ndof);
        apply_sternheimer_fe_overlap(system, control.vectors[a_idx], sf);
        for (int i = 0; i < ndof; ++i) b_ctrl[i + a_idx * ndof] = sf[i];
    }
    auto g_ctrl_det  = evaluate_fe_gw_greens_matrix(res_z4, 0, false, nc, b_ctrl.data(), nc, b_ctrl.data(), true);
    auto g_ctrl_full = evaluate_fe_gw_greens_matrix(res_z4, 0, false, nc, b_ctrl.data(), nc, b_ctrl.data(), false);
    auto g_ctrl_ref  = matmul_ah_g_b(ndof, nc, b_ctrl.data(), G_exact_neg[0], nc, b_ctrl.data());
    std::printf("[Test C] Zero-AO-variance (Ns=4): |full-det| = %.3e, |full-exact_diag| = %.3e\n",
                max_abs_diff(g_ctrl_full, g_ctrl_det), max_abs_diff(g_ctrl_full, g_ctrl_ref));

    // TEST D: Monte Carlo 1/sqrt(Ns) convergence on complement
    auto ref_neg0 = matmul_ah_g_b(ndof, nL, bL.data(), G_exact_neg[0], nR, bR.data());
    auto det_neg0 = evaluate_fe_gw_greens_matrix(res_z4, 0, false, nL, bL.data(), nR, bR.data(), true);
    std::printf("[Test D] Det-only error = %.4e\n", max_abs_diff(det_neg0, ref_neg0));
    for (int ns : {16, 64, 256, 1024})
    {
        auto z_mc = make_fe_gw_z4_dual_samples(ndof, ns, 0, 99991ULL, 13ULL);
        const SternheimerFEGWGreenResult res_mc = solve_fe_gw_greens_function_imagfreq(
            hamiltonian, k, mu_ha, control, {freqs[0]}, ns, z_mc, opts);
        auto got_mc = evaluate_fe_gw_greens_matrix(res_mc, 0, false, nL, bL.data(), nR, bR.data(), false);
        std::printf("[Test D] Ns=%4d: max_err = %.4e\n", ns, max_abs_diff(got_mc, ref_neg0));
    }

    if (max_err_neg > 1e-10 || max_err_pos > 1e-10 || herm_err > 1e-13 || max_abs_diff(g_ctrl_full, g_ctrl_det) > 1e-10)
    {
        std::fprintf(stderr, "FAILED validation thresholds!\n");
        return 1;
    }
    // TEST E: Verify BLAS zgemm_ grid projection and complex-q raw W_q + V_grid^{-1} conjugate match
    {
        const int mch = 4;
        const int ngrid_t = 12;
        const double dv = 0.25;
        std::vector<ModuleRI::SternheimerABFBlochGridChannel> dens(static_cast<std::size_t>(mch));
        std::vector<ModuleRI::SternheimerABFBlochGridChannel> pots(static_cast<std::size_t>(mch));
        for (int a = 0; a < mch; ++a)
        {
            dens[static_cast<std::size_t>(a)].potential_r.resize(static_cast<std::size_t>(ngrid_t));
            pots[static_cast<std::size_t>(a)].potential_r.resize(static_cast<std::size_t>(ngrid_t));
            for (int ir = 0; ir < ngrid_t; ++ir)
            {
                dens[static_cast<std::size_t>(a)].potential_r[static_cast<std::size_t>(ir)]
                    = std::complex<double>(std::sin(0.3 * (a + 1) * (ir + 1)), std::cos(0.2 * (a + 2) * (ir + 1)));
                pots[static_cast<std::size_t>(a)].potential_r[static_cast<std::size_t>(ir)]
                    = std::complex<double>(std::cos(0.17 * (a + 1) * (ir + 2)), -std::sin(0.41 * (a + 1) * (ir + 1)));
            }
        }
        const std::vector<std::complex<double>> got_proj = ModuleRI::sternheimer_grid_projected_matrix(dens, pots, dv);
        double proj_err = 0.0;
        for (int r = 0; r < mch; ++r)
        {
            for (int c = 0; c < mch; ++c)
            {
                std::complex<double> ref_val(0.0, 0.0);
                for (int ir = 0; ir < ngrid_t; ++ir)
                {
                    ref_val += std::conj(dens[static_cast<std::size_t>(r)].potential_r[static_cast<std::size_t>(ir)])
                               * pots[static_cast<std::size_t>(c)].potential_r[static_cast<std::size_t>(ir)];
                }
                ref_val *= dv;
                const double diff_rc = std::abs(got_proj[static_cast<std::size_t>(r) * mch + c] - ref_val);
                proj_err = std::max(proj_err, diff_rc);
            }
        }
        std::printf("[Test E1] zgemm grid projection max_err = %.3e\n", proj_err);
        if (proj_err > 1e-13)
        {
            return 1;
        }

        // Compare raw W_q + V_grid^{-1} vs pre-inverted row-major K_q on a 4-kpt complex-q periodic mesh
        const long pid_val = static_cast<long>(getpid());
        const std::string tag = std::to_string(pid_val);
        const std::string tmp_root = "/tmp/fe_gw_test_e_" + tag;
        const std::string dir_k = tmp_root + "/wc_k";
        const std::string dir_w = tmp_root + "/wc_w";
        const std::string out_k = tmp_root + "/out_k";
        const std::string out_w = tmp_root + "/out_w";
        const std::string tf_path = tmp_root + "/tfgrid.txt";
        mkdir(tmp_root.c_str(), 0755);
        mkdir(dir_k.c_str(), 0755);
        mkdir(dir_w.c_str(), 0755);
        mkdir(out_k.c_str(), 0755);
        mkdir(out_w.c_str(), 0755);
        {
            std::ofstream tf(tf_path.c_str());
            tf << "2 -0.05\n";
            tf << "0.10 0.50\n";
            tf << "0.20 1.20\n";
            tf << "0.60 0.40\n0.30 0.70\n";
            tf << "0.50 0.20\n0.10 0.60\n";
            tf << "0.65 0.35\n0.25 0.75\n";
            tf << "0.55 0.15\n0.05 0.65\n";
        }
        // Complex Hermitian 2x2 V_grid(q) with strong complex off-diagonal for q=(0.25,0,0) and (0.75,0,0)
        std::vector<std::vector<std::complex<double>>> v_mats(4, std::vector<std::complex<double>>(4));
        std::vector<std::vector<std::complex<double>>> w_mats(4, std::vector<std::complex<double>>(4));
        std::vector<std::vector<std::complex<double>>> k_mats(4, std::vector<std::complex<double>>(4));
        for (int iq = 0; iq < 4; ++iq)
        {
            const double sign_q = (iq == 1) ? 1.0 : ((iq == 3) ? -1.0 : 0.0);
            const std::complex<double> v00(4.0, 0.0);
            const std::complex<double> v11(2.5, 0.0);
            const std::complex<double> v01(0.4, 1.3 * sign_q);
            const std::complex<double> v10(0.4, -1.3 * sign_q);
            v_mats[static_cast<std::size_t>(iq)] = {v00, v01, v10, v11};
            const std::complex<double> k00(-0.18, 0.0);
            const std::complex<double> k11(-0.12, 0.0);
            const std::complex<double> k01(-0.04, 0.09 * sign_q);
            const std::complex<double> k10(-0.04, -0.09 * sign_q);
            k_mats[static_cast<std::size_t>(iq)] = {k00, k01, k10, k11};
            // W = V * K * V (Hermitian, in row-major order)
            std::vector<std::complex<double>> kv(4, std::complex<double>(0.0, 0.0));
            std::vector<std::complex<double>> vkv(4, std::complex<double>(0.0, 0.0));
            for (int r = 0; r < 2; ++r)
            {
                for (int c = 0; c < 2; ++c)
                {
                    for (int m = 0; m < 2; ++m)
                    {
                        kv[static_cast<std::size_t>(r) * 2 + c]
                            += k_mats[static_cast<std::size_t>(iq)][static_cast<std::size_t>(r) * 2 + m]
                               * v_mats[static_cast<std::size_t>(iq)][static_cast<std::size_t>(m) * 2 + c];
                    }
                }
            }
            for (int r = 0; r < 2; ++r)
            {
                for (int c = 0; c < 2; ++c)
                {
                    for (int m = 0; m < 2; ++m)
                    {
                        vkv[static_cast<std::size_t>(r) * 2 + c]
                            += v_mats[static_cast<std::size_t>(iq)][static_cast<std::size_t>(r) * 2 + m]
                               * kv[static_cast<std::size_t>(m) * 2 + c];
                    }
                }
            }
            w_mats[static_cast<std::size_t>(iq)] = vkv;
            for (int itau = 0; itau < 2; ++itau)
            {
                const std::string fk = dir_k + "/K_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                const std::string fw = dir_w + "/W_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                std::ofstream ok(fk.c_str(), std::ios::binary);
                ok.write(reinterpret_cast<const char*>(k_mats[static_cast<std::size_t>(iq)].data()), 4 * sizeof(std::complex<double>));
                std::ofstream ow(fw.c_str(), std::ios::binary);
                ow.write(reinterpret_cast<const char*>(w_mats[static_cast<std::size_t>(iq)].data()), 4 * sizeof(std::complex<double>));
            }
        }
        SternheimerFEGWPeriodicInput in_k;
        in_k.local_potential.dims[0] = 4;
        in_k.local_potential.dims[1] = 4;
        in_k.local_potential.dims[2] = 4;
        for (int d = 0; d < 3; ++d)
        {
            for (int e = 0; e < 3; ++e)
            {
                in_k.local_potential.cell[d][e] = (d == e) ? 5.0 : 0.0;
            }
        }
        in_k.local_potential.values.assign(64, -0.3);
        in_k.local_potential.z_fastest = true;
        in_k.n1 = 2;
        in_k.n2 = 2;
        in_k.nz = 2;
        in_k.order = 2;
        in_k.quadrature_points = 2;
        in_k.solver_tolerance = 1e-8;
        in_k.solver_max_iterations = 200;
        in_k.num_channels = 2;
        in_k.nsamples = 2;
        in_k.max_target_bands = 2;
        in_k.tfgrid_path = tf_path;
        in_k.target_k_indices = {0};
        in_k.kpoints_reduced = {{0.0, 0.0, 0.0}, {0.25, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.75, 0.0, 0.0}};
        in_k.kpoint_wavefunctions_provider = [](int ik, std::vector<std::vector<std::complex<double>>>& psi_k, std::vector<double>& eig_ry) {
            psi_k.assign(2, std::vector<std::complex<double>>(64));
            eig_ry = {-0.3, 0.4};
            for (int ix = 0; ix < 4; ++ix)
            {
                for (int iy = 0; iy < 4; ++iy)
                {
                    for (int iz = 0; iz < 4; ++iz)
                    {
                        const int idx = (ix * 4 + iy) * 4 + iz;
                        const double x = 0.25 * ix;
                        const double ph = 6.283185307179586 * (0.25 * ik * x);
                        const std::complex<double> bk(std::cos(ph), std::sin(ph));
                        psi_k[0][static_cast<std::size_t>(idx)] = bk * std::complex<double>(0.2 + 0.1 * std::cos(6.2831853 * x), 0.0);
                        psi_k[1][static_cast<std::size_t>(idx)] = bk * std::complex<double>(0.15 * std::sin(6.2831853 * x), 0.05 * iz);
                    }
                }
            }
        };
        in_k.qpoint_channels_provider = [](int iq, std::vector<std::vector<std::complex<double>>>& chan_r) {
            chan_r.assign(2, std::vector<std::complex<double>>(64));
            for (int ix = 0; ix < 4; ++ix)
            {
                for (int iy = 0; iy < 4; ++iy)
                {
                    for (int iz = 0; iz < 4; ++iz)
                    {
                        const int idx = (ix * 4 + iy) * 4 + iz;
                        const double ph = 6.283185307179586 * (0.25 * iq * 0.25 * ix);
                        const std::complex<double> bq(std::cos(ph), std::sin(ph));
                        chan_r[0][static_cast<std::size_t>(idx)] = bq * std::complex<double>(0.4 + 0.1 * ix, 0.0);
                        chan_r[1][static_cast<std::size_t>(idx)] = bq * std::complex<double>(0.2, 0.1 * (iy - iz));
                    }
                }
            }
        };
        in_k.wc_dir = dir_k;
        in_k.out_dir = out_k;
        run_sternheimer_fe_gw_periodic(in_k);

        SternheimerFEGWPeriodicInput in_w = in_k;
        in_w.wc_dir = dir_w;
        in_w.out_dir = out_w;
        in_w.qpoint_coulomb_matrix_provider = [&v_mats](int iq, std::vector<std::complex<double>>& vgrid_row) {
            vgrid_row = v_mats[static_cast<std::size_t>(iq)];
        };
        run_sternheimer_fe_gw_periodic(in_w);

        auto read_det_vals = [](const std::string& path) {
            std::vector<double> vals;
            std::ifstream ifs(path.c_str());
            std::string line;
            while (std::getline(ifs, line))
            {
                if (line.empty() || line[0] == '#') continue;
                int a, b, c;
                double w, re, im;
                if (std::sscanf(line.c_str(), "%d %d %d %lf %lf %lf", &a, &b, &c, &w, &re, &im) == 6)
                {
                    vals.push_back(re);
                    vals.push_back(im);
                }
            }
            return vals;
        };
        const std::vector<double> vk = read_det_vals(out_k + "/sigc_fe_gw_det.txt");
        const std::vector<double> vw = read_det_vals(out_w + "/sigc_fe_gw_det.txt");
        double gw_diff = 0.0;
        for (std::size_t i = 0; i < vk.size(); ++i)
        {
            gw_diff = std::max(gw_diff, std::abs(vk[i] - vw[i]));
        }
        std::printf("[Test E2] complex-q W_q+Vgrid^{-1} vs row-major K_q max_err = %.3e (nvals=%zu)\n", gw_diff, vk.size());
        // Cleanup scratch files cleanly without shell rm
        for (int iq = 0; iq < 4; ++iq)
        {
            for (int itau = 0; itau < 2; ++itau)
            {
                const std::string fk = dir_k + "/K_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                const std::string fw = dir_w + "/W_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                std::remove(fk.c_str());
                std::remove(fw.c_str());
            }
        }
        const std::string sk1 = out_k + "/sigc_fe_gw_det.txt";
        const std::string sk2 = out_k + "/sigc_fe_gw_comp.txt";
        const std::string sk3 = out_k + "/sigc_fe_gw_full.txt";
        const std::string sw1 = out_w + "/sigc_fe_gw_det.txt";
        const std::string sw2 = out_w + "/sigc_fe_gw_comp.txt";
        const std::string sw3 = out_w + "/sigc_fe_gw_full.txt";
        std::remove(sk1.c_str()); std::remove(sk2.c_str()); std::remove(sk3.c_str());
        std::remove(sw1.c_str()); std::remove(sw2.c_str()); std::remove(sw3.c_str());
        std::remove(tf_path.c_str());
        rmdir(dir_k.c_str()); rmdir(dir_w.c_str());
        rmdir(out_k.c_str()); rmdir(out_w.c_str());
        rmdir(tmp_root.c_str());
        if (vk.empty() || vw.size() != vk.size() || gw_diff > 1e-11)
        {
            std::fprintf(stderr, "FAILED Test E2 complex-q W_q/Vgrid^{-1} match!\n");
            return 1;
        }
    }

    std::printf("ALL FE-GW UNIT TESTS PASSED!\n");
    return 0;
}
