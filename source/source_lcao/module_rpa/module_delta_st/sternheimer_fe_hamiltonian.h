#ifndef STERNHEIMER_FE_HAMILTONIAN_H
#define STERNHEIMER_FE_HAMILTONIAN_H

// FE Hamiltonian for the Delta-Sternheimer response.
//
// The DFT side stays on ABACUS's uniform FFT grid.  Only this operator acts on
// the FE response space.  It mirrors the finite-difference Hamiltonian
// interface: the kinetic part carries the Bloch vector k, while the local and
// nonlocal potential matrices are periodic and k-independent.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"

#include <complex>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFENonlocalAtom
{
    double center[3] = {0.0, 0.0, 0.0};
    SternheimerFEProjectorSet set;
    // Radial-pair coupling D_{ip,jp}; the angular coupling is diagonal in m.
    std::vector<std::vector<double>> d_matrix;
};

class SternheimerFEHamiltonian
{
  public:
    using Complex = std::complex<double>;

    SternheimerFEHamiltonian(const SternheimerFEMesh& mesh,
                             const SternheimerFESystem& system,
                             const SternheimerFEGridFunction* local_potential,
                             const std::vector<SternheimerFENonlocalAtom>* atoms,
                             int quadrature_points = 5);

    int ndof() const { return ndof_; }
    bool has_local_potential() const { return has_local_; }
    bool has_nonlocal() const { return !nonlocal_atoms_.empty(); }

    const SternheimerFESparseMatrix& local_matrix() const { return local_; }
    const SternheimerFESystem& system() const { return system_; }
    const SternheimerFEMesh& mesh() const { return mesh_; }
    const std::vector<double>& overlap_diag() const { return overlap_diag_; }
    const std::vector<double>& kinetic_diag() const { return kinetic_diag_; }
    const std::vector<double>& local_diag() const { return local_diag_; }

    // y = V_local x.
    void apply_local(const std::vector<Complex>& x, std::vector<Complex>& y) const;
    // y += V_nonlocal x.
    void add_nonlocal(const std::vector<Complex>& x, std::vector<Complex>& y) const;
    // y = [T(k) + V_local + V_nonlocal] x.
    void apply(const double k[3], const std::vector<Complex>& x, std::vector<Complex>& y) const;
    // y = [T(k) + V_local + V_nonlocal + shift_s * S] x (matrix-free sum-factorization).
    void apply_shifted(const double k[3], Complex shift_s, const std::vector<Complex>& x,
                       std::vector<Complex>& y) const;

    // 2-level coarse p=1 correction: z += P * A_c(eff_s)^{-1} * P^T * r.
    // Complex-symmetric when k == 0; no-op if order <= 1.
    bool has_coarse_p1() const { return coarse_ndof_ > 0; }
    void add_coarse_p1_correction(Complex eff_s, const std::vector<Complex>& r,
                                  std::vector<Complex>& z, int max_coarse_iters = 40,
                                  double coarse_tol = 1e-4) const;

    // Rebuild nonlocal projector rows for a specific Cartesian Bloch vector k
    // (Bohr^-1), preserving the local potential and mesh without reassembly.
    void rebuild_nonlocal_for_k(const double k_cart[3]);

    // Sum over all degrees of freedom of every nonlocal channel projection;
    // used by the partition-of-unity validation.
    std::vector<double> nonlocal_channel_sums() const;

    struct SparseChannel
    {
        std::vector<int> indices;
        std::vector<double> values;
        std::vector<Complex> values_c; // populated when nonlocal_is_complex_ == true
    };

    struct AtomNonlocal
    {
        std::vector<SternheimerFEProjectorChannel> channels;
        std::vector<SparseChannel> rows; // per channel: B_cI
        std::vector<std::vector<double>> d_matrix; // channel x channel
    };

    struct ElementMetric
    {
        double abs_det = 0.0;
        // 0.5 * (J^{-1} J^{-T}) symmetric 3x3 tensor: [00, 01, 02, 11, 12, 22].
        double half_g[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        // J^{-1} rows: inv_j[a][d] = d(xi_a)/d(x_d).
        double inv_j[3][3] = {{0.0}};
    };

    // Read-only accessors for GPU/HIP matrix-free & nonlocal backends.
    int order() const { return order_; }
    int poly_p() const { return p_; }
    int quad_n() const { return qn_; }
    int num_elements() const { return num_elements_; }
    bool matrix_free_ready() const { return matrix_free_ready_; }
    bool nonlocal_is_complex() const { return nonlocal_is_complex_; }
    const std::vector<double>& b1d() const { return b1d_; }
    const std::vector<double>& d1d() const { return d1d_; }
    const std::vector<double>& w3d() const { return w3d_; }
    const std::vector<int>& elem_dofs() const { return elem_dofs_; }
    const std::vector<ElementMetric>& elem_metrics() const { return elem_metrics_; }
    const std::vector<double>& elem_vloc_w() const { return elem_vloc_w_; }
    const std::vector<AtomNonlocal>& nonlocal_atoms() const { return nonlocal_atoms_; }

  private:

    void apply_shifted_matrix_free(const double k[3], Complex shift_s,
                                   const std::vector<Complex>& x,
                                   std::vector<Complex>& y) const;

    const SternheimerFEMesh& mesh_;
    SternheimerFESystem system_;
    int ndof_ = 0;
    int order_ = 0;
    int p_ = 0;
    int qn_ = 0;
    int num_elements_ = 0;
    bool has_local_ = false;
    bool fused_csr_ready_ = false;
    bool matrix_free_ready_ = false;
    SternheimerFESparseMatrix local_;
    // Merged real static operator: 0.5 * kinetic + (has_local_ ? local_ : 0),
    // sharing CSR structure with system_.overlap when fused_csr_ready_ is true.
    std::vector<double> static_real_val_;
    // Matrix-free sum-factorization data (compact, L2/L3 cache resident).
    std::vector<double> b1d_;          // [qn_ * p_]: B(q, k)
    std::vector<double> d1d_;          // [qn_ * p_]: dB/dxi(q, k)
    std::vector<double> w3d_;          // [qn_^3]: w_q1 * w_q2 * w_q3
    std::vector<int> elem_dofs_;       // [num_elements_ * p_^3]
    std::vector<ElementMetric> elem_metrics_; // [num_elements_]
    std::vector<double> elem_vloc_w_;  // [num_elements_ * qn_^3]: w3d * abs_det * V_loc(x_q)
    // Coarse p=1 (trilinear) Galerkin operator for 2-level p-multigrid preconditioning.
    int coarse_ndof_ = 0;
    std::vector<int> prolong_idx_;     // [ndof_ * 8]
    std::vector<double> prolong_w_;    // [ndof_ * 8]
    std::vector<int> coarse_row_ptr_;
    std::vector<int> coarse_col_;
    std::vector<double> coarse_h0_val_; // 0.5 * K_c + V_loc_c
    std::vector<double> coarse_k_diag_; // diag(0.5 * K_c)
    std::vector<double> coarse_s_val_;  // S_c
    std::vector<double> coarse_s_diag_; // diag(S_c)
    std::vector<double> coarse_h0_diag_;
    std::vector<double> overlap_diag_;
    std::vector<double> kinetic_diag_;
    std::vector<double> local_diag_;
    std::vector<SternheimerFENonlocalAtom> source_atoms_;
    bool nonlocal_is_complex_ = false;
    std::vector<AtomNonlocal> nonlocal_atoms_;
};

} // namespace fe
} // namespace ModuleRI

#endif
