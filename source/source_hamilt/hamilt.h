#ifndef MODULEHAMILT_H
#define MODULEHAMILT_H

#include <complex>
#include <vector>

#include "matrixblock.h"
#include "source_psi/psi.h"
#include "operator.h"
#include "hamilt_base.h"

namespace hamilt
{

template <typename T, typename Device = base_device::DEVICE_CPU>
class Hamilt : public HamiltBase
{
  public:
    virtual ~Hamilt(){};

    /// for target K point, update consequence of hPsi() and matrix()
    void updateHk(const int ik) override { return; }

    /// refresh status of Hamiltonian, for example, refresh H(R) and S(R) in LCAO case
    void refresh(bool yes = true) override { return; }

    /// get the class name
    std::string get_classname() const override { return classname; }

    /// get the operator chain
    void* get_ops() override { return static_cast<void*>(ops); }

    /// core function: for solving eigenvalues of Hamiltonian with iterative method
	virtual void hPsi(
			const T* psi_in, 
			T* hpsi, 
			const size_t size) const
	{
		return;
	}

    virtual void sPsi(const T* psi_in, // psi
                      T* spsi,         // spsi
                      const int nrow,  // dimension of spsi: nbands * nrow
                      const int npw,   // number of plane waves
                      const int nbands // number of bands
    ) const
    {
        syncmem_op()(spsi, psi_in, static_cast<size_t>(nbands * nrow));
    }

	/// core function: return H(k) and S(k) matrixs for direct solving eigenvalues.
	virtual void matrix(
			MatrixBlock<std::complex<double>> &hk_in, 
			MatrixBlock<std::complex<double>> &sk_in){return;}

	virtual void matrix(
			MatrixBlock<double> &hk_in, 
			MatrixBlock<double> &sk_in){return;}

    virtual std::vector<T> matrix() { return std::vector<T>(); }

    /// H(k) and S(k) for several k points in the local layout of matrix(), one block per k.
    /// False when the Hamiltonian cannot build them together (then use updateHk and matrix).
    /// With sk_same, the caller still holds the S(k) of iks this object returned before: when it
    /// is unchanged, sk is left empty and *sk_same set to true.
    virtual bool updateHks(const std::vector<int>& iks, std::vector<T>& hk, std::vector<T>& sk,
                           bool* sk_same = nullptr)
    {
        return false;
    }

    std::string classname = "none";

    /// first node operator, add operations from each operators
    Operator<T, Device>* ops = nullptr;

protected:

    Device* ctx = {};
    using syncmem_op = base_device::memory::synchronize_memory_op<T, Device, Device>;
};

} // namespace hamilt

#endif
