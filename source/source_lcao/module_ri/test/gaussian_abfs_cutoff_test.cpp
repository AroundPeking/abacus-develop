#include "../gaussian_abfs.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace
{
void require(const bool condition, const char* message)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}
}

int main()
{
    // The real-space Gaussian subtraction must stay strictly inside the support
    // of the bare auxiliary orbital, so the cutoff is angular-momentum
    // independent and equals the historical sqrt(35/lambda).  The l-aware
    // radius reaches 10.46 bohr at l = 8 for lambda = 1, which exceeds the
    // 10 bohr support of the ABFS orbitals and breaks the Ewald cancellation.
    for (const double lambda: {0.5, 1.0, 2.0})
    {
        const double expected = std::sqrt(35.0 / lambda);
        for (const int angular_momentum: {0, 1, 2, 4, 6, 8})
        {
            const double cutoff = Gaussian_Abfs::radial_cutoff(lambda, angular_momentum);
            require(std::abs(cutoff - expected) < 1.0e-12 * expected,
                    "Gaussian radial cutoff must be the angular-momentum independent sqrt(35/lambda)");
        }
    }

    // lambda = 1 is the value used by the 2D Ewald production runs; the cutoff
    // must be small enough to leave the l = 8 Gaussian inside a 10 bohr basis.
    require(Gaussian_Abfs::radial_cutoff(1.0, 8) < 10.0,
            "the l = 8 Gaussian must stay inside the 10 bohr ABFS support");

    bool rejected = false;
    try
    {
        (void)Gaussian_Abfs::radial_cutoff(0.0, 8);
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    require(rejected, "non-positive lambda must be rejected");
    return 0;
}
