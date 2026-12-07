#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_abacus_nonlocal.h"

#include "source_cell/atom_spec.h"
#include "source_cell/unitcell.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fd_projector_sampler.h"

#include <stdexcept>
#include <vector>

namespace
{

// Rydberg -> Hartree.  The FD path runs with kinetic_prefactor = 1.0 and dion
// in Ry; the FE assembly is in Hartree, so only the D matrix is halved.
constexpr double kRyToHa = 0.5;

void validate_unitcell(const UnitCell& ucell)
{
    if (ucell.ntype < 0)
    {
        throw std::invalid_argument("FE nonlocal: negative ntype.");
    }
    if (ucell.lat0 <= 0.0)
    {
        throw std::invalid_argument("FE nonlocal: requires a positive lat0.");
    }
    if (ucell.ntype > 0 && ucell.atoms == nullptr)
    {
        throw std::invalid_argument("FE nonlocal: null atom list.");
    }
}

void validate_atom_pseudo(const Atom& atom)
{
    if (atom.na < 0)
    {
        throw std::invalid_argument("FE nonlocal: negative atom count.");
    }
    if (static_cast<int>(atom.tau.size()) < atom.na)
    {
        throw std::invalid_argument("FE nonlocal: atom position count mismatch.");
    }
    if (atom.ncpp.nbeta == 0)
    {
        return;
    }
    if (atom.ncpp.tvanp)
    {
        throw std::invalid_argument("FE nonlocal: ultrasoft projectors are not supported.");
    }
    if (atom.ncpp.has_so)
    {
        throw std::invalid_argument("FE nonlocal: spin-orbit projectors are not supported.");
    }
    if (atom.ncpp.mesh <= 1 || static_cast<int>(atom.ncpp.r.size()) != atom.ncpp.mesh)
    {
        throw std::invalid_argument("FE nonlocal: projector radial mesh size mismatch.");
    }
}

} // namespace

namespace ModuleRI
{
namespace fe
{

std::vector<SternheimerFENonlocalAtom>
make_sternheimer_fe_nonlocal_atoms_from_unitcell(const UnitCell& ucell)
{
    validate_unitcell(ucell);

    std::vector<SternheimerFENonlocalAtom> atoms;
    for (int it = 0; it != ucell.ntype; ++it)
    {
        const Atom& atom = ucell.atoms[it];
        validate_atom_pseudo(atom);
        if (atom.ncpp.nbeta == 0)
        {
            continue;
        }

        const SternheimerFDRadialProjectorSet radial_set
            = make_sternheimer_fd_radial_projector_set_from_abacus_matrices(atom.ncpp.r,
                                                                            atom.ncpp.betar,
                                                                            atom.ncpp.lll,
                                                                            atom.ncpp.dion);
        for (int ia = 0; ia != atom.na; ++ia)
        {
            SternheimerFENonlocalAtom entry;
            entry.set.radial_grid = radial_set.radial_grid;
            entry.set.beta_radials = radial_set.beta_radials;
            entry.set.angular_momenta = radial_set.angular_momenta;
            const int nproj = static_cast<int>(radial_set.beta_radials.size());
            entry.d_matrix.assign(static_cast<std::size_t>(nproj), std::vector<double>(static_cast<std::size_t>(nproj), 0.0));
            for (int ip = 0; ip != nproj; ++ip)
            {
                for (int jp = 0; jp != nproj; ++jp)
                {
                    // d_radial is complex<double> only because the FD type
                    // reuses one container for SOC; it is fed from ABACUS's
                    // real dion matrix and validate_atom_pseudo already rejected
                    // has_so, so .real() states that fact rather than dropping
                    // data.
                    entry.d_matrix[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)]
                        = kRyToHa * radial_set.d_radial[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].real();
                }
            }
            entry.center[0] = atom.tau[ia].x * ucell.lat0;
            entry.center[1] = atom.tau[ia].y * ucell.lat0;
            entry.center[2] = atom.tau[ia].z * ucell.lat0;
            atoms.push_back(std::move(entry));
        }
    }
    return atoms;
}

} // namespace fe
} // namespace ModuleRI
