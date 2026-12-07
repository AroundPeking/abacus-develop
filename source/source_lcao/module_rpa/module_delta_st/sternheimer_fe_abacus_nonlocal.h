#ifndef STERNHEIMER_FE_ABACUS_NONLOCAL_H
#define STERNHEIMER_FE_ABACUS_NONLOCAL_H

// Build the FE nonlocal pseudopotential from an ABACUS UnitCell.
//
// The FE response operator has to carry the same nonlocal term as the
// finite-difference reference, otherwise the two discretisation paths solve
// different Hamiltonians and no comparison between them means anything.
// The projector radials are taken from the same ABACUS matrices (betar, lll,
// dion) that the FD sampler uses, so the two backends share one provenance.
//
// Units: the FD path runs in Rydberg (kinetic_prefactor = 1.0, dion in Ry),
// while the FE assembly is in Hartree.  The radial projectors beta(r) are
// unitless once the angular part is factored out, so only the D matrix is
// halved here.  This is the one place in the FE backend where a Ry->Ha
// conversion of a pseudopotential quantity happens.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"

#include <vector>

class UnitCell;

namespace ModuleRI
{
namespace fe
{

// One SternheimerFENonlocalAtom per atom in the cell that has projectors.
// Returns an empty vector when no atom carries a nonlocal projector.
std::vector<SternheimerFENonlocalAtom>
make_sternheimer_fe_nonlocal_atoms_from_unitcell(const UnitCell& ucell);

} // namespace fe
} // namespace ModuleRI

#endif
