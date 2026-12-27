#ifndef ABACUS_K_BATCH_DDLA_H
#define ABACUS_K_BATCH_DDLA_H
#include "k_batch_panel.h"

namespace hsolver
{
bool prepare_ddla_batch(const KBatchPanel& panel);
int solve_ddla_batch(KBatchPanel& panel);
void release_ddla_batch();
}
#endif
