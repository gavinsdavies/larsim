////////////////////////////////////////////////////////////////////////
// File:        IonAndScintAlg.h
// Description: Framework-free part of the IonAndScint module. Fills the numbers
//              of photons and electrons of one collection of energy deposits,
//              applies the space charge position offsets and, for the gap
//              volume, moves the recovered charge to the active volume.
// Input:  'sim::SimEnergyDeposit' collection of one volume
// Output: updated 'sim::SimEnergyDeposit' collection(s)
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_IONIZATIONSCINTILLATION_IONANDSCINTALG_H
#define LARSIM_IONIZATIONSCINTILLATION_IONANDSCINTALG_H

#include "lardataobj/Simulation/SimEnergyDeposit.h"

#include <string>
#include <vector>

namespace detinfo {
  class DetectorPropertiesData;
}

namespace gap {
  class IGapChargeTransport;
}

namespace spacecharge {
  class SpaceCharge;
}

namespace larg4 {
  class ISCalc;

  struct IonAndScintConfig {
    bool savePriorSCE; // also fill IonAndScintDeposits::priorSCE
  };

  struct IonAndScintDeposits {
    std::vector<sim::SimEnergyDeposit> deposits;
    std::vector<sim::SimEnergyDeposit> priorSCE; // stays empty unless savePriorSCE is set
  };

  // Processes the deposits in order. `volumeName` is the volume the collection comes from (the
  // product instance name); it is compared with the volume of the gap tool.
  // `gapTool` may be null (no charge recovery).
  // `isCalc` is dereferenced once per deposit, so it may be null only if `edeps` is empty. It holds
  // the random engine and keeps state between calls: do not share it between concurrent calls.
  IonAndScintDeposits makeIonAndScintDeposits(
    IonAndScintConfig const& cfg,
    std::vector<sim::SimEnergyDeposit> const& edeps,
    std::string const& volumeName,
    detinfo::DetectorPropertiesData const& detProp,
    spacecharge::SpaceCharge const& sce,
    gap::IGapChargeTransport const* gapTool, // PHLEX-TRANSITIONAL: implemented by an art tool
    ISCalc* isCalc); // PHLEX-TRANSITIONAL: holds the random engine and service providers
}

#endif // LARSIM_IONIZATIONSCINTILLATION_IONANDSCINTALG_H
