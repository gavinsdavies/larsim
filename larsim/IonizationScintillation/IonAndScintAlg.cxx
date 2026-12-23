////////////////////////////////////////////////////////////////////////
// File:        IonAndScintAlg.cxx
// Description: Framework-free part of the IonAndScint module, see IonAndScintAlg.h
////////////////////////////////////////////////////////////////////////

#include "larsim/IonizationScintillation/IonAndScintAlg.h"

#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "larevt/SpaceCharge/SpaceCharge.h"
#include "larsim/IonizationScintillation/IGapChargeTransport.hh"
#include "larsim/IonizationScintillation/ISCalc.h"
#include "larsim/IonizationScintillation/ISCalcCorrelated.h"

#include <cmath>

namespace larg4 {

  //......................................................................
  IonAndScintDeposits makeIonAndScintDeposits(IonAndScintConfig const& cfg,
                                              std::vector<sim::SimEnergyDeposit> const& edeps,
                                              std::string const& volumeName,
                                              detinfo::DetectorPropertiesData const& detProp,
                                              spacecharge::SpaceCharge const& sce,
                                              gap::IGapChargeTransport const* gapTool,
                                              ISCalc* isCalc)
  {
    IonAndScintDeposits result;
    auto& simedep = result.deposits;
    auto& simedep1 = result.priorSCE; // for prior-SCE depos

    for (sim::SimEnergyDeposit const& edepi : edeps) {
      bool isGap = gapTool && volumeName == gapTool->Volume();

      ISCalcCorrelated* fISAlg_gap = nullptr;

      if (isGap) {
        // PHLEX-TRANSITIONAL: the gap settings are mutable state of the shared calculator
        fISAlg_gap = dynamic_cast<ISCalcCorrelated*>(isCalc);
        if (fISAlg_gap) fISAlg_gap->SetGapAware(true);
        if (fISAlg_gap) fISAlg_gap->SetMaxGap(gapTool->MaxGap());
      }

      auto const isCalcData = isCalc->CalcIonAndScint(detProp, edepi);

      if (fISAlg_gap) fISAlg_gap->SetGapAware(false);
      int ph_num = round(isCalcData.numPhotons);
      int ion_num = round(isCalcData.numElectrons);
      float scintyield = isCalcData.scintillationYieldRatio;
      float edep_tmp = edepi.Energy();
      geo::Point_t startPos_tmp = edepi.Start();
      geo::Point_t endPos_tmp = edepi.End();
      double startTime_tmp = edepi.StartT();
      double endTime_tmp = edepi.EndT();
      int trackID_tmp = edepi.TrackID();
      int pdgCode_tmp = edepi.PdgCode();
      int origTrackID_tmp = edepi.OrigTrackID();
      if (sce.EnableSimSpatialSCE()) {
        auto posOffsetsStart = sce.GetPosOffsets({edepi.StartX(), edepi.StartY(), edepi.StartZ()});
        auto posOffsetsEnd = sce.GetPosOffsets({edepi.EndX(), edepi.EndY(), edepi.EndZ()});
        startPos_tmp =
          geo::Point_t{(float)(edepi.StartX() - posOffsetsStart.X()), // x should be subtracted
                       (float)(edepi.StartY() + posOffsetsStart.Y()),
                       (float)(edepi.StartZ() + posOffsetsStart.Z())};
        endPos_tmp =
          geo::Point_t{(float)(edepi.EndX() - posOffsetsEnd.X()), // x should be subtracted
                       (float)(edepi.EndY() + posOffsetsEnd.Y()),
                       (float)(edepi.EndZ() + posOffsetsEnd.Z())};
      }

      //----------gap charge-----------------------
      if (!isGap) {
        simedep.emplace_back(ph_num,
                             ion_num,
                             scintyield,
                             edep_tmp,
                             startPos_tmp,
                             endPos_tmp,
                             startTime_tmp,
                             endTime_tmp,
                             trackID_tmp,
                             pdgCode_tmp,
                             origTrackID_tmp);
      }
      else {
        // --- Move charge ---
        auto [shiftedStart, movedCharge] =
          gapTool->GetOffset(edepi.StartX(), edepi.StartY(), edepi.StartZ(), ion_num);
        if (movedCharge < 0) {
          // Not actually a gap, do nothing special
          simedep.emplace_back(ph_num,
                               ion_num,
                               scintyield,
                               edep_tmp,
                               startPos_tmp,
                               endPos_tmp,
                               startTime_tmp,
                               endTime_tmp,
                               trackID_tmp,
                               pdgCode_tmp,
                               origTrackID_tmp);
          continue;
        }
        else {
          //GAP (light only)
          simedep.emplace_back(ph_num, // all photons stay
                               0,      // NO charge
                               scintyield,
                               edep_tmp,
                               edepi.Start(), // original position
                               edepi.End(),
                               startTime_tmp,
                               endTime_tmp,
                               trackID_tmp,
                               pdgCode_tmp,
                               origTrackID_tmp);

          // ACTIVE (charge only)
          if (
            movedCharge >
            0) { //movedCharge = 0 happens when the energy deposition was in the gap but too far from the active volume to be recovered
            geo::Point_t shiftedEnd{edepi.EndX() + shiftedStart.X() - edepi.StartX(),
                                    edepi.EndY() + shiftedStart.Y() - edepi.StartY(),
                                    edepi.EndZ() + shiftedStart.Z() - edepi.StartZ()};

            simedep.emplace_back(0,           // NO photons
                                 movedCharge, // fraction of the charge
                                 scintyield,
                                 edep_tmp,
                                 shiftedStart,
                                 shiftedEnd, //new position in the active volume
                                 startTime_tmp,
                                 endTime_tmp,
                                 trackID_tmp,
                                 pdgCode_tmp,
                                 origTrackID_tmp);
          }
        }
      }

      //----------gap charge-----------------------

      if (cfg.savePriorSCE) {
        simedep1.emplace_back(ph_num,
                              ion_num,
                              scintyield,
                              edepi.Energy(),
                              edepi.Start(),
                              edepi.End(),
                              edepi.StartT(),
                              edepi.EndT(),
                              edepi.TrackID(),
                              edepi.PdgCode(),
                              edepi.OrigTrackID());
      }
    }

    return result;
  }
} // namespace larg4
