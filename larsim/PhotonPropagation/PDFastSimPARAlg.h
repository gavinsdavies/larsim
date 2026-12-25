////////////////////////////////////////////////////////////////////////
// File:        PDFastSimPARAlg.h
// Description:
// Fast simulation of the photons detected by each optical detector from a
// collection of sim::SimEnergyDeposit, given a model of the visibility of the
// detectors and of the photon arrival times.
//
// This is the algorithm of the PDFastSimPAR module, without art: the module
// reads the configuration, builds the models and stores the results.
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_PHOTONPROPAGATION_PDFASTSIMPARALG_H
#define LARSIM_PHOTONPROPAGATION_PDFASTSIMPARALG_H

// LArSoft libraries
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardataobj/Simulation/OpDetBacktrackerRecord.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "lardataobj/Simulation/SimPhotons.h"

#include <cstddef>
#include <functional>
#include <map>
#include <vector>

namespace CLHEP {
  class RandPoissonQ;
}

namespace phot {
  class OpticalPath;
  class ScintTime;

  // Configuration read by the algorithm. There are no defaults here: they are in
  // the FHiCL description of the module.
  struct PDFastSimPARConfig {
    bool doFastComponent;
    bool doSlowComponent;
    bool doReflectedLight;
    bool includeAnodeReflections;
    bool includePropTime;
    bool useLitePhotons;
    bool opaqueCathode;
    bool onlyActiveVolume;
    std::vector<int> restrictedTPCs; // empty: simulate in all TPCs
  };

  // What the algorithm asks of the detector geometry and of the visibility model.
  struct PDFastSimPARModels {
    // whether a point is in the active volume; used only with onlyActiveVolume
    std::function<bool(geo::Point_t const& scintPoint)> isInActiveVolume;

    // number of the TPC that contains a point
    std::function<int(geo::Point_t const& scintPoint)> tpcNumber;

    // visibility of each optical detector for direct light
    std::function<void(std::vector<double>& visibilities, geo::Point_t const& scintPoint)>
      directVisibilities;

    // visibility of each optical detector for light reflected by the anode
    // (anodeMode, used only with includeAnodeReflections) or by the cathode
    // (used only with doReflectedLight)
    std::function<
      void(std::vector<double>& visibilities, geo::Point_t const& scintPoint, bool anodeMode)>
      reflectedVisibilities;
  };

  // Fills arrivalTimes (already sized, one entry per photon) with propagation times.
  // May draw random numbers.
  using PropagationTimeFunction = std::function<void(std::vector<double>& arrivalTimes,
                                                     geo::Point_t const& scintPoint,
                                                     std::size_t opChannel,
                                                     bool reflected)>;

  struct PDFastSimPARResult {
    // With useLitePhotons: one entry per optical detector in the photon collections,
    // one entry per optical detector with photons in the backtracker records.
    std::vector<sim::SimPhotonsLite> photonsLite;
    std::vector<sim::OpDetBacktrackerRecord> backtrackerRecords;
    std::vector<sim::SimPhotonsLite> photonsLiteReflected;
    std::vector<sim::OpDetBacktrackerRecord> backtrackerRecordsReflected;

    // Without useLitePhotons: one entry per optical detector.
    std::vector<sim::SimPhotons> photons;
    std::vector<sim::SimPhotons> photonsReflected;

    // Counts for the summary message.
    int numPoints{0};
    int numFastPhotons{0};
    int numSlowPhotons{0};
    int numDetectedFastPhotons{0};
    int numDetectedSlowPhotons{0};

    // Deposits skipped because of restrictedTPCs: TPC number -> deposits.
    std::map<int, std::size_t> skippedDeposits;
  };

  // Draws the number of photons detected by each optical detector, given its
  // visibility and the number of photons emitted. DetectedNumPhotons must have at
  // least as many entries as OpDetVisibilities. One draw for each visibility, in order
  // (a zero mean takes no number from the engine).
  // PHLEX-TRANSITIONAL: random engine (inside randPoissPhot)
  void detectedNumPhotons(std::vector<int>& DetectedNumPhotons,
                          const std::vector<double>& OpDetVisibilities,
                          const int NumPhotons,
                          CLHEP::RandPoissonQ& randPoissPhot);

  // Simulates the photons detected from all the energy deposits.
  //
  // opDetCenters has one entry per optical detector, in channel order, and sets the
  // number of detectors. propagationTime is called only with includePropTime.
  //
  // The arguments from opticalPath on may keep a state, so they must not be shared by
  // concurrent calls. The result depends on the order of the deposits, because all of
  // them draw from the same random engines: propagationTime and scintTime may share
  // one, and the photon arrival times of a channel are drawn before its scintillation
  // times.
  // PHLEX-TRANSITIONAL: random engines (inside propagationTime, scintTime, randPoissPhot)
  PDFastSimPARResult simulatePhotonsPAR(PDFastSimPARConfig const& cfg,
                                        std::vector<sim::SimEnergyDeposit> const& edeps,
                                        std::vector<geo::Point_t> const& opDetCenters,
                                        PDFastSimPARModels const& models,
                                        OpticalPath& opticalPath,
                                        PropagationTimeFunction const& propagationTime,
                                        ScintTime& scintTime,
                                        CLHEP::RandPoissonQ& randPoissPhot);

} // namespace phot

#endif
