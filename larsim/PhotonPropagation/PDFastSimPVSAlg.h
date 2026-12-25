////////////////////////////////////////////////////////////////////////
// File:        PDFastSimPVSAlg.h
// Description:
// Fast simulation of the optical detector response to scintillation photons, using the
// visibility of each optical channel from the point where the photons are produced.
// Extracted from PDFastSimPVS_module.cc, which reads the configuration and the energy
// deposits, and provides the visibilities and the random sources.
////////////////////////////////////////////////////////////////////////
#ifndef LARSIM_PHOTONPROPAGATION_PDFASTSIMPVSALG_H
#define LARSIM_PHOTONPROPAGATION_PDFASTSIMPVSALG_H

// LArSoft libraries
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardataobj/Simulation/OpDetBacktrackerRecord.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "lardataobj/Simulation/SimPhotons.h"
#include "larsim/PhotonPropagation/PhotonVisibilityTypes.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace phot {

  class ScintTime;

  /// Settings of the simulation. There are no defaults here: they are in the module.
  struct PDFastSimPVSConfig {
    bool doFastComponent;
    bool doSlowComponent;
    bool includePropTime;
    bool useLitePhotons; ///< fill `sim::SimPhotonsLite` and backtracker records
    bool storeReflected; ///< simulate reflected light too
    std::size_t nOpChannels;
  };

  /// Simulated photons. Only the collections of the selected photon type are filled.
  /// Photon collections have one entry per channel; backtracker records are in the order in
  /// which the channels first detect light.
  struct PDFastSimPVSResult {
    // SimPhotonsLite
    std::vector<sim::SimPhotonsLite> photonsLite;
    std::vector<sim::OpDetBacktrackerRecord> backtrackerRecords;
    std::vector<sim::SimPhotonsLite> photonsLiteReflected;
    std::vector<sim::OpDetBacktrackerRecord> backtrackerRecordsReflected;
    // SimPhotons
    std::vector<sim::SimPhotons> photons;
    std::vector<sim::SimPhotons> photonsReflected;
  };

  /// Returns the visibility of a point from all channels, for direct or reflected light.
  /// The result is a view of data owned by the source. A source may use the same memory for
  /// each call (`phot::PhotonVisibilityService` does when it interpolates).
  using VisibilityLookup = std::function<MappedCounts_t(geo::Point_t const& point, bool reflected)>;

  /// Returns a random number from a Poisson distribution with the specified mean.
  using PoissonSampler = std::function<long(double mean)>;

  /// Sets each element of `arrivalTimes` to a propagation time from `x0` to `opChannel` [ns].
  using PropagationTimeSampler = std::function<void(std::vector<double>& arrivalTimes,
                                                    geo::Point_t const& x0,
                                                    std::size_t opChannel,
                                                    bool reflected)>;

  /**
   * @brief Simulates the photons detected on each channel from all energy deposits.
   * @param cfg settings
   * @param edeps energy deposits, with their number of scintillation photons
   * @param getAllVisibilities source of the visibilities
   * @param firePoisson source of the number of detected photons
   * @param scintTime source of the scintillation times
   * @param propagationTime source of the propagation times;
   *                        not used (may be empty) unless `cfg.includePropTime` is set
   *
   * The random sources keep state between calls. The order and the number of the calls to
   * them are part of the result.
   */
  PDFastSimPVSResult SimulatePhotonsPVS(
    PDFastSimPVSConfig const& cfg,
    std::vector<sim::SimEnergyDeposit> const& edeps,
    VisibilityLookup const& getAllVisibilities,
    PoissonSampler const& firePoisson,              // PHLEX-TRANSITIONAL: random engine
    ScintTime& scintTime,                           // PHLEX-TRANSITIONAL: random engine, art tool
    PropagationTimeSampler const& propagationTime); // PHLEX-TRANSITIONAL: random engine

  /// Adds `btr` to the record of the same channel in `opbtr`, or appends it if there is none.
  /// `ChannelMap` holds the index in `opbtr` of the record of each channel (-1: no record).
  void AddOpDetBTR(std::vector<sim::OpDetBacktrackerRecord>& opbtr,
                   std::vector<int>& ChannelMap,
                   const sim::OpDetBacktrackerRecord& btr);

} // namespace phot

#endif // LARSIM_PHOTONPROPAGATION_PDFASTSIMPVSALG_H
