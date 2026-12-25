////////////////////////////////////////////////////////////////////////
/// \file  RadioGenAlg.h
/// \brief Generation of radiological decays, independent of the framework
///
/// The algorithm of the `evgen::RadioGen` module: see `RadioGen_module.cc` for
/// the description of the generator, its configuration and its authors.
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_EVENTGENERATOR_RADIOGENALG_H
#define LARSIM_EVENTGENERATOR_RADIOGENALG_H

// nusimdata includes
#include "nusimdata/SimulationBase/MCTruth.h"

// ROOT includes
#include "TH1D.h"

// C++ includes
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class TGeoManager;

namespace CLHEP {
  class HepRandomEngine;
}

namespace detinfo {
  class DetectorClocksData;
  class DetectorPropertiesData;
}

namespace evgen {

  /// What to generate. All the lists run in parallel: entry `i` of each of them
  /// describes the decays of one nuclide in one box-shaped volume.
  struct RadioGenCfg {
    std::vector<std::string> nuclide; ///< List of nuclides to simulate.  Example:  "39Ar".
    std::vector<std::string>
      material; ///< List of regexes of materials in which to generate the decays.  Example: "LAr"
    std::vector<double> bq;    ///< Radioactivity in Becquerels (decay per sec) per cubic cm.
    std::vector<double> t0;    ///< Beginning of time window to simulate in ns
    std::vector<double> t1;    ///< End of time window to simulate in ns
    std::vector<double> x0;    ///< Bottom corner x position (cm) in world coordinates
    std::vector<double> y0;    ///< Bottom corner y position (cm) in world coordinates
    std::vector<double> z0;    ///< Bottom corner z position (cm) in world coordinates
    std::vector<double> x1;    ///< Top corner x position (cm) in world coordinates
    std::vector<double> y1;    ///< Top corner y position (cm) in world coordinates
    std::vector<double> z1;    ///< Top corner z position (cm) in world coordinates
    bool isFirstSignalSpecial; ///< Whether the first decay of each entry happens at time 0.
  };

  /// Spectra of the decay products. All the lists run in parallel, one entry per
  /// spectrum file read; a missing spectrum is a null pointer with integral 0.
  /// The four integrals of an entry are normalized to add up to 1, unless all are 0.
  struct RadioGenSpectra {
    std::vector<std::string> spectrumname;
    std::vector<std::unique_ptr<TH1D>> alphaspectrum;
    std::vector<double> alphaintegral;
    std::vector<std::unique_ptr<TH1D>> betaspectrum;
    std::vector<double> betaintegral;
    std::vector<std::unique_ptr<TH1D>> gammaspectrum;
    std::vector<double> gammaintegral;
    std::vector<std::unique_ptr<TH1D>> neutronspectrum;
    std::vector<double> neutronintegral;
  };

  /// Adds all volumes with the specified name to the coordinates in `cfg`.
  /// Volumes must be boxes aligned to the world frame axes.
  /// @return the number of volumes added
  std::size_t addVolume(std::string const& volumeName,
                        TGeoManager const& geomanager,
                        RadioGenCfg& cfg);

  /// Returns the start and end of the readout window, in simulation time [ns].
  std::pair<double, double> defaultTimeWindow(detinfo::DetectorClocksData const& clockData,
                                              detinfo::DetectorPropertiesData const& detInfo);

  /// Reads the spectrum files of all the `nuclides` which need one.
  /// The files are looked for in `pathToFile`, relative to `FW_SEARCH_PATH`.
  RadioGenSpectra readSpectra(std::vector<std::string> const& nuclides,
                              std::string const& pathToFile);

  /// Generates the decays of entry `i` of `cfg` and adds their products to `mct`.
  /// Each product takes `trackidcounter` as track ID, and then decrements it.
  void sampleOne(RadioGenCfg const& cfg,
                 RadioGenSpectra const& spectra,
                 unsigned int i,
                 int& trackidcounter,
                 simb::MCTruth& mct,
                 TGeoManager& geomanager,
                 // PHLEX-TRANSITIONAL: random engine, seeded by the module; draw order matters
                 CLHEP::HepRandomEngine& engine);

  /// Generates the decays of all the entries of `cfg`, for one event.
  simb::MCTruth generateDecays(
    RadioGenCfg const& cfg,
    RadioGenSpectra const& spectra,
    TGeoManager& geomanager,
    // PHLEX-TRANSITIONAL: random engine, seeded by the module; draw order matters
    CLHEP::HepRandomEngine& engine);

} // namespace evgen

#endif // LARSIM_EVENTGENERATOR_RADIOGENALG_H
