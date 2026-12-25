////////////////////////////////////////////////////////////////////////
/// \file  RadioGen_module.cc
/// \brief Generator for radiological decays
///
/// Module designed to produce a set list of particles for MC to model radiological decays
///
/// \author  trj@fnal.gov
//           Rn222 generation feature added by gleb.sinev@duke.edu
//           (based on a generator by jason.stock@mines.sdsmt.edu)
//           JStock. Added preliminary changes to get ready for Ar42 implimentation. This includes allowing for multiple particles from the same decay.
//           Ar42 generation added by JStock (jason.stock@mines.sdsmt.edu).
//             Ar42 is designed to handle 5 separate different
//             beta decay modes, each with it's own chains of
//             possible dexcitation gammas. Because of the
//             high energies, and the relatively high rate
//             expected in the DUNE FD, these chains are
//             completely simulated instead of relying on the
//             existing machinery in this module. To make the
//             treatment of multiple decay products and
//             dexcitation chains generally available would
//             require a significant redesign of the module
//             and possibly of the .root files data structure
//             for each radiological.
//
//           Dec 01, 2017 JStock
//             Adding the ability to make 8.997 MeV Gammas for
//             Ni59 Calibration sources. This is another "hacky"
//             fix to something that really deserves a more
//             elegant and comprehensive solution.
//
//           Aug 2023 L Paulucci
//             Adding a fhicl parameter for generic path to radiogen files
////////////////////////////////////////////////////////////////////////

// C++ includes.
#include <algorithm> // std::min()
#include <cstddef>
#include <memory>
#include <string>
#include <utility> // std::pair<>
#include <vector>

// Framework includes
#include "art/Framework/Core/EDProducer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Principal/Run.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "cetlib/exempt_ptr.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/ParameterSet.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

// nurandom includes
#include "nurandom/RandomUtils/NuRandomService.h"

// nusimdata, nugen includes
#include "nugen/EventGeneratorBase/evgenbase.h"
#include "nusimdata/SimulationBase/MCTruth.h"

// lar includes
#include "larcore/CoreUtils/ServiceUtil.h"
#include "larcore/Geometry/Geometry.h"
#include "larcorealg/CoreUtils/counter.h"
#include "larcorealg/Geometry/GeometryCore.h"
#include "larcoreobj/SummaryData/RunData.h"
#include "lardata/DetectorInfoServices/DetectorClocksService.h"
#include "lardata/DetectorInfoServices/DetectorPropertiesService.h"
#include "lardataalg/DetectorInfo/DetectorClocksData.h"
#include "lardataalg/DetectorInfo/DetectorPropertiesData.h"
#include "larsim/EventGenerator/RadioGenAlg.h"

#include "range/v3/view/enumerate.hpp"

namespace simb {
  class MCTruth;
}

namespace evgen {

  /**
   * @brief Module to generate particles created by radiological decay,
   *        patterned off of `SingleGen`.
   *
   * The module generates the products of radioactive decay of some known
   * nuclides.
   * Each nuclide decay producing a single particle (with exceptions, as for
   * example argon(A=42)), whose spectrum is specified in a ROOT file to be
   * found in the `FW_SEARCH_PATH` path, and it can be a alpha, beta, gamma or
   * neutron. In case multiple decay channels are possible, each decay is
   * stochastically chosen weighting the channels according to the integral of
   * their spectrum. The normalization of the spectrum is otherwise ignored.
   *
   * Nuclides can be added by making the proper distributions available in
   * a file called after the name used for it in the `Nuclide` configuration
   * parameter (e.g `14C.root` if the nuclide key is `14C`): check the existing
   * nuclide files for examples.
   *
   * A special treatment is encoded for argon(A=42) and radon(A=222) (and,
   * "temporary", for nichel(A=59) ).
   *
   * Decays happen only in volumes specified in the configuration, and with a
   * rate also specified in the configuration. Volumes are always box-shaped,
   * and can be specified by coordinates or by name. In addition, within each
   * volume decays will be generated only in the subvolumes matching the
   * specified materials.
   *
   *
   * @note All beta decays emit positrons.
   *
   *
   * Configuration parameters
   * -------------------------
   *
   * * `X0`, `Y0`, `Z0`, `X1`, `Y1`, `Z1` (lists of real numbers, optional):
   *     if specified, they describe the box volumes where to generate decays;
   *     all lists must have the same size, and each entry `i` defines the box
   *     between coordinates `(X0[i], Y0[i], Z0[i])` and `(X1[i], Y1[i], Z1[i])`
   *     expressed in world coordinates and in centimeters;
   * * `Volumes` (list of strings, optional): if specified, each entry
   *     represents all the volumes in the geometry whose name exactly matches
   *     the entry; the volumes are added _after_ the ones explicitly listed by
   *     their coordinates (configuration parameters `X0`, `Y0`, `Z0`, `X1`,
   *     `Y1` and `Z1`); each volume name counts as one entry, even if it
   *     expands to multiple volumes;
   *     `Volumes` can be omitted if volumes are specified with the coordinate
   *     parameters;
   * * `Nuclide` (list of strings, mandatory): the list of decaying nuclides,
   *     one per volume entry; note that each of the elements in `X0` (and
   *     the other 5 coordinate parameters) and each of the elements in
   *     `Volumes` counts as one entry, even for entries of the latter which
   *     match multiple volumes (in that case, all matching volumes are
   *     assigned the same nuclide parameters);
   *     since documentation is never maintained, refer to the code for a list
   *     of the supported materials; a subset of them is:
   *     `39Ar`, `60Co`, `85Kr`, `40K`, `232Th`, `238U`, `222Rn`, `59Ni` and
   *     `42Ar`;
   * * `Material` (list of regular expressions, mandatory): for each nuclide,
   *     the name of the materials allowed to decay in this mode; this name
   *     is a regular expression (C++ default `std::regex`), which needs to
   *     match the name of the material as specified in the detector geometry
   *     (usually in GDML format); a material is mandatory for each nuclide;
   *     if no material selection is desired, the all-matching pattern `".*"`
   *     can be used;
   * * `BqPercc` (list of real numbers, mandatory): activity of the nuclides, in
   *     the same order as they are in `Nuclide` parameter; each value is
   *     specified as becquerel per cubic centimeter;
   * * `T0`, `T1` (list of real values, optional): range of time when the decay
   *     may happen, in @ref DetectorClocksSimulationTime "simulation time";
   *     each nuclide is assigned a time range; differently from the other
   *     parameters, the list of times _can_ be shorter than the number of
   *     nuclides, in which case all the nuclides with no matching time range
   *     will be assigned the last range specified; as a specially special case,
   *     if no time is specified at all, the time window is assigned as from
   *     one readout window
   *     (`detinfo::DetectorPropertiesData::ReadOutWindowSize()`) before the
   *     @ref DetectorClocksHardwareTrigger "nominal hardware trigger time"
   *     (`detinfo::DetectorClocksData::TriggerTime()`) up to a number of
   *     ticks after the trigger time equivalent to the full simulated TPC
   *     waveform (`detinfo::DetectorPropertiesData::NumberTimeSamples()`);
   *     this makes it a quite poor default, so you may want to avoid it.
   *
   */
  class RadioGen : public art::EDProducer {
  public:
    explicit RadioGen(fhicl::ParameterSet const& pset);

  private:
    // This is called for each event.
    void produce(art::Event& evt);
    void beginRun(art::Run& run);

    /// Prints the settings for the specified nuclide and volume.
    template <typename Stream>
    void dumpNuclideSettings(Stream&& out,
                             std::size_t iNucl,
                             std::string const& volumeName = {}) const;

    /// Returns the start and end of the readout window.
    std::pair<double, double> defaulttimewindow() const;

    RadioGenCfg fCfg; ///< What to generate; complete only at the end of the constructor.
    RadioGenSpectra fSpectra; ///< Spectra of the decay products, read at construction.
    CLHEP::HepRandomEngine& fEngine;
  };
}

namespace {
  /// Reads the coordinates of the boxes, and `IsFirstSignalSpecial`.
  evgen::RadioGenCfg readBoxes(fhicl::ParameterSet const& pset)
  {
    evgen::RadioGenCfg cfg{};
    cfg.x0 = pset.get<std::vector<double>>("X0", {});
    cfg.y0 = pset.get<std::vector<double>>("Y0", {});
    cfg.z0 = pset.get<std::vector<double>>("Z0", {});
    cfg.x1 = pset.get<std::vector<double>>("X1", {});
    cfg.y1 = pset.get<std::vector<double>>("Y1", {});
    cfg.z1 = pset.get<std::vector<double>>("Z1", {});
    cfg.isFirstSignalSpecial = pset.get<bool>("IsFirstSignalSpecial", false);
    return cfg;
  }
}

namespace evgen {

  //____________________________________________________________________________
  RadioGen::RadioGen(fhicl::ParameterSet const& pset)
    : EDProducer{pset}
    , fCfg(readBoxes(pset))
    // create a default random engine; obtain the random seed from NuRandomService,
    // unless overridden in configuration with key "Seed"
    , fEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(createEngine(0),
                                                                                 pset,
                                                                                 "Seed"))
  {
    produces<std::vector<simb::MCTruth>>();
    produces<sumdata::RunData, art::InRun>();

    auto const fPathToFile = pset.get<std::string>("PathToFile", "Radionuclides/");
    auto const nuclide = pset.get<std::vector<std::string>>("Nuclide");
    auto const material = pset.get<std::vector<std::string>>("Material");
    auto const Bq = pset.get<std::vector<double>>("BqPercc");
    auto t0 = pset.get<std::vector<double>>("T0", {});
    auto t1 = pset.get<std::vector<double>>("T1", {});

    if (fPathToFile.find_last_of('/') !=
        fPathToFile.length() - 1) { //Checking that last character in path is a forward slash
      throw cet::exception("RadioGen")
        << "Last entry of the path to radiological files needs to be a forward slash ('/')\n";
    }

    if (fCfg.t0.empty() || fCfg.t1.empty()) { // better be both empty...
      if (!fCfg.t0.empty() || !fCfg.t1.empty()) {
        throw art::Exception(art::errors::Configuration)
          << "RadioGen T0 and T1 need to be both non-empty, or both empty"
             " (now T0 has "
          << fCfg.t0.size() << " entries and T1 has " << fCfg.t0.size() << ")\n";
      }
      auto const [defaultT0, defaultT1] = defaulttimewindow();
      t0.push_back(defaultT0);
      t1.push_back(defaultT1);
    }

    //
    // First, the materials are assigned to the coordinates explicitly
    // configured; then, each of the remaining materials is assigned to one
    // of the named volumes.
    // TODO: reaction to mismatches is "not so great".
    //
    mf::LogInfo("RadioGen") << "Configuring activity:";
    for (std::size_t iCoord : util::counter(fCfg.x0.size())) {

      fCfg.nuclide.push_back(nuclide.at(iCoord));
      fCfg.material.push_back(material.at(iCoord));
      fCfg.bq.push_back(Bq.at(iCoord));
      // replicate the last timing if none is specified
      fCfg.t0.push_back(t0[std::min(iCoord, t0.size() - 1U)]);
      fCfg.t1.push_back(t1[std::min(iCoord, t1.size() - 1U)]);

      dumpNuclideSettings(mf::LogVerbatim("RadioGen"), iCoord);

    } // for

    std::size_t iNext = fCfg.x0.size();
    auto const volumes = pset.get<std::vector<std::string>>("Volumes", {});
    for (auto&& [iVolume, volName] : volumes | ranges::views::enumerate) {
      // this expands the coordinate vectors
      auto const& geom = *(lar::providerFrom<geo::Geometry>());
      auto const nVolumes = addVolume(volName, *(geom.ROOTGeoManager()), fCfg);
      if (nVolumes == 0) {
        throw art::Exception(art::errors::Configuration)
          << "No volume named '" << volName << "' was found!\n";
      }

      std::size_t const iVolFirst = fCfg.nuclide.size();
      for (auto iVolInstance : util::counter(nVolumes)) {
        fCfg.nuclide.push_back(nuclide.at(iNext));
        fCfg.material.push_back(material.at(iNext));
        fCfg.bq.push_back(Bq.at(iNext));
        // replicate the last timing if none is specified
        fCfg.t0.push_back(t0[std::min(iNext, t0.size() - 1U)]);
        fCfg.t1.push_back(t1[std::min(iNext, t1.size() - 1U)]);

        dumpNuclideSettings(mf::LogVerbatim("RadioGen"), iVolFirst + iVolInstance, volName);
      }
      ++iNext;
    } // for

    // check for consistency of vector sizes
    unsigned int nsize = fCfg.nuclide.size();
    if (nsize == 0) {
      throw art::Exception(art::errors::Configuration) << "No nuclide configured!\n";
    }

    if (fCfg.material.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Material vector and Nuclide vector\n";
    if (fCfg.bq.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Bq vector and Nuclide vector\n";
    if (fCfg.t0.size() != nsize)
      throw cet::exception("RadioGen") << "Different size T0 vector and Nuclide vector\n";
    if (fCfg.t1.size() != nsize)
      throw cet::exception("RadioGen") << "Different size T1 vector and Nuclide vector\n";
    if (fCfg.x0.size() != nsize)
      throw cet::exception("RadioGen") << "Different size X0 vector and Nuclide vector\n";
    if (fCfg.y0.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Y0 vector and Nuclide vector\n";
    if (fCfg.z0.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Z0 vector and Nuclide vector\n";
    if (fCfg.x1.size() != nsize)
      throw cet::exception("RadioGen") << "Different size X1 vector and Nuclide vector\n";
    if (fCfg.y1.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Y1 vector and Nuclide vector\n";
    if (fCfg.z1.size() != nsize)
      throw cet::exception("RadioGen") << "Different size Z1 vector and Nuclide vector\n";

    fSpectra = readSpectra(fCfg.nuclide, fPathToFile);
  }

  //____________________________________________________________________________
  void RadioGen::beginRun(art::Run& run)
  {
    art::ServiceHandle<geo::Geometry const> geo;
    run.put(std::make_unique<sumdata::RunData>(geo->DetectorName()), art::fullRun());
  }

  //____________________________________________________________________________
  void RadioGen::produce(art::Event& evt)
  {
    art::ServiceHandle<geo::Geometry const> geo;

    ///unique_ptr allows ownership to be transferred to the art::Event after the put statement
    std::unique_ptr<std::vector<simb::MCTruth>> truthcol(new std::vector<simb::MCTruth>);

    simb::MCTruth truth = generateDecays(fCfg, fSpectra, *(geo->ROOTGeoManager()), fEngine);

    MF_LOG_DEBUG("RadioGen") << truth;
    truthcol->push_back(truth);
    evt.put(std::move(truthcol));
  }

  //____________________________________________________________________________
  template <typename Stream>
  void RadioGen::dumpNuclideSettings(Stream&& out,
                                     std::size_t iNucl,
                                     std::string const& volumeName /* = {} */) const
  {

    out << "[#" << iNucl << "]  " << fCfg.nuclide[iNucl] << " (" << fCfg.bq[iNucl] << " Bq/cm^3)"
        << " in " << fCfg.material[iNucl] << " from " << fCfg.t0[iNucl] << " to " << fCfg.t1[iNucl]
        << " ns in ( " << fCfg.x0[iNucl] << ", " << fCfg.y0[iNucl] << ", " << fCfg.z0[iNucl]
        << ") to ( " << fCfg.x1[iNucl] << ", " << fCfg.y1[iNucl] << ", " << fCfg.z1[iNucl] << ")";
    if (!volumeName.empty()) out << " (\"" << volumeName << "\")";

  } // RadioGen::dumpNuclideSettings()

  //____________________________________________________________________________
  std::pair<double, double> RadioGen::defaulttimewindow() const
  {
    auto const clockData = art::ServiceHandle<detinfo::DetectorClocksService>()->DataForJob();
    auto const detInfo = art::ServiceHandle<detinfo::DetectorPropertiesService>()->DataForJob();
    return defaultTimeWindow(clockData, detInfo);
  } // RadioGen::defaulttimewindow()

} //end namespace evgen

DEFINE_ART_MODULE(evgen::RadioGen)
