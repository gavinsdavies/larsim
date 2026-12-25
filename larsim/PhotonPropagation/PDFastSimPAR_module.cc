////////////////////////////////////////////////////////////////////////
// Class:       PDFastSimPAR
// Plugin Type: producer
// File:        PDFastSimPAR_module.cc
// Description:
// - acts on sim::SimEnergyDeposit from LArG4Main,
// - simulate (fast, photon visibility service) the OpDet response to optical
// photons Input: 'sim::SimEnergyDeposit' Output: 'sim::OpDetBacktrackerRecord'
// Fast simulation of propagating the photons created from SimEnergyDeposits.

// This module does a fast simulation of propagating the photons created from
// SimEnergyDeposits, This simulation is done using the Semi-Analytical model, which
// stores the visibilities of each optical channel with respect to each optical
// voxel in the TPC volume, to avoid propagating single photons using Geant4. At
// the end of this module a collection of the propagated photons either as
//'sim::OpDetBacktrackerRecord' are placed into the art event.

// The steps this module takes are:
//  - to take number of photon and the vertex information from
//  'sim::SimEnergyDeposits',
//  - use the Semi-Analytical model (visibilities) to determine the amount of visible
//  photons at each optical channel,
//  - visible photons: the number of photons times the visibility at the middle
//  of the Geant4 step for a given optical channel.
//  - other photon information is got from 'sim::SimEnergyDeposits'
//  - add 'sim::OpDetBacktrackerRecord' to event
// Aug. 19 by Mu Wei
// Restructured Nov. 21 by P. Green
////////////////////////////////////////////////////////////////////////

// LArSoft libraries
#include "larcore/CoreUtils/ServiceUtil.h"
#include "larcore/Geometry/Geometry.h"
#include "larcorealg/Geometry/BoxBoundedGeo.h"
#include "larcorealg/Geometry/OpDetGeo.h"
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardataobj/Simulation/OpDetBacktrackerRecord.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "lardataobj/Simulation/SimPhotons.h"
#include "larsim/IonizationScintillation/ISTPC.h"
#include "larsim/PhotonPropagation/OpticalPathTools/OpticalPath.h"
#include "larsim/PhotonPropagation/PDFastSimPARAlg.h"
#include "larsim/PhotonPropagation/PropagationTimeModel.h"
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"
#include "larsim/PhotonPropagation/SemiAnalyticalModel.h"

#include "nurandom/RandomUtils/NuRandomService.h"

// Art libraries
#include "art/Framework/Core/EDProducer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art/Utilities/make_tool.h"
#include "canvas/Utilities/Exception.h"
#include "canvas/Utilities/InputTag.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/ParameterSet.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/Comment.h"
#include "fhiclcpp/types/DelegatedParameter.h"
#include "fhiclcpp/types/Name.h"
#include "fhiclcpp/types/OptionalDelegatedParameter.h"
#include "fhiclcpp/types/Sequence.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

// Random numbers
#include "CLHEP/Random/RandPoissonQ.h"

#include "range/v3/view/enumerate.hpp"

#include <ctime>
#include <memory>
#include <utility>
#include <vector>

namespace phot {
  class PDFastSimPAR : public art::EDProducer {
  public:
    // Define the fhicl configuration
    struct Config {
      using Name = fhicl::Name;
      using Comment = fhicl::Comment;
      using DP = fhicl::DelegatedParameter;
      using ODP = fhicl::OptionalDelegatedParameter;
      const std::vector<int> default_TPCs{};
      fhicl::Atom<art::InputTag> SimulationLabel{Name("SimulationLabel"),
                                                 Comment("SimEnergyDeposit label.")};
      fhicl::Atom<bool> DoFastComponent{Name("DoFastComponent"),
                                        Comment("Simulate slow scintillation light, default true"),
                                        true};
      fhicl::Atom<bool> DoSlowComponent{Name("DoSlowComponent"),
                                        Comment("Simulate slow scintillation light")};
      fhicl::Atom<bool> DoReflectedLight{Name("DoReflectedLight"),
                                         Comment("Simulate reflected visible light")};
      fhicl::Atom<bool> IncludeAnodeReflections{
        Name("IncludeAnodeReflections"),
        Comment("Simulate anode reflections, default false"),
        false};
      fhicl::Atom<bool> IncludePropTime{Name("IncludePropTime"),
                                        Comment("Simulate light propagation time")};
      fhicl::Atom<bool> GeoPropTimeOnly{
        Name("GeoPropTimeOnly"),
        Comment("Simulate light propagation time geometric approximation, default false"),
        false};
      fhicl::Atom<bool> UseLitePhotons{
        Name("UseLitePhotons"),
        Comment("Store SimPhotonsLite/OpDetBTRs instead of SimPhotons")};
      fhicl::Atom<bool> OpaqueCathode{Name("OpaqueCathode"),
                                      Comment("Photons cannot cross the cathode")};
      fhicl::Atom<bool> OnlyActiveVolume{
        Name("OnlyActiveVolume"),
        Comment("PAR fast sim usually only for active volume, default true"),
        true};
      fhicl::Sequence<int> RestrictedTPCs{Name("RestrictedTPCs"),
                                          Comment("Simulate for EDeps only in these TPCs.\nDefault "
                                                  "is empty which means simulate in all TPCs"),
                                          default_TPCs};
      fhicl::Atom<bool> OnlyOneCryostat{Name("OnlyOneCryostat"),
                                        Comment("Set to true if light is only supported in C:1")};
      DP ScintTimeTool{Name("ScintTimeTool"),
                       Comment("Tool describing scintillation time structure")};
      DP OpticalPathTool{
        Name("OpticalPathTool"),
        Comment(
          "Tool to determine visibility of optical detectors from scintillation emission points")};
      fhicl::Atom<bool> UseXeAbsorption{
        Name("UseXeAbsorption"),
        Comment("Use Xe absorption length instead of Ar, default false"),
        false};
      ODP VUVTiming{Name("VUVTiming"), Comment("Configuration for UV timing parameterization")};
      ODP VISTiming{Name("VISTiming"),
                    Comment("Configuration for visible timing parameterization")};
      DP VUVHits{Name("VUVHits"), Comment("Configuration for UV visibility parameterization")};
      ODP VISHits{Name("VISHits"),
                  Comment("Configuration for visibile visibility parameterization")};
      fhicl::Atom<bool> Verbose{Name("Verbose"), Comment("Print verbose information"), false};
    };
    using Parameters = art::EDProducer::Table<Config>;

    explicit PDFastSimPAR(Parameters const& config);
    void produce(art::Event&) override;

  private:
    // copies what the algorithm needs from the FHiCL configuration
    static PDFastSimPARConfig makeAlgConfig(Config const& config);

    std::vector<geo::Point_t> opDetCenters() const;

    // semi-analytical model
    std::unique_ptr<SemiAnalyticalModel> fVisibilityModel;

    // propagation time model
    std::unique_ptr<PropagationTimeModel> fPropTimeModel;

    // random numbers
    CLHEP::HepRandomEngine& fPhotonEngine;
    std::unique_ptr<CLHEP::RandPoissonQ> fRandPoissPhot;
    CLHEP::HepRandomEngine& fScintTimeEngine;
    std::unique_ptr<ScintTime> fScintTime; // Tool to retrieve timinig of scintillation

    // Tool to to determine visibility of optical detectors from scintillation emission points
    std::shared_ptr<OpticalPath> fOpticalPath;

    // geometry properties
    geo::GeometryCore const& fGeom;
    larg4::ISTPC fISTPC;
    const size_t fNOpChannels;
    const std::vector<geo::BoxBoundedGeo> fActiveVolumes;
    const int fNTPC;
    double fDriftDistance;
    const std::vector<geo::Point_t> fOpDetCenter;

    // Module behavior
    const art::InputTag fSimTag;
    const PDFastSimPARConfig fAlgConfig;
    const bool fGeoPropTimeOnly;
    const bool fOnlyOneCryostat;
    const bool fUseXeAbsorption;
  };

  //......................................................................
  PDFastSimPAR::PDFastSimPAR(Parameters const& config)
    : art::EDProducer{config}
    , fPhotonEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "photon"),
        "HepJamesRandom",
        "photon",
        config.get_PSet(),
        "SeedPhoton"))
    , fRandPoissPhot(std::make_unique<CLHEP::RandPoissonQ>(fPhotonEngine))
    , fScintTimeEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "scinttime"),
        "HepJamesRandom",
        "scinttime",
        config.get_PSet(),
        "SeedScintTime"))
    , fScintTime{art::make_tool<phot::ScintTime>(config().ScintTimeTool.get<fhicl::ParameterSet>())}
    , fOpticalPath{std::shared_ptr<phot::OpticalPath>(
        art::make_tool<phot::OpticalPath>(config().OpticalPathTool.get<fhicl::ParameterSet>()))}
    , fGeom(*(lar::providerFrom<geo::Geometry>()))
    , fISTPC{fGeom}
    , fNOpChannels(fGeom.NOpDets())
    , fActiveVolumes(fISTPC.extractActiveLArVolume(fGeom))
    , fNTPC(fGeom.NTPC())
    , fOpDetCenter(opDetCenters())
    , fSimTag(config().SimulationLabel())
    , fAlgConfig(makeAlgConfig(config()))
    , fGeoPropTimeOnly(config().GeoPropTimeOnly())
    , fOnlyOneCryostat(config().OnlyOneCryostat())
    , fUseXeAbsorption(config().UseXeAbsorption())
  {
    mf::LogInfo("PDFastSimPAR") << "Initializing PDFastSimPAR." << std::endl;

    // Parameterized Simulation
    fhicl::ParameterSet VUVHitsParams = config().VUVHits.get<fhicl::ParameterSet>();
    fhicl::ParameterSet VUVTimingParams;
    fhicl::ParameterSet VISHitsParams;
    fhicl::ParameterSet VISTimingParams;

    // Validate configuration options
    if (fAlgConfig.includePropTime &&
        !config().VUVTiming.get_if_present<fhicl::ParameterSet>(VUVTimingParams)) {
      throw art::Exception(art::errors::Configuration)
        << "Propagation time simulation requested, but VUVTiming not specified."
        << "\n";
    }
    if ((fAlgConfig.doReflectedLight || fAlgConfig.includeAnodeReflections) &&
        !config().VISHits.get_if_present<fhicl::ParameterSet>(VISHitsParams)) {
      throw art::Exception(art::errors::Configuration)
        << "Reflected light or anode reflections simulation requested, but VisHits not specified."
        << "\n";
    }
    if (fAlgConfig.doReflectedLight && fAlgConfig.includePropTime &&
        !config().VISTiming.get_if_present<fhicl::ParameterSet>(VISTimingParams)) {
      throw art::Exception(art::errors::Configuration)
        << "Reflected light propagation time simulation requested, but VISTiming not specified."
        << "\n";
    }
    if (fGeom.Ncryostats() > 1U) {
      if (fOnlyOneCryostat) {
        mf::LogWarning("PDFastSimPAR")
          << std::string(80, '=') << "\nA detector with " << fGeom.Ncryostats()
          << " cryostats is configured"
          << " , and semi-analytic model is requested for scintillation photon propagation."
          << " THIS CONFIGURATION IS NOT SUPPORTED and it is open to bugs"
          << " (e.g. scintillation may be detected only in cryostat #0)."
          << "\nThis would be normally a fatal error, but it has been forcibly overridden."
          << "\n"
          << std::string(80, '=');
      }
      else {
        throw art::Exception(art::errors::Configuration)
          << "Photon propagation via semi-analytic model is not supported yet"
          << " on detectors with more than one cryostat.";
      }
    }

    mf::LogDebug("PDFastSimPAR") << "Only generating edeps in the following TPCs:";
    for (const auto& tpc : fAlgConfig.restrictedTPCs)
      mf::LogDebug("PDFastSimPAR") << tpc;

    // Initialise the Scintillation Time
    fScintTime->initRand(fScintTimeEngine);

    // photo-detector visibility model (semi-analytical model)
    fVisibilityModel = std::make_unique<SemiAnalyticalModel>(VUVHitsParams,
                                                             VISHitsParams,
                                                             fOpticalPath,
                                                             fAlgConfig.doReflectedLight,
                                                             fAlgConfig.includeAnodeReflections,
                                                             fUseXeAbsorption);

    // propagation time model
    if (fAlgConfig.includePropTime)
      fPropTimeModel = std::make_unique<PropagationTimeModel>(VUVTimingParams,
                                                              VISTimingParams,
                                                              fScintTimeEngine,
                                                              fAlgConfig.doReflectedLight,
                                                              fGeoPropTimeOnly);

    {
      mf::LogInfo("PDFastSimPAR") << "PDFastSimPAR: active volume boundaries from "
                                  << fActiveVolumes.size() << " volumes:";
      for (auto const& [iCryo, box] : ::ranges::views::enumerate(fActiveVolumes)) {
        mf::LogInfo("PDFastSimPAR")
          << "\n - C:" << iCryo << ": " << box.Min() << " -- " << box.Max() << " cm";
      }
    }

    if (fAlgConfig.useLitePhotons) {
      mf::LogInfo("PDFastSimPAR") << "Using Lite Photons";
      produces<std::vector<sim::SimPhotonsLite>>();
      produces<std::vector<sim::OpDetBacktrackerRecord>>();
      if (fAlgConfig.doReflectedLight) {
        mf::LogInfo("PDFastSimPAR") << "Storing Reflected Photons";
        produces<std::vector<sim::SimPhotonsLite>>("Reflected");
        produces<std::vector<sim::OpDetBacktrackerRecord>>("Reflected");
      }
    }
    else {
      mf::LogInfo("PDFastSimPAR") << "Using Sim Photons";
      produces<std::vector<sim::SimPhotons>>();
      if (fAlgConfig.doReflectedLight) {
        mf::LogInfo("PDFastSimPAR") << "Storing Reflected Photons";
        produces<std::vector<sim::SimPhotons>>("Reflected");
      }
    }

    // determine drift distance
    fDriftDistance = fGeom.TPC().DriftDistance();
    // for multiple TPCs, use second TPC to skip small volume at edges of detector (DUNE)
    if (fNTPC > 1 && fDriftDistance < 50)
      fDriftDistance = fGeom.TPC(geo::TPCID{0, 1}).DriftDistance();

    mf::LogInfo("PDFastSimPAR") << "PDFastSimPAR Initialization finish.\n"
                                << "Simulate using semi-analytic model for number of hits."
                                << std::endl;
  }

  //......................................................................
  PDFastSimPARConfig PDFastSimPAR::makeAlgConfig(Config const& config)
  {
    PDFastSimPARConfig cfg;
    cfg.doFastComponent = config.DoFastComponent();
    cfg.doSlowComponent = config.DoSlowComponent();
    cfg.doReflectedLight = config.DoReflectedLight();
    cfg.includeAnodeReflections = config.IncludeAnodeReflections();
    cfg.includePropTime = config.IncludePropTime();
    cfg.useLitePhotons = config.UseLitePhotons();
    cfg.opaqueCathode = config.OpaqueCathode();
    cfg.onlyActiveVolume = config.OnlyActiveVolume();
    cfg.restrictedTPCs = config.RestrictedTPCs();
    return cfg;
  }

  //......................................................................
  void PDFastSimPAR::produce(art::Event& event)
  {
    mf::LogTrace("PDFastSimPAR") << "PDFastSimPAR Module Producer"
                                 << "EventID: " << event.event();

    auto const edepHandle = event.getHandle<std::vector<sim::SimEnergyDeposit>>(fSimTag);
    if (!edepHandle) {
      mf::LogError("PDFastSimPAR") << "PDFastSimPAR Module Cannot getByLabel: " << fSimTag;
      return;
    }

    auto const& edeps = *edepHandle;

    // what the algorithm needs from the geometry and from the visibility model
    PDFastSimPARModels models;
    models.isInActiveVolume = [this](geo::Point_t const& scintPoint) {
      return fISTPC.isScintInActiveVolume(scintPoint);
    };
    models.tpcNumber = [this](geo::Point_t const& scintPoint) -> int {
      return fGeom.PositionToTPCID(scintPoint).TPC;
    };
    models.directVisibilities = [this](std::vector<double>& visibilities,
                                       geo::Point_t const& scintPoint) {
      fVisibilityModel->detectedDirectVisibilities(visibilities, scintPoint);
    };
    models.reflectedVisibilities =
      [this](std::vector<double>& visibilities, geo::Point_t const& scintPoint, bool anodeMode) {
        fVisibilityModel->detectedReflectedVisibilities(visibilities, scintPoint, anodeMode);
      };

    // fPropTimeModel exists only with IncludePropTime, and is used only then
    PropagationTimeFunction const propagationTime = [this](std::vector<double>& arrivalTimes,
                                                           geo::Point_t const& scintPoint,
                                                           size_t opChannel,
                                                           bool reflected) {
      fPropTimeModel->propagationTime(arrivalTimes, scintPoint, opChannel, reflected);
    };

    mf::LogTrace("PDFastSimPAR") << "Creating SimPhotonsLite/SimPhotons from " << edeps.size()
                                 << " energy deposits\n";

    PDFastSimPARResult result = simulatePhotonsPAR(fAlgConfig,
                                                   edeps,
                                                   fOpDetCenter,
                                                   models,
                                                   *fOpticalPath,
                                                   propagationTime,
                                                   *fScintTime,
                                                   *fRandPoissPhot);

    mf::LogTrace("PDFastSimPAR") << "Total points: " << result.numPoints
                                 << ", total fast photons: " << result.numFastPhotons
                                 << ", total slow photons: " << result.numSlowPhotons
                                 << "\ndetected fast photons: " << result.numDetectedFastPhotons
                                 << ", detected slow photons: " << result.numDetectedSlowPhotons;

    // Only the titles: the lists that should follow them have always been empty, because
    // they were printed before the records were filled.
    mf::LogDebug("PDFastSimPAR") << "Number of entries in opbtrs";
    mf::LogDebug("PDFastSimPAR") << "Number of entries in opbtrs refelected";

    for (const auto& [tpc, nskipped] : result.skippedDeposits) {
      mf::LogDebug("PDFastSimPAR") << "Skipped " << nskipped << " edeps in TPC " << tpc;
    }

    if (fAlgConfig.useLitePhotons) {
      event.put(std::make_unique<std::vector<sim::SimPhotonsLite>>(std::move(result.photonsLite)));
      event.put(std::make_unique<std::vector<sim::OpDetBacktrackerRecord>>(
        std::move(result.backtrackerRecords)));
      if (fAlgConfig.doReflectedLight) {
        event.put(std::make_unique<std::vector<sim::SimPhotonsLite>>(
                    std::move(result.photonsLiteReflected)),
                  "Reflected");
        event.put(std::make_unique<std::vector<sim::OpDetBacktrackerRecord>>(
                    std::move(result.backtrackerRecordsReflected)),
                  "Reflected");
      }
    }
    else {
      event.put(std::make_unique<std::vector<sim::SimPhotons>>(std::move(result.photons)));
      if (fAlgConfig.doReflectedLight) {
        event.put(
          std::make_unique<std::vector<sim::SimPhotons>>(std::move(result.photonsReflected)),
          "Reflected");
      }
    }
  }

  //......................................................................
  std::vector<geo::Point_t> PDFastSimPAR::opDetCenters() const
  {
    std::vector<geo::Point_t> opDetCenter;
    for (size_t const i : ::ranges::views::ints(size_t(0), fNOpChannels)) {
      geo::OpDetGeo const& opDet = fGeom.OpDetGeoFromOpDet(i);
      opDetCenter.push_back(opDet.GetCenter());
    }
    return opDetCenter;
  }
  // ---------------------------------------------------------------------------

} // namespace phot

DEFINE_ART_MODULE(phot::PDFastSimPAR)
