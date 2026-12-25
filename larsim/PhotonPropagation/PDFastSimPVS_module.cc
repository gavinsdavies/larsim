////////////////////////////////////////////////////////////////////////
// Class:       PDFastSimPVS
// Plugin Type: producer
// File:        PDFastSimPVS_module.cc
// Description:
// - acts on sim::SimEnergyDeposit from LArG4Main,
// - simulate (fast, photon visibility service) the OpDet response to optical photons
// Input: 'sim::SimEnergyDeposit'
// Output: 'sim::OpDetBacktrackerRecord'
//Fast simulation of propagating the photons created from SimEnergyDeposits.

//This module does a fast simulation of propagating the photons created from SimEnergyDeposits,
//This simulation is done using the PhotonLibrary, which stores the visibilities of each optical channel
//with respect to each optical voxel in the TPC volume, to avoid propagating single photons using Geant4.
//At the end of this module a collection of the propagated photons either as
//'sim::OpDetBacktrackerRecord' are placed into the art event.

//The steps this module takes are:
//  - to take number of photon and the vertex information from 'sim::SimEnergyDeposits',
//  - use the PhotonLibrary (visibilities) to determine the amount of visible photons at each optical channel,
//  - visible photons: the number of photons times the visibility at the middle of the Geant4 step for a given optical channel.
//  - other photon information is got from 'sim::SimEnergyDeposits'
//  - add 'sim::OpDetBacktrackerRecord' to event
//The simulation itself is in PDFastSimPVSAlg.
// Aug. 19 by Mu Wei
// Restructured Nov. 21 by P. Green
////////////////////////////////////////////////////////////////////////

// LArSoft libraries
#include "lardata/DetectorInfoServices/LArPropertiesService.h"
#include "lardataobj/Simulation/OpDetBacktrackerRecord.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "lardataobj/Simulation/SimPhotons.h"
#include "larsim/PhotonPropagation/PDFastSimPVSAlg.h"
#include "larsim/PhotonPropagation/PhotonVisibilityService.h"
#include "larsim/PhotonPropagation/PropagationTimeModel.h"
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"
#include "larsim/Simulation/LArG4Parameters.h"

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
#include "fhiclcpp/ParameterSet.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

#include "CLHEP/Random/RandPoissonQ.h"

#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

namespace phot {
  class PDFastSimPVS : public art::EDProducer {
  public:
    explicit PDFastSimPVS(fhicl::ParameterSet const&);
    void produce(art::Event&) override;

  private:
    art::ServiceHandle<PhotonVisibilityService const> fPVS;
    const bool fGeoPropTimeOnly;
    const PDFastSimPVSConfig fCfg;
    const art::InputTag fSimTag;
    CLHEP::HepRandomEngine& fPhotonEngine;
    std::unique_ptr<CLHEP::RandPoissonQ> fRandPoissPhot;
    CLHEP::HepRandomEngine& fScintTimeEngine;
    std::unique_ptr<ScintTime> fScintTime; // Tool to retrive timing of scintillation
    std::unique_ptr<PropagationTimeModel> fPropTimeModel;
  };

  //......................................................................
  PDFastSimPVS::PDFastSimPVS(fhicl::ParameterSet const& pset)
    : art::EDProducer{pset}
    , fPVS(art::ServiceHandle<PhotonVisibilityService const>())
    , fGeoPropTimeOnly(pset.get<bool>("GeoPropTimeOnly", false))
    , fCfg{.doFastComponent = pset.get<bool>("DoFastComponent", true),
           .doSlowComponent = pset.get<bool>("DoSlowComponent", true),
           .includePropTime = pset.get<bool>("IncludePropTime", false),
           .useLitePhotons = art::ServiceHandle<sim::LArG4Parameters const>()->UseLitePhotons(),
           .storeReflected = fPVS->StoreReflected(),
           .nOpChannels = fPVS->NOpChannels()}
    , fSimTag{pset.get<art::InputTag>("SimulationLabel")}
    , fPhotonEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "photon"),
        "HepJamesRandom",
        "photon",
        pset,
        "SeedPhoton"))
    , fRandPoissPhot(std::make_unique<CLHEP::RandPoissonQ>(fPhotonEngine))
    , fScintTimeEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "scinttime"),
        "HepJamesRandom",
        "scinttime",
        pset,
        "SeedScintTime"))
    , fScintTime{art::make_tool<phot::ScintTime>(pset.get<fhicl::ParameterSet>("ScintTimeTool"))}
  {
    mf::LogInfo("PDFastSimPVS") << "Initializing PDFastSimPVS." << std::endl;
    fhicl::ParameterSet VUVTimingParams;
    fhicl::ParameterSet VISTimingParams;
    // Validate configuration options
    if (fCfg.includePropTime &&
        !pset.get_if_present<fhicl::ParameterSet>("VUVTiming", VUVTimingParams)) {
      throw art::Exception(art::errors::Configuration)
        << "Propagation time simulation requested, but VUVTiming not specified."
        << "\n";
    }
    if (fCfg.includePropTime && fCfg.storeReflected &&
        !pset.get_if_present<fhicl::ParameterSet>("VISTiming", VISTimingParams)) {
      throw art::Exception(art::errors::Configuration)
        << "Reflected light propagation time simulation requested, but VISTiming not specified."
        << "\n";
    }
    // Initialise the Scintillation Time
    fScintTime->initRand(fScintTimeEngine);

    // propagation time model
    if (fCfg.includePropTime)
      fPropTimeModel = std::make_unique<PropagationTimeModel>(VUVTimingParams,
                                                              VISTimingParams,
                                                              fScintTimeEngine,
                                                              fCfg.storeReflected,
                                                              fGeoPropTimeOnly);

    if (fCfg.useLitePhotons) {
      mf::LogInfo("PDFastSimPVS") << "Use Lite Photon." << std::endl;
      produces<std::vector<sim::SimPhotonsLite>>();
      produces<std::vector<sim::OpDetBacktrackerRecord>>();

      if (fCfg.storeReflected) {
        mf::LogInfo("PDFastSimPVS") << "Store Reflected Photons";
        produces<std::vector<sim::SimPhotonsLite>>("Reflected");
        produces<std::vector<sim::OpDetBacktrackerRecord>>("Reflected");
      }
    }
    else {
      mf::LogInfo("PDFastSimPVS") << "Use Sim Photon.";
      produces<std::vector<sim::SimPhotons>>();
      if (fCfg.storeReflected) {
        mf::LogInfo("PDFastSimPVS") << "Store Reflected Photons";
        produces<std::vector<sim::SimPhotons>>("Reflected");
      }
    }
    mf::LogInfo("PDFastSimPVS") << "PDFastSimPVS Initialization finish" << std::endl;
  }

  //......................................................................
  void PDFastSimPVS::produce(art::Event& event)
  {
    auto const edepHandle = event.getHandle<std::vector<sim::SimEnergyDeposit>>(fSimTag);
    if (!edepHandle) {
      mf::LogWarning("PDFastSimPVS") << "PDFastSimPVS Module Cannot getByLabel: " << fSimTag;
      return;
    }

    auto const getAllVisibilities = [this](geo::Point_t const& point, bool const reflected) {
      return fPVS->GetAllVisibilities(point, reflected);
    };
    auto const firePoisson = [this](double const mean) { return fRandPoissPhot->fire(mean); };
    PropagationTimeSampler propagationTime; // empty unless propagation times are included
    if (fPropTimeModel) {
      propagationTime = [this](std::vector<double>& arrivalTimes,
                               geo::Point_t const& x0,
                               std::size_t const opChannel,
                               bool const reflected) {
        fPropTimeModel->propagationTime(arrivalTimes, x0, opChannel, reflected);
      };
    }

    PDFastSimPVSResult result = SimulatePhotonsPVS(
      fCfg, *edepHandle, getAllVisibilities, firePoisson, *fScintTime, propagationTime);

    if (fCfg.useLitePhotons) {
      event.put(std::make_unique<std::vector<sim::SimPhotonsLite>>(std::move(result.photonsLite)));
      event.put(std::make_unique<std::vector<sim::OpDetBacktrackerRecord>>(
        std::move(result.backtrackerRecords)));
      if (fCfg.storeReflected) {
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
      if (fCfg.storeReflected) {
        event.put(
          std::make_unique<std::vector<sim::SimPhotons>>(std::move(result.photonsReflected)),
          "Reflected");
      }
    }
  }

} // namespace

DEFINE_ART_MODULE(phot::PDFastSimPVS)
