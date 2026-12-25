////////////////////////////////////////////////////////////////////////
/// \file  CORSIKAGen_module.cc
/// \brief Generator for cosmic-ray secondaries based on pre-generated CORSIKA shower databases.
///
/// \author  Matthew.Bass@physics.ox.ac.uk
////////////////////////////////////////////////////////////////////////

// ROOT includes
#include "TDatabasePDG.h"
#include "TString.h"
#include "TSystem.h" //need BaseName and DirName

// Framework includes
#include "art/Framework/Core/EDProducer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Run.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "fhiclcpp/ParameterSet.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

// art extensions
#include "nurandom/RandomUtils/NuRandomService.h"

// larsoft includes
#include "larcore/Geometry/Geometry.h"
#include "larcorealg/Geometry/GeometryCore.h"
#include "larcoreobj/SummaryData/RunData.h"
#include "larsim/EventGenerator/CORSIKA/CORSIKAGenAlg.h"
#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

#include "CLHEP/Random/RandFlat.h"
#include "ifdh.h" //to handle flux files
#include <sqlite3.h>

namespace evgen {

  /**
   * @brief LArSoft interface to CORSIKA event generator.
   *
   * @note A presentation on this module by the original author is archived at:
   *       https://indico.fnal.gov/event/10893/contribution/3/material/slides
   *
   * In CORSIKA jargon, a "shower" is the cascade of particles resulting from
   * a primary cosmic ray interaction.
   * This module creates a single `simb::MCTruth` object (stored as data product
   * into a `std::vector<simb::MCTruth>` with a single entry) containing all
   * the particles from cosmic ray showers crossing a _surface_ above the
   * detector.
   *
   * The generation procedure consists of selecting showers from a database of
   * *pregenerated* events, and then to adapt them to the parameters requested
   * in the module configuration. Pregenerated showers are "observed" at a
   * altitude set in CORSIKA configuration.
   *
   * Databases need to be stored as files in SQLite3 format. Multiple file
   * sources can be specified (`ShowerInputFiles` configuration parameter).
   * From each source, one database file is selected and copied locally via
   * IFDH.
   * From each source, showers are extracted proportionally to the relative flux
   * specified in the configuration (specified in `ShowerFluxConstants`,
   * see @ref CORSIKAGen_Normalization "normalization" below).
   * The actual number of showers per event and per source is extracted
   * according to a Poisson distribution around the predicted average number of
   * primary cosmic rays for that source.
   *
   *
   * Flux normalization
   * -------------------
   *
   * @anchor CORSIKAGen_Normalization
   *
   * CORSIKA generates showers from each specific cosmic ray type @f$ A @f$
   * (e.g. iron, proton, etc.) according to a power law distribution
   * @f$ \Phi_{A}(E) \propto E^{-\gamma_{A}} @f$ of the primary
   * particle energy @f$ E @f$ [GeV]. When sampling pregenerated events, we
   * bypass the normalization imposed by CORSIKA and gain complete
   * control on it.
   *
   * Within CORSIKAGen, for each source (usually each on a different primary
   * cosmic ray type, e.g. iron, proton, etc.), the average number of generated
   * showers is
   * @f$ n_{A} = \pi S T k_{A} \int E^{-\gamma_{A}} dE @f$ with @f$ S @f$ the
   * area of the surface the flux passes across, @f$ T @f$ the exposure time,
   * the integral defined over the full energy range of the pregenerated showers
   * in the source, and @f$ k_{A} @f$ a factor specified in the configuration
   * (`ShowerFluxConstants` parameters).
   * This is the flux of primary cosmic rays, not of the observed particles
   * from their showers. Note that it depends on an area and a time interval,
   * but it is uniform with respect to translations and constant in time.
   *
   * As explained @ref CORSIKAGen_Coverage "below", we consider only the
   * secondary particles that cross an "observation" surface.
   * After cosmic ray primary particles cross the flux surface (@f$ S_{\Phi} @f$
   * above), they develop into showers of particles that spread across large
   * areas. Limiting ourself to the observation of particles on a small surface
   * @f$ S_{o} @f$ has two effects. We lose the part of the showers that misses
   * that surface @f$ S_{o} @f$. Also, considering a span of time with
   * multiple showers, we miss particles from other hypothetical showers
   * whose primaries crossed outside the generation surface @f$ S_{\Phi} @f$
   * whose shower development would leak into @f$ S_{o} @f$: we did not simulate
   * those showers at all!
   * In terms of total flux of observed particles, under the assumption that the
   * flux is uniform in space, choosing @f$ S_{\Phi} @f$ the same size as
   * @f$ S_{o} @f$ makes the two effects get the same size: just as many
   * particles from primaries from @f$ S_{\Phi} @f$ leak out of @f$ S_{o} @f$,
   * as many particles from primaries from outside @f$ S_{\Phi} @f$ sneak in
   * @f$ S_{o} @f$.
   * In that case, counting _all_ the particles from the primaries crossing a
   * surface @f$ S_{\Phi} @f$ of area _S_ regardless of where they land
   * yields the right amount of cosmic ray secondary particles across an
   * observation surface @f$ S_{o} @f$ also of area _S_. Practically,
   * the particles landing outside @f$ S_{o} @f$ need to be recovered to
   * preserve the correct normalization, which is described in the
   * @ref CORSIKAGen_Coverage "next section".
   *
   *
   * Surface coverage, position and timing
   * --------------------------------------
   *
   * @anchor CORSIKAGen_Coverage
   *
   * The surface we detect the particles through (let's call it @f$ S_{d} @f$)
   * is defined by the smallest _rectangle_ including all cryostats in the
   * detector, and located at the height of the ceiling of the tallest cryostat.
   * This surface can be increased by specifying a positive value for
   * `ShowerAreaExtension` configuration parameter, in which case each side of
   * the rectangle will be extended by that amount.
   *
   * Showers are extracted one by one from the pregenerated samples and treated
   * independently.
   * Ideally, the detection surface @f$ S_{d} @f$ would be at the same exact
   * altitude as the observation surface set in CORSIKA (called @f$ S_{o} @f$
   * above). In practice, we go the other way around, with the assumption that
   * the shower observed at @f$ S_{d} @f$ would be very close to the one we
   * actually generated at @f$ S_{o} @f$, and teleport the generated particles
   * on @f$ S_{d} @f$. Since the cryostats may be just meters from the earth
   * surface @f$ S_{o} @f$ lies on, this is an acceptable approximation.
   *
   * All the particles of one shower are compelled within surface @f$ S_{d} @f$
   * as a first step. As explained when describing the
   * @anchor CORSIKAGen_Normalization "normalization", we need to keep all the
   * shower particles, one way or the other.
   * So, particles of the shower that fell out of @f$ S_{d} @f$ are repackaged
   * into other showers and translated back in. This is equivalent to assume the
   * primary cosmic rays originating such shower would happen outside
   * our generation volume (@f$ S_{\Phi} @f$), and their shower would then spill
   * into @f$ S_{d} @f$. Since these repackaged showers are in principle
   * independent and uncorrelated, they are assigned a random time different
   * than the main shower, leveraging the assumption of constantness of the
   * flux.
   *
   * As for the azimuth, this module uses an approximation by setting north
   * direction to match the _z_ axis of LArSoft geometry (typically assumed
   * to be the direction of the beam particle).
   *
   * The particles so manipulated are then back-propagated from the observation
   * surface to an absolute height defined by `ProjectToHeight` (although for
   * particular combination of position and direction, the particles might be
   * propagated back to the edge of the world, or even outside it).
   *
   * As a final filter, only the particles whose straight projections cross any
   * of the cryostats (with some buffer volume around, defined by `BufferBox`)
   * are stored, while the other ones are discarded. Note that the actual
   * interactions that particles from the generation surface undergo may deviate
   * them enough to miss the cryostats anyway, and conversely particles that
   * have been filtered out because shooting off the cryostats might have been
   * subsequently deviated to actually cross them. This effect is not corrected
   * for at this time.
   *
   * The time of the showers is uniformly distributed within the configured
   * time interval, defined by `SampleTime` starting from `TimeOffset`.
   *
   *
   * Configuration parameters
   * =========================
   *
   * * `ShowerInputFiles` (list of paths; mandatory): a list of file paths to
   *     pregenerated CORSIKA shower files. Each entry can be a single file or
   *     use wildcards (`*`) to specify a set of files to choose among.
   *     Paths and wildcards are processed by IFDH.
   * * `ShowerFluxConstants` (list of real numbers; mandatory): for each entry
   *     @f$ A @f$ in `ShowerInputFiles`, specify the normalization factor
   *     @f$ K_{A} @f$ of their distribution [@f$ m^{-2}s^{-1} @f$]
   * * `ProjectToHeight` (real, default: `0`): the generated particles will
   *     appear to come from this height [cm]
   * * `TimeOffset` (real; default: `0`): start time of the exposure window [s],
   *     relative to the
   *     @ref DetectorClocksSimulationTime "simulation time start"
   * * `SampleTime` (real; mandatory): duration of the simulated exposure to
   *     cosmic rays [s]
   * * `ShowerAreaExtension` (real; default: `0`):
   *     extend the size of the observation surface of shower particles (_S_)
   *     by this much [cm]; e.g. 1000 will extend 10 m on each side
   * * `RandomXZShift` (real; default: `0`): the original position of each
   *     shower is randomly shifted within a square with this length as side
   *     [cm]
   * * `BufferBox` (list of six lengths, all `0` by default):
   *     extension to the volume of each cryostat for the purpose of filtering
   *     out the particles which do not cross the detector; each cryostat volume
   *     is independently extended by the same amount, specified here as
   *     *shifts* to lower _x_, higher _x_, lower _y_, higher _y_, lower _z_
   *     and higher _z_, in that order [cm] (note that to extend e.g. the
   *     negative _x_ side by 5 meters the parameter value should be -500)
   * * `SeedGenerator` (integer): force random number generator for event
   *     generation to the specified value
   * * `SeedPoisson` (integer): force random number generator for number of
   *     showers to the specified value
   * * `Seed`: alias for `SeedGenerator`
   *
   *
   * Random engines
   * ---------------
   *
   * Currently two random engines are used:
   * * a generator engine (driven by `SeedGenerator`), of general use
   * * a "Poisson" engine (driven by `SeedPoisson`), only used to determine the
   *     number of showers to be selected on each event
   *
   */
  class CORSIKAGen : public art::EDProducer {
  public:
    explicit CORSIKAGen(fhicl::ParameterSet const& pset);
    virtual ~CORSIKAGen();

    void produce(art::Event& evt);
    void beginRun(art::Run& run);

  private:
    /// Everything read from the FHiCL configuration, except the seeds.
    struct ModuleConfig {
      std::vector<std::string> showerInputFiles; ///< Set of CORSIKA shower data files to use
      std::string showerCopyType; // ifdh file selection and copying (default) or direct file path
      corsika::Config alg;        ///< Configuration of the algorithm
    };

    static ModuleConfig readConfig(fhicl::ParameterSet const& p);

    void openDBs(std::string const& module_label);
    void populateNShowers();
    void populateTOffset();

    int fShowerInputs = 0;         ///< Number of shower inputs to process from
    corsika::ShowerSetup fSetup{}; ///< Filled in the constructor by the populateXxx() functions
    ifdh_ns::ifdh* fIFDH = 0;      ///< (optional) flux file handling

    ModuleConfig const fCfg; ///< fcl parameters
    sqlite3* fdb[5];         ///< Pointers to sqlite3 database object, max of 5
    CLHEP::HepRandomEngine& fGenEngine;
    CLHEP::HepRandomEngine& fPoisEngine;
  };
}

namespace {
  /// Returns the boundaries of all the cryostats, in the order of the geometry.
  std::vector<evgen::corsika::BoxLimits> cryostatLimits(geo::GeometryCore const& geom)
  {
    std::vector<evgen::corsika::BoxLimits> limits;
    for (auto const& cryostat : geom.Iterate<geo::CryostatGeo>()) {
      evgen::corsika::BoxLimits bounds = {0., 0., 0., 0., 0., 0.};
      cryostat.Boundaries(bounds.data());
      limits.push_back(bounds);
    }
    return limits;
  }
}

namespace evgen {

  CORSIKAGen::ModuleConfig CORSIKAGen::readConfig(fhicl::ParameterSet const& p)
  {
    // the order of the lookups decides which error is reported first
    ModuleConfig cfg{};
    cfg.alg.projectToHeight = p.get<double>("ProjectToHeight", 0.);
    cfg.showerInputFiles = p.get<std::vector<std::string>>("ShowerInputFiles");
    cfg.showerCopyType = p.get<std::string>("ShowerCopyType", "IFDH");
    cfg.alg.showerFluxConstants = p.get<std::vector<double>>("ShowerFluxConstants");
    cfg.alg.sampleTime = p.get<double>("SampleTime", 0.);
    cfg.alg.toffset = p.get<double>("TimeOffset", 0.);
    cfg.alg.buffBox = p.get<std::vector<double>>("BufferBox", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    cfg.alg.showerAreaExtension = p.get<double>("ShowerAreaExtension", 0.);
    cfg.alg.randomXZShift = p.get<double>("RandomXZShift", 0.);
    return cfg;
  }

  CORSIKAGen::CORSIKAGen(fhicl::ParameterSet const& p)
    : EDProducer{p}
    , fCfg(readConfig(p))
    , fGenEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "gen"),
        "HepJamesRandom",
        "gen",
        p,
        {"Seed", "SeedGenerator"}))
    , fPoisEngine(art::ServiceHandle<rndm::NuRandomService>()->registerAndSeedEngine(
        createEngine(0, "HepJamesRandom", "pois"),
        "HepJamesRandom",
        "pois",
        p,
        "SeedPoisson"))
  {
    if (fCfg.showerInputFiles.size() != fCfg.alg.showerFluxConstants.size() ||
        fCfg.showerInputFiles.size() == 0 || fCfg.alg.showerFluxConstants.size() == 0)
      throw cet::exception("CORSIKAGen")
        << "ShowerInputFiles and ShowerFluxConstants have different or invalid sizes!"
        << "\n";
    fShowerInputs = fCfg.showerInputFiles.size();

    if (fCfg.alg.sampleTime == 0.) throw cet::exception("CORSIKAGen") << "SampleTime not set!";

    if (fCfg.alg.projectToHeight == 0.)
      mf::LogInfo("CORSIKAGen") << "Using 0. for fProjectToHeight!";
    // create a default random engine; obtain the random seed from NuRandomService,
    // unless overridden in configuration with key "Seed"

    this->openDBs(p.get<std::string>("module_label"));
    this->populateNShowers();
    this->populateTOffset();

    produces<std::vector<simb::MCTruth>>();
    produces<sumdata::RunData, art::InRun>();
  }

  CORSIKAGen::~CORSIKAGen()
  {
    for (int i = 0; i < fShowerInputs; i++) {
      sqlite3_close(fdb[i]);
    }
    //cleanup temp files
    fIFDH->cleanup();
  }

  void CORSIKAGen::openDBs(std::string const& module_label)
  {
    //choose files based on fCfg.showerInputFiles, copy them with ifdh, open them
    // for c2: statement is unused
    //sqlite3_stmt *statement;
    CLHEP::RandFlat flat(fGenEngine);

    //setup ifdh object
    if (!fIFDH) fIFDH = new ifdh_ns::ifdh;
    const char* ifdh_debug_env = std::getenv("IFDH_DEBUG_LEVEL");
    if (ifdh_debug_env) {
      mf::LogInfo("CORSIKAGen") << "IFDH_DEBUG_LEVEL: " << ifdh_debug_env << "\n";
      fIFDH->set_debug(ifdh_debug_env);
    }

    //get ifdh path for each file in fCfg.showerInputFiles, put into selectedflist
    //if 1 file returned, use that file
    //if >1 file returned, randomly select one file
    //if 0 returned, make exeption for missing files
    std::vector<std::pair<std::string, long>> selectedflist;
    for (int i = 0; i < fShowerInputs; i++) {
      if (fCfg.showerInputFiles[i].find("*") == std::string::npos) {
        //if there are no wildcards, don't call findMatchingFiles
        selectedflist.push_back(std::make_pair(fCfg.showerInputFiles[i], 0));
        mf::LogInfo("CorsikaGen") << "Selected" << selectedflist.back().first << "\n";
      }
      else {
        //use findMatchingFiles
        //default to IFDH approach when wildcards in path
        std::vector<std::pair<std::string, long>> flist;
        std::string path(gSystem->DirName(fCfg.showerInputFiles[i].c_str()));
        std::string pattern(gSystem->BaseName(fCfg.showerInputFiles[i].c_str()));
        flist = fIFDH->findMatchingFiles(path, pattern);
        unsigned int selIndex = corsika::chooseFile(flist, path, pattern, flat);
        selectedflist.push_back(flist[selIndex]);
        mf::LogInfo("CorsikaGen") << "For " << fCfg.showerInputFiles[i] << ":" << pattern
                                  << "\nFound " << flist.size() << " candidate files"
                                  << "\nChoosing file number " << selIndex << "\n"
                                  << "\nSelected " << selectedflist.back().first << "\n";
      }
    }

    //do the fetching, store local filepaths in locallist
    std::vector<std::string> locallist;
    for (unsigned int i = 0; i < selectedflist.size(); i++) {
      mf::LogInfo("CorsikaGen") << "Fetching: " << selectedflist[i].first << " "
                                << selectedflist[i].second << "\n";
      if (fCfg.showerCopyType == "IFDH") {
        std::string fetchedfile(fIFDH->fetchInput(selectedflist[i].first));
        MF_LOG_DEBUG("CorsikaGen") << "Fetched; local path: " << fetchedfile << "; copy type: IFDH";
        locallist.push_back(fetchedfile);
      }
      else if (fCfg.showerCopyType == "DIRECT") {
        std::string fetchedfile(selectedflist[i].first);
        MF_LOG_DEBUG("CorsikaGen")
          << "Fetched; local path: " << fetchedfile << "; copy type: DIRECT";
        locallist.push_back(fetchedfile);
      }
      else
        throw cet::exception("CORSIKAGen")
          << "Error copying shower db: ShowerCopyType must be \"IFDH\" or \"DIRECT\"\n";
    }

    //open the files in fShowerInputFilesLocalPaths with sqlite3
    for (unsigned int i = 0; i < locallist.size(); i++) {
      //prepare and execute statement to attach db file
      int res = sqlite3_open(locallist[i].c_str(), &fdb[i]);
      if (res != SQLITE_OK)
        throw cet::exception("CORSIKAGen")
          << "Error opening db: (" << locallist[i].c_str() << ") (" << res
          << "): " << sqlite3_errmsg(fdb[i]) << "; memory used:<<" << sqlite3_memory_used() << "/"
          << sqlite3_memory_highwater(0) << "\n";
      else
        mf::LogInfo("CORSIKAGen") << "Attached db " << locallist[i] << "\n";
    }
  }

  void CORSIKAGen::populateTOffset()
  {
    //populate toffsetCorsika by finding minimum ParticleTime from db file

    std::vector<double> minParticleTimes;
    for (int i = 0; i < fShowerInputs; i++) {
      double const t = corsika::readMinParticleTime(fdb[i]);
      mf::LogInfo("CORSIKAGen") << "For showers input " << i << " found particles.min(t)=" << t
                                << "\n";
      minParticleTimes.push_back(t);
    }
    fSetup.toffsetCorsika = corsika::computeTOffset(minParticleTimes);

    mf::LogInfo("CORSIKAGen") << "Found corsika timeoffset [ns]: " << fSetup.toffsetCorsika << "\n";
  }

  void CORSIKAGen::populateNShowers()
  {
    //populate vector of the number of showers per event based on:
    //AREA the showers are being distributed over
    //TIME of the event (sampleTime)
    //flux constants that determine the overall normalizations (showerFluxConstants)
    //Energy range over which the sample was generated (ERANGE_*)
    //power spectrum over which the sample was generated (ESLOPE)

    art::ServiceHandle<geo::Geometry const> geom;
    auto const cryostats = cryostatLimits(*geom);
    for (auto const& bounds : cryostats) {
      for (unsigned int bnd = 0; bnd < 6; bnd++) {
        mf::LogVerbatim("CORSIKAGen") << "Cryo Boundary: " << bnd << "=" << bounds[bnd]
                                      << " ( + Buffer=" << fCfg.alg.buffBox[bnd] << ")\n";
      }
    }
    fSetup.showerBounds = corsika::computeShowerBounds(cryostats, fCfg.alg.showerAreaExtension);

    double const showersArea = corsika::computeShowersArea(fSetup.showerBounds);

    mf::LogInfo("CORSIKAGen")
      << "Area extended by : " << fCfg.alg.showerAreaExtension
      << "\nShowers to be distributed betweeen: x=" << fSetup.showerBounds[0] << ","
      << fSetup.showerBounds[1] << " & z=" << fSetup.showerBounds[4] << ","
      << fSetup.showerBounds[5]
      << "\nShowers to be distributed with random XZ shift: " << fCfg.alg.randomXZShift << " cm"
      << "\nShowers to be distributed over area: " << showersArea << " m^2"
      << "\nShowers to be distributed over time: " << fCfg.alg.sampleTime << " s"
      << "\nShowers to be distributed with time offset: " << fCfg.alg.toffset << " s"
      << "\nShowers to be distributed at y: " << fSetup.showerBounds[3] << " cm";

    for (int i = 0; i < fShowerInputs; i++) {
      corsika::InputInfo const info = corsika::readInputInfo(fdb[i]);
      fSetup.maxShowers.push_back(info.maxShowers);
      mf::LogVerbatim("CORSIKAGen")
        << "For showers input " << i << " found e_hi=" << info.upperLimitOfEnergyRange
        << ", e_lo=" << info.lowerLimitOfEnergyRange << ", slope=" << info.energySlope
        << ", k=" << fCfg.alg.showerFluxConstants[i] << "\n";

      double const NShowers = corsika::computeNShowers(
        info, showersArea, fCfg.alg.showerFluxConstants[i], fCfg.alg.sampleTime);
      fSetup.nShowersPerEvent.push_back(NShowers);
      mf::LogVerbatim("CORSIKAGen")
        << "For showers input " << i << " the number of showers per event is " << (int)NShowers
        << "\n";
    }
  }

  void CORSIKAGen::beginRun(art::Run& run)
  {
    art::ServiceHandle<geo::Geometry const> geo;
    run.put(std::make_unique<sumdata::RunData>(geo->DetectorName()), art::fullRun());
  }

  void CORSIKAGen::produce(art::Event& evt)
  {
    std::unique_ptr<std::vector<simb::MCTruth>> truthcol(new std::vector<simb::MCTruth>);

    //TDatabasePDG is for looking up particle masses
    static TDatabasePDG* pdgt = TDatabasePDG::Instance();

    art::ServiceHandle<geo::Geometry const> geom;
    corsika::BoxLimits worldBox;
    geom->WorldBox(
      &worldBox[0], &worldBox[1], &worldBox[2], &worldBox[3], &worldBox[4], &worldBox[5]);
    auto const cryostats = cryostatLimits(*geom);

    std::vector<sqlite3*> const dbs(fdb, fdb + fShowerInputs);

    corsika::Reports reports;
    reports.showersDrawn = [](int i, double mean, int nShowerCntr) {
      mf::LogInfo("CORSIKAGEN") << " Shower input " << i << " with mean " << mean << " generating "
                                << nShowerCntr;
    };
    reports.queryBuilt = [](TString const& kthisStatement) {
      MF_LOG_DEBUG("CORSIKAGen") << "Executing: " << kthisStatement;
    };

    simb::MCTruth const pretruth = corsika::generateShowers(
      fCfg.alg, fSetup, dbs, worldBox, reports, *pdgt, fGenEngine, fPoisEngine);
    mf::LogInfo("CORSIKAGen") << "GetSample number of particles returned: " << pretruth.NParticles()
                              << "\n";

    simb::MCTruth const truth =
      corsika::selectCrossingParticles(pretruth, cryostats, fCfg.alg.buffBox);

    mf::LogInfo("CORSIKAGen")
      << "Number of particles from getsample crossing cryostat + bounding box: "
      << truth.NParticles() << "\n";

    truthcol->push_back(truth);
    evt.put(std::move(truthcol));

    return;
  } // end produce

} // end namespace

namespace evgen {

  DEFINE_ART_MODULE(CORSIKAGen)

}
