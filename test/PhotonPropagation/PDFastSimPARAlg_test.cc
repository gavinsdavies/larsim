/**
 * @file   PDFastSimPARAlg_test.cc
 * @brief  Characterization tests of the algorithm of the PDFastSimPAR module.
 * @see    larsim/PhotonPropagation/PDFastSimPARAlg.h
 *
 * Expected values are traced from the module before the extraction:
 * larsim/PhotonPropagation/PDFastSimPAR_module.cc at tag v11_01_02. Line numbers
 * below ("L428") are lines of that file.
 *
 * Numbers of detected photons: the module calls CLHEP::RandPoissonQ::fire(mean).
 * In CLHEP 2.4.7.2 (RandPoissonQ.cc, poissonDeviateSmall), a mean of zero takes
 * nothing from the engine and gives 0. A mean below 10 takes one value r and
 * gives the smallest N whose Poisson cumulative probability exceeds r. The
 * engine used here returns 0.5 unless a test scripts other values, and for an
 * integer mean from 1 to 9 the median is the mean: N == mean.
 * Other values used below:
 *   mean 1: r = 0.1 -> 0, r = 0.9 -> 2
 *   mean 2: r = 0.1 -> 0, r = 0.3 -> 1, r = 0.5 -> 2, r = 0.8 -> 3, r = 0.9 -> 4
 *
 * No art, geometry or service is needed: the visibility model, the propagation
 * time and the two tools are replaced by the fakes below.
 */

#define BOOST_TEST_MODULE (PDFastSimPARAlg_test)
#include "boost/test/unit_test.hpp"

#include "larsim/PhotonPropagation/OpticalPathTools/OpticalPath.h"
#include "larsim/PhotonPropagation/PDFastSimPARAlg.h"
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"

#include "CLHEP/Random/RandPoissonQ.h"
#include "CLHEP/Random/RandomEngine.h"
#include "CLHEP/Units/SystemOfUnits.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace tt = boost::test_tools;

namespace {

  using Log = std::vector<std::string>; // calls made by the algorithm, in order
  using Counts = std::map<int, int>;    // SimPhotonsLite: time -> photons

  // Engine of the Poisson draws: returns the scripted values, then 0.5.
  class ScriptedEngine : public CLHEP::HepRandomEngine {
  public:
    explicit ScriptedEngine(Log& log) : fLog(log) {}

    std::vector<double> script;
    std::size_t nTaken{0};

    double flat() override
    {
      fLog.push_back("draw");
      double const r = (nTaken < script.size()) ? script[nTaken] : 0.5;
      ++nTaken;
      return r;
    }
    void flatArray(const int size, double* vect) override
    {
      for (int i = 0; i < size; ++i)
        vect[i] = flat();
    }
    void setSeed(long, int) override {}
    void setSeeds(const long*, int) override {}
    void saveStatus(const char*) const override {}
    void restoreStatus(const char*) override {}
    void showStatus() const override {}
    std::string name() const override { return "ScriptedEngine"; }

  private:
    Log& fLog;
  };

  // Scintillation times: the scripted values, then 10 ns (fast) and 20 ns (slow).
  class FakeScintTime : public phot::ScintTime {
  public:
    explicit FakeScintTime(Log& log) : fLog(log) {}

    std::vector<double> fastTimes;
    std::vector<double> slowTimes;

    void initRand(CLHEP::HepRandomEngine&) override { fLog.push_back("initRand"); }
    void GenScintTime(bool, CLHEP::HepRandomEngine&) override { fLog.push_back("GenScintTime"); }
    double fastScintTime() override
    {
      fLog.push_back("fast");
      double const t = (fNFast < fastTimes.size()) ? fastTimes[fNFast] : 10.;
      ++fNFast;
      return t;
    }
    double slowScintTime() override
    {
      fLog.push_back("slow");
      double const t = (fNSlow < slowTimes.size()) ? slowTimes[fNSlow] : 20.;
      ++fNSlow;
      return t;
    }

  private:
    Log& fLog;
    std::size_t fNFast{0};
    std::size_t fNSlow{0};
  };

  // Detector number i has its centre at z = i; the detectors in `hidden` are not visible.
  class FakeOpticalPath : public phot::OpticalPath {
  public:
    explicit FakeOpticalPath(Log& log) : fLog(log) {}

    std::set<int> hidden;
    std::vector<geo::Point_t> scintPoints;

    const bool isOpDetVisible(geo::Point_t const& ScintPoint,
                              geo::Point_t const& OpDetPoint) override
    {
      int const channel = static_cast<int>(OpDetPoint.Z());
      fLog.push_back("visible " + std::to_string(channel));
      scintPoints.push_back(ScintPoint);
      return hidden.count(channel) == 0;
    }

  private:
    Log& fLog;
  };

  // Everything simulatePhotonsPAR takes. By default: both components, lite
  // photons, all other switches off, all visibilities zero.
  struct Rig {
    explicit Rig(std::size_t nChannels)
      : direct(nChannels, 0.), anode(nChannels, 0.), cathode(nChannels, 0.)
    {
      cfg.doFastComponent = true;
      cfg.doSlowComponent = true;
      cfg.useLitePhotons = true;
      for (std::size_t i = 0; i < nChannels; ++i)
        centers.emplace_back(0., 0., static_cast<double>(i));
    }

    Log log;
    ScriptedEngine engine{log};
    CLHEP::RandPoissonQ poisson{engine};
    FakeScintTime scintTime{log};
    FakeOpticalPath opticalPath{log};
    phot::PDFastSimPARConfig cfg{};
    std::vector<geo::Point_t> centers;
    // one entry per detector: the callbacks must not return more
    std::vector<double> direct;
    std::vector<double> anode;
    std::vector<double> cathode;
    // propagation time of photon i of a request: propFirst + i * propStep
    double propFirst{0.};
    double propStep{0.};
    std::vector<geo::Point_t> points; // points passed to the callbacks

    // Fake geometry: active volume is x >= 0; TPC number n covers 100n <= x < 100(n+1).
    phot::PDFastSimPARResult run(std::vector<sim::SimEnergyDeposit> const& edeps)
    {
      phot::PDFastSimPARModels models;
      models.isInActiveVolume = [this](geo::Point_t const& point) {
        log.push_back("active");
        points.push_back(point);
        return point.X() >= 0.;
      };
      models.tpcNumber = [this](geo::Point_t const& point) {
        log.push_back("tpc");
        points.push_back(point);
        return static_cast<int>(std::floor(point.X() / 100.));
      };
      models.directVisibilities = [this](std::vector<double>& vis, geo::Point_t const& point) {
        log.push_back("directVis");
        points.push_back(point);
        vis = direct;
      };
      models.reflectedVisibilities =
        [this](std::vector<double>& vis, geo::Point_t const& point, bool anodeMode) {
          log.push_back(anodeMode ? "anodeVis" : "cathodeVis");
          points.push_back(point);
          vis = anodeMode ? anode : cathode;
        };
      phot::PropagationTimeFunction const propagationTime = [this](std::vector<double>& times,
                                                                   geo::Point_t const& point,
                                                                   std::size_t channel,
                                                                   bool reflected) {
        log.push_back("prop " + std::to_string(channel) + (reflected ? " reflected " : " direct ") +
                      std::to_string(times.size()));
        points.push_back(point);
        for (std::size_t i = 0; i < times.size(); ++i)
          times[i] = propFirst + static_cast<double>(i) * propStep;
      };

      return phot::simulatePhotonsPAR(
        cfg, edeps, centers, models, opticalPath, propagationTime, scintTime, poisson);
    }
  };

  // The algorithm reads NumPhotons, NumFPhotons and NumSPhotons (from the number
  // of photons and the fast fraction), Energy, Start, End, StartT and TrackID. The
  // end time is set apart from the start time, so that using it would show.
  sim::SimEnergyDeposit makeDeposit(int nPhotons,
                                    double fastFraction,
                                    geo::Point_t const& start,
                                    geo::Point_t const& end,
                                    double startTime,
                                    int trackID,
                                    double energy)
  {
    return sim::SimEnergyDeposit(
      nPhotons, 0, fastFraction, energy, start, end, startTime, startTime + 50., trackID, 13);
  }

  // A point-like deposit at (x, 0, 0), at time 0, of track 1, with 1 MeV.
  sim::SimEnergyDeposit depositAt(double x, int nPhotons, double fastFraction)
  {
    geo::Point_t const point{x, 0., 0.};
    return makeDeposit(nPhotons, fastFraction, point, point, 0., 1, 1.);
  }

  std::vector<double> recordTimes(sim::OpDetBacktrackerRecord const& record)
  {
    std::vector<double> times;
    for (auto const& entry : record.timePDclockSDPsMap())
      times.push_back(entry.first);
    return times;
  }

  std::vector<float> photonTimes(sim::SimPhotons const& photons)
  {
    std::vector<float> times;
    for (auto const& photon : photons)
      times.push_back(photon.Time);
    return times;
  }

  void checkPoint(geo::Point_t const& point, double x, double y, double z)
  {
    BOOST_TEST(point.X() == x);
    BOOST_TEST(point.Y() == y);
    BOOST_TEST(point.Z() == z);
  }

} // namespace

//------------------------------------------------------------------------------
// detectedNumPhotons
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(detected_num_photons_draws_in_order_and_not_for_zero_mean)
{
  Log log;
  ScriptedEngine engine{log};
  engine.script = {0.3, 0.9};
  CLHEP::RandPoissonQ poisson{engine};
  std::vector<int> detected{-7, -7, -7, -7};

  // L727-729: one fire(visibility * photons) for each visibility, in order. Means
  // are 2, 0, 2. The zero mean takes nothing, so 0.9 goes to the third entry.
  // The loop runs over the visibilities: the fourth entry is not written.
  phot::detectedNumPhotons(detected, {0.25, 0., 0.25}, 8, poisson);

  std::vector<int> const expected{1, 0, 4, -7};
  BOOST_TEST(detected == expected, tt::per_element());
  BOOST_TEST(engine.nTaken == 2u);
}

BOOST_AUTO_TEST_CASE(detected_num_photons_without_emitted_photons_takes_nothing)
{
  Log log;
  ScriptedEngine engine{log};
  CLHEP::RandPoissonQ poisson{engine};
  std::vector<int> detected{-7, -7};

  // L728: all means are 0.
  phot::detectedNumPhotons(detected, {0.5, 1.}, 0, poisson);

  std::vector<int> const expected{0, 0};
  BOOST_TEST(detected == expected, tt::per_element());
  BOOST_TEST(engine.nTaken == 0u);
}

//------------------------------------------------------------------------------
// empty input
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(no_deposits_gives_one_empty_lite_entry_per_detector_and_no_records)
{
  Rig rig{3};
  rig.cfg.doReflectedLight = true;
  rig.cfg.includeAnodeReflections = true;
  rig.cfg.includePropTime = true;

  auto const result = rig.run({});

  // L375-382: both lite collections have one entry per detector, numbered.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 3u);
  BOOST_REQUIRE_EQUAL(result.photonsLiteReflected.size(), 3u);
  for (int i = 0; i < 3; ++i) {
    BOOST_TEST(result.photonsLite[i].OpChannel == i);
    BOOST_TEST(result.photonsLite[i].DetectedPhotons.empty());
    BOOST_TEST(result.photonsLiteReflected[i].OpChannel == i);
    BOOST_TEST(result.photonsLiteReflected[i].DetectedPhotons.empty());
  }
  // L383: the full photon collections are not sized.
  BOOST_TEST(result.photons.empty());
  BOOST_TEST(result.photonsReflected.empty());
  // L656-665: the helper maps are empty.
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
  // L400-404, L409: nothing counted; L411: nothing called.
  BOOST_TEST(result.numPoints == 0);
  BOOST_TEST(result.numFastPhotons == 0);
  BOOST_TEST(result.numSlowPhotons == 0);
  BOOST_TEST(result.numDetectedFastPhotons == 0);
  BOOST_TEST(result.numDetectedSlowPhotons == 0);
  BOOST_TEST(result.skippedDeposits.empty());
  BOOST_TEST(rig.log.empty());
}

BOOST_AUTO_TEST_CASE(no_deposits_gives_one_empty_full_entry_per_detector)
{
  Rig rig{3};
  rig.cfg.useLitePhotons = false;

  auto const result = rig.run({});

  // L383-389: both full collections are sized and numbered, also without
  // reflected light (the module then does not store the second one, L672).
  BOOST_REQUIRE_EQUAL(result.photons.size(), 3u);
  BOOST_REQUIRE_EQUAL(result.photonsReflected.size(), 3u);
  for (int i = 0; i < 3; ++i) {
    BOOST_TEST(result.photons[i].OpChannel() == i);
    BOOST_TEST(result.photons[i].empty());
    BOOST_TEST(result.photonsReflected[i].OpChannel() == i);
    BOOST_TEST(result.photonsReflected[i].empty());
  }
  BOOST_TEST(result.photonsLite.empty());
  BOOST_TEST(result.photonsLiteReflected.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

//------------------------------------------------------------------------------
// order of the calls and of the random draws
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(minimal_configuration_calls_only_tpc_visibility_draws_and_times)
{
  Rig rig{1};
  rig.direct = {1.};

  auto const result = rig.run({depositAt(50., 2, 0.5)});

  // 1 fast and 1 slow photon. L437 is short-circuited: no active volume test.
  // L441 asks the TPC number even without restriction. L457-459: visibility,
  // fast draw, slow draw. No anode (L461), cathode (L482), optical path (L494)
  // or propagation (L509). L521, L558: one time each, fast first.
  Log const expected{"tpc", "directVis", "draw", "draw", "fast", "slow"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
}

BOOST_AUTO_TEST_CASE(call_order_with_every_switch_on)
{
  Rig rig{2};
  rig.cfg.onlyActiveVolume = true;
  rig.cfg.opaqueCathode = true;
  rig.cfg.includeAnodeReflections = true;
  rig.cfg.doReflectedLight = true;
  rig.cfg.includePropTime = true;
  rig.direct = {1., 1.};
  rig.anode = {1., 0.};
  rig.cathode = {0., 1.};

  rig.run({depositAt(50., 2, 0.5)});

  // 1 fast and 1 slow photon emitted.
  // L437, L441, L457-459 (both detectors fast, then both slow).
  // L466-468: anode, only detector 0 has a nonzero mean.
  // L484-486: cathode, only detector 1.
  // L491-512: direct light on all detectors, then reflected. The optical path is
  // asked (L494) before the photon counts are looked at (L503), so also for
  // detector 0 in the reflected pass, which has no reflected photon.
  // Detector 0 has 2 + 2 direct photons (L472, L475), detector 1 has 1 + 1.
  Log const expected{
    "active",     "tpc",
    "directVis",  "draw",
    "draw",       "draw",
    "draw",       "anodeVis",
    "draw",       "draw",
    "cathodeVis", "draw",
    "draw",                                                             //
    "visible 0",  "prop 0 direct 4", "fast", "fast", "slow", "slow",    //
    "visible 1",  "prop 1 direct 2", "fast", "slow",                    //
    "visible 0",                                                        //
    "visible 1",  "prop 1 reflected 2", "fast", "slow"};
  BOOST_TEST(rig.log == expected, tt::per_element());
}

BOOST_AUTO_TEST_CASE(poisson_draws_are_all_detectors_fast_then_all_detectors_slow)
{
  Rig rig{2};
  rig.direct = {1., 1.};
  rig.engine.script = {0.3, 0.5, 0.8, 0.9};

  auto const result = rig.run({depositAt(50., 4, 0.5)});

  // L458-459, means 2: fast 0 -> 1, fast 1 -> 2, slow 0 -> 3, slow 1 -> 4.
  // Fast photons arrive at 10 ns, slow ones at 20 ns.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 2u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 1}, {20, 3}}));
  BOOST_CHECK(result.photonsLite[1].DetectedPhotons == (Counts{{10, 2}, {20, 4}}));
  BOOST_TEST(rig.engine.nTaken == 4u);
}

BOOST_AUTO_TEST_CASE(draws_are_direct_anode_cathode_and_anode_light_adds_to_direct)
{
  Rig rig{1};
  rig.cfg.includeAnodeReflections = true;
  rig.cfg.doReflectedLight = true;
  rig.direct = {1.};
  rig.anode = {1.};
  rig.cathode = {1.};
  rig.engine.script = {0.3, 0.5, 0.8, 0.9, 0.3, 0.9};

  auto const result = rig.run({depositAt(50., 4, 0.5)});

  // Means 2. L458-459 direct fast 1, slow 2; L467-468 anode fast 3, slow 4;
  // L485-486 cathode fast 1, slow 4. L472, L475: direct fast 4, slow 6.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.photonsLiteReflected.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 4}, {20, 6}}));
  BOOST_CHECK(result.photonsLiteReflected[0].DetectedPhotons == (Counts{{10, 1}, {20, 4}}));
  BOOST_TEST(rig.engine.nTaken == 6u);
  // L518, L555: the detected counts include both passes.
  BOOST_TEST(result.numDetectedFastPhotons == 5);
  BOOST_TEST(result.numDetectedSlowPhotons == 10);

  // L433, L539-549, L526-536: energy per detected photon is 1 MeV / 4.
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.backtrackerRecordsReflected.size(), 1u);
  auto const& direct = result.backtrackerRecords[0].timePDclockSDPsMap();
  auto const& reflected = result.backtrackerRecordsReflected[0].timePDclockSDPsMap();
  BOOST_REQUIRE_EQUAL(direct.size(), 2u);
  BOOST_REQUIRE_EQUAL(reflected.size(), 2u);
  BOOST_REQUIRE_EQUAL(direct[0].second.size(), 1u);
  BOOST_REQUIRE_EQUAL(direct[1].second.size(), 1u);
  BOOST_REQUIRE_EQUAL(reflected[0].second.size(), 1u);
  BOOST_REQUIRE_EQUAL(reflected[1].second.size(), 1u);
  BOOST_TEST(direct[0].second[0].numPhotons == 4.f);
  BOOST_TEST(direct[0].second[0].energy == 1.f);
  BOOST_TEST(direct[1].second[0].numPhotons == 6.f);
  BOOST_TEST(direct[1].second[0].energy == 1.5f);
  BOOST_TEST(reflected[0].second[0].numPhotons == 1.f);
  BOOST_TEST(reflected[0].second[0].energy == 0.25f);
  BOOST_TEST(reflected[1].second[0].numPhotons == 4.f);
  BOOST_TEST(reflected[1].second[0].energy == 1.f);
}

BOOST_AUTO_TEST_CASE(anode_light_alone_fills_the_direct_collections)
{
  Rig rig{1};
  rig.cfg.includeAnodeReflections = true;
  rig.anode = {1.};

  auto const result = rig.run({depositAt(50., 4, 0.5)});

  // L458-459: zero means, nothing taken. L466-476: anode 2 fast, 2 slow, added
  // to the direct counts. L482: no cathode visibility without reflected light.
  Log const expected{"tpc", "directVis", "anodeVis", "draw", "draw", "fast", "fast", "slow", "slow"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 2}, {20, 2}}));
  BOOST_TEST(result.backtrackerRecords.size() == 1u);
  // L377: sized but empty; L662: no reflected records.
  BOOST_REQUIRE_EQUAL(result.photonsLiteReflected.size(), 1u);
  BOOST_TEST(result.photonsLiteReflected[0].DetectedPhotons.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

BOOST_AUTO_TEST_CASE(reflected_light_goes_to_its_own_collections)
{
  Rig rig{2};
  rig.cfg.doReflectedLight = true;
  rig.direct = {1., 0.};
  rig.cathode = {0., 1.};

  auto const result = rig.run({depositAt(50., 2, 0.5)});

  // 1 fast, 1 slow. L491-501: pass 0 takes the direct counts (detector 0), pass 1
  // the cathode counts (detector 1); L525-546 and L662-664 keep them apart.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 2u);
  BOOST_REQUIRE_EQUAL(result.photonsLiteReflected.size(), 2u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
  BOOST_TEST(result.photonsLite[1].DetectedPhotons.empty());
  BOOST_TEST(result.photonsLiteReflected[0].DetectedPhotons.empty());
  BOOST_CHECK(result.photonsLiteReflected[1].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.backtrackerRecordsReflected.size(), 1u);
  BOOST_TEST(result.backtrackerRecords[0].OpDetNum() == 0);
  BOOST_TEST(result.backtrackerRecordsReflected[0].OpDetNum() == 1);
  BOOST_TEST(rig.engine.nTaken == 4u);
}

BOOST_AUTO_TEST_CASE(callbacks_get_the_middle_of_the_deposit_and_the_detector_centres)
{
  Rig rig{2};
  rig.cfg.onlyActiveVolume = true;
  rig.cfg.opaqueCathode = true;
  rig.cfg.includeAnodeReflections = true;
  rig.cfg.doReflectedLight = true;
  rig.cfg.includePropTime = true;
  rig.direct = {1., 0.};

  rig.run({makeDeposit(2, 0.5, {1., 2., 3.}, {3., 6., 11.}, 0., 1, 1.)});

  // L433-434: the middle point is (2, 4, 7). It goes to L437, L441, L457, L466,
  // L484, L511 (detector 0, direct pass only): 6 calls.
  BOOST_REQUIRE_EQUAL(rig.points.size(), 6u);
  for (auto const& point : rig.points)
    checkPoint(point, 2., 4., 7.);
  // L494: two detectors in two passes; the fake reads the channel from the centre.
  BOOST_REQUIRE_EQUAL(rig.opticalPath.scintPoints.size(), 4u);
  for (auto const& point : rig.opticalPath.scintPoints)
    checkPoint(point, 2., 4., 7.);
}

//------------------------------------------------------------------------------
// number of values taken from the engine; skipped deposits
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(zero_visibility_or_zero_photons_takes_nothing_from_the_engine)
{
  // L728: detectors 0 and 2 have zero means: one fast and one slow draw.
  Rig rig{3};
  rig.direct = {0., 1., 0.};
  rig.run({depositAt(50., 4, 0.5)});
  BOOST_TEST(rig.engine.nTaken == 2u);

  // L458: all fast means are zero (no fast photon): three slow draws only.
  Rig slowOnly{3};
  slowOnly.direct = {1., 1., 1.};
  slowOnly.run({depositAt(50., 2, 0.)});
  BOOST_TEST(slowOnly.engine.nTaken == 3u);
}

BOOST_AUTO_TEST_CASE(deposit_without_photons_is_counted_and_skipped_before_any_call)
{
  Rig rig{1};
  rig.direct = {1.};

  auto const result = rig.run({depositAt(50., 0, 0.5)});

  // L420 counts the deposit, L428 skips it.
  BOOST_TEST(result.numPoints == 1);
  BOOST_TEST(rig.log.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.skippedDeposits.empty());
}

BOOST_AUTO_TEST_CASE(deposit_with_photons_of_a_disabled_component_only_is_skipped)
{
  // L425-428: the photons are counted, then the deposit is skipped.
  Rig noSlow{1};
  noSlow.cfg.doSlowComponent = false;
  noSlow.direct = {1.};
  auto const slowOnly = noSlow.run({depositAt(50., 3, 0.)});
  BOOST_TEST(noSlow.log.empty());
  BOOST_TEST(slowOnly.numSlowPhotons == 3);
  BOOST_TEST(slowOnly.numDetectedSlowPhotons == 0);

  Rig noFast{1};
  noFast.cfg.doFastComponent = false;
  noFast.direct = {1.};
  auto const fastOnly = noFast.run({depositAt(50., 3, 1.)});
  BOOST_TEST(noFast.log.empty());
  BOOST_TEST(fastOnly.numFastPhotons == 3);
  BOOST_TEST(fastOnly.numDetectedFastPhotons == 0);
}

BOOST_AUTO_TEST_CASE(disabled_component_is_still_drawn_issue10)
{
  Rig rig{1};
  rig.cfg.doSlowComponent = false;
  rig.cfg.includePropTime = true;
  rig.direct = {1.};

  // 2 fast and 2 slow photons.
  auto const result = rig.run({depositAt(50., 4, 0.5)});

  // L458-459 draw both. L510 asks times for fast + slow. L553 then drops slow.
  Log const expected{"tpc", "directVis", "draw", "draw", "prop 0 direct 4", "fast", "fast"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 2}}));
  BOOST_TEST(result.numDetectedFastPhotons == 2);
  BOOST_TEST(result.numDetectedSlowPhotons == 0);
  BOOST_TEST(result.numSlowPhotons == 2);
}

BOOST_AUTO_TEST_CASE(disabled_fast_component_keeps_its_places_in_the_propagation_times_issue10)
{
  Rig rig{1};
  rig.cfg.doFastComponent = false;
  rig.cfg.includePropTime = true;
  rig.direct = {1.};
  rig.propFirst = 100.;
  rig.propStep = 100.;

  // 2 fast and 6 slow photons.
  auto const result = rig.run({depositAt(50., 8, 0.25)});

  // L510: 8 times, 100..800 ns. L559: slow photon i takes time 2 + i, that is
  // 300..800 ns, plus 20 ns of scintillation. No fast time is drawn (L516).
  Log const expected{
    "tpc", "directVis", "draw", "draw", "prop 0 direct 8",
    "slow", "slow", "slow", "slow", "slow", "slow"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons ==
              (Counts{{320, 1}, {420, 1}, {520, 1}, {620, 1}, {720, 1}, {820, 1}}));
}

BOOST_AUTO_TEST_CASE(detector_with_photons_of_a_disabled_component_only_asks_no_times)
{
  Rig rig{1};
  rig.cfg.doFastComponent = false;
  rig.cfg.includePropTime = true;
  rig.direct = {1.};
  rig.engine.script = {0.5, 0.1};

  auto const result = rig.run({depositAt(50., 4, 0.5)});

  // Means 2: fast 2, slow 0. L503-505 skips the detector before L509.
  Log const expected{"tpc", "directVis", "draw", "draw"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_TEST(result.photonsLite[0].DetectedPhotons.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
}

//------------------------------------------------------------------------------
// opaque cathode
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(opaque_cathode_drops_a_hidden_detector_with_nonzero_visibility_issue3)
{
  Rig rig{2};
  rig.cfg.opaqueCathode = true;
  rig.cfg.doReflectedLight = true;
  rig.cfg.includePropTime = true;
  rig.direct = {1., 1.};
  rig.cathode = {1., 1.};
  rig.opticalPath.hidden = {1};

  auto const result = rig.run({depositAt(50., 2, 0.5)});

  // L458-459 and L485-486 draw for every detector: 8 values. L494-495 then drops
  // detector 1 in both passes, before any time is asked for.
  Log const expected{"tpc",       "directVis",
                     "draw",      "draw",
                     "draw",      "draw",
                     "cathodeVis", "draw",
                     "draw",      "draw",
                     "draw", //
                     "visible 0", "prop 0 direct 2",    "fast", "slow", "visible 1", //
                     "visible 0", "prop 0 reflected 2", "fast", "slow", "visible 1"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 2u);
  BOOST_REQUIRE_EQUAL(result.photonsLiteReflected.size(), 2u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
  BOOST_CHECK(result.photonsLiteReflected[0].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
  BOOST_TEST(result.photonsLite[1].DetectedPhotons.empty());
  BOOST_TEST(result.photonsLiteReflected[1].DetectedPhotons.empty());
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.backtrackerRecordsReflected.size(), 1u);
  BOOST_TEST(result.backtrackerRecords[0].OpDetNum() == 0);
  BOOST_TEST(result.backtrackerRecordsReflected[0].OpDetNum() == 0);
  // L518, L555: photons of the hidden detector are not counted as detected.
  BOOST_TEST(result.numDetectedFastPhotons == 2);
  BOOST_TEST(result.numDetectedSlowPhotons == 2);
}

BOOST_AUTO_TEST_CASE(without_opaque_cathode_the_optical_path_is_not_asked_issue3)
{
  Rig rig{2};
  rig.direct = {1., 1.};
  rig.opticalPath.hidden = {1};

  auto const result = rig.run({depositAt(50., 2, 0.5)});

  // L494: the condition is short-circuited; detector 1 keeps its photons.
  Log const expected{
    "tpc", "directVis", "draw", "draw", "draw", "draw", "fast", "slow", "fast", "slow"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 2u);
  BOOST_CHECK(result.photonsLite[1].DetectedPhotons == (Counts{{10, 1}, {20, 1}}));
}

//------------------------------------------------------------------------------
// active volume and restricted TPCs
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(only_active_volume_skips_outside_deposits_before_the_tpc_number)
{
  Rig rig{1};
  rig.cfg.onlyActiveVolume = true;
  rig.direct = {1.};

  auto const result = rig.run({depositAt(-50., 2, 0.5)});

  // L437: skipped before L441, and not listed as skipped by TPC (L447).
  Log const expected{"active"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  BOOST_TEST(result.skippedDeposits.empty());
  BOOST_TEST(result.numPoints == 1);
  BOOST_TEST(result.numFastPhotons == 1);
  BOOST_TEST(result.numSlowPhotons == 1);
  BOOST_TEST(result.numDetectedFastPhotons == 0);
  BOOST_TEST(result.numDetectedSlowPhotons == 0);
}

BOOST_AUTO_TEST_CASE(restricted_tpcs_skip_and_count_the_other_deposits)
{
  Rig rig{1};
  rig.cfg.onlyActiveVolume = true;
  rig.cfg.restrictedTPCs = {3, 1};
  rig.direct = {1.};

  auto const result = rig.run({depositAt(50., 2, 0.5),    // TPC 0: skipped
                               depositAt(150., 2, 0.5),   // TPC 1: simulated
                               depositAt(250., 2, 0.5),   // TPC 2: skipped
                               depositAt(260., 2, 0.5),   // TPC 2: skipped
                               depositAt(-50., 2, 0.5),   // outside: not counted by TPC
                               depositAt(50., 0, 0.5)});  // no photon: not counted by TPC

  // L437, L441-449.
  std::map<int, std::size_t> const expectedSkipped{{0, 1}, {2, 2}};
  BOOST_CHECK(result.skippedDeposits == expectedSkipped);
  Log const expected{"active", "tpc",                                                    //
                     "active", "tpc", "directVis", "draw", "draw", "fast", "slow",        //
                     "active", "tpc",                                                    //
                     "active", "tpc",                                                    //
                     "active"};
  BOOST_TEST(rig.log == expected, tt::per_element());
  // L425-426 count before any skip.
  BOOST_TEST(result.numPoints == 6);
  BOOST_TEST(result.numFastPhotons == 5);
  BOOST_TEST(result.numSlowPhotons == 5);
  BOOST_TEST(result.numDetectedFastPhotons == 1);
  BOOST_TEST(result.numDetectedSlowPhotons == 1);
}

BOOST_AUTO_TEST_CASE(restricted_tpcs_are_ignored_without_only_active_volume_issue4)
{
  Rig rig{1};
  rig.cfg.restrictedTPCs = {1};
  rig.direct = {1.};

  auto const result = rig.run(
    {depositAt(50., 2, 0.5), depositAt(150., 2, 0.5), depositAt(-50., 2, 0.5)});

  // L437 and L446 both need OnlyActiveVolume: all three are simulated.
  BOOST_TEST(result.skippedDeposits.empty());
  BOOST_TEST(rig.engine.nTaken == 6u);
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 3}, {20, 3}}));
}

//------------------------------------------------------------------------------
// times
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(propagation_times_are_used_for_fast_photons_first_then_slow)
{
  // 2 fast and 6 slow photons; times 100..800 ns.
  // L522: fast photon i takes time i: 110, 210. L559: slow photon i takes time
  // 2 + i, plus 20 ns: 320..820.
  Rig lite{1};
  lite.cfg.includePropTime = true;
  lite.direct = {1.};
  lite.propFirst = 100.;
  lite.propStep = 100.;
  auto const liteResult = lite.run({depositAt(50., 8, 0.25)});
  BOOST_REQUIRE_EQUAL(liteResult.photonsLite.size(), 1u);
  BOOST_CHECK(
    liteResult.photonsLite[0].DetectedPhotons ==
    (Counts{
      {110, 1}, {210, 1}, {320, 1}, {420, 1}, {520, 1}, {620, 1}, {720, 1}, {820, 1}}));

  // L607, L620: the same for full photons, in the order of insertion.
  Rig full{1};
  full.cfg.useLitePhotons = false;
  full.cfg.includePropTime = true;
  full.direct = {1.};
  full.propFirst = 100.;
  full.propStep = 100.;
  auto const fullResult = full.run({depositAt(50., 8, 0.25)});
  BOOST_REQUIRE_EQUAL(fullResult.photons.size(), 1u);
  std::vector<float> const expected{110.f, 210.f, 320.f, 420.f, 520.f, 620.f, 720.f, 820.f};
  BOOST_TEST(photonTimes(fullResult.photons[0]) == expected, tt::per_element());
}

BOOST_AUTO_TEST_CASE(lite_time_is_rounded_after_adding_all_contributions)
{
  Rig rig{1};
  rig.cfg.includePropTime = true;
  rig.direct = {1.};
  rig.propFirst = 0.3;
  rig.scintTime.fastTimes = {0.3};
  geo::Point_t const point{50., 0., 0.};

  auto const result = rig.run({makeDeposit(1, 1., point, point, 0.3, 1, 1.)});

  // L521-524: round(0.3 + 0.3 + 0.3) = 1. Rounding each term would give 0.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{1, 1}}));
}

BOOST_AUTO_TEST_CASE(lite_times_round_half_away_from_zero_also_when_negative)
{
  Rig rig{1};
  rig.direct = {1.};
  rig.scintTime.fastTimes = {7.5, 8.5, 9.5, 10.5, 12.5, 8.6};
  geo::Point_t const point{50., 0., 0.};

  // 6 fast photons, start time -10 ns.
  auto const result = rig.run({makeDeposit(6, 1., point, point, -10., 1, 6.)});

  // L524, std::round of -2.5, -1.5, -0.5, 0.5, 2.5, -1.4:
  // -3, -2, -1, 1, 3, -1.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons ==
              (Counts{{-3, 1}, {-2, 1}, {-1, 2}, {1, 1}, {3, 1}}));
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  std::vector<double> const expected{-3., -2., -1., 1., 3.};
  BOOST_TEST(recordTimes(result.backtrackerRecords[0]) == expected, tt::per_element());
}

//------------------------------------------------------------------------------
// full photons
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(full_photons_are_appended_fast_then_slow_deposit_by_deposit)
{
  Rig rig{2};
  rig.cfg.useLitePhotons = false;
  rig.direct = {0., 1.};
  rig.scintTime.fastTimes = {1.25, 1.25};
  rig.scintTime.slowTimes = {2.5, 2.5};

  // 1 fast and 1 slow photon from each deposit.
  auto const result =
    rig.run({makeDeposit(2, 0.5, {1., 2., 3.}, {3., 6., 11.}, 100., 7, 1.),
             makeDeposit(2, 0.5, {4., 5., 6.}, {6., 7., 8.}, -10., 4, 1.)});

  BOOST_REQUIRE_EQUAL(result.photons.size(), 2u);
  BOOST_TEST(result.photons[0].empty());
  auto const& photons = result.photons[1];
  BOOST_REQUIRE_EQUAL(photons.size(), 4u);
  // L606-612, L619-625: StartT + scintillation time, not rounded.
  std::vector<float> const expectedTimes{101.25f, 102.5f, -8.75f, -7.5f};
  BOOST_TEST(photonTimes(photons) == expectedTimes, tt::per_element());
  // L593-595: not in a sensitive detector, position is the end of the step.
  for (std::size_t i = 0; i < 4; ++i) {
    BOOST_TEST(!photons[i].SetInSD);
    BOOST_TEST(photons[i].MotherTrackID == (i < 2 ? 7 : 4));
  }
  checkPoint(photons[0].InitialPosition, 3., 6., 11.);
  checkPoint(photons[1].InitialPosition, 3., 6., 11.);
  checkPoint(photons[2].InitialPosition, 6., 7., 8.);
  checkPoint(photons[3].InitialPosition, 6., 7., 8.);
  // L654: no lite photons and no records in this mode.
  BOOST_TEST(result.photonsLite.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.numDetectedFastPhotons == 2);
  BOOST_TEST(result.numDetectedSlowPhotons == 2);
}

BOOST_AUTO_TEST_CASE(full_photon_energy_is_in_MeV_and_depends_on_the_pass_issue6)
{
  Rig rig{1};
  rig.cfg.useLitePhotons = false;
  rig.cfg.includeAnodeReflections = true;
  rig.cfg.doReflectedLight = true;
  rig.anode = {1.};
  rig.cathode = {1.};

  // 1 fast and 1 slow photon.
  auto const result = rig.run({depositAt(50., 2, 0.5)});

  BOOST_REQUIRE_EQUAL(result.photons.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.photonsReflected.size(), 1u);
  BOOST_REQUIRE_EQUAL(result.photons[0].size(), 2u);
  BOOST_REQUIRE_EQUAL(result.photonsReflected[0].size(), 2u);
  // L596-599: 9.7 eV for the direct pass (here only anode light), 2.9 eV for
  // the reflected one, stored as float.
  for (auto const& photon : result.photons[0])
    BOOST_TEST(photon.Energy == static_cast<float>(9.7 * CLHEP::eV));
  for (auto const& photon : result.photonsReflected[0])
    BOOST_TEST(photon.Energy == static_cast<float>(2.9 * CLHEP::eV));
  // CLHEP's unit of energy is the MeV; the data product says GeV. Tolerance:
  // the value is computed and stored in single precision.
  BOOST_TEST(static_cast<double>(result.photons[0][0].Energy) == 9.7e-6, tt::tolerance(1e-6));
  BOOST_TEST(static_cast<double>(result.photonsReflected[0][0].Energy) == 2.9e-6,
             tt::tolerance(1e-6));
}

//------------------------------------------------------------------------------
// backtracker records
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(records_are_ordered_by_detector_and_only_for_detectors_with_photons)
{
  Rig rig{3};
  rig.direct = {1., 1., 1.};
  // Fast photons only, means 1. First deposit: 0, 0, 2. Second: 1, 0, 0.
  rig.engine.script = {0.1, 0.1, 0.9, 0.5, 0.1, 0.1};

  auto const result = rig.run({depositAt(50., 1, 1.), depositAt(60., 1, 1.)});

  // L656-658: the map of helpers is ordered by channel, although detector 2
  // received photons first.
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 2u);
  BOOST_TEST(result.backtrackerRecords[0].OpDetNum() == 0);
  BOOST_TEST(result.backtrackerRecords[1].OpDetNum() == 2);
  // L376-381: the lite collection still has all detectors.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 3u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 1}}));
  BOOST_TEST(result.photonsLite[1].DetectedPhotons.empty());
  BOOST_CHECK(result.photonsLite[2].DetectedPhotons == (Counts{{10, 2}}));
}

BOOST_AUTO_TEST_CASE(records_order_times_ascending_and_tracks_by_first_arrival)
{
  Rig rig{1};
  rig.direct = {1.};
  geo::Point_t const point{50., 0., 0.};

  auto const result = rig.run({makeDeposit(1, 1., point, point, 100., 9, 1.),
                               makeDeposit(1, 1., point, point, 100., 3, 2.),
                               makeDeposit(1, 1., point, point, 0., 1, 4.)});

  // L656-658 and OBTRHelper (a map by time, a list per time): times ascend; at
  // 110 ns the tracks stay in the order of the deposits, 9 before 3.
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  auto const& entries = result.backtrackerRecords[0].timePDclockSDPsMap();
  BOOST_REQUIRE_EQUAL(entries.size(), 2u);
  BOOST_TEST(entries[0].first == 10.);
  BOOST_TEST(entries[1].first == 110.);
  BOOST_REQUIRE_EQUAL(entries[0].second.size(), 1u);
  BOOST_REQUIRE_EQUAL(entries[1].second.size(), 2u);
  BOOST_TEST(entries[0].second[0].trackID == 1);
  BOOST_TEST(entries[0].second[0].energy == 4.f);
  BOOST_TEST(entries[1].second[0].trackID == 9);
  BOOST_TEST(entries[1].second[0].energy == 1.f);
  BOOST_TEST(entries[1].second[1].trackID == 3);
  BOOST_TEST(entries[1].second[1].energy == 2.f);
}

BOOST_AUTO_TEST_CASE(records_merge_deposits_of_one_track_at_the_same_time)
{
  Rig rig{1};
  rig.direct = {1.};
  geo::Point_t const first{0., 0., 0.};
  geo::Point_t const second{4., 8., 12.};

  // 2 photons at 0.5 MeV / 2 each, then 6 photons at 3 MeV / 6 each.
  auto const result = rig.run(
    {makeDeposit(2, 1., first, first, 0., 5, 0.5), makeDeposit(6, 1., second, second, 0., 5, 3.)});

  // L432, L539-549: one entry; photons and energy add up, the position is the
  // average weighted by photons: (2 * 0 + 6 * 4) / 8 = 3, and so on.
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  auto const& entries = result.backtrackerRecords[0].timePDclockSDPsMap();
  BOOST_REQUIRE_EQUAL(entries.size(), 1u);
  BOOST_REQUIRE_EQUAL(entries[0].second.size(), 1u);
  auto const& sdp = entries[0].second[0];
  BOOST_TEST(sdp.trackID == 5);
  BOOST_TEST(sdp.numPhotons == 8.f);
  BOOST_TEST(sdp.energy == 3.5f);
  // Tolerance: the average is updated photon by photon in single precision.
  BOOST_TEST(static_cast<double>(sdp.x) == 3., tt::tolerance(1e-5));
  BOOST_TEST(static_cast<double>(sdp.y) == 6., tt::tolerance(1e-5));
  BOOST_TEST(static_cast<double>(sdp.z) == 9., tt::tolerance(1e-5));
}

BOOST_AUTO_TEST_CASE(records_hold_the_middle_of_the_step_not_its_end_issue7)
{
  Rig rig{1};
  rig.direct = {1.};

  auto const result = rig.run({makeDeposit(1, 1., {1., 2., 3.}, {3., 6., 11.}, 0., 1, 1.)});

  // L433 gives the records (2, 4, 7); full photons take End() (L594).
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  auto const& entries = result.backtrackerRecords[0].timePDclockSDPsMap();
  BOOST_REQUIRE_EQUAL(entries.size(), 1u);
  BOOST_REQUIRE_EQUAL(entries[0].second.size(), 1u);
  BOOST_TEST(entries[0].second[0].x == 2.f);
  BOOST_TEST(entries[0].second[0].y == 4.f);
  BOOST_TEST(entries[0].second[0].z == 7.f);
}

BOOST_AUTO_TEST_CASE(photons_without_energy_are_counted_but_not_recorded_issue8)
{
  Rig rig{1};
  rig.direct = {1.};
  geo::Point_t const point{50., 0., 0.};

  auto const result = rig.run({makeDeposit(2, 1., point, point, 0., 1, 0.)});

  // L539 counts the photons; AddScintillationPhotonsToMap (L718) logs an error
  // and returns for an energy of 0.
  BOOST_REQUIRE_EQUAL(result.photonsLite.size(), 1u);
  BOOST_CHECK(result.photonsLite[0].DetectedPhotons == (Counts{{10, 2}}));
  for (auto const& record : result.backtrackerRecords)
    BOOST_TEST(record.timePDclockSDPsMap().empty());
}

BOOST_AUTO_TEST_CASE(record_is_made_for_a_detector_with_no_accepted_photon_quirk)
{
  Rig rig{1};
  rig.direct = {1.};
  geo::Point_t const point{50., 0., 0.};

  auto const result = rig.run({makeDeposit(2, 1., point, point, 0., 1, 0.)});

  // L711-714 creates the helper before the photon is refused, and L656-658 makes
  // a record from every helper.
  BOOST_REQUIRE_EQUAL(result.backtrackerRecords.size(), 1u);
  BOOST_TEST(result.backtrackerRecords[0].OpDetNum() == 0);
  BOOST_TEST(result.backtrackerRecords[0].timePDclockSDPsMap().empty());
}
