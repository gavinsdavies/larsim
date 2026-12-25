/**
 * @file   PDFastSimPVSAlg_test.cc
 * @brief  Characterization tests for `phot::SimulatePhotonsPVS()` and `phot::AddOpDetBTR()`.
 * @see    `larsim/PhotonPropagation/PDFastSimPVSAlg.h`
 *
 * The tests pin what `PDFastSimPVS_module.cc` did before the algorithm was extracted from it.
 * "orig Lnnn" is a line of that module at commit c9e1e33480fe08d319d9e764baefbfec4b1caae9
 * (larsim v11_01_02). Expected values were traced from those lines.
 *
 * The visibilities, the random sources and the propagation times are scripted here, so no
 * service, geometry or photon library is needed.
 */

// Boost libraries
#define BOOST_TEST_MODULE (PDFastSimPVSAlg_test)
#include "boost/test/unit_test.hpp"

// LArSoft libraries
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardataobj/Simulation/OpDetBacktrackerRecord.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "lardataobj/Simulation/SimPhotons.h"
#include "larsim/PhotonPropagation/PDFastSimPVSAlg.h"
#include "larsim/PhotonPropagation/PhotonVisibilityTypes.h"
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"

#include "CLHEP/Units/SystemOfUnits.h"

// C/C++ standard libraries
#include <cmath>
#include <cstddef>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace tt = boost::test_tools;

//------------------------------------------------------------------------------
namespace {

  /// Calls to the sources, in the order in which they were made.
  using Log = std::vector<std::string>;

  /// Returns the scripted times in order, and 0 once a script is used up.
  class ScriptedScintTime : public phot::ScintTime {
  public:
    explicit ScriptedScintTime(Log& log) : fLog(log) {}

    void initRand(CLHEP::HepRandomEngine&) override {}
    void GenScintTime(bool, CLHEP::HepRandomEngine&) override {}

    double fastScintTime() override
    {
      fLog.push_back("fast");
      return next(fast);
    }

    double slowScintTime() override
    {
      fLog.push_back("slow");
      return next(slow);
    }

    std::deque<double> fast;
    std::deque<double> slow;

  private:
    static double next(std::deque<double>& script)
    {
      if (script.empty()) return 0.;
      double const value = script.front();
      script.pop_front();
      return value;
    }

    Log& fLog;
  };

  /**
   * The visibilities and random sources given to the algorithm.
   *
   * Channel `i` has the `i`-th visibility. A point with negative x has no direct light entry
   * in the "library". The propagation time of the `i`-th photon of a call is `10 (i+1)` ns.
   */
  struct Sources {
    Sources(std::vector<float> directVisibility, std::vector<float> reflectedVisibility)
      : direct(std::move(directVisibility))
      , reflected(std::move(reflectedVisibility))
      , channelMap(direct.size())
      , buffer(direct.size())
    {
      std::iota(channelMap.begin(), channelMap.end(), 0);
    }

    std::vector<float> direct;
    std::vector<float> reflected;
    std::vector<int> channelMap;
    std::vector<float> buffer; ///< the one buffer of all lookups, if `sharedBuffer` is set
    bool sharedBuffer = false;

    Log log;
    std::deque<long> counts;               ///< what the Poisson source returns
    std::vector<double> means;             ///< what the Poisson source was asked
    std::vector<double> lookupPoints;      ///< x, y, z of each visibility lookup
    std::vector<double> propagationPoints; ///< x, y, z of each propagation time request
    ScriptedScintTime scint{log};

    phot::MappedCounts_t view(float const* data) const
    {
      return {data, std::cref(channelMap), channelMap.size()};
    }

    phot::VisibilityLookup visibility()
    {
      return [this](geo::Point_t const& point, bool isReflected) {
        log.push_back(isReflected ? "lookup reflected" : "lookup direct");
        lookupPoints.push_back(point.X());
        lookupPoints.push_back(point.Y());
        lookupPoints.push_back(point.Z());
        if (!isReflected && point.X() < 0.) return view(nullptr);
        std::vector<float> const& values = isReflected ? reflected : direct;
        if (values.empty()) return view(nullptr); // no entry for this kind of light
        if (!sharedBuffer) return view(values.data());
        for (std::size_t i = 0; i < buffer.size(); ++i)
          buffer[i] = values[i];
        return view(buffer.data());
      };
    }

    phot::PoissonSampler poisson()
    {
      return [this](double mean) {
        log.push_back("poisson");
        means.push_back(mean);
        BOOST_REQUIRE(!counts.empty());
        long const count = counts.front();
        counts.pop_front();
        return count;
      };
    }

    phot::PropagationTimeSampler propagation()
    {
      return [this](std::vector<double>& arrivalTimes,
                    geo::Point_t const& x0,
                    std::size_t channel,
                    bool isReflected) {
        std::string call = "propagation ch";
        call += std::to_string(channel);
        call += isReflected ? " reflected n" : " direct n";
        call += std::to_string(arrivalTimes.size());
        log.push_back(call);
        propagationPoints.push_back(x0.X());
        propagationPoints.push_back(x0.Y());
        propagationPoints.push_back(x0.Z());
        for (std::size_t i = 0; i < arrivalTimes.size(); ++i)
          arrivalTimes[i] = 10. * (i + 1);
      };
    }

    /// Runs the algorithm; as in the module, the sampler is empty without propagation times.
    phot::PDFastSimPVSResult run(phot::PDFastSimPVSConfig const& cfg,
                                 std::vector<sim::SimEnergyDeposit> const& edeps)
    {
      phot::PropagationTimeSampler propagationTime;
      if (cfg.includePropTime) propagationTime = propagation();
      return phot::SimulatePhotonsPVS(
        cfg, edeps, visibility(), poisson(), scint, propagationTime);
    }
  };

  /// Both components, lite photons, no propagation time, direct light only.
  phot::PDFastSimPVSConfig config(std::size_t nChannels)
  {
    return {.doFastComponent = true,
            .doSlowComponent = true,
            .includePropTime = false,
            .useLitePhotons = true,
            .storeReflected = false,
            .nOpChannels = nChannels};
  }

  /**
   * The algorithm reads: number of photons, fast fraction (through `NumFPhotons()` and
   * `NumSPhotons()`), energy, start and end position, start time and track ID.
   */
  sim::SimEnergyDeposit makeEdep(int nPhotons,
                                 double fastFraction,
                                 double energy,
                                 int trackID,
                                 double startTime = 0.,
                                 geo::Point_t const& start = {0., 0., 0.},
                                 geo::Point_t const& end = {0., 0., 0.})
  {
    return {nPhotons, 0, fastFraction, energy, start, end, startTime, startTime, trackID};
  }

  std::vector<int> channelsOf(std::vector<sim::OpDetBacktrackerRecord> const& records)
  {
    std::vector<int> channels;
    for (auto const& record : records)
      channels.push_back(record.OpDetNum());
    return channels;
  }

  std::vector<int> channelsOf(std::vector<sim::SimPhotonsLite> const& collection)
  {
    std::vector<int> channels;
    for (auto const& photons : collection)
      channels.push_back(photons.OpChannel);
    return channels;
  }

  std::vector<int> channelsOf(std::vector<sim::SimPhotons> const& collection)
  {
    std::vector<int> channels;
    for (auto const& photons : collection)
      channels.push_back(photons.fOpChannel);
    return channels;
  }

  std::vector<double> timesOf(sim::OpDetBacktrackerRecord const& record)
  {
    std::vector<double> times;
    for (auto const& entry : record.timePDclockSDPsMap())
      times.push_back(entry.first);
    return times;
  }

  std::vector<float> timesOf(sim::SimPhotons const& photons)
  {
    std::vector<float> times;
    for (auto const& photon : photons)
      times.push_back(photon.Time);
    return times;
  }

} // local namespace

//------------------------------------------------------------------------------
//--- random call order
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(call_order_is_per_channel_and_direct_before_reflected)
{
  Sources src{{0.5f, 0.25f}, {0.125f, 0.75f}};
  auto cfg = config(2);
  cfg.includePropTime = true;
  cfg.storeReflected = true;
  src.counts = {1, 2, 2, 1, 1, 1, 1, 1};

  // 8 photons, fast fraction 0.25: 2 fast and 6 slow (orig L205-206)
  src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L211-217: direct lookup, then reflected. L236-237: all channels of direct light,
  // then all of reflected light. Per channel: fast Poisson, slow Poisson (L243-246),
  // propagation times for fast plus slow (L254-255), fast times (L262-264), slow (L277-279).
  Log const expected{"lookup direct", "lookup reflected",
                     "poisson", "poisson", "propagation ch0 direct n3", "fast", "slow", "slow",
                     "poisson", "poisson", "propagation ch1 direct n3", "fast", "fast", "slow",
                     "poisson", "poisson", "propagation ch0 reflected n2", "fast", "slow",
                     "poisson", "poisson", "propagation ch1 reflected n2", "fast", "slow"};
  BOOST_TEST(src.log == expected, tt::per_element());

  // orig L239, L244, L246: number of photons of the component times the visibility
  std::vector<double> const means{1.0, 3.0, 0.5, 1.5, 0.25, 0.75, 1.5, 4.5};
  BOOST_TEST(src.means == means, tt::per_element());
  BOOST_TEST(src.counts.empty());
}

BOOST_AUTO_TEST_CASE(disabled_fast_component_is_still_drawn_and_has_propagation_times)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.includePropTime = true;
  cfg.doFastComponent = false;
  src.counts = {2, 3};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L243-246 do not look at the component flags; L254 counts both components;
  // L261 skips the fast times only
  Log const expected{
    "lookup direct", "poisson", "poisson", "propagation ch0 direct n5", "slow", "slow", "slow"};
  BOOST_TEST(src.log == expected, tt::per_element());
  std::vector<double> const means{1.0, 3.0};
  BOOST_TEST(src.means == means, tt::per_element());

  // orig L280: slow photon i takes transport_time[2 + i] = 30, 40, 50
  std::map<int, int> const times{{30, 1}, {40, 1}, {50, 1}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
}

BOOST_AUTO_TEST_CASE(disabled_slow_component_is_still_drawn_and_has_propagation_times)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.includePropTime = true;
  cfg.doSlowComponent = false;
  src.counts = {2, 3};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L243-246, L254, L276: as above, with the slow times skipped
  Log const expected{
    "lookup direct", "poisson", "poisson", "propagation ch0 direct n5", "fast", "fast"};
  BOOST_TEST(src.log == expected, tt::per_element());

  // orig L265: fast photon i takes transport_time[i] = 10, 20
  std::map<int, int> const times{{10, 1}, {20, 1}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
}

BOOST_AUTO_TEST_CASE(channel_detecting_only_a_disabled_component_is_skipped)
{
  Sources src{{0.5f, 0.5f}, {}};
  auto cfg = config(2);
  cfg.includePropTime = true;
  cfg.doSlowComponent = false;
  src.counts = {0, 3, 1, 0};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L247-249: channel 0 has slow photons only, and slow is off: no times, no record
  Log const expected{"lookup direct",
                     "poisson",
                     "poisson",
                     "poisson",
                     "poisson",
                     "propagation ch1 direct n1",
                     "fast"};
  BOOST_TEST(src.log == expected, tt::per_element());
  BOOST_TEST(result.photonsLite.at(0).DetectedPhotons.empty());
  std::vector<int> const records{1};
  BOOST_TEST(channelsOf(result.backtrackerRecords) == records, tt::per_element());
}

BOOST_AUTO_TEST_CASE(channel_with_no_detected_photons_has_no_times_and_no_record)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.includePropTime = true;
  src.counts = {0, 0};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L247-249: nothing detected, so the loop goes to the next channel
  Log const expected{"lookup direct", "poisson", "poisson"};
  BOOST_TEST(src.log == expected, tt::per_element());
  BOOST_TEST(result.photonsLite.at(0).DetectedPhotons.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
}

BOOST_AUTO_TEST_CASE(component_without_photons_is_not_drawn)
{
  Sources src{{0.5f}, {}};
  src.counts = {1, 1};

  // first deposit: 8 fast, 0 slow; second: 0 fast, 8 slow
  src.run(config(1), {makeEdep(8, 1.0, 2.0, 7), makeEdep(8, 0.0, 2.0, 7)});

  // orig L244, L246: a component with no photons gives 0 without a call to the source
  Log const expected{
    "lookup direct", "poisson", "fast", "lookup direct", "poisson", "slow"};
  BOOST_TEST(src.log == expected, tt::per_element());
  std::vector<double> const means{4.0, 4.0};
  BOOST_TEST(src.means == means, tt::per_element());
}

BOOST_AUTO_TEST_CASE(poisson_means_use_the_float_visibilities)
{
  Sources src{{0.1f}, {0.3f}};
  auto cfg = config(1);
  cfg.storeReflected = true;
  src.counts = {0, 0, 0, 0};

  src.run(cfg, {makeEdep(1000, 0.25, 2.0, 7)});

  // orig L239: the float visibility becomes a double; L244, L246: int times that double.
  // 250 fast and 750 slow photons.
  double const direct = static_cast<double>(0.1f);
  double const reflected = static_cast<double>(0.3f);
  std::vector<double> const means{250 * direct, 750 * direct, 250 * reflected, 750 * reflected};
  BOOST_TEST(src.means == means, tt::per_element());
  BOOST_TEST(src.means.at(0) != 25.0); // not the value for a visibility of exactly 0.1
}

BOOST_AUTO_TEST_CASE(visibility_below_1e_minus_9_draws_nothing)
{
  // the float closest to 1e-9 is below 1e-9; the next float is above it
  float const below = 1e-9f;
  float const above = std::nextafter(below, 1.0f);
  BOOST_REQUIRE(static_cast<double>(below) < 1e-9);
  BOOST_REQUIRE(static_cast<double>(above) > 1e-9);

  Sources src{{0.0f, below, above}, {}};
  src.counts = {0, 0};

  auto const result = src.run(config(3), {makeEdep(1000, 0.5, 2.0, 7)});

  // orig L240: only channel 2 passes the threshold
  Log const expected{"lookup direct", "poisson", "poisson"};
  BOOST_TEST(src.log == expected, tt::per_element());
  double const mean = 500 * static_cast<double>(above);
  std::vector<double> const means{mean, mean};
  BOOST_TEST(src.means == means, tt::per_element());
  BOOST_TEST(result.backtrackerRecords.empty());
}

//------------------------------------------------------------------------------
//--- skipped deposits
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(deposit_without_enabled_photons_makes_no_lookup)
{
  // orig L207: no photons at all
  Sources none{{0.5f}, {0.5f}};
  auto cfg = config(1);
  cfg.storeReflected = true;
  auto const result = none.run(cfg, {makeEdep(0, 0.25, 2.0, 7)});
  BOOST_TEST(none.log.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());

  // orig L207: only fast photons, and fast is off
  Sources fastOnly{{0.5f}, {}};
  auto noFast = config(1);
  noFast.doFastComponent = false;
  fastOnly.run(noFast, {makeEdep(8, 1.0, 2.0, 7)});
  BOOST_TEST(fastOnly.log.empty());

  // orig L207: only slow photons, and slow is off
  Sources slowOnly{{0.5f}, {}};
  auto noSlow = config(1);
  noSlow.doSlowComponent = false;
  slowOnly.run(noSlow, {makeEdep(8, 0.0, 2.0, 7)});
  BOOST_TEST(slowOnly.log.empty());
}

BOOST_AUTO_TEST_CASE(position_without_library_entry_is_skipped_and_later_deposits_processed)
{
  Sources src{{0.5f}, {}};
  src.counts = {1};
  geo::Point_t const outside{-1., 0., 0.};
  geo::Point_t const inside{1., 0., 0.};

  auto const result = src.run(config(1),
                              {makeEdep(8, 1.0, 2.0, 1, 0., outside, outside),
                               makeEdep(8, 1.0, 2.0, 2, 0., inside, inside)});

  // orig L219-224: the first deposit is skipped with `continue`, the loop goes on
  Log const expected{"lookup direct", "lookup direct", "poisson", "fast"};
  BOOST_TEST(src.log == expected, tt::per_element());
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  auto const& entries = result.backtrackerRecords.front().timePDclockSDPsMap();
  BOOST_REQUIRE(entries.size() == 1u);
  BOOST_REQUIRE(entries.front().second.size() == 1u);
  BOOST_TEST(entries.front().second.front().trackID == 2);
}

BOOST_AUTO_TEST_CASE(missing_direct_entry_skips_the_deposit_after_both_lookups)
{
  Sources src{{0.5f}, {0.5f}};
  auto cfg = config(1);
  cfg.storeReflected = true;
  geo::Point_t const outside{-1., 0., 0.};

  auto const result = src.run(cfg, {makeEdep(8, 1.0, 2.0, 1, 0., outside, outside)});

  // orig L211-214 before L219: the reflected lookup is made, then the deposit is dropped,
  // although reflected light had an entry
  Log const expected{"lookup direct", "lookup reflected"};
  BOOST_TEST(src.log == expected, tt::per_element());
  BOOST_TEST(result.photonsLiteReflected.at(0).DetectedPhotons.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

BOOST_AUTO_TEST_CASE(missing_both_entries_skips_the_deposit_before_any_read)
{
  Sources src{{0.5f}, {}}; // no reflected entry anywhere
  auto cfg = config(1);
  cfg.storeReflected = true;
  geo::Point_t const outside{-1., 0., 0.};

  auto const result = src.run(cfg, {makeEdep(8, 1.0, 2.0, 1, 0., outside, outside)});

  // orig L215-216 only warns about the reflected entry; L219-224 then skips the deposit,
  // so the missing visibilities are never read at L239
  Log const expected{"lookup direct", "lookup reflected"};
  BOOST_TEST(src.log == expected, tt::per_element());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

//------------------------------------------------------------------------------
//--- times
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(without_propagation_time_the_empty_sampler_is_not_called)
{
  auto cfg = config(1);
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(8, 0.25, 2.0, 7, 100.)};

  // `run()` passes an empty function here; a call would throw std::bad_function_call
  Sources lite{{0.5f}, {}};
  lite.counts = {1, 1};
  lite.scint.fast = {1.};
  lite.scint.slow = {20.};
  auto const liteResult = lite.run(cfg, edeps);

  // orig L253, L264-265, L279-280: start time plus scintillation time only
  std::map<int, int> const times{{101, 1}, {120, 1}};
  BOOST_CHECK(liteResult.photonsLite.at(0).DetectedPhotons == times);

  cfg.useLitePhotons = false;
  Sources full{{0.5f}, {}};
  full.counts = {1, 1};
  full.scint.fast = {1.};
  full.scint.slow = {20.};
  auto const fullResult = full.run(cfg, edeps);

  // orig L311-313, L322-324
  std::vector<float> const fullTimes{101.f, 120.f};
  BOOST_TEST(timesOf(fullResult.photons.at(0)) == fullTimes, tt::per_element());
}

BOOST_AUTO_TEST_CASE(slow_photons_take_the_propagation_times_after_the_fast_ones)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.includePropTime = true;
  src.counts = {2, 3};
  src.scint.fast = {1., 2.};
  src.scint.slow = {100., 200., 300.};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7, 1000.)});

  // orig L264-265: 1000 + 1 + 10, 1000 + 2 + 20
  // orig L279-280: transport_time[2 + i]: 1000 + 100 + 30, + 200 + 40, + 300 + 50
  std::map<int, int> const times{{1011, 1}, {1022, 1}, {1130, 1}, {1240, 1}, {1350, 1}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
  std::vector<double> const recordTimes{1011., 1022., 1130., 1240., 1350.};
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  BOOST_TEST(timesOf(result.backtrackerRecords.front()) == recordTimes, tt::per_element());
}

BOOST_AUTO_TEST_CASE(lite_times_are_rounded_half_away_from_zero)
{
  Sources src{{0.5f}, {}};
  src.counts = {8};
  src.scint.fast = {0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1.25, -0.25};

  auto const result = src.run(config(1), {makeEdep(8, 1.0, 2.0, 7)});

  // orig L268: std::round, then the cast: 1, 2, 3, -1, -2, -3, 1, 0
  std::map<int, int> const times{{-3, 1}, {-2, 1}, {-1, 1}, {0, 1}, {1, 2}, {2, 1}, {3, 1}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
  std::vector<double> const recordTimes{-3., -2., -1., 0., 1., 2., 3.};
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  BOOST_TEST(timesOf(result.backtrackerRecords.front()) == recordTimes, tt::per_element());

  // orig L264-268: the sum is rounded, not its terms: 1000.25 + 0.25 gives 1001
  Sources sum{{0.5f}, {}};
  sum.counts = {1};
  sum.scint.fast = {0.25};
  auto const summed = sum.run(config(1), {makeEdep(8, 1.0, 2.0, 7, 1000.25)});
  std::map<int, int> const summedTimes{{1001, 1}};
  BOOST_CHECK(summed.photonsLite.at(0).DetectedPhotons == summedTimes);
}

BOOST_AUTO_TEST_CASE(lite_times_above_the_int_maximum_are_clamped)
{
  constexpr int Max = std::numeric_limits<int>::max();
  Sources src{{0.5f}, {}};
  src.counts = {4};
  src.scint.fast = {Max - 1.0, static_cast<double>(Max), 3.0e9,
                    std::numeric_limits<double>::infinity()};

  auto const result = src.run(config(1), {makeEdep(8, 1.0, 2.0, 7)});

  // orig L266-268: only a time above the maximum is replaced; the maximum itself converts
  std::map<int, int> const times{{Max - 1, 1}, {Max, 3}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
  std::vector<double> const recordTimes{Max - 1.0, static_cast<double>(Max)};
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  BOOST_TEST(timesOf(result.backtrackerRecords.front()) == recordTimes, tt::per_element());
}

//------------------------------------------------------------------------------
//--- collections and records
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(lite_collections_number_every_channel_even_when_empty)
{
  Sources src{{0.5f, 0.5f, 0.5f}, {}};

  auto const result = src.run(config(3), {});

  // orig L177-183: both collections are sized and numbered, also with reflected light off
  std::vector<int> const channels{0, 1, 2};
  BOOST_TEST(channelsOf(result.photonsLite) == channels, tt::per_element());
  BOOST_TEST(channelsOf(result.photonsLiteReflected) == channels, tt::per_element());
  for (auto const& photons : result.photonsLite)
    BOOST_TEST(photons.DetectedPhotons.empty());
  for (auto const& photons : result.photonsLiteReflected)
    BOOST_TEST(photons.DetectedPhotons.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
  BOOST_TEST(result.photons.empty());
  BOOST_TEST(result.photonsReflected.empty());
  BOOST_TEST(src.log.empty());
}

BOOST_AUTO_TEST_CASE(full_collections_number_every_channel_even_when_empty)
{
  Sources src{{0.5f, 0.5f, 0.5f}, {}};
  auto cfg = config(3);
  cfg.useLitePhotons = false;

  auto const result = src.run(cfg, {});

  // orig L185-191
  std::vector<int> const channels{0, 1, 2};
  BOOST_TEST(channelsOf(result.photons) == channels, tt::per_element());
  BOOST_TEST(channelsOf(result.photonsReflected) == channels, tt::per_element());
  for (auto const& photons : result.photons)
    BOOST_TEST(photons.empty());
  for (auto const& photons : result.photonsReflected)
    BOOST_TEST(photons.empty());
  BOOST_TEST(result.photonsLite.empty());
  BOOST_TEST(result.photonsLiteReflected.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

BOOST_AUTO_TEST_CASE(records_are_in_order_of_first_detection)
{
  Sources src{{0.5f, 0.5f, 0.5f, 0.5f}, {}};
  // track 7 is detected on channel 3; track 8 on channels 1 and 3
  src.counts = {0, 0, 0, 1, 0, 1, 0, 1};

  auto const result = src.run(config(4), {makeEdep(8, 1.0, 2.0, 7), makeEdep(8, 1.0, 2.0, 8)});

  // orig L358-360: a new channel is appended; L363-369: a known one is merged in place
  std::vector<int> const records{3, 1};
  BOOST_TEST(channelsOf(result.backtrackerRecords) == records, tt::per_element());
  BOOST_REQUIRE(result.backtrackerRecords.size() == 2u);

  auto const& third = result.backtrackerRecords[0].timePDclockSDPsMap();
  BOOST_REQUIRE(third.size() == 1u);
  BOOST_REQUIRE(third.front().second.size() == 2u);
  BOOST_TEST(third.front().second[0].trackID == 7);
  BOOST_TEST(third.front().second[1].trackID == 8);

  auto const& first = result.backtrackerRecords[1].timePDclockSDPsMap();
  BOOST_REQUIRE(first.size() == 1u);
  BOOST_REQUIRE(first.front().second.size() == 1u);
  BOOST_TEST(first.front().second[0].trackID == 8);

  // the photon collection stays in channel order (orig L272)
  std::map<int, int> const two{{0, 2}};
  BOOST_CHECK(result.photonsLite.at(3).DetectedPhotons == two);
}

BOOST_AUTO_TEST_CASE(same_track_and_time_from_two_deposits_merge_with_weighted_position)
{
  Sources src{{0.5f}, {}};
  src.counts = {1, 3};
  geo::Point_t const origin{0., 0., 0.};
  geo::Point_t const away{4., 8., 12.};

  auto const result = src.run(config(1),
                              {makeEdep(8, 1.0, 2.0, 7, 0., origin, origin),
                               makeEdep(8, 1.0, 4.0, 7, 0., away, away)});

  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  auto const& entries = result.backtrackerRecords.front().timePDclockSDPsMap();
  BOOST_REQUIRE(entries.size() == 1u);
  BOOST_REQUIRE(entries.front().second.size() == 1u);
  auto const& sdp = entries.front().second.front();

  // orig L229: 2/8 = 0.25 and 4/8 = 0.5 MeV per detected photon. L368-369 with
  // OpDetBacktrackerRecord::AddScintillationPhotons(): 1 + 3 photons, 0.25 + 1.5 MeV,
  // position averaged with the photon numbers as weights
  BOOST_TEST(sdp.numPhotons == 4.f);
  BOOST_TEST(sdp.energy == 1.75f);
  BOOST_TEST(sdp.x == 3.f);
  BOOST_TEST(sdp.y == 6.f);
  BOOST_TEST(sdp.z == 9.f);
}

BOOST_AUTO_TEST_CASE(add_opdet_btr_appends_new_channels_and_merges_known_ones)
{
  double const origin[3] = {0., 0., 0.};
  double const far[3] = {4., 8., 12.};
  double const other[3] = {1., 2., 3.};
  double const early[3] = {5., 6., 7.};

  sim::OpDetBacktrackerRecord first(2);
  first.AddScintillationPhotons(5, 10., 1., origin, 1.0);
  sim::OpDetBacktrackerRecord second(0);
  second.AddScintillationPhotons(9, 3., 2., other, 0.5);
  sim::OpDetBacktrackerRecord third(2);
  third.AddScintillationPhotons(5, 10., 3., far, 2.0);
  third.AddScintillationPhotons(6, 10., 1., other, 0.5);
  third.AddScintillationPhotons(5, 7., 1., early, 0.25);

  std::vector<sim::OpDetBacktrackerRecord> records;
  std::vector<int> channelMap(3, -1);
  phot::AddOpDetBTR(records, channelMap, first);
  phot::AddOpDetBTR(records, channelMap, second);
  phot::AddOpDetBTR(records, channelMap, third);

  // orig L357-360: channels 2 and 0 are appended in call order, and the map keeps the index
  std::vector<int> const channels{2, 0};
  BOOST_TEST(channelsOf(records) == channels, tt::per_element());
  std::vector<int> const expectedMap{1, -1, 0};
  BOOST_TEST(channelMap == expectedMap, tt::per_element());

  // orig L363-370: each entry of the third record is added to the first one
  BOOST_REQUIRE(records.size() == 2u);
  std::vector<double> const times{7., 10.};
  BOOST_TEST(timesOf(records.front()) == times, tt::per_element());
  auto const& entries = records.front().timePDclockSDPsMap();
  BOOST_REQUIRE(entries.size() == 2u);

  BOOST_REQUIRE(entries[0].second.size() == 1u);
  auto const& added = entries[0].second[0];
  BOOST_TEST(added.trackID == 5);
  BOOST_TEST(added.numPhotons == 1.f);
  BOOST_TEST(added.energy == 0.25f);
  BOOST_TEST(added.x == 5.f);
  BOOST_TEST(added.y == 6.f);
  BOOST_TEST(added.z == 7.f);

  BOOST_REQUIRE(entries[1].second.size() == 2u);
  auto const& merged = entries[1].second[0];
  BOOST_TEST(merged.trackID == 5);
  BOOST_TEST(merged.numPhotons == 4.f);
  BOOST_TEST(merged.energy == 3.f);
  BOOST_TEST(merged.x == 3.f);
  BOOST_TEST(merged.y == 6.f);
  BOOST_TEST(merged.z == 9.f);
  auto const& appended = entries[1].second[1];
  BOOST_TEST(appended.trackID == 6);
  BOOST_TEST(appended.numPhotons == 1.f);
  BOOST_TEST(appended.energy == 0.5f);
  BOOST_TEST(appended.x == 1.f);
  BOOST_TEST(appended.y == 2.f);
  BOOST_TEST(appended.z == 3.f);
}

BOOST_AUTO_TEST_CASE(lite_records_use_the_midpoint_and_the_energy_share_of_all_photons)
{
  Sources src{{0.5f}, {0.5f}};
  auto cfg = config(1);
  cfg.includePropTime = true;
  cfg.storeReflected = true;
  cfg.doFastComponent = false;
  src.counts = {2, 3, 0, 0};
  geo::Point_t const start{0., 0., 0.};
  geo::Point_t const end{2., 4., 6.};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7, 0., start, end)});

  // orig L209-214: both lookups at the midpoint; L232, L255: propagation from it too
  std::vector<double> const lookups{1., 2., 3., 1., 2., 3.};
  BOOST_TEST(src.lookupPoints == lookups, tt::per_element());
  std::vector<double> const origin{1., 2., 3.};
  BOOST_TEST(src.propagationPoints == origin, tt::per_element());

  // orig L228-229: 2 MeV over all 8 photons, also with the fast component off.
  // L280: the 3 slow photons take transport_time[2..4], so they are at 30, 40 and 50 ns
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  std::vector<double> const times{30., 40., 50.};
  BOOST_TEST(timesOf(result.backtrackerRecords.front()) == times, tt::per_element());
  for (auto const& entry : result.backtrackerRecords.front().timePDclockSDPsMap()) {
    BOOST_REQUIRE(entry.second.size() == 1u);
    auto const& sdp = entry.second.front();
    BOOST_TEST(sdp.trackID == 7);
    BOOST_TEST(sdp.numPhotons == 1.f);
    BOOST_TEST(sdp.energy == 0.25f);
    BOOST_TEST(sdp.x == 1.f);
    BOOST_TEST(sdp.y == 2.f);
    BOOST_TEST(sdp.z == 3.f);
  }
}

BOOST_AUTO_TEST_CASE(photons_without_energy_are_counted_but_not_recorded_issue11)
{
  Sources src{{0.5f}, {}};
  src.counts = {2};

  auto const result = src.run(config(1), {makeEdep(8, 1.0, 0.0, 7)});

  // orig L269-273: the photon is counted, then given to the record with energy 0, which
  // AddScintillationPhotons() rejects. L294, L358-360: the empty record is still stored
  std::map<int, int> const times{{0, 2}};
  BOOST_CHECK(result.photonsLite.at(0).DetectedPhotons == times);
  BOOST_REQUIRE(result.backtrackerRecords.size() == 1u);
  BOOST_TEST(result.backtrackerRecords.front().OpDetNum() == 0);
  BOOST_TEST(result.backtrackerRecords.front().timePDclockSDPsMap().empty());
}

//------------------------------------------------------------------------------
//--- reflected light
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(reflected_light_fills_its_own_collections_and_records)
{
  Sources src{{0.0f, 0.5f}, {0.5f, 0.5f}};
  auto cfg = config(2);
  cfg.storeReflected = true;
  src.counts = {1, 2, 3};
  src.scint.fast = {100., 200., 201., 300., 301., 302.};

  auto const result = src.run(cfg, {makeEdep(8, 1.0, 2.0, 7)});

  // orig L211-214: direct lookup first; L236-237: direct channel 1, then reflected 0 and 1
  Log const expected{"lookup direct",
                     "lookup reflected",
                     "poisson",
                     "fast",
                     "poisson",
                     "fast",
                     "fast",
                     "poisson",
                     "fast",
                     "fast",
                     "fast"};
  BOOST_TEST(src.log == expected, tt::per_element());

  // orig L269-272
  std::map<int, int> const direct1{{100, 1}};
  std::map<int, int> const reflected0{{200, 1}, {201, 1}};
  std::map<int, int> const reflected1{{300, 1}, {301, 1}, {302, 1}};
  BOOST_TEST(result.photonsLite.at(0).DetectedPhotons.empty());
  BOOST_CHECK(result.photonsLite.at(1).DetectedPhotons == direct1);
  BOOST_CHECK(result.photonsLiteReflected.at(0).DetectedPhotons == reflected0);
  BOOST_CHECK(result.photonsLiteReflected.at(1).DetectedPhotons == reflected1);

  // orig L291-294: one record list and one channel map for each
  std::vector<int> const directRecords{1};
  std::vector<int> const reflectedRecords{0, 1};
  BOOST_TEST(channelsOf(result.backtrackerRecords) == directRecords, tt::per_element());
  BOOST_TEST(channelsOf(result.backtrackerRecordsReflected) == reflectedRecords,
             tt::per_element());
}

BOOST_AUTO_TEST_CASE(direct_light_reads_the_shared_buffer_after_the_reflected_lookup_issue1)
{
  Sources src{{0.5f, 0.5f}, {0.25f, 0.0f}};
  src.sharedBuffer = true;
  auto cfg = config(2);
  cfg.storeReflected = true;
  src.counts = {1, 1};

  auto const result = src.run(cfg, {makeEdep(8, 1.0, 2.0, 7)});

  // orig L211-214 fill the same memory twice before L239 reads it: direct light sees the
  // reflected values, 0.25 on channel 0 and nothing on channel 1
  std::vector<double> const means{2.0, 2.0};
  BOOST_TEST(src.means == means, tt::per_element());
  std::vector<int> const records{0};
  BOOST_TEST(channelsOf(result.backtrackerRecords) == records, tt::per_element());
  BOOST_TEST(channelsOf(result.backtrackerRecordsReflected) == records, tt::per_element());
}

//------------------------------------------------------------------------------
//--- full photons
//------------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(full_photons_store_the_end_position_issue8_and_fixed_energies_issue9)
{
  Sources src{{0.5f}, {0.5f}};
  auto cfg = config(1);
  cfg.useLitePhotons = false;
  cfg.includePropTime = true;
  cfg.storeReflected = true;
  src.counts = {2, 1, 1, 1};
  src.scint.fast = {5., 4., 7.};
  src.scint.slow = {1., 2.};
  geo::Point_t const start{0., 0., 0.};
  geo::Point_t const end{2., 4., 6.};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7, 1000., start, end)});

  // orig L311-313, L322-324: fast photons, then slow ones, not sorted by time
  BOOST_REQUIRE(result.photons.size() == 1u);
  BOOST_REQUIRE(result.photonsReflected.size() == 1u);
  std::vector<float> const direct{1015.f, 1024.f, 1031.f};
  std::vector<float> const reflected{1017.f, 1022.f};
  BOOST_TEST(timesOf(result.photons[0]) == direct, tt::per_element());
  BOOST_TEST(timesOf(result.photonsReflected[0]) == reflected, tt::per_element());

  // orig L300-302, L306; FinalLocalPosition is never set
  for (auto const& photon : result.photons[0]) {
    BOOST_TEST(!photon.SetInSD);
    BOOST_TEST(photon.InitialPosition.X() == 2.);
    BOOST_TEST(photon.InitialPosition.Y() == 4.);
    BOOST_TEST(photon.InitialPosition.Z() == 6.);
    BOOST_TEST(photon.FinalLocalPosition.X() == 0.);
    BOOST_TEST(photon.FinalLocalPosition.Y() == 0.);
    BOOST_TEST(photon.FinalLocalPosition.Z() == 0.);
    BOOST_TEST(photon.MotherTrackID == 7);
    BOOST_TEST(photon.Energy == static_cast<float>(9.7 * CLHEP::eV));
  }
  // orig L300-304
  for (auto const& photon : result.photonsReflected[0]) {
    BOOST_TEST(!photon.SetInSD);
    BOOST_TEST(photon.InitialPosition.X() == 2.);
    BOOST_TEST(photon.InitialPosition.Y() == 4.);
    BOOST_TEST(photon.InitialPosition.Z() == 6.);
    BOOST_TEST(photon.MotherTrackID == 7);
    BOOST_TEST(photon.Energy == static_cast<float>(2.9 * CLHEP::eV));
  }

  // orig L259, L298: full mode makes no lite photons and no records
  BOOST_TEST(result.photonsLite.empty());
  BOOST_TEST(result.photonsLiteReflected.empty());
  BOOST_TEST(result.backtrackerRecords.empty());
  BOOST_TEST(result.backtrackerRecordsReflected.empty());
}

BOOST_AUTO_TEST_CASE(full_photon_times_are_floats_without_rounding_or_clamp)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.useLitePhotons = false;
  src.counts = {4};
  src.scint.fast = {16777217.0, 3.0e9, -2.5, 0.1};

  auto const result = src.run(cfg, {makeEdep(8, 1.0, 2.0, 7)});

  // orig L313: the double is narrowed to float (2^24 + 1 is not a float); no std::round
  // and no limit, unlike L266-268
  std::vector<float> const times{16777216.f, 3.0e9f, -2.5f, static_cast<float>(0.1)};
  BOOST_TEST(timesOf(result.photons.at(0)) == times, tt::per_element());
}

BOOST_AUTO_TEST_CASE(full_mode_disabled_fast_component_is_drawn_and_offsets_slow_photons)
{
  Sources src{{0.5f}, {}};
  auto cfg = config(1);
  cfg.useLitePhotons = false;
  cfg.includePropTime = true;
  cfg.doFastComponent = false;
  src.counts = {2, 1};

  auto const result = src.run(cfg, {makeEdep(8, 0.25, 2.0, 7)});

  // orig L243-246, L254: draws and times for both; L308 skips fast; L323: transport_time[2]
  Log const expected{
    "lookup direct", "poisson", "poisson", "propagation ch0 direct n3", "slow"};
  BOOST_TEST(src.log == expected, tt::per_element());
  std::vector<float> const times{30.f};
  BOOST_TEST(timesOf(result.photons.at(0)) == times, tt::per_element());
}
