////////////////////////////////////////////////////////////////////////
/// \file  CORSIKAGenAlg_test.cc
/// \brief Characterization tests of the framework-free part of CORSIKAGen.
///
/// The tests record what CORSIKAGen_module.cc did at larsim v11_01_02,
/// including behaviour that looks wrong. "L" numbers in the comments are lines
/// of that original module, not of CORSIKAGenAlg.cxx. Names ending in
/// `_issueN` refer to the list of suspected issues of the migration notes;
/// names ending in `_quirk` are oddities found while writing the tests.
////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_MODULE (CORSIKAGenAlg_test)
#include "boost/test/unit_test.hpp"

#include "larsim/EventGenerator/CORSIKA/CORSIKAGenAlg.h"

#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

#include "cetlib_except/exception.h"

#include "CLHEP/Random/JamesRandom.h"
#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandPoissonQ.h"
#include "CLHEP/Random/RandomEngine.h"

#include "TDatabasePDG.h"
#include "TLorentzVector.h"
#include "TParticlePDG.h"
#include "TString.h"

#include <sqlite3.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using evgen::corsika::BoxLimits;
using evgen::corsika::Config;
using evgen::corsika::InputInfo;
using evgen::corsika::Reports;
using evgen::corsika::ShowerSetup;

namespace {

  using FileList = std::vector<std::pair<std::string, long>>;

  // --- strings -------------------------------------------------------------

  /// Concatenates by appending only: gcc 13 at -O3 can give a false
  /// -Wrestrict warning on `"literal" + std::string`.
  template <typename... Parts>
  std::string concat(Parts const&... parts)
  {
    std::string result;
    ((result += parts), ...);
    return result;
  }

  // --- exceptions ----------------------------------------------------------

  /// Expects `function` to throw a `cet::exception` of category "CORSIKAGen"
  /// whose text contains `text`.
  template <typename Function>
  void checkThrowsCorsika(Function&& function, std::string const& text)
  {
    auto const matches = [&text](cet::exception const& e) {
      BOOST_TEST_MESSAGE(e.explain_self());
      return e.category() == "CORSIKAGen" && e.explain_self().find(text) != std::string::npos;
    };
    BOOST_CHECK_EXCEPTION(function(), cet::exception, matches);
  }

  // --- random engines ------------------------------------------------------

  /// Engine that returns a fixed list of numbers, to pin a rounding expression.
  class ScriptedEngine : public CLHEP::HepRandomEngine {
  public:
    explicit ScriptedEngine(std::vector<double> values) : fValues(std::move(values)) {}

    double flat() override { return fValues.at(fUsed++); }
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

    std::size_t used() const { return fUsed; }

  private:
    std::vector<double> fValues;
    std::size_t fUsed = 0;
  };

  /// The two engines given to the algorithm, and a second pair with the same
  /// seeds, on which the tests repeat the draws of the original module.
  struct Engines {
    CLHEP::HepJamesRandom gen{2001L};
    CLHEP::HepJamesRandom pois{2002L};
    CLHEP::HepJamesRandom refGen{2001L};
    CLHEP::HepJamesRandom refPois{2002L};
  };

  void advance(CLHEP::HepRandomEngine& engine, int draws)
  {
    for (int i = 0; i < draws; ++i)
      engine.flat();
  }

  void checkSameState(CLHEP::HepRandomEngine const& engine, CLHEP::HepRandomEngine const& reference)
  {
    BOOST_CHECK(engine.put() == reference.put());
  }

  // --- in-memory database --------------------------------------------------

  class MemoryDb {
  public:
    explicit MemoryDb(std::string const& script = "")
    {
      BOOST_REQUIRE_EQUAL(sqlite3_open(":memory:", &fDb), SQLITE_OK);
      exec(script);
    }

    MemoryDb(MemoryDb const&) = delete;
    MemoryDb& operator=(MemoryDb const&) = delete;

    ~MemoryDb()
    {
      // The algorithm never finalizes its statements (issue 1), and
      // sqlite3_close() does not close a database that still has some.
      while (sqlite3_stmt* statement = sqlite3_next_stmt(fDb, nullptr))
        sqlite3_finalize(statement);
      BOOST_CHECK_EQUAL(sqlite3_close(fDb), SQLITE_OK);
    }

    void exec(std::string const& script)
    {
      BOOST_REQUIRE_EQUAL(sqlite3_exec(fDb, script.c_str(), nullptr, nullptr, nullptr), SQLITE_OK);
    }

    sqlite3* get() const { return fDb; }

    /// Number of statements that are prepared and not finalized.
    int openStatements() const
    {
      int n = 0;
      for (sqlite3_stmt* s = sqlite3_next_stmt(fDb, nullptr); s; s = sqlite3_next_stmt(fDb, s))
        ++n;
      return n;
    }

  private:
    sqlite3* fDb = nullptr;
  };

  std::string const kShowerSchema =
    "CREATE TABLE showers(id INTEGER PRIMARY KEY);"
    "CREATE TABLE particles(shower INTEGER, pdg INTEGER, px REAL, py REAL, pz REAL,"
    " x REAL, z REAL, t REAL, e REAL);";

  /// One row of table `particles`, in the column order of the original query
  /// (L644): shower,pdg,px,py,pz,x,z,t,e.
  struct Row {
    int shower;
    int pdg;
    double px, py, pz, x, z, t, e;
  };

  std::string insertShower(int id)
  {
    return concat("INSERT INTO showers VALUES(", std::to_string(id), ");");
  }

  /// The test values are integers and halves, which std::to_string() keeps exactly.
  std::string insertParticle(Row const& row)
  {
    std::string script = concat("INSERT INTO particles VALUES(",
                                std::to_string(row.shower),
                                ",",
                                std::to_string(row.pdg));
    for (double const value : {row.px, row.py, row.pz, row.x, row.z, row.t, row.e})
      script += concat(",", std::to_string(value));
    script += ");";
    return script;
  }

  /// Database with one shower of one particle that goes straight down.
  std::string oneShowerScript(Row const& row)
  {
    return concat(kShowerSchema, insertShower(row.shower), insertParticle(row));
  }

  // --- the original module, repeated by hand -------------------------------

  /// The statement of the original module, L643-L645.
  char const* const kOriginalStatement =
    "select shower,pdg,px,py,pz,x,z,t,e from particles where shower in (select id from showers "
    "ORDER BY substr(id*%f,length(id)+2) limit %d) ORDER BY substr(shower*%f,length(shower)+2)";

  /// L692
  std::string originalStatement(double rnd, int limit)
  {
    return TString::Format(kOriginalStatement, rnd, limit, rnd).Data();
  }

  /// Rows in the order in which `sql` returns them.
  std::vector<Row> fetchRows(sqlite3* db, std::string const& sql)
  {
    sqlite3_stmt* statement = nullptr;
    BOOST_REQUIRE_EQUAL(sqlite3_prepare_v2(db, sql.c_str(), -1, &statement, nullptr), SQLITE_OK);
    std::vector<Row> rows;
    while (sqlite3_step(statement) == SQLITE_ROW) {
      rows.push_back({sqlite3_column_int(statement, 0),
                      sqlite3_column_int(statement, 1),
                      sqlite3_column_double(statement, 2),
                      sqlite3_column_double(statement, 3),
                      sqlite3_column_double(statement, 4),
                      sqlite3_column_double(statement, 5),
                      sqlite3_column_double(statement, 6),
                      sqlite3_column_double(statement, 7),
                      sqlite3_column_double(statement, 8)});
    }
    sqlite3_finalize(statement);
    return rows;
  }

  /// The five numbers of a shower; all 0 until the first draw (L675).
  struct ShowerDraws {
    double time = 0., timex = 0., timez = 0., xOffset = 0., zOffset = 0.;
  };

  /// L715-L720
  ShowerDraws drawShower(CLHEP::HepRandomEngine& engine, Config const& cfg)
  {
    ShowerDraws d;
    d.time = 1e9 * (engine.flat() * cfg.sampleTime);
    d.timex = 1e9 * (engine.flat() * cfg.sampleTime);
    d.timez = 1e9 * (engine.flat() * cfg.sampleTime);
    d.xOffset = engine.flat() * cfg.randomXZShift - (cfg.randomXZShift / 2);
    d.zOffset = engine.flat() * cfg.randomXZShift - (cfg.randomXZShift / 2);
    return d;
  }

  struct Placement {
    double x, z, t;
    int boxnoX, boxnoZ;
  };

  /// Position before the back projection (L737-L744) and time (L752-L755),
  /// with wrapvar() (L493) and wrapvarBoxNo() (L499-L500) written out.
  Placement originalPlacement(Row const& row,
                              ShowerDraws const& d,
                              Config const& cfg,
                              ShowerSetup const& setup)
  {
    Placement p;

    double const xVar = row.z + d.xOffset; // column 6
    double const xLow = setup.showerBounds[0], xHigh = setup.showerBounds[1];
    p.boxnoX = int(std::floor(xVar / (xHigh - xLow)));
    p.x = (xVar - (xHigh - xLow) * std::floor(xVar / (xHigh - xLow))) + xLow;

    double const zVar = -row.x + d.zOffset; // column 5
    double const zLow = setup.showerBounds[4], zHigh = setup.showerBounds[5];
    p.boxnoZ = int(std::floor(zVar / (zHigh - zLow)));
    p.z = (zVar - (zHigh - zLow) * std::floor(zVar / (zHigh - zLow))) + zLow;

    double const t = row.t + d.time + (1e9 * cfg.toffset) - setup.toffsetCorsika +
                     d.timex * p.boxnoX + d.timez * p.boxnoZ;
    double const tLow = 1e9 * cfg.toffset, tHigh = 1e9 * (cfg.toffset + cfg.sampleTime);
    p.t = (t - (tHigh - tLow) * std::floor(t / (tHigh - tLow))) + tLow;
    return p;
  }

  /// Checks a particle whose row has db momentum (0, -1, 0). Its back
  /// projection only moves it up to y = ProjectToHeight (L378-L398).
  void checkStraightDown(simb::MCParticle const& particle,
                         int trackId,
                         Row const& row,
                         Placement const& expected,
                         Config const& cfg)
  {
    // L757: track ID, PDG, process, mother, status
    BOOST_CHECK_EQUAL(particle.TrackId(), trackId);
    BOOST_CHECK_EQUAL(particle.PdgCode(), row.pdg);
    BOOST_CHECK_EQUAL(particle.Process(), "primary");
    BOOST_CHECK_EQUAL(particle.Mother(), -200);
    BOOST_CHECK_EQUAL(particle.StatusCode(), 1);
    BOOST_REQUIRE_EQUAL(particle.NumberTrajectoryPoints(), 1u);
    BOOST_CHECK_EQUAL(particle.Position().X(), expected.x);
    BOOST_CHECK_EQUAL(particle.Position().Y(), cfg.projectToHeight);
    BOOST_CHECK_EQUAL(particle.Position().Z(), expected.z);
    BOOST_CHECK_EQUAL(particle.Position().T(), expected.t);
    // L730-L733: px = column 4, py = column 3, pz = -column 2
    BOOST_CHECK_EQUAL(particle.Momentum().Px(), row.pz);
    BOOST_CHECK_EQUAL(particle.Momentum().Py(), row.py);
    BOOST_CHECK_EQUAL(particle.Momentum().Pz(), -row.px);
    BOOST_CHECK_EQUAL(particle.Momentum().E(), row.e);
  }

  // --- inputs of generateShowers() -----------------------------------------

  BoxLimits const kWorld{-1000., 1000., -1000., 1000., -1000., 1000.};

  Config showerConfig(double randomXZShift)
  {
    Config cfg{};
    cfg.projectToHeight = 500.;
    cfg.sampleTime = 0.004;
    cfg.toffset = -0.001;
    cfg.randomXZShift = randomXZShift;
    return cfg;
  }

  ShowerSetup showerSetup(std::vector<double> means, std::vector<int> maxShowers)
  {
    ShowerSetup setup{};
    setup.showerBounds = {-200., 200., 0., 100., -300., 300.};
    setup.nShowersPerEvent = std::move(means);
    setup.maxShowers = std::move(maxShowers);
    setup.toffsetCorsika = 100.;
    return setup;
  }

  TDatabasePDG const& pdgDatabase()
  {
    return *TDatabasePDG::Instance();
  }

  simb::MCTruth runShowers(Config const& cfg,
                           ShowerSetup const& setup,
                           std::vector<sqlite3*> const& dbs,
                           Engines& engines,
                           Reports const& reports = {})
  {
    return evgen::corsika::generateShowers(
      cfg, setup, dbs, kWorld, reports, pdgDatabase(), engines.gen, engines.pois);
  }

  std::string drawnEvent(int input, double mean, int nShowers)
  {
    return concat("drawn ",
                  std::to_string(input),
                  " ",
                  std::to_string(mean),
                  " ",
                  std::to_string(nShowers));
  }

  Reports recordingReports(std::vector<std::string>& events)
  {
    Reports reports;
    reports.showersDrawn = [&events](int input, double mean, int nShowers) {
      events.push_back(drawnEvent(input, mean, nShowers));
    };
    reports.queryBuilt = [&events](TString const& statement) {
      events.push_back(concat("query ", statement.Data()));
    };
    return reports;
  }

  // --- inputs of the selection ---------------------------------------------

  using Triple = std::array<double, 3>;

  BoxLimits const kBox{-100., 100., -200., 200., -300., 300.};

  bool crosses(Triple const& point, Triple const& direction, BoxLimits const& box = kBox)
  {
    return evgen::corsika::intersectsBox(point.data(), direction.data(), box);
  }

  simb::MCParticle makeParticle(int trackId, Triple const& position, Triple const& momentum)
  {
    // The selection reads Position() and Momentum(); the rest is copied.
    simb::MCParticle particle(trackId, 13, "primary", -200, 0.105, 1);
    particle.AddTrajectoryPoint(TLorentzVector(position[0], position[1], position[2], 12.5),
                                TLorentzVector(momentum[0], momentum[1], momentum[2], 7.5));
    return particle;
  }

  std::vector<int> trackIds(simb::MCTruth const& truth)
  {
    std::vector<int> ids;
    for (int i = 0; i < truth.NParticles(); ++i)
      ids.push_back(truth.GetParticle(i).TrackId());
    return ids;
  }

  /// Back projection from `point` with momentum `momentum` to the box kBox.
  Triple project(Triple const& point, Triple const& momentum, BoxLimits const& box = kBox)
  {
    Triple out{};
    evgen::corsika::ProjectToBoxEdge(point.data(),
                                     momentum.data(),
                                     box[0],
                                     box[1],
                                     box[2],
                                     box[3],
                                     box[4],
                                     box[5],
                                     out.data());
    return out;
  }

  void checkPoint(Triple const& point, double x, double y, double z)
  {
    BOOST_CHECK_EQUAL(point[0], x);
    BOOST_CHECK_EQUAL(point[1], y);
    BOOST_CHECK_EQUAL(point[2], z);
  }

  void checkBounds(BoxLimits const& actual, BoxLimits const& expected)
  {
    BOOST_CHECK_EQUAL_COLLECTIONS(actual.begin(), actual.end(), expected.begin(), expected.end());
  }

  /// Hides a value from the optimizer, so that the test calls pow() at run time
  /// like the algorithm does.
  double atRunTime(double value)
  {
    volatile double v = value;
    return v;
  }

} // namespace

// ===========================================================================
// chooseFile
// ===========================================================================

BOOST_AUTO_TEST_CASE(chooseFile_no_match_throws)
{
  // L443-L445: neither one nor more than one file, so the module throws.
  Engines engines;
  CLHEP::RandFlat flat(engines.gen);
  checkThrowsCorsika(
    [&flat] {
      evgen::corsika::chooseFile(FileList{}, "/data/showers", "p_showers_*.db", flat);
    },
    "No files returned for path:pattern: /data/showers:p_showers_*.db");
  checkSameState(engines.gen, engines.refGen); // no draw on this path
}

BOOST_AUTO_TEST_CASE(chooseFile_one_match_takes_no_draw)
{
  // L436-L437: index 0 without calling flat().
  Engines engines;
  CLHEP::RandFlat flat(engines.gen);
  FileList const files{{"a.db", 1}};
  BOOST_CHECK_EQUAL(evgen::corsika::chooseFile(files, "dir", "*.db", flat), 0u);
  checkSameState(engines.gen, engines.refGen);
}

BOOST_AUTO_TEST_CASE(chooseFile_several_matches_take_one_draw)
{
  // L439-L441: one flat() per call, index (unsigned int)(flat()*(n-1) + 0.5).
  Engines engines;
  CLHEP::RandFlat flat(engines.gen);
  FileList const files{{"a.db", 1}, {"b.db", 2}, {"c.db", 3}, {"d.db", 4}, {"e.db", 5}};
  for (int call = 0; call < 50; ++call) {
    auto const expected = (unsigned int)(engines.refGen.flat() * (files.size() - 1) + 0.5);
    BOOST_CHECK_EQUAL(evgen::corsika::chooseFile(files, "dir", "*.db", flat), expected);
  }
  checkSameState(engines.gen, engines.refGen);
}

BOOST_AUTO_TEST_CASE(chooseFile_rounds_to_nearest_so_end_files_are_rarer_issue8)
{
  // L440-L441 with 3 files: (unsigned int)(r*2 + 0.5)
  //   r = 0.2  -> 0.9 -> 0
  //   r = 0.25 -> 1.0 -> 1
  //   r = 0.3  -> 1.1 -> 1
  //   r = 0.7  -> 1.9 -> 1
  //   r = 0.75 -> 2.0 -> 2
  //   r = 0.8  -> 2.1 -> 2
  // so the first and last file each get 1/4 of the range and the middle one 1/2.
  ScriptedEngine engine({0.2, 0.25, 0.3, 0.7, 0.75, 0.8});
  CLHEP::RandFlat flat(engine);
  FileList const files{{"a.db", 1}, {"b.db", 2}, {"c.db", 3}};
  for (unsigned int const expected : {0u, 1u, 1u, 1u, 2u, 2u}) {
    BOOST_CHECK_EQUAL(evgen::corsika::chooseFile(files, "dir", "*.db", flat), expected);
  }
  BOOST_CHECK_EQUAL(engine.used(), 6u);
}

// ===========================================================================
// shower area and normalization
// ===========================================================================

BOOST_AUTO_TEST_CASE(computeShowerBounds_keeps_largest_magnitude_and_extends_x_and_z)
{
  // L548-L556, starting from six zeros (L269-L275):
  //   first cryostat:  every value beats 0 -> {-100, 200, -50, 60, 10, 500}
  //   second cryostat: [0] |-300|>100 -> -300; [1] 150<200; [2] 40<50;
  //                    [3] |80|>60 -> 80; [4] 20>10 -> 20; [5] 400<500
  std::vector<BoxLimits> const cryostats{{-100., 200., -50., 60., 10., 500.},
                                         {-300., 150., -40., 80., 20., 400.}};
  checkBounds(evgen::corsika::computeShowerBounds(cryostats, 0.),
              {-300., 200., -50., 80., 20., 500.});
  // L558-L561: the extension moves [0], [4] down and [1], [5] up; y stays.
  checkBounds(evgen::corsika::computeShowerBounds(cryostats, 1000.),
              {-1300., 1200., -50., 80., -980., 1500.});
}

BOOST_AUTO_TEST_CASE(computeShowerBounds_equal_magnitude_keeps_first)
{
  // L554 uses ">", so +300 does not replace -300, and +7 does not replace -7.
  std::vector<BoxLimits> const cryostats{{-300., 5., -7., 1., 1., 1.},
                                         {300., -5., 7., -1., -1., -1.}};
  checkBounds(evgen::corsika::computeShowerBounds(cryostats, 0.), {-300., 5., -7., 1., 1., 1.});
}

BOOST_AUTO_TEST_CASE(computeShowerBounds_limits_on_one_side_of_zero_issue5)
{
  // L554: the lower x limit is 300 (larger magnitude than 100), so the first
  // cryostat, at x in [100, 200], is not covered. Same for z, mirrored.
  std::vector<BoxLimits> const cryostats{{100., 200., 0., 1., -200., -100.},
                                         {300., 400., 0., 1., -400., -300.}};
  checkBounds(evgen::corsika::computeShowerBounds(cryostats, 0.),
              {300., 400., 0., 1., -400., -300.});
}

BOOST_AUTO_TEST_CASE(computeShowerBounds_without_cryostats_is_only_the_extension)
{
  // L548: the loop body never runs, L558-L561 apply to zeros.
  checkBounds(evgen::corsika::computeShowerBounds({}, 10.), {-10., 10., 0., 0., -10., 10.});
}

BOOST_AUTO_TEST_CASE(computeShowersArea_is_x_times_z_in_square_metres)
{
  // L563-L564: (b1/100 - b0/100) * (b5/100 - b4/100) = 5 m * 4.8 m; y is not used.
  BoxLimits const bounds{-300., 200., -50., 80., 20., 500.};
  double const expected = (200. / 100 - (-300.) / 100) * (500. / 100 - 20. / 100);
  BOOST_CHECK_EQUAL(evgen::corsika::computeShowersArea(bounds), expected);
  // computed value: 24 m^2 within rounding
  BOOST_CHECK_CLOSE_FRACTION(evgen::corsika::computeShowersArea(bounds), 24., 1e-12);
}

BOOST_AUTO_TEST_CASE(computeNShowers_power_law_integral)
{
  // L595-L597 and L615-L617, with erange_low = 1, erange_high = 10, slope = -2:
  // 1-gamma = -1, (10^-1 - 1^-1)/(-1) = 0.9, so pi*100*0.5*0.9*2 = 90 pi.
  InputInfo const info{10., 1., -2., 0};
  BOOST_CHECK_CLOSE_FRACTION(
    evgen::corsika::computeNShowers(info, 100., 0.5, 2.), 90. * M_PI, 1e-12);
}

BOOST_AUTO_TEST_CASE(computeNShowers_repeats_the_original_expression)
{
  // L595-L597, L615-L617, same grouping.
  double const hi = atRunTime(100000.), lo = atRunTime(1.), slope = atRunTime(-2.7);
  double const area = atRunTime(24.3), k = atRunTime(1.8e4), sampleTime = atRunTime(0.004);
  double const oneMinusGamma = 1 + slope;
  double const Ei = std::pow(lo, oneMinusGamma);
  double const Ef = std::pow(hi, oneMinusGamma);
  double const expected = (M_PI * area * k * (Ef - Ei) / oneMinusGamma) * sampleTime;
  BOOST_CHECK_EQUAL(
    evgen::corsika::computeNShowers(InputInfo{hi, lo, slope, 0}, area, k, sampleTime), expected);
}

BOOST_AUTO_TEST_CASE(computeNShowers_slope_minus_one_is_nan_issue17)
{
  // L595: 1-gamma = 0; L596-L597: both powers are 1; L615-L616: 0/0.
  InputInfo const info{10., 1., -1., 0};
  BOOST_CHECK(std::isnan(evgen::corsika::computeNShowers(info, 100., 0.5, 2.)));
}

BOOST_AUTO_TEST_CASE(computeTOffset_takes_the_first_value_even_if_positive)
{
  // L520: i == 0 replaces the initial 0 (L276-L277) whatever the value.
  BOOST_CHECK_EQUAL(evgen::corsika::computeTOffset({7.5, 9.}), 7.5);
}

BOOST_AUTO_TEST_CASE(computeTOffset_takes_a_later_smaller_value)
{
  // L520: 5 (i == 0), 10 is not smaller, 2 is, -3 is, 4 is not.
  BOOST_CHECK_EQUAL(evgen::corsika::computeTOffset({5., 10., 2.}), 2.);
  BOOST_CHECK_EQUAL(evgen::corsika::computeTOffset({5., -3., 4.}), -3.);
}

BOOST_AUTO_TEST_CASE(computeTOffset_without_inputs_is_zero)
{
  // L276-L277: the initial value; the loop of L511 does not run.
  BOOST_CHECK_EQUAL(evgen::corsika::computeTOffset({}), 0.);
}

// ===========================================================================
// wrapping and back projection
// ===========================================================================

BOOST_AUTO_TEST_CASE(wrapvar_wraps_by_width_and_then_adds_low_issue13)
{
  using evgen::corsika::wrapvar;
  // L493: (var - w*floor(var/w)) + low, w = high - low.
  // low = 0: negative values and the edges.
  BOOST_CHECK_EQUAL(wrapvar(-50., 0., 200.), 150.);
  BOOST_CHECK_EQUAL(wrapvar(0., 0., 200.), 0.);
  BOOST_CHECK_EQUAL(wrapvar(200., 0., 200.), 0.);
  BOOST_CHECK_EQUAL(wrapvar(-200., 0., 200.), 0.);
  // low = 100, high = 300, w = 200: a value already in range is shifted.
  BOOST_CHECK_EQUAL(wrapvar(150., 100., 300.), 250.);
  BOOST_CHECK_EQUAL(wrapvar(250., 100., 300.), 150.);
  BOOST_CHECK_EQUAL(wrapvar(-50., 100., 300.), 250.);
  BOOST_CHECK_EQUAL(wrapvar(100., 100., 300.), 200.); // lower limit
  BOOST_CHECK_EQUAL(wrapvar(300., 100., 300.), 200.); // upper limit
  BOOST_CHECK_EQUAL(wrapvar(200., 100., 300.), 100.); // var == w
  // negative low, as for the shower bounds
  BOOST_CHECK_EQUAL(wrapvar(0., -500., 500.), -500.);
  BOOST_CHECK_EQUAL(wrapvar(600., -500., 500.), 100.);
}

BOOST_AUTO_TEST_CASE(wrapvarBoxNo_counts_widths_from_zero_not_from_low_issue13)
{
  // L499: boxno = int(floor(var/(high-low))); L500: same value as wrapvar().
  auto check = [](double var, double value, int boxno) {
    int actualBox = 99;
    BOOST_CHECK_EQUAL(evgen::corsika::wrapvarBoxNo(var, 100., 300., actualBox), value);
    BOOST_CHECK_EQUAL(actualBox, boxno);
  };
  check(150., 250., 0); // inside [low, high], box 0
  check(250., 150., 1); // inside [low, high], box 1
  check(-50., 250., -1);
  check(-450., 250., -3); // -450 + 600 + 100
  check(200., 100., 1);
  check(300., 200., 1);
  check(650., 150., 3); // 650 - 600 + 100
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_reaches_each_wall)
{
  // L368: direction is minus the momentum; L374-L385: distance to the wall
  // faced, 99e99 for a zero component; L389-L394: the smallest; L398: step.
  Triple const origin{0., 0., 0.};
  checkPoint(project(origin, {-1., 0., 0.}), 100., 0., 0.);
  checkPoint(project(origin, {1., 0., 0.}), -100., 0., 0.);
  checkPoint(project(origin, {0., -1., 0.}), 0., 200., 0.); // down-going
  checkPoint(project(origin, {0., 1., 0.}), 0., -200., 0.);
  checkPoint(project(origin, {0., 0., -1.}), 0., 0., 300.);
  checkPoint(project(origin, {0., 0., 1.}), 0., 0., -300.);
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_takes_the_shortest_of_three_distances)
{
  Triple const origin{0., 0., 0.};
  // distances (dx, dy, dz): (50, 200, 300) -> x
  checkPoint(project(origin, {-2., -1., -1.}), 100., 50., 50.);
  // (100, 50, 300) -> y
  checkPoint(project(origin, {-1., -4., -1.}), 50., 200., 50.);
  // (100, 200, 50) -> z
  checkPoint(project(origin, {-1., -1., -6.}), 50., 50., 300.);
  // a start point away from the centre: (-100-10)/-2 = 55, 180, 270 -> x
  checkPoint(project({10., 20., 30.}, {2., -1., -1.}), -100., 75., 85.);
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_zero_momentum_stays_in_place)
{
  // L371-L385: all three distances stay 99e99, no comparison is strict,
  // d stays 0 (L388).
  checkPoint(project({1., 2., 3.}, {0., 0., 0.}), 1., 2., 3.);
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_tie_of_the_shortest_distances_does_not_move_issue7)
{
  // L389-L394 use "<" only; with two or three equal shortest distances, d = 0.
  Triple const origin{0., 0., 0.};
  checkPoint(project(origin, {-1., -2., -1.}), 0., 0., 0.); // (100, 100, 300)
  checkPoint(project(origin, {-1., -1., -3.}), 0., 0., 0.); // (100, 200, 100)
  checkPoint(project(origin, {-1., -4., -6.}), 0., 0., 0.); // (100, 50, 50)
  checkPoint(project(origin, {-1., -2., -3.}), 0., 0., 0.); // (100, 100, 100)
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_tie_of_the_longer_distances_is_harmless)
{
  Triple const origin{0., 0., 0.};
  // (50, 200, 200) -> L389-L390, x
  checkPoint(project(origin, {-2., -1., -1.5}), 100., 50., 75.);
  // (100, 25, 100) -> L391-L392, y
  checkPoint(project(origin, {-1., -8., -3.}), 25., 200., 75.);
  // (100, 100, 25) -> L393-L394, z
  checkPoint(project(origin, {-1., -2., -12.}), 25., 50., 300.);
}

BOOST_AUTO_TEST_CASE(ProjectToBoxEdge_height_below_start_moves_forward_issue6)
{
  // Upper y limit 0, start at y = 50. L378: dy = (0 - 50)/1 = -50, which is
  // the smallest (L391), so the point moves along the momentum.
  BoxLimits const box{-100., 100., -200., 0., -300., 300.};
  checkPoint(project({0., 50., 0.}, {0., -1., 0.}, box), 0., 0., 0.);
  // with dx = 100 as well: d = -50, x goes the same way as the momentum
  checkPoint(project({0., 50., 0.}, {-1., -1., 0.}, box), -50., 0., 0.);
}

// ===========================================================================
// selection
// ===========================================================================

BOOST_AUTO_TEST_CASE(intersectsBox_x_faces)
{
  // A line along x. L843-L850 (bnd 0, 1) accept it; on the y and z faces a
  // division by the zero component gives an infinity or a NaN, which fails.
  BOOST_CHECK(crosses({-500., 0., 0.}, {1., 0., 0.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_y_faces)
{
  // A line along y: only L852-L860 (bnd 2, 3) can accept it.
  BOOST_CHECK(crosses({50., -500., 50.}, {0., 1., 0.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_z_faces)
{
  // A line along z: only L862-L870 (bnd 4, 5) can accept it.
  BOOST_CHECK(crosses({50., 50., -900.}, {0., 0., 1.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_oblique_hit_and_misses)
{
  // x = -100: y = 500 - 400 = 100, z = 0 (L844-L847) -> inside.
  BOOST_CHECK(crosses({-500., 500., 0.}, {1., -1., 0.}));
  // parallel to an axis, outside the face: every test fails.
  BOOST_CHECK(!crosses({0., 500., 0.}, {1., 0., 0.}));
  BOOST_CHECK(!crosses({0., 1000., 0.}, {1., 0., 1.}));
  // general direction, passing far from the box on all six planes
  BOOST_CHECK(!crosses({0., 1000., 0.}, {1., 1., 1.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_face_limits_are_inside)
{
  // L846-L847 use ">=" and "<=".
  BOOST_CHECK(crosses({-500., 200., 300.}, {1., 0., 0.}));
  BOOST_CHECK(crosses({-500., -200., -300.}, {1., 0., 0.}));
  BOOST_CHECK(!crosses({-500., 200.5, 0.}, {1., 0., 0.}));
  BOOST_CHECK(!crosses({-500., 0., 300.5}, {1., 0., 0.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_y_and_z_face_limits_are_inside)
{
  // L856-L857: on the y faces, x and z are tested with ">=" and "<=". Only
  // those faces can accept a line along y.
  BOOST_CHECK(crosses({100., -500., 300.}, {0., 1., 0.}));
  BOOST_CHECK(crosses({-100., -500., -300.}, {0., 1., 0.}));
  BOOST_CHECK(!crosses({100.5, -500., 0.}, {0., 1., 0.}));
  BOOST_CHECK(!crosses({0., -500., 300.5}, {0., 1., 0.}));
  // L866-L867: the same for x and y on the z faces, with a line along z.
  BOOST_CHECK(crosses({100., 200., -900.}, {0., 0., 1.}));
  BOOST_CHECK(crosses({-100., -200., -900.}, {0., 0., 1.}));
  BOOST_CHECK(!crosses({100.5, 0., -900.}, {0., 0., 1.}));
  BOOST_CHECK(!crosses({0., 200.5, -900.}, {0., 0., 1.}));
}

BOOST_AUTO_TEST_CASE(intersectsBox_also_accepts_a_box_behind_the_particle_quirk)
{
  // L841-L871 never check the sign of the step: the particle above the box
  // and going up is accepted.
  BOOST_CHECK(crosses({0., 500., 0.}, {0., 1., 0.}));
  BOOST_CHECK(crosses({0., 500., 0.}, {0., -1., 0.}));
}

BOOST_AUTO_TEST_CASE(selectCrossingParticles_two_cryostats_order_origin_no_duplicate)
{
  BoxLimits const second{500., 700., -200., 200., -300., 300.};
  simb::MCTruth pretruth;
  pretruth.Add(makeParticle(10, {600., 1000., 0.}, {0., -1., 0.})); // second only
  pretruth.Add(makeParticle(11, {300., 1000., 0.}, {0., -1., 0.})); // neither
  pretruth.Add(makeParticle(12, {0., 1000., 0.}, {0., -1., 0.}));   // first only
  pretruth.Add(makeParticle(13, {-1000., 0., 0.}, {1., 0., 0.}));   // both
  pretruth.Add(makeParticle(14, {900., 1000., 0.}, {0., -1., 0.})); // neither

  auto const truth = evgen::corsika::selectCrossingParticles(
    pretruth, {kBox, second}, {0., 0., 0., 0., 0., 0.});

  // L821: particles are taken in order; L875-L876: added at the first
  // cryostat hit, then the cryostat loop stops.
  std::vector<int> const expected{10, 12, 13};
  auto const actual = trackIds(truth);
  BOOST_CHECK_EQUAL_COLLECTIONS(actual.begin(), actual.end(), expected.begin(), expected.end());
  BOOST_CHECK_EQUAL(truth.Origin(), simb::kCosmicRay); // L814

  // L875 copies the particle
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 3);
  simb::MCParticle const& first = truth.GetParticle(0);
  BOOST_CHECK_EQUAL(first.PdgCode(), 13);
  BOOST_CHECK_EQUAL(first.Mass(), 0.105);
  BOOST_CHECK_EQUAL(first.Position().X(), 600.);
  BOOST_CHECK_EQUAL(first.Position().Y(), 1000.);
  BOOST_CHECK_EQUAL(first.Position().T(), 12.5);
  BOOST_CHECK_EQUAL(first.Momentum().Py(), -1.);
  BOOST_CHECK_EQUAL(first.Momentum().E(), 7.5);
}

BOOST_AUTO_TEST_CASE(selectCrossingParticles_buffer_box_is_added_to_the_limits)
{
  simb::MCTruth pretruth;
  pretruth.Add(makeParticle(1, {-500., 500., 0.}, {1., 0., 0.}));  // above the box
  pretruth.Add(makeParticle(2, {-90., 1000., 0.}, {0., -1., 0.})); // near the low x side

  // no buffer: only particle 2
  auto const plain =
    evgen::corsika::selectCrossingParticles(pretruth, {kBox}, {0., 0., 0., 0., 0., 0.});
  BOOST_CHECK(trackIds(plain) == std::vector<int>{2});

  // L836-L837: upper y limit 200 + 350 = 550, so particle 1 is now inside
  auto const taller =
    evgen::corsika::selectCrossingParticles(pretruth, {kBox}, {0., 0., 0., 350., 0., 0.});
  BOOST_CHECK(trackIds(taller) == (std::vector<int>{1, 2}));

  // the values are shifts, not extensions: +50 on the low x limit shrinks
  auto const narrower =
    evgen::corsika::selectCrossingParticles(pretruth, {kBox}, {50., 0., 0., 0., 0., 0.});
  BOOST_CHECK_EQUAL(narrower.NParticles(), 0);
}

BOOST_AUTO_TEST_CASE(selectCrossingParticles_each_buffer_shift_moves_its_own_limit)
{
  // L836-L837: bounds[cb] + BufferBox[cb] for cb = 0 to 5. Particle k passes
  // 50 cm outside limit k of kBox, so only a shift of entry k takes it in.
  simb::MCTruth pretruth;
  pretruth.Add(makeParticle(0, {-150., 1000., 0.}, {0., -1., 0.})); // low x
  pretruth.Add(makeParticle(1, {150., 1000., 0.}, {0., -1., 0.}));  // high x
  pretruth.Add(makeParticle(2, {-1000., -250., 0.}, {1., 0., 0.})); // low y
  pretruth.Add(makeParticle(3, {-1000., 250., 0.}, {1., 0., 0.}));  // high y
  pretruth.Add(makeParticle(4, {-1000., 0., -350.}, {1., 0., 0.})); // low z
  pretruth.Add(makeParticle(5, {-1000., 0., 350.}, {1., 0., 0.}));  // high z

  std::vector<double> const noBuffer(6, 0.);
  BOOST_CHECK_EQUAL(
    evgen::corsika::selectCrossingParticles(pretruth, {kBox}, noBuffer).NParticles(), 0);

  for (int k = 0; k < 6; ++k) {
    std::vector<double> buffer(6, 0.);
    buffer[k] = (k % 2 == 0) ? -100. : 100.; // outwards
    auto const actual =
      trackIds(evgen::corsika::selectCrossingParticles(pretruth, {kBox}, buffer));
    std::vector<int> const expected{k};
    BOOST_CHECK_EQUAL_COLLECTIONS(actual.begin(), actual.end(), expected.begin(), expected.end());
  }
}

BOOST_AUTO_TEST_CASE(selectCrossingParticles_empty_inputs)
{
  std::vector<double> const noBuffer(6, 0.);
  // L814 sets the origin before the particle loop.
  auto const nothing =
    evgen::corsika::selectCrossingParticles(simb::MCTruth{}, {kBox}, noBuffer);
  BOOST_CHECK_EQUAL(nothing.NParticles(), 0);
  BOOST_CHECK_EQUAL(nothing.Origin(), simb::kCosmicRay);
  // no cryostat: the loop of L830 does not run
  simb::MCTruth pretruth;
  pretruth.Add(makeParticle(1, {0., 1000., 0.}, {0., -1., 0.}));
  BOOST_CHECK_EQUAL(
    evgen::corsika::selectCrossingParticles(pretruth, {}, noBuffer).NParticles(), 0);
}

// ===========================================================================
// database reads at the start of the job
// ===========================================================================

BOOST_AUTO_TEST_CASE(readInputInfo_reads_the_first_row_by_column_name)
{
  MemoryDb db("CREATE TABLE input(nshow INTEGER, eslope REAL, erange_low REAL, erange_high REAL);"
              "INSERT INTO input VALUES(4000, -2.5, 1.5, 100000);"
              "INSERT INTO input VALUES(4, 5, 6, 7);");
  // L580: erange_high,erange_low,eslope,nshow are columns 0 to 3 (L591-L594);
  // L589 takes one step only.
  InputInfo const info = evgen::corsika::readInputInfo(db.get());
  BOOST_CHECK_EQUAL(info.upperLimitOfEnergyRange, 100000.);
  BOOST_CHECK_EQUAL(info.lowerLimitOfEnergyRange, 1.5);
  BOOST_CHECK_EQUAL(info.energySlope, -2.5);
  BOOST_CHECK_EQUAL(info.maxShowers, 4000);
}

BOOST_AUTO_TEST_CASE(readInputInfo_missing_table_throws)
{
  MemoryDb db;
  // L609-L611
  checkThrowsCorsika([&db] { evgen::corsika::readInputInfo(db.get()); },
                     "Error preparing statement: (select erange_high,erange_low,eslope,nshow from "
                     "input); ERROR:no such table: input");
}

BOOST_AUTO_TEST_CASE(readInputInfo_empty_table_throws)
{
  MemoryDb db("CREATE TABLE input(erange_high REAL, erange_low REAL, eslope REAL, nshow INTEGER);");
  // L603-L606: the step returns SQLITE_DONE (101).
  checkThrowsCorsika([&db] { evgen::corsika::readInputInfo(db.get()); },
                     "Unexpected sqlite3_step return value: (101); ERROR:");
}

BOOST_AUTO_TEST_CASE(readMinParticleTime_returns_the_smallest_time)
{
  MemoryDb db(concat(kShowerSchema,
                     insertParticle({1, 13, 0., -1., 0., 0., 0., 50.5, 1.}),
                     insertParticle({1, 13, 0., -1., 0., 0., 0., 12.5, 1.}),
                     insertParticle({2, 13, 0., -1., 0., 0., 0., 99., 1.})));
  // L508, L517
  BOOST_CHECK_EQUAL(evgen::corsika::readMinParticleTime(db.get()), 12.5);
}

BOOST_AUTO_TEST_CASE(readMinParticleTime_empty_table_gives_zero_quirk)
{
  MemoryDb db(kShowerSchema);
  // min() of no rows is one row holding NULL, so L516 is taken and
  // sqlite3_column_double() of NULL is 0.
  BOOST_CHECK_EQUAL(evgen::corsika::readMinParticleTime(db.get()), 0.);
}

BOOST_AUTO_TEST_CASE(readMinParticleTime_missing_table_throws)
{
  MemoryDb db;
  // L528-L531
  checkThrowsCorsika(
    [&db] { evgen::corsika::readMinParticleTime(db.get()); },
    "Error preparing statement: (select min(t) from particles); ERROR:no such table: particles");
}

BOOST_AUTO_TEST_CASE(readMinParticleTime_failed_step_throws)
{
  // abs() of the smallest integer is an error when the row is evaluated, not
  // when the statement is prepared.
  MemoryDb db("CREATE TABLE raw(v INTEGER);"
              "INSERT INTO raw VALUES(-9223372036854775807-1);"
              "CREATE VIEW particles AS SELECT abs(v) AS t FROM raw;");
  // L522-L525: SQLITE_ERROR (1) from the sqlite3_prepare() interface.
  checkThrowsCorsika([&db] { evgen::corsika::readMinParticleTime(db.get()); },
                     "Unexpected sqlite3_step return value: (1); ERROR:");
}

// ===========================================================================
// generateShowers
// ===========================================================================

BOOST_AUTO_TEST_CASE(generateShowers_rotates_columns_and_builds_the_particle)
{
  // columns: shower, pdg, px, py, pz, x, z, t, e
  Row const row{1, 13, 3., -4., 5., 7., 911., 1234.5, 10.};
  MemoryDb db(oneShowerScript(row));
  Config const cfg = showerConfig(0.);
  ShowerSetup const setup = showerSetup({20.}, {1000});
  Engines engines;

  auto const truth = runShowers(cfg, setup, {db.get()}, engines);

  CLHEP::RandPoissonQ poisson(engines.refPois);
  BOOST_REQUIRE_GT(poisson.fire(20.), 0); // L678

  engines.refGen.flat(); // L691, the query
  ShowerDraws const d = drawShower(engines.refGen, cfg);
  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  simb::MCParticle const& p = truth.GetParticle(0);
  BOOST_CHECK_EQUAL(p.TrackId(), 0);
  BOOST_CHECK_EQUAL(p.PdgCode(), 13);
  BOOST_CHECK_EQUAL(p.Mother(), -200);
  BOOST_CHECK_EQUAL(p.Process(), "primary");
  BOOST_CHECK_EQUAL(p.StatusCode(), 1);
  // L724-L726
  BOOST_CHECK_EQUAL(p.Mass(), pdgDatabase().GetParticle(13)->Mass());
  BOOST_CHECK_CLOSE_FRACTION(p.Mass(), 0.1056584, 1e-5);

  // L730-L732: momentum (column 4, column 3, -column 2) = (5, -4, -3)
  BOOST_CHECK_EQUAL(p.Momentum().Px(), 5.);
  BOOST_CHECK_EQUAL(p.Momentum().Py(), -4.);
  BOOST_CHECK_EQUAL(p.Momentum().Pz(), -3.);
  BOOST_CHECK_EQUAL(p.Momentum().E(), 10.);

  // L737-L744, offsets 0 because RandomXZShift is 0:
  //   x: column 6 = 911, width 400, box 2 -> 911 - 800 - 200 = -89
  //   z: -column 5 = -7, width 600, box -1 -> -7 + 600 - 300 = 293
  // L769: the start point is (-89, 100, 293).
  // L371-L398 with direction (-5, 4, 3): dy = (500 - 100)/4 = 100 is the
  // shortest, so the end point is (-89 - 500, 100 + 400, 293 + 300).
  BOOST_REQUIRE_EQUAL(p.NumberTrajectoryPoints(), 1u);
  BOOST_CHECK_EQUAL(p.Position().X(), -589.);
  BOOST_CHECK_EQUAL(p.Position().Y(), 500.);
  BOOST_CHECK_EQUAL(p.Position().Z(), 593.);

  // L752-L755 with boxes 2 and -1
  double const raw = 1234.5 + d.time + (1e9 * cfg.toffset) - 100. + d.timex * 2 + d.timez * -1;
  double const low = 1e9 * cfg.toffset;
  double const high = 1e9 * (cfg.toffset + cfg.sampleTime);
  double const expected = (raw - (high - low) * std::floor(raw / (high - low))) + low;
  BOOST_CHECK_EQUAL(p.Position().T(), expected);
  BOOST_CHECK_GE(p.Position().T(), low);
  BOOST_CHECK_LT(p.Position().T(), high);
}

BOOST_AUTO_TEST_CASE(generateShowers_ends_on_the_shrunk_walls_of_an_asymmetric_world)
{
  // L655: WorldBox() gives x1, x2, y1, y2, z1, z2. L660-L665: x1, y1 and z1
  // go up by 1e-5, x2 and z2 go down by 1e-5, y2 is ProjectToHeight.
  BoxLimits const world{-900., 1000., -1100., 1200., -1300., 1400.};
  double const x1 = world[0] + 1.e-5, x2 = world[1] - 1.e-5;
  double const y1 = world[2] + 1.e-5;
  double const z1 = world[4] + 1.e-5, z2 = world[5] - 1.e-5;

  // columns: shower, pdg, px, py, pz, x, z, t, e. All rows start at
  // (0, 100, 0): x = 200 - 200, z = 300 - 300 (L737-L744, L769). The momentum
  // is (column 4, column 3, -column 2) (L730-L732). e numbers the row.
  std::vector<Row> const rows{{1, 13, 0., -1., -8., -300., 200., 0., 0.},  // to x2
                              {1, 13, 0., -1., 8., -300., 200., 0., 1.},   // to x1
                              {1, 13, 8., -1., 0., -300., 200., 0., 2.},   // to z2
                              {1, 13, -8., -1., 0., -300., 200., 0., 3.},  // to z1
                              {1, 13, 0., 1., 0., -300., 200., 0., 4.}};   // up-going, to y1
  std::string script = concat(kShowerSchema, insertShower(1));
  for (Row const& row : rows)
    script += insertParticle(row);
  MemoryDb db(script);
  Engines engines;

  auto const truth = evgen::corsika::generateShowers(showerConfig(0.),
                                                     showerSetup({20.}, {1000}),
                                                     {db.get()},
                                                     world,
                                                     Reports{},
                                                     pdgDatabase(),
                                                     engines.gen,
                                                     engines.pois);

  // L374-L398: the distance to the side wall is below the 400 to the ceiling
  // (125, 112.5, 175, 162.5). Momenta of 8 and 1 keep the arithmetic exact.
  // The up-going row only has a y distance, to y1.
  std::array<Triple, 5> const expected{{{x2, 100. + x2 / 8., 0.},
                                        {x1, 100. + x1 / -8., 0.},
                                        {0., 100. + z2 / 8., z2},
                                        {0., 100. + z1 / -8., z1},
                                        {0., y1, 0.}}};
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 5);
  int seen = 0;
  for (int i = 0; i < truth.NParticles(); ++i) {
    simb::MCParticle const& p = truth.GetParticle(i);
    int const row = static_cast<int>(p.Momentum().E());
    seen |= 1 << row;
    Triple const& end = expected.at(row);
    checkPoint(
      {p.Position().X(), p.Position().Y(), p.Position().Z()}, end[0], end[1], end[2]);
  }
  BOOST_CHECK_EQUAL(seen, 31); // each row once
}

BOOST_AUTO_TEST_CASE(generateShowers_masses_and_track_ids)
{
  std::vector<Row> const rows{{1, 13, 0., -1., 0., 1., 2., 3., 4.},
                              {1, 2212, 0., -1., 0., 1., 2., 3., 4.},
                              {1, 987654321, 0., -1., 0., 1., 2., 3., 4.}};
  MemoryDb db(concat(kShowerSchema,
                     insertShower(1),
                     insertParticle(rows[0]),
                     insertParticle(rows[1]),
                     insertParticle(rows[2])));
  Engines engines;

  auto const truth =
    runShowers(showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 3);
  int found = 0;
  for (int i = 0; i < truth.NParticles(); ++i) {
    simb::MCParticle const& p = truth.GetParticle(i);
    BOOST_CHECK_EQUAL(p.TrackId(), i); // L668, L757, L778
    // L724-L726: 0 for a code the particle database does not know
    if (p.PdgCode() == 13) {
      ++found;
      BOOST_CHECK_EQUAL(p.Mass(), pdgDatabase().GetParticle(13)->Mass());
    }
    else if (p.PdgCode() == 2212) {
      ++found;
      BOOST_CHECK_EQUAL(p.Mass(), pdgDatabase().GetParticle(2212)->Mass());
      BOOST_CHECK_CLOSE_FRACTION(p.Mass(), 0.938272, 1e-5);
    }
    else if (p.PdgCode() == 987654321) {
      ++found;
      BOOST_CHECK_EQUAL(p.Mass(), 0.);
    }
  }
  BOOST_CHECK_EQUAL(found, 3);
}

BOOST_AUTO_TEST_CASE(generateShowers_repeats_queries_with_the_original_draws)
{
  // Two inputs, five showers of two particles each, more showers requested
  // than maxShowers, so the query of L694 repeats. The loop of L677-L798 is
  // repeated here with a second pair of engines.
  std::vector<std::string> scripts{kShowerSchema, kShowerSchema};
  for (int input = 0; input < 2; ++input) {
    for (int n = 1; n <= 5; ++n) {
      int const shower = 100 * input + n;
      scripts[input] += insertShower(shower);
      for (int k = 0; k < 2; ++k) {
        int const pdg = input == 0 ? (k == 0 ? 13 : -13) : (k == 0 ? 2112 : 22);
        scripts[input] += insertParticle({shower,
                                          pdg,
                                          0.,
                                          -1.,
                                          0.,
                                          37. * n + k,
                                          211. * n - k,
                                          1000. * n + k,
                                          10. * shower + k});
      }
    }
  }
  MemoryDb db0(scripts[0]);
  MemoryDb db1(scripts[1]);
  std::vector<sqlite3*> const dbs{db0.get(), db1.get()};
  Config const cfg = showerConfig(1000.);
  ShowerSetup const setup = showerSetup({20., 30.}, {2, 3});
  Engines engines;
  std::vector<std::string> events;

  auto const truth = runShowers(cfg, setup, dbs, engines, recordingReports(events));

  CLHEP::RandFlat flat(engines.refGen);         // L647
  CLHEP::RandPoissonQ randpois(engines.refPois); // L648
  std::vector<std::string> expectedEvents;
  int trackId = 0;    // L668
  int lastShower = 0; // L669
  ShowerDraws draws;  // L675
  bool sawBoxX = false, sawBoxZ = false;
  for (int i = 0; i < 2; ++i) {
    int nShowerCntr = randpois.fire(setup.nShowersPerEvent[i]); // L678: one per input
    expectedEvents.push_back(drawnEvent(i, setup.nShowersPerEvent[i], nShowerCntr));
    BOOST_REQUIRE_GT(nShowerCntr, setup.maxShowers[i]); // the query must repeat
    while (nShowerCntr > 0) {
      // L684-L689
      int const nShowerQry =
        nShowerCntr > setup.maxShowers[i] ? setup.maxShowers[i] : nShowerCntr;
      double const thisrnd = flat(); // L691: one per query
      std::string const sql = originalStatement(thisrnd, nShowerQry);
      expectedEvents.push_back(concat("query ", sql));
      for (Row const& row : fetchRows(dbs[i], sql)) {
        if (row.shower != lastShower) draws = drawShower(engines.refGen, cfg); // L713
        Placement const where = originalPlacement(row, draws, cfg, setup);
        sawBoxX = sawBoxX || where.boxnoX != 0;
        sawBoxZ = sawBoxZ || where.boxnoZ != 0;
        BOOST_REQUIRE_LT(trackId, truth.NParticles());
        checkStraightDown(truth.GetParticle(trackId), trackId, row, where, cfg);
        ++trackId;
        lastShower = row.shower; // L779
      }
      nShowerCntr -= nShowerQry; // L796
    }
  }

  BOOST_CHECK_EQUAL(truth.NParticles(), trackId);
  BOOST_CHECK(sawBoxX); // both box terms of L753 were used
  BOOST_CHECK(sawBoxZ);
  // L679 comes after the Poisson draw and before the queries of that input
  BOOST_CHECK_EQUAL_COLLECTIONS(
    events.begin(), events.end(), expectedEvents.begin(), expectedEvents.end());
  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);
}

BOOST_AUTO_TEST_CASE(generateShowers_same_shower_is_not_redrawn_across_queries_and_inputs_issue11)
{
  // Both databases hold only shower 7, and each query returns one shower.
  Row const row0{7, 13, 0., -1., 0., 7., 911., 1234.5, 10.};
  Row const row1{7, -13, 0., -1., 0., 7., 911., 1234.5, 20.};
  MemoryDb db0(oneShowerScript(row0));
  MemoryDb db1(oneShowerScript(row1));
  Config const cfg = showerConfig(1000.);
  ShowerSetup const setup = showerSetup({20., 20.}, {1, 1});
  Engines engines;

  auto const truth = runShowers(cfg, setup, {db0.get(), db1.get()}, engines);

  CLHEP::RandPoissonQ randpois(engines.refPois);
  int const n0 = randpois.fire(20.); // L678
  int const n1 = randpois.fire(20.);
  BOOST_REQUIRE_GT(n0, 1);
  BOOST_REQUIRE_GT(n1, 0);

  engines.refGen.flat(); // first query
  // L713-L720: the only shower draws of the event
  ShowerDraws const d = drawShower(engines.refGen, cfg);
  advance(engines.refGen, (n0 - 1) + n1); // the other queries
  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), n0 + n1);
  for (int i = 0; i < truth.NParticles(); ++i) {
    Row const& row = i < n0 ? row0 : row1;
    checkStraightDown(truth.GetParticle(i), i, row, originalPlacement(row, d, cfg, setup), cfg);
  }
}

BOOST_AUTO_TEST_CASE(generateShowers_shower_number_zero_gets_no_draws_issue11)
{
  Row const row{0, 13, 0., -1., 0., 7., 11., 1234.5, 10.};
  MemoryDb db(oneShowerScript(row));
  Config const cfg = showerConfig(1000.);
  Engines engines;

  auto const truth = runShowers(cfg, showerSetup({20.}, {1000}), {db.get()}, engines);

  // L669, L713: 0 equals the initial lastShower; only the query draws (L691).
  engines.refGen.flat();
  checkSameState(engines.gen, engines.refGen);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  simb::MCParticle const& p = truth.GetParticle(0);
  // L675: offsets are 0, not -RandomXZShift/2.
  //   x = 11 - 200 = -189; z = -7 + 600 - 300 = 293, box -1
  BOOST_CHECK_EQUAL(p.Position().X(), -189.);
  BOOST_CHECK_EQUAL(p.Position().Y(), 500.);
  BOOST_CHECK_EQUAL(p.Position().Z(), 293.);
  // L752-L755: 1234.5 - 1e6 - 100 = -998865.5; window width 4e6, so
  // -998865.5 + 4e6 = 3001134.5, then + low (-1e6) = 2001134.5 ns.
  BOOST_CHECK_CLOSE_FRACTION(p.Position().T(), 2001134.5, 1e-12);
}

BOOST_AUTO_TEST_CASE(generateShowers_each_call_starts_with_no_previous_shower)
{
  Row const row{1, 13, 0., -1., 0., 7., 911., 1234.5, 10.};
  MemoryDb db(oneShowerScript(row));
  Config const cfg = showerConfig(1000.);
  ShowerSetup const setup = showerSetup({20.}, {1000});
  Engines engines;

  auto const first = runShowers(cfg, setup, {db.get()}, engines);
  auto const second = runShowers(cfg, setup, {db.get()}, engines);

  CLHEP::RandPoissonQ randpois(engines.refPois);
  BOOST_REQUIRE_GT(randpois.fire(20.), 0);
  BOOST_REQUIRE_GT(randpois.fire(20.), 0);
  // lastShower is a local that starts at 0 in each event (L669-L670)
  engines.refGen.flat();
  ShowerDraws const d1 = drawShower(engines.refGen, cfg);
  engines.refGen.flat();
  ShowerDraws const d2 = drawShower(engines.refGen, cfg);

  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);
  BOOST_REQUIRE_EQUAL(first.NParticles(), 1);
  BOOST_REQUIRE_EQUAL(second.NParticles(), 1);
  checkStraightDown(first.GetParticle(0), 0, row, originalPlacement(row, d1, cfg, setup), cfg);
  checkStraightDown(second.GetParticle(0), 0, row, originalPlacement(row, d2, cfg, setup), cfg);
}

BOOST_AUTO_TEST_CASE(generateShowers_input_with_no_showers_runs_no_query)
{
  MemoryDb empty; // no tables: a query on it would throw
  MemoryDb db(oneShowerScript({1, 13, 0., -1., 0., 7., 911., 1234.5, 10.}));
  Engines engines;
  std::vector<std::string> events;

  auto const truth = runShowers(showerConfig(1000.),
                                showerSetup({0., 20.}, {1000, 1000}),
                                {empty.get(), db.get()},
                                engines,
                                recordingReports(events));

  CLHEP::RandPoissonQ randpois(engines.refPois);
  int const n0 = randpois.fire(0.); // L678
  int const n1 = randpois.fire(20.);
  BOOST_CHECK_EQUAL(n0, 0);
  BOOST_REQUIRE_GT(n1, 0);
  double const thisrnd = engines.refGen.flat();
  advance(engines.refGen, 5);

  // L679 reports both inputs; L682 skips the query of the first
  std::vector<std::string> const expected{
    drawnEvent(0, 0., 0),
    drawnEvent(1, 20., n1),
    concat("query ", originalStatement(thisrnd, n1))};
  BOOST_CHECK_EQUAL_COLLECTIONS(events.begin(), events.end(), expected.begin(), expected.end());
  BOOST_CHECK_EQUAL(truth.NParticles(), 1);
  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);
}

BOOST_AUTO_TEST_CASE(generateShowers_query_random_number_has_six_decimals_issue12)
{
  MemoryDb db(oneShowerScript({1, 13, 0., -1., 0., 7., 911., 1234.5, 10.}));
  Engines engines;
  std::vector<std::string> events;

  runShowers(
    showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines, recordingReports(events));

  CLHEP::RandPoissonQ randpois(engines.refPois);
  int const n = randpois.fire(20.);
  BOOST_REQUIRE_GT(n, 0);
  // L643-L645, L692: "%f" keeps six decimals; std::to_string() formats with "%f"
  std::string const r = std::to_string(engines.refGen.flat());
  BOOST_REQUIRE_EQUAL(r.size(), 8u); // "0.dddddd"
  std::string const expected =
    concat("query select shower,pdg,px,py,pz,x,z,t,e from particles where shower in ",
           "(select id from showers ORDER BY substr(id*",
           r,
           ",length(id)+2) limit ",
           std::to_string(n),
           ") ORDER BY substr(shower*",
           r,
           ",length(shower)+2)");
  BOOST_REQUIRE_EQUAL(events.size(), 2u);
  BOOST_CHECK_EQUAL(events[1], expected);
}

BOOST_AUTO_TEST_CASE(generateShowers_trusts_the_shower_limit_issue10)
{
  // maxShowers says 1000 but the database holds one shower.
  MemoryDb db(oneShowerScript({1, 13, 0., -1., 0., 7., 911., 1234.5, 10.}));
  Engines engines;

  auto const truth =
    runShowers(showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines);

  CLHEP::RandPoissonQ randpois(engines.refPois);
  BOOST_REQUIRE_GT(randpois.fire(20.), 1);
  // L684-L689, L796: one query; the showers it does not return are dropped
  BOOST_CHECK_EQUAL(truth.NParticles(), 1);
}

BOOST_AUTO_TEST_CASE(generateShowers_shower_limit_zero_never_finishes_issue9)
{
  MemoryDb db(oneShowerScript({1, 13, 0., -1., 0., 7., 911., 1234.5, 10.}));
  Engines engines;
  struct StopLoop {};
  int queries = 0;
  Reports reports;
  reports.queryBuilt = [&queries](TString const& statement) {
    BOOST_CHECK(std::string(statement.Data()).find("limit 0)") != std::string::npos);
    if (++queries == 100) throw StopLoop{};
  };

  // L684-L686 query 0 showers, L796 subtracts 0: only the throw ends it.
  BOOST_CHECK_THROW(
    runShowers(showerConfig(0.), showerSetup({20.}, {0}), {db.get()}, engines, reports), StopLoop);
  BOOST_CHECK_EQUAL(queries, 100);
  advance(engines.refGen, 100); // L691, once per query
  checkSameState(engines.gen, engines.refGen);
}

BOOST_AUTO_TEST_CASE(generateShowers_failed_prepare_throws_after_the_query_draw)
{
  MemoryDb db("CREATE TABLE particles(shower INTEGER, pdg INTEGER, px REAL, py REAL, pz REAL,"
              " x REAL, z REAL, t REAL, e REAL);"); // no table `showers`
  Engines engines;

  CLHEP::RandPoissonQ randpois(engines.refPois);
  int const n = randpois.fire(20.);
  BOOST_REQUIRE_GT(n, 0);
  std::string const sql = originalStatement(engines.refGen.flat(), n);

  // L791-L794
  checkThrowsCorsika(
    [&db, &engines] {
      runShowers(showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines);
    },
    concat("Error preparing statement: (", sql, "); ERROR:no such table: showers"));
  checkSameState(engines.gen, engines.refGen);
  checkSameState(engines.pois, engines.refPois);
}

BOOST_AUTO_TEST_CASE(generateShowers_failed_step_throws)
{
  MemoryDb db("CREATE TABLE showers(id INTEGER PRIMARY KEY);"
              "INSERT INTO showers VALUES(1);"
              "CREATE TABLE raw(v INTEGER);"
              "INSERT INTO raw VALUES(-9223372036854775807-1);"
              "CREATE VIEW particles AS SELECT 1 AS shower, 13 AS pdg, abs(v) AS px, 0 AS py,"
              " 0 AS pz, 0 AS x, 0 AS z, 0 AS t, 0 AS e FROM raw;");
  Engines engines;

  // L784-L787
  checkThrowsCorsika(
    [&db, &engines] {
      runShowers(showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines);
    },
    "Unexpected sqlite3_step return value: (1); ERROR:");
  engines.refGen.flat(); // the query draw; no shower was read
  checkSameState(engines.gen, engines.refGen);
}

BOOST_AUTO_TEST_CASE(statements_are_never_finalized_issue1)
{
  MemoryDb db(concat(
    oneShowerScript({1, 13, 0., -1., 0., 7., 911., 1234.5, 10.}),
    "CREATE TABLE input(erange_high REAL, erange_low REAL, eslope REAL, nshow INTEGER);",
    "INSERT INTO input VALUES(100, 1, -2.5, 1000);"));
  Engines engines;

  // L587 (no finalize up to L622)
  evgen::corsika::readInputInfo(db.get());
  BOOST_CHECK_EQUAL(db.openStatements(), 1);
  // L513
  evgen::corsika::readMinParticleTime(db.get());
  BOOST_CHECK_EQUAL(db.openStatements(), 2);
  // L694: one more per query
  runShowers(showerConfig(0.), showerSetup({20.}, {1000}), {db.get()}, engines);
  BOOST_CHECK_EQUAL(db.openStatements(), 3);
}
