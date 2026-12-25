// Characterization tests for larsim/EventGenerator/RadioGenAlg.
//
// They record what the code does today, including behaviour that looks wrong. "Lnnn" is a line
// of larsim/EventGenerator/RadioGen_module.cc at v11_01_02 (c9e1e334), the module the algorithm
// was extracted from. "Issue n" is the suspected issue of that number in MIGRATION_NOTES.md.
//
// The random engine is scripted: each case lists the numbers the engine returns, in order.
// CLHEP::RandFlat::fire() returns one of them unchanged. CLHEP::RandPoisson::fire(mean), for a
// mean below 12, multiplies them until the product is not above exp(-mean), and returns the
// number of values used minus one.
//
// The four draws in the argument list of `TLorentzVector pos(...)` (L562-566) have an
// unspecified order in C++. Where a position or time is checked, either the four values are
// equal or only the set of results is compared.

#define BOOST_TEST_MODULE RadioGenAlg_test
#include "boost/test/unit_test.hpp"

#include "larsim/EventGenerator/RadioGenAlg.h"

#include "cetlib_except/exception.h"
#include "lardataalg/DetectorInfo/DetectorClocksData.h"
#include "lardataalg/DetectorInfo/DetectorProperties.h"
#include "lardataalg/DetectorInfo/DetectorPropertiesData.h"
#include "lardataalg/DetectorInfo/ElecClock.h"
#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

#include "CLHEP/Random/RandomEngine.h"

#include "TDatabasePDG.h"
#include "TFile.h"
#include "TGeoBBox.h"
#include "TGeoManager.h"
#include "TGeoMaterial.h"
#include "TGeoMatrix.h"
#include "TGeoMedium.h"
#include "TGeoVolume.h"
#include "TGraph.h"
#include "TH1.h"
#include "TH1D.h"
#include "TParticlePDG.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tt = boost::test_tools;

namespace {

  // Mass constants of the original module, L281-283 (GeV).
  constexpr double electronMass = 0.000510998928;
  constexpr double alphaMass = 3.727379240;
  constexpr double neutronMass = 0.9395654133;

  constexpr int alphaPDG = 1000020040;

  //---------------------------------------------------------------------------
  // Random engine

  using Draws = std::vector<double>;

  /// Returns the listed values in order, and throws when there are no more.
  class ScriptedEngine : public CLHEP::HepRandomEngine {
  public:
    explicit ScriptedEngine(Draws values) : fValues{std::move(values)} {}

    double flat() override
    {
      if (fNext >= fValues.size()) throw std::out_of_range("ScriptedEngine: no more values");
      return fValues[fNext++];
    }

    void flatArray(int const size, double* vect) override
    {
      for (int i = 0; i < size; ++i)
        vect[i] = flat();
    }
    void setSeed(long, int) override {}
    void setSeeds(long const*, int) override {}
    void saveStatus(char const*) const override {}
    void restoreStatus(char const*) override {}
    void showStatus() const override {}
    std::string name() const override { return "ScriptedEngine"; }

    std::size_t used() const { return fNext; }
    std::size_t size() const { return fValues.size(); }

  private:
    Draws fValues;
    std::size_t fNext = 0;
  };

  Draws join(std::initializer_list<Draws> parts)
  {
    Draws all;
    for (Draws const& part : parts)
      all.insert(all.end(), part.begin(), part.end());
    return all;
  }

  /// Draws which make the Poisson generator return `n` (L553), for 0.01 < mean < 6.
  Draws candidates(std::size_t n)
  {
    Draws draws(n, 0.999);
    draws.push_back(0.001);
    return draws;
  }

  /// Position and time draws, all equal: the middle of the box and of the time window.
  Draws const middle(4, 0.5);

  /// Direction draws: cos(theta) = 2*0.5 - 1 = 0 and phi = 0 (L683-691), momentum along +x.
  /// CLHEP documents flat() as excluding its end points, so the 0.0 is outside that range. It is
  /// used on purpose: only phi = 0 gives py == 0 and px == p exactly.
  Draws const alongX{0.5, 0.0};

  /// A draw below every branching threshold, inside the range of flat().
  constexpr double nearZero = 1.0e-12;

  //---------------------------------------------------------------------------
  // Geometry

  /// A vacuum world, |x|, |y|, |z| < 500 cm. Only one may exist at a time (TGeoManager).
  class TestGeometry {
  public:
    TestGeometry()
      : fManager{std::make_unique<TGeoManager>("radiogen_test", "RadioGen test geometry")}
    {
      auto* nothing = new TGeoMaterial("Vacuum", 0., 0., 0.);
      auto* vacuumMedium = new TGeoMedium("mediumVacuum", 1, nothing);
      auto* liquid = new TGeoMaterial("LAr", 39.95, 18., 1.4);
      fArgon = new TGeoMedium("mediumArgon", 2, liquid);
      fWorld = fManager->MakeBox("volWorld", vacuumMedium, 500., 500., 500.);
      fManager->SetTopVolume(fWorld);
    }

    TGeoManager& manager() { return *fManager; }
    TGeoVolume* world() { return fWorld; }
    TGeoMedium* argon() { return fArgon; }

    TGeoVolume* box(char const* name, double dx, double dy, double dz)
    {
      return fManager->MakeBox(name, fArgon, dx, dy, dz);
    }

    void close() { fManager->CloseGeometry(); }

  private:
    std::unique_ptr<TGeoManager> fManager;
    TGeoMedium* fArgon = nullptr;
    TGeoVolume* fWorld = nullptr;
  };

  /// LAr in |x|, |y|, |z| < 100 cm, vacuum outside.
  struct SamplingGeometry : TestGeometry {
    SamplingGeometry()
    {
      world()->AddNode(box("volTank", 100., 100., 100.), 1);
      close();
    }
  };

  //---------------------------------------------------------------------------
  // Configuration

  /// Adds an entry in a cube from `lo` to `hi`, in the time window 1000 to 1064 ns,
  /// with an activity which gives a Poisson mean of 1 (L550-552).
  void addEntry(evgen::RadioGenCfg& cfg,
                std::string const& nuclide,
                std::string const& material = "LAr",
                double lo = 0.,
                double hi = 64.)
  {
    double const side = hi - lo;
    cfg.nuclide.push_back(nuclide);
    cfg.material.push_back(material);
    cfg.bq.push_back(1.0e9 / (side * side * side * 64.));
    cfg.t0.push_back(1000.);
    cfg.t1.push_back(1064.);
    cfg.x0.push_back(lo);
    cfg.y0.push_back(lo);
    cfg.z0.push_back(lo);
    cfg.x1.push_back(hi);
    cfg.y1.push_back(hi);
    cfg.z1.push_back(hi);
  }

  evgen::RadioGenCfg oneEntry(std::string const& nuclide,
                              std::string const& material = "LAr",
                              double lo = 0.,
                              double hi = 64.)
  {
    evgen::RadioGenCfg cfg{};
    addEntry(cfg, nuclide, material, lo, hi);
    return cfg;
  }

  //---------------------------------------------------------------------------
  // Spectra

  std::unique_ptr<TH1D> makeHist(std::vector<double> const& contents,
                                 double xmax,
                                 char const* name = "hist")
  {
    int const n = static_cast<int>(contents.size());
    auto hist = std::make_unique<TH1D>(name, name, n, 0., xmax);
    hist->SetDirectory(nullptr);
    for (int i = 0; i < n; ++i)
      hist->SetBinContent(i + 1, contents[i]);
    return hist;
  }

  struct Spectrum {
    double integral = 0.;
    std::unique_ptr<TH1D> hist;
  };

  /// One bin from 0 to `width` keV: a draw r gives the kinetic energy r * width (L917-922).
  Spectrum oneBin(double integral, double width)
  {
    return {integral, makeHist({1.}, width)};
  }

  void addSpectrum(evgen::RadioGenSpectra& spectra,
                   std::string const& name,
                   Spectrum alpha,
                   Spectrum beta,
                   Spectrum gamma,
                   Spectrum neutron)
  {
    spectra.spectrumname.push_back(name);
    spectra.alphaintegral.push_back(alpha.integral);
    spectra.alphaspectrum.push_back(std::move(alpha.hist));
    spectra.betaintegral.push_back(beta.integral);
    spectra.betaspectrum.push_back(std::move(beta.hist));
    spectra.gammaintegral.push_back(gamma.integral);
    spectra.gammaspectrum.push_back(std::move(gamma.hist));
    spectra.neutronintegral.push_back(neutron.integral);
    spectra.neutronspectrum.push_back(std::move(neutron.hist));
  }

  /// The five 42Ar beta spectra; a draw of 0.5 in channel k gives k * 500 keV.
  evgen::RadioGenSpectra ar42Spectra()
  {
    evgen::RadioGenSpectra spectra;
    for (int k = 1; k <= 5; ++k)
      addSpectrum(spectra, "42Ar_" + std::to_string(k), {}, oneBin(1., 1000. * k), {}, {});
    return spectra;
  }

  /// Momentum for kinetic energy `t` and mass `m`, L885-887.
  double momentum(double t, double m)
  {
    double const e = t + m;
    return std::sqrt(e * e - m * m);
  }

  //---------------------------------------------------------------------------
  // Checks

  void checkGamma(simb::MCParticle const& part, int trackId, double energy)
  {
    // Ar42Gamma2-5 (L934-1005): PDG 22, mass 0, momentum copied from the table in the code.
    // With the `alongX` draws, px = p*1*1 and E = sqrt(p*p) are exactly p (L686-691).
    BOOST_TEST(part.TrackId() == trackId);
    BOOST_TEST(part.PdgCode() == 22);
    BOOST_TEST(part.Px() == energy);
    BOOST_TEST(part.Py() == 0.);
    BOOST_TEST(part.Pz() == 0.);
    BOOST_TEST(part.E() == energy);
    BOOST_TEST(part.Mass() == 0.);
  }

  /// One 42Ar decay; `tail` are the draws after those of the beta particle.
  void checkAr42Chain(double bSelect,
                      int channel,
                      Draws const& tail,
                      std::vector<double> const& gammaEnergies)
  {
    SamplingGeometry geo;
    auto const cfg = oneEntry("42Ar");
    auto const spectra = ar42Spectra();
    // Poisson (L553), position (L562-566), channel (L608), type and energy (L849, L917),
    // beta direction (L683, L687), then the gamma chain.
    ScriptedEngine engine{join({candidates(1), middle, {bSelect, 0.5, 0.5}, alongX, tail})};

    auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

    BOOST_TEST(engine.used() == engine.size());
    int const nExpected = 1 + static_cast<int>(gammaEnergies.size());
    BOOST_REQUIRE_EQUAL(truth.NParticles(), nExpected);

    // The beta comes first (L611, L616, L623, L630, L635), from the spectrum of this channel.
    auto const& beta = truth.GetParticle(0);
    BOOST_TEST(beta.TrackId() == -1);
    BOOST_TEST(beta.PdgCode() == 11);
    BOOST_TEST(beta.Px() == momentum(channel * 500. / 1.0e6, electronMass), tt::tolerance(1e-10));

    for (std::size_t i = 0; i < gammaEnergies.size(); ++i) {
      BOOST_TEST_CONTEXT("gamma " << i)
      {
        checkGamma(truth.GetParticle(static_cast<int>(i) + 1),
                   -2 - static_cast<int>(i),
                   gammaEnergies[i]);
      }
    }

    // All products of a decay share one point (L653-673): middle of box and window.
    for (int i = 0; i < truth.NParticles(); ++i) {
      auto const& part = truth.GetParticle(i);
      BOOST_TEST(part.Vx() == 32.);
      BOOST_TEST(part.Vy() == 32.);
      BOOST_TEST(part.Vz() == 32.);
      BOOST_TEST(part.T() == 1032.);
    }
  }

  // Branching constants, written as in L960 and L981-982 so that the doubles are identical.
  double const gamma4Chain1 = (0.052 / (0.052 + 0.020));
  double const gamma5Chain1 = (0.0033 / (0.0033 + 0.0201 + 0.041));
  double const gamma5Chain2 = (0.0201 / (0.0033 + 0.0201 + 0.041));

  auto radioGenError(std::string text)
  {
    return [text = std::move(text)](cet::exception const& e) {
      return e.category() == "RadioGen" && std::string{e.what()}.find(text) != std::string::npos;
    };
  }

  //---------------------------------------------------------------------------
  // Spectrum files, written in the working directory of the test

  using Graphs = std::map<std::string, std::vector<double>>;

  void writeSpectrumFile(std::string const& dir, std::string const& filename, Graphs const& graphs)
  {
    std::filesystem::create_directories(dir);
    TFile file((dir + filename).c_str(), "RECREATE");
    for (auto const& [name, y] : graphs) {
      std::vector<double> x;
      for (std::size_t i = 0; i < y.size(); ++i)
        x.push_back(1000. + 7. * i); // the x values are not used (L745-748)
      TGraph graph(static_cast<int>(y.size()), x.data(), y.data());
      graph.Write(name.c_str());
    }
    file.Close();
  }

  /// readfile() looks for the files relative to FW_SEARCH_PATH (L722-726).
  void searchInWorkingDirectory()
  {
    ::setenv("FW_SEARCH_PATH", ".", 1);
  }

  //---------------------------------------------------------------------------
  // Detector properties: defaultTimeWindow() reads only the two sizes (L1061-1062).

  class FixedProperties : public detinfo::DetectorProperties {
  public:
    using detinfo::DetectorProperties::Density; // the overload without argument

    double Efield(unsigned int) const override { return 0.; }
    double DriftVelocity(double, double) const override { return 0.; }
    double BirksCorrection(double) const override { return 0.; }
    double BirksCorrection(double, double) const override { return 0.; }
    double ModBoxCorrection(double) const override { return 0.; }
    double ModBoxCorrection(double, double) const override { return 0.; }
    double ElectronLifetime() const override { return 0.; }
    double Density(double) const override { return 0.; }
    double Temperature() const override { return 0.; }
    double Eloss(double, double, double) const override { return 0.; }
    double ElossVar(double, double) const override { return 0.; }
    double ElectronsToADC() const override { return 0.; }
    unsigned int NumberTimeSamples() const override { return 3000; }
    unsigned int ReadOutWindowSize() const override { return 2000; }
    double TimeOffsetU() const override { return 0.; }
    double TimeOffsetV() const override { return 0.; }
    double TimeOffsetZ() const override { return 0.; }
    bool SimpleBoundary() const override { return false; }
    detinfo::DetectorPropertiesData DataFor(detinfo::DetectorClocksData const&) const override
    {
      return detinfo::DetectorPropertiesData{*this, 0., {}, {}};
    }
  };

} // local namespace

//=============================================================================
// 222Rn and 59Ni

BOOST_AUTO_TEST_CASE(rn222_decay_makes_one_alpha_from_eight_draws)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("222Rn");
  // L553 Poisson -> 1; L562-566 four draws; L580-592 -> dirCalc, two draws.
  ScriptedEngine engine{join({candidates(1), middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 8u);
  BOOST_TEST(truth.Origin() == simb::kSingleParticle); // L468
  BOOST_TEST(!truth.NeutrinoSet());
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);

  // L582-592: t = 0.00548952 GeV, mass m_alpha; L664-667: explicit mass, mother -1, status 1.
  auto const& part = truth.GetParticle(0);
  double const p = momentum(0.00548952, alphaMass);
  BOOST_TEST(part.TrackId() == -1);
  BOOST_TEST(part.PdgCode() == alphaPDG);
  BOOST_TEST(part.StatusCode() == 1);
  BOOST_TEST(part.Mother() == -1);
  BOOST_TEST(part.Process() == "primary");
  BOOST_TEST(part.EndProcess() == "");
  BOOST_TEST(part.Mass() == alphaMass);
  BOOST_TEST(part.Weight() == 0.);
  BOOST_TEST(part.NumberTrajectoryPoints() == 1u);
  BOOST_TEST(part.Px() == p, tt::tolerance(1e-10));
  BOOST_TEST(part.Py() == 0.);
  BOOST_TEST(part.Pz() == 0.);
  BOOST_TEST(part.E() == std::sqrt(p * p + alphaMass * alphaMass), tt::tolerance(1e-12));
  BOOST_TEST(part.Vx() == 32.);
  BOOST_TEST(part.Vy() == 32.);
  BOOST_TEST(part.Vz() == 32.);
  BOOST_TEST(part.T() == 1032.);
}

BOOST_AUTO_TEST_CASE(ni59_decay_makes_one_gamma_from_eight_draws)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni");
  // L594-601: p = 0.008997 GeV copied, mass 0, PDG 22, one dirCalc.
  ScriptedEngine engine{join({candidates(1), middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 8u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  checkGamma(truth.GetParticle(0), -1, 0.008997);
}

BOOST_AUTO_TEST_CASE(direction_draws_cos_theta_then_phi)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni");
  // L683: first draw, cos(theta) = 2*0.75 - 1 = 0.5. L687: second, phi = 2 pi 0.25.
  ScriptedEngine engine{join({candidates(1), middle, {0.75, 0.25}})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  auto const& part = truth.GetParticle(0);
  double const p = 0.008997;
  BOOST_CHECK_SMALL(part.Px(), 1e-15); // cos(pi/2)
  BOOST_TEST(part.Py() == p * std::sqrt(0.75), tt::tolerance(1e-12));
  BOOST_TEST(part.Pz() == p * 0.5, tt::tolerance(1e-12));
}

//=============================================================================
// Candidates, position, material

BOOST_AUTO_TEST_CASE(position_and_time_take_four_draws_in_compiler_order)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni");
  // L562-566: which of x, y, z, t gets which of the four values is up to the compiler.
  ScriptedEngine engine{join({candidates(1), {0.125, 0.25, 0.5, 0.75}, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 8u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  auto const& part = truth.GetParticle(0);
  // Box 0 to 64 cm, window 1000 to 1064 ns: each result is offset + draw * 64, exact in binary.
  std::vector<double> fractions{
    part.Vx() / 64., part.Vy() / 64., part.Vz() / 64., (part.T() - 1000.) / 64.};
  std::sort(fractions.begin(), fractions.end());
  std::vector<double> const expected{0.125, 0.25, 0.5, 0.75};
  BOOST_TEST(fractions == expected, tt::per_element());
}

BOOST_AUTO_TEST_CASE(candidate_count_follows_activity_time_window_and_volume)
{
  SamplingGeometry geo;
  // L550-552: |0.5 Bq/cc * 2e9 ns * 1 * 2 * 1 cm3| / 1e9 = mean 2; exp(-2) = 0.135335...
  evgen::RadioGenCfg cfg{};
  cfg.nuclide = {"59Ni"};
  cfg.material = {"nothing"}; // every candidate is rejected (L571), after its four draws
  cfg.bq = {0.5};
  cfg.t0 = {1.0e9};
  cfg.t1 = {3.0e9};
  cfg.x0 = {0.};
  cfg.y0 = {0.};
  cfg.z0 = {0.};
  cfg.x1 = {1.};
  cfg.y1 = {2.};
  cfg.z1 = {1.};

  // 0.5 * 0.5 * 0.5413 = 0.135325 is not above exp(-2): two candidates.
  ScriptedEngine two{join({{0.5, 0.5, 0.5413}, middle, middle})};
  BOOST_TEST(evgen::generateDecays(cfg, {}, geo.manager(), two).NParticles() == 0);
  BOOST_TEST(two.used() == 11u);

  // 0.5 * 0.5 * 0.5414 = 0.13535 is above it; one more draw makes three candidates.
  ScriptedEngine three{join({{0.5, 0.5, 0.5414, 0.5}, middle, middle, middle})};
  BOOST_TEST(evgen::generateDecays(cfg, {}, geo.manager(), three).NParticles() == 0);
  BOOST_TEST(three.used() == 16u);
}

BOOST_AUTO_TEST_CASE(zero_activity_takes_one_draw_and_makes_nothing)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  cfg.bq[0] = 0.;
  // L553: exp(-0) = 1, so the first draw ends the Poisson loop with 0.
  ScriptedEngine engine{Draws{0.5}};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 1u);
  BOOST_TEST(truth.NParticles() == 0);
}

BOOST_AUTO_TEST_CASE(reversed_corner_is_accepted_quirk)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  cfg.x0[0] = 64.;
  cfg.x1[0] = 0.;
  // L551: x1 - x0 = -64 makes the product negative, and fabs gives a mean of +1. Without fabs
  // the mean would be -1, for which CLHEP returns 0 candidates without a draw.
  // L563: x = 64 + 0.25 * (0 - 64).
  ScriptedEngine engine{join({candidates(1), {0.25, 0.25, 0.25, 0.25}, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 8u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  auto const& part = truth.GetParticle(0);
  BOOST_TEST(part.Vx() == 48.);
  BOOST_TEST(part.Vy() == 16.);
  BOOST_TEST(part.Vz() == 16.);
  BOOST_TEST(part.T() == 1016.);
}

BOOST_AUTO_TEST_CASE(negative_activity_is_accepted_quirk)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  cfg.bq[0] = -cfg.bq[0];
  // L551: the activity alone makes the product negative, and fabs gives a mean of +1. Without
  // fabs the mean would be -1, for which CLHEP returns 0 candidates without a draw.
  ScriptedEngine engine{join({candidates(1), middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 8u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  checkGamma(truth.GetParticle(0), -1, 0.008997);
}

BOOST_AUTO_TEST_CASE(material_pattern_must_match_the_whole_material_name)
{
  SamplingGeometry geo;
  // Box -400 to 400 cm: draws of 0.5 give the origin (LAr), 0.875 gives (300,300,300) (vacuum).
  struct Trial {
    std::string pattern;
    double draw;
    bool accepted;
  };
  std::vector<Trial> const trials{{"LAr", 0.5, true},
                                  {"LA", 0.5, false},           // no partial match
                                  {"lar", 0.5, false},          // case sensitive
                                  {"mediumArgon", 0.5, false},  // material, not medium, name
                                  {"L.r", 0.5, true},           // a regular expression
                                  {"LAr", 0.875, false},
                                  {"LAr|Vacuum", 0.875, true},
                                  {".*", 0.875, true}};
  for (auto const& trial : trials) {
    BOOST_TEST_CONTEXT("pattern " << trial.pattern << ", draw " << trial.draw)
    {
      auto const cfg = oneEntry("59Ni", trial.pattern, -400., 400.);
      // L569-571: std::regex_match of the material name at the point.
      ScriptedEngine engine{join({candidates(1), Draws(4, trial.draw), alongX})};
      auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);
      BOOST_TEST(truth.NParticles() == (trial.accepted ? 1 : 0));
      BOOST_TEST(engine.used() == (trial.accepted ? 8u : 6u));
    }
  }
}

BOOST_AUTO_TEST_CASE(rejected_candidate_takes_no_product_draws_and_no_track_id)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni", "LAr", -400., 400.);
  // First candidate in vacuum: L571 `continue` before any product. Second in LAr.
  ScriptedEngine engine{join({candidates(2), Draws(4, 0.875), middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 13u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  BOOST_TEST(truth.GetParticle(0).TrackId() == -1);
}

BOOST_AUTO_TEST_CASE(wildcard_star_is_not_a_material_pattern_issue9)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni", "*");
  // L553 draws first, then L555 builds the std::regex, which rejects a leading `*`.
  ScriptedEngine engine{candidates(0)};

  BOOST_CHECK_THROW(evgen::generateDecays(cfg, {}, geo.manager(), engine), std::regex_error);
  BOOST_TEST(engine.used() == 1u);
}

//=============================================================================
// IsFirstSignalSpecial

BOOST_AUTO_TEST_CASE(first_signal_special_puts_first_candidate_at_time_zero)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  cfg.isFirstSignalSpecial = true;
  // L566: candidate 0 has t = 0 and only three draws; candidate 1 has four.
  ScriptedEngine engine{join({candidates(2), {0.125, 0.25, 0.5}, alongX, middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 14u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 2);
  auto const& first = truth.GetParticle(0);
  BOOST_TEST(first.T() == 0.);
  std::vector<double> fractions{first.Vx() / 64., first.Vy() / 64., first.Vz() / 64.};
  std::sort(fractions.begin(), fractions.end());
  std::vector<double> const expected{0.125, 0.25, 0.5};
  BOOST_TEST(fractions == expected, tt::per_element());
  BOOST_TEST(truth.GetParticle(1).T() == 1032.);
}

BOOST_AUTO_TEST_CASE(first_signal_special_applies_to_each_entry_issue5)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  addEntry(cfg, "222Rn");
  cfg.isFirstSignalSpecial = true;
  // L556 restarts idecay for each entry, so L566 holds once per entry, not once per event.
  Draws const three(3, 0.5);
  ScriptedEngine engine{join({candidates(1), three, alongX, candidates(1), three, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 14u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 2);
  BOOST_TEST(truth.GetParticle(0).T() == 0.);
  BOOST_TEST(truth.GetParticle(1).T() == 0.);
}

BOOST_AUTO_TEST_CASE(rejected_first_candidate_leaves_no_decay_at_time_zero_issue5)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni", "LAr", -400., 400.);
  cfg.isFirstSignalSpecial = true;
  // Candidate 0 (three draws) is in vacuum and dropped at L571; candidate 1 has a drawn time.
  ScriptedEngine engine{join({candidates(2), Draws(3, 0.875), middle, alongX})};

  auto const truth = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  BOOST_TEST(engine.used() == 12u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  BOOST_TEST(truth.GetParticle(0).T() == 1032.);
}

//=============================================================================
// General case

BOOST_AUTO_TEST_CASE(general_decay_takes_type_then_energy_then_direction)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("test");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "test", {}, oneBin(1., 1000.), {}, {});
  // L849 type draw, L917 energy draw (x = 1000 * 0.25 keV), L683 and L687 direction.
  ScriptedEngine engine{join({candidates(1), middle, {0.5, 0.25}, alongX})};

  auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

  BOOST_TEST(engine.used() == 10u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  auto const& part = truth.GetParticle(0);
  BOOST_TEST(part.TrackId() == -1);
  BOOST_TEST(part.PdgCode() == 11); // L864
  BOOST_TEST(part.StatusCode() == 1);
  BOOST_TEST(part.Mother() == -1);
  BOOST_TEST(part.Process() == "primary");
  BOOST_TEST(part.Px() == momentum(250. / 1.0e6, electronMass), tt::tolerance(1e-10));
  BOOST_TEST(part.E() == 250. / 1.0e6 + electronMass, tt::tolerance(1e-10));
}

BOOST_AUTO_TEST_CASE(particle_type_follows_cumulative_integrals)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("mix");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra,
              "mix",
              oneBin(0.25, 1000.),
              oneBin(0.25, 2000.),
              oneBin(0.25, 3000.),
              oneBin(0.25, 4000.));
  // L858-878: alpha, beta, gamma with `<=` on the running sum, else neutron.
  struct Trial {
    double rtype;
    int pdg;
    double width;
    double mass;
  };
  std::vector<Trial> const trials{{0.25, alphaPDG, 1000., alphaMass},
                                  {0.2500001, 11, 2000., electronMass},
                                  {0.5, 11, 2000., electronMass},
                                  {0.75, 22, 3000., 0.},
                                  {0.7500001, 2112, 4000., neutronMass}};
  for (auto const& trial : trials) {
    BOOST_TEST_CONTEXT("type draw " << trial.rtype)
    {
      ScriptedEngine engine{join({candidates(1), middle, {trial.rtype, 0.5}, alongX})};
      auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);
      BOOST_TEST(engine.used() == 10u);
      BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
      auto const& part = truth.GetParticle(0);
      double const t = 0.5 * trial.width / 1.0e6;
      BOOST_TEST(part.PdgCode() == trial.pdg);
      BOOST_TEST(part.Px() == momentum(t, trial.mass), tt::tolerance(1e-10));
      BOOST_TEST(part.E() == t + trial.mass, tt::tolerance(1e-10));
    }
  }
}

BOOST_AUTO_TEST_CASE(energy_is_interpolated_inside_the_chosen_bin)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("steps");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "steps", {}, {}, {1., makeHist({1., 0., 3.}, 300.)}, {});
  // L905-923: partial sums 0, 0.25, 0.25, 1; bins 100 keV wide.
  //   0.125: bin 1, 0 + 100 * 0.125/0.25 = 50 keV
  //   0.25 : the search returns the first equal sum (the empty bin 2): its low edge, 100 keV
  //   0.625: bin 3, 200 + 100 * 0.375/0.75 = 250 keV
  std::vector<std::pair<double, double>> const trials{{0.125, 50.}, {0.25, 100.}, {0.625, 250.}};
  for (auto const& [draw, keV] : trials) {
    BOOST_TEST_CONTEXT("energy draw " << draw)
    {
      ScriptedEngine engine{join({candidates(1), middle, {0.5, draw}, alongX})};
      auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);
      BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
      BOOST_TEST(truth.GetParticle(0).E() == keV / 1.0e6, tt::tolerance(1e-12));
    }
  }
}

BOOST_AUTO_TEST_CASE(empty_spectrum_gives_zero_kinetic_energy_without_a_draw)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("empty");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "empty", {}, {1., makeHist({0., 0.}, 200.)}, {}, {});
  // L912 returns 0 before the draw of L917.
  ScriptedEngine engine{join({candidates(1), middle, {0.5}, alongX})};

  auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

  BOOST_TEST(engine.used() == 9u);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  BOOST_TEST(truth.GetParticle(0).PdgCode() == 11);
  BOOST_TEST(truth.GetParticle(0).Px() == 0.);
  BOOST_TEST(truth.GetParticle(0).E() == electronMass, tt::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(stored_mass_is_from_pdg_table_energy_from_constant_issue10)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("mix");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "mix", {}, oneBin(0.5, 1000.), {}, oneBin(0.5, 1000.));
  ScriptedEngine engine{
    join({candidates(2), middle, {0.25, 0.5}, alongX, middle, {0.75, 0.5}, alongX})};

  auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 2);
  // L670: no mass is passed, so MCParticle takes the ROOT table value.
  // L691: E uses the constants of L281-283.
  std::vector<std::pair<int, double>> const species{{11, electronMass}, {2112, neutronMass}};
  for (int i = 0; i < 2; ++i) {
    auto const [pdg, constant] = species[i];
    auto const& part = truth.GetParticle(i);
    double const tableMass = TDatabasePDG::Instance()->GetParticle(pdg)->Mass();
    double const p = momentum(500. / 1.0e6, constant);
    BOOST_TEST(part.PdgCode() == pdg);
    BOOST_TEST(part.Mass() == tableMass);
    BOOST_TEST(part.Mass() != constant);
    BOOST_TEST(part.E() == std::sqrt(p * p + constant * constant), tt::tolerance(1e-12));
  }
}

BOOST_AUTO_TEST_CASE(first_spectrum_with_a_name_is_used_issue13)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("twice");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "twice", {}, {}, oneBin(1., 1000.), {});
  addSpectrum(spectra, "twice", {}, {}, oneBin(1., 2000.), {});
  // L837-842: the search stops at the first match.
  ScriptedEngine engine{join({candidates(1), middle, {0.5, 0.5}, alongX})};

  auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 1);
  BOOST_TEST(truth.GetParticle(0).E() == 500. / 1.0e6, tt::tolerance(1e-12));
}

//=============================================================================
// Exceptions while sampling

BOOST_AUTO_TEST_CASE(nuclide_without_spectrum_throws_when_a_decay_is_accepted)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("99Xx");

  // No candidate: samplespectrum() is never called.
  ScriptedEngine none{candidates(0)};
  BOOST_TEST(evgen::generateDecays(cfg, {}, geo.manager(), none).NParticles() == 0);

  // L843-846: thrown before the type draw of L849.
  ScriptedEngine engine{join({candidates(1), middle})};
  BOOST_CHECK_EXCEPTION(evgen::generateDecays(cfg, {}, geo.manager(), engine),
                        cet::exception,
                        radioGenError("Ununderstood nuclide:  99Xx"));
  BOOST_TEST(engine.used() == 6u);
}

BOOST_AUTO_TEST_CASE(type_draw_above_all_spectra_throws_without_redraw_issue8)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("half");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "half", {}, oneBin(0.5, 1000.), {}, {});
  // L854-884: ten tries with the same rtype = 0.75. The last value must stay unused.
  ScriptedEngine engine{join({candidates(1), middle, {0.75, 0.25}})};

  BOOST_CHECK_EXCEPTION(evgen::generateDecays(cfg, spectra, geo.manager(), engine),
                        cet::exception,
                        radioGenError("Normalization problem with nuclide:  half"));
  BOOST_TEST(engine.used() == 7u);
}

BOOST_AUTO_TEST_CASE(negative_bin_throws)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("bad");
  evgen::RadioGenSpectra spectra;
  addSpectrum(spectra, "bad", {}, {1., makeHist({1., -1.}, 200., "badhist")}, {}, {});
  // L907-908.
  ScriptedEngine engine{join({candidates(1), middle, {0.5}})};

  BOOST_CHECK_EXCEPTION(evgen::generateDecays(cfg, spectra, geo.manager(), engine),
                        cet::exception,
                        radioGenError("Negative bin:  2 badhist"));
}

//=============================================================================
// 42Ar

BOOST_AUTO_TEST_CASE(ar42_channel_thresholds_are_exclusive)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("42Ar");
  auto const spectra = ar42Spectra();
  // L609, L614, L621, L628: `bSelect < threshold`, so the threshold belongs to the next channel.
  struct Trial {
    double bSelect;
    int channel;
  };
  std::vector<Trial> const trials{{nearZero, 1},
                                  {std::nextafter(0.819, 0.), 1},
                                  {0.819, 2},
                                  {std::nextafter(0.9954, 0.), 2},
                                  {0.9954, 3},
                                  {std::nextafter(0.9988, 0.), 3},
                                  {0.9988, 4},
                                  {std::nextafter(0.9993, 0.), 4},
                                  {0.9993, 5},
                                  {0.99999, 5}};
  // With every later draw 0.5, the channels give 0, 1, 2, 2 and 2 gammas.
  std::vector<int> const nParticles{1, 2, 3, 3, 3};
  for (auto const& trial : trials) {
    BOOST_TEST_CONTEXT("channel draw " << trial.bSelect)
    {
      ScriptedEngine engine{join({candidates(1), middle, {trial.bSelect}, Draws(20, 0.5)})};
      auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);
      BOOST_REQUIRE_EQUAL(truth.NParticles(), nParticles[trial.channel - 1]);
      BOOST_TEST(truth.GetParticle(0).E() == trial.channel * 500. / 1.0e6 + electronMass,
                 tt::tolerance(1e-10));
    }
  }
}

BOOST_AUTO_TEST_CASE(ar42_channel1_beta_only)
{
  checkAr42Chain(0.5, 1, {}, {}); // L609-613
}

BOOST_AUTO_TEST_CASE(ar42_channel2_one_gamma)
{
  checkAr42Chain(0.9, 2, alongX, {0.0015246}); // L617, L938
}

BOOST_AUTO_TEST_CASE(ar42_channel3_two_gammas)
{
  checkAr42Chain(0.997, 3, join({alongX, alongX}), {0.0003126, 0.0015246}); // L948-952
}

BOOST_AUTO_TEST_CASE(ar42_channel4_first_chain)
{
  // L961: draw below chan1 -> 899.7 keV, then Ar42Gamma2.
  checkAr42Chain(0.999, 4, join({{nearZero}, alongX, alongX}), {0.0008997, 0.0015246});
}

BOOST_AUTO_TEST_CASE(ar42_channel4_second_chain)
{
  // L961: `<`, so a draw equal to chan1 gives the 2424.3 keV gamma alone (L968-973).
  checkAr42Chain(0.999, 4, join({{gamma4Chain1}, alongX}), {0.0024243});
}

BOOST_AUTO_TEST_CASE(ar42_channel5_first_chain)
{
  // L984-989: 692.0 and 1228.0 keV, then Ar42Gamma2.
  checkAr42Chain(
    0.9995, 5, join({{nearZero}, alongX, alongX, alongX}), {0.000692, 0.001228, 0.0015246});
}

BOOST_AUTO_TEST_CASE(ar42_channel5_second_chain_then_channel4_first)
{
  // L984 `<`: chan1 itself is the second chain (L991-996): 1021.2 keV, then Ar42Gamma4,
  // whose own draw comes after the 1021.2 keV direction.
  checkAr42Chain(0.9995,
                 5,
                 join({{gamma5Chain1}, alongX, {nearZero}, alongX, alongX}),
                 {0.0010212, 0.0008997, 0.0015246});
}

BOOST_AUTO_TEST_CASE(ar42_channel5_second_chain_then_channel4_second)
{
  checkAr42Chain(
    0.9995, 5, join({{gamma5Chain1}, alongX, {gamma4Chain1}, alongX}), {0.0010212, 0.0024243});
}

BOOST_AUTO_TEST_CASE(ar42_channel5_third_chain)
{
  // L991 `<`: chan1 + chan2 itself is the third chain (L998-1003).
  checkAr42Chain(0.9995,
                 5,
                 join({{gamma5Chain1 + gamma5Chain2}, alongX, alongX}),
                 {0.0019208, 0.0015246});
}

//=============================================================================
// Entries and track IDs

BOOST_AUTO_TEST_CASE(track_ids_run_on_over_entries_in_entry_order)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("59Ni");
  addEntry(cfg, "222Rn");
  addEntry(cfg, "42Ar");
  addEntry(cfg, "222Rn");
  auto const spectra = ar42Spectra();
  // L470-473: one counter for all entries; each entry has its own Poisson draw.
  ScriptedEngine engine{join({candidates(2), middle, alongX, middle, alongX, // 59Ni
                              candidates(0),                                 // 222Rn, none
                              candidates(1), middle, {0.9, 0.5, 0.5}, alongX, alongX, // 42Ar
                              candidates(1), middle, alongX})};                       // 222Rn

  auto const truth = evgen::generateDecays(cfg, spectra, geo.manager(), engine);

  BOOST_TEST(engine.used() == engine.size());
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 5);
  std::vector<int> ids, pdgs;
  for (int i = 0; i < truth.NParticles(); ++i) {
    ids.push_back(truth.GetParticle(i).TrackId());
    pdgs.push_back(truth.GetParticle(i).PdgCode());
  }
  std::vector<int> const expectedIds{-1, -2, -3, -4, -5};
  std::vector<int> const expectedPdgs{22, 22, 11, 22, alphaPDG};
  BOOST_TEST(ids == expectedIds, tt::per_element());
  BOOST_TEST(pdgs == expectedPdgs, tt::per_element());
}

BOOST_AUTO_TEST_CASE(track_ids_restart_in_each_event)
{
  SamplingGeometry geo;
  auto const cfg = oneEntry("59Ni");
  Draws const oneDecay = join({candidates(1), middle, alongX});
  ScriptedEngine engine{join({oneDecay, oneDecay})};

  auto const first = evgen::generateDecays(cfg, {}, geo.manager(), engine);
  auto const second = evgen::generateDecays(cfg, {}, geo.manager(), engine);

  // L470: the counter is set to -1 at the start of every event.
  BOOST_REQUIRE_EQUAL(first.NParticles(), 1);
  BOOST_REQUIRE_EQUAL(second.NParticles(), 1);
  BOOST_TEST(first.GetParticle(0).TrackId() == -1);
  BOOST_TEST(second.GetParticle(0).TrackId() == -1);
}

BOOST_AUTO_TEST_CASE(sample_one_appends_and_continues_from_the_given_counter)
{
  SamplingGeometry geo;
  auto cfg = oneEntry("222Rn");
  addEntry(cfg, "59Ni");
  simb::MCTruth truth;
  int counter = -10;
  ScriptedEngine engine{join({candidates(1), middle, alongX, candidates(1), middle, alongX})};

  // L539-675: entry `i` only; L655-659 take the counter, then decrement it.
  evgen::sampleOne(cfg, {}, 1, counter, truth, geo.manager(), engine);
  evgen::sampleOne(cfg, {}, 0, counter, truth, geo.manager(), engine);

  BOOST_TEST(counter == -12);
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 2);
  BOOST_TEST(truth.GetParticle(0).PdgCode() == 22);
  BOOST_TEST(truth.GetParticle(0).TrackId() == -10);
  BOOST_TEST(truth.GetParticle(1).PdgCode() == alphaPDG);
  BOOST_TEST(truth.GetParticle(1).TrackId() == -11);
}

BOOST_AUTO_TEST_CASE(no_entries_give_an_empty_single_particle_truth)
{
  SamplingGeometry geo;
  ScriptedEngine engine{Draws{}};

  // L467-473 with an empty list.
  auto const truth = evgen::generateDecays({}, {}, geo.manager(), engine);

  BOOST_TEST(truth.Origin() == simb::kSingleParticle);
  BOOST_TEST(truth.NParticles() == 0);
  BOOST_TEST(engine.used() == 0u);
}

//=============================================================================
// readSpectra

BOOST_AUTO_TEST_CASE(radon_and_nickel_need_no_spectrum_file)
{
  searchInWorkingDirectory();

  // L420-425.
  auto const spectra = evgen::readSpectra({"222Rn", "59Ni"}, "radiogen_none/");

  BOOST_TEST(spectra.spectrumname.empty());
  BOOST_TEST(spectra.alphaspectrum.empty());
  BOOST_TEST(spectra.alphaintegral.empty());
  BOOST_TEST(spectra.betaspectrum.empty());
  BOOST_TEST(spectra.betaintegral.empty());
  BOOST_TEST(spectra.gammaspectrum.empty());
  BOOST_TEST(spectra.gammaintegral.empty());
  BOOST_TEST(spectra.neutronspectrum.empty());
  BOOST_TEST(spectra.neutronintegral.empty());
}

BOOST_AUTO_TEST_CASE(spectrum_files_and_their_order)
{
  searchInWorkingDirectory();
  std::string const dir = "radiogen_names/";
  // L403-451: file name for each nuclide; the bin content identifies the file.
  std::vector<std::pair<std::string, std::string>> const files{
    {"39Ar", "Argon_39.root"},
    {"60Co", "Cobalt_60.root"},
    {"85Kr", "Krypton_85.root"},
    {"40K", "Potassium_40.root"},
    {"232Th", "Thorium_232.root"},
    {"238U", "Uranium_238.root"},
    {"14C", "14C.root"},
    {"42Ar_1", "Argon_42_1.root"},
    {"42Ar_2", "Argon_42_2.root"},
    {"42Ar_3", "Argon_42_3.root"},
    {"42Ar_4", "Argon_42_4.root"},
    {"42Ar_5", "Argon_42_5.root"}};
  for (std::size_t i = 0; i < files.size(); ++i)
    writeSpectrumFile(dir, files[i].second, {{"Betas", {i + 1.}}});

  auto const spectra = evgen::readSpectra(
    {"39Ar", "60Co", "85Kr", "40K", "232Th", "238U", "14C", "222Rn", "59Ni", "42Ar"}, dir);

  BOOST_REQUIRE_EQUAL(spectra.spectrumname.size(), files.size());
  BOOST_REQUIRE_EQUAL(spectra.betaspectrum.size(), files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    BOOST_TEST_CONTEXT(files[i].second)
    {
      BOOST_TEST(spectra.spectrumname[i] == files[i].first);
      BOOST_REQUIRE(static_cast<bool>(spectra.betaspectrum[i]));
      BOOST_TEST(spectra.betaspectrum[i]->GetBinContent(1) == i + 1.);
      BOOST_TEST(spectra.betaintegral[i] == 1.);
    }
  }
}

BOOST_AUTO_TEST_CASE(graph_points_become_unit_bins_issue13)
{
  searchInWorkingDirectory();
  std::string const dir = "radiogen_graphs/";
  writeSpectrumFile(
    dir,
    "Foo.root",
    {{"Alphas", {1.}}, {"Betas", {1., 2., 1.}}, {"Gammas", {3.}}, {"Neutrons", {2.}}});
  TH1::AddDirectory(true);

  auto const spectra = evgen::readSpectra({"Foo"}, dir);

  BOOST_TEST(TH1::AddDirectoryStatus()); // L716, L820: restored
  BOOST_REQUIRE_EQUAL(spectra.spectrumname.size(), 1u);
  BOOST_REQUIRE(static_cast<bool>(spectra.alphaspectrum[0]));
  BOOST_REQUIRE(static_cast<bool>(spectra.betaspectrum[0]));
  BOOST_REQUIRE(static_cast<bool>(spectra.gammaspectrum[0]));
  BOOST_REQUIRE(static_cast<bool>(spectra.neutronspectrum[0]));

  // L822-829: integrals 1, 4, 3, 2 divided by their sum, 10.
  BOOST_TEST(spectra.alphaintegral[0] == 0.1, tt::tolerance(1e-14));
  BOOST_TEST(spectra.betaintegral[0] == 0.4, tt::tolerance(1e-14));
  BOOST_TEST(spectra.gammaintegral[0] == 0.3, tt::tolerance(1e-14));
  BOOST_TEST(spectra.neutronintegral[0] == 0.2, tt::tolerance(1e-14));

  // L759-770: bins [0, np] whatever the x values, contents copied, errors 0.
  TH1D const& beta = *spectra.betaspectrum[0];
  BOOST_TEST(std::string{beta.GetName()} == "RadioGen_Foo_Beta");
  BOOST_TEST(std::string{beta.GetTitle()} == "Beta Spectrum");
  BOOST_TEST(beta.GetNbinsX() == 3);
  BOOST_TEST(beta.GetBinLowEdge(1) == 0.);
  BOOST_TEST(beta.GetBinLowEdge(4) == 3.);
  BOOST_TEST(beta.GetBinContent(1) == 1.);
  BOOST_TEST(beta.GetBinContent(2) == 2.);
  BOOST_TEST(beta.GetBinContent(3) == 1.);
  BOOST_TEST(beta.GetBinError(2) == 0.);
  BOOST_TEST(std::string{spectra.alphaspectrum[0]->GetName()} == "RadioGen_Foo_Alpha");
  BOOST_TEST(std::string{spectra.gammaspectrum[0]->GetName()} == "RadioGen_Foo_Gamma");
  BOOST_TEST(std::string{spectra.neutronspectrum[0]->GetName()} == "RadioGen_Foo_Neutron");
}

BOOST_AUTO_TEST_CASE(all_zero_graphs_keep_zero_integrals)
{
  searchInWorkingDirectory();
  std::string const dir = "radiogen_zero/";
  writeSpectrumFile(dir, "Zero.root", {{"Betas", {0., 0.}}});

  auto const spectra = evgen::readSpectra({"Zero"}, dir);

  // L824: no normalization when the total is 0. Missing graphs: null and 0 (L753-756).
  BOOST_REQUIRE_EQUAL(spectra.spectrumname.size(), 1u);
  BOOST_TEST(static_cast<bool>(spectra.betaspectrum[0]));
  BOOST_TEST(!spectra.alphaspectrum[0]);
  BOOST_TEST(!spectra.gammaspectrum[0]);
  BOOST_TEST(!spectra.neutronspectrum[0]);
  BOOST_TEST(spectra.alphaintegral[0] == 0.);
  BOOST_TEST(spectra.betaintegral[0] == 0.);
  BOOST_TEST(spectra.gammaintegral[0] == 0.);
  BOOST_TEST(spectra.neutronintegral[0] == 0.);
}

BOOST_AUTO_TEST_CASE(file_without_graphs_is_accepted_and_fails_at_first_decay_quirk)
{
  searchInWorkingDirectory();
  std::string const dir = "radiogen_nographs/";
  writeSpectrumFile(dir, "Hollow.root", {});

  auto const spectra = evgen::readSpectra({"Hollow"}, dir);

  // L733-817: all four spectra null, no error while reading.
  BOOST_REQUIRE_EQUAL(spectra.spectrumname.size(), 1u);
  BOOST_TEST(!spectra.alphaspectrum[0]);
  BOOST_TEST(!spectra.betaspectrum[0]);
  BOOST_TEST(!spectra.gammaspectrum[0]);
  BOOST_TEST(!spectra.neutronspectrum[0]);

  // L881-883.
  SamplingGeometry geo;
  auto const cfg = oneEntry("Hollow");
  ScriptedEngine engine{join({candidates(1), middle, {0.5}})};
  BOOST_CHECK_EXCEPTION(evgen::generateDecays(cfg, spectra, geo.manager(), engine),
                        cet::exception,
                        radioGenError("Normalization problem with nuclide:  Hollow"));
}

BOOST_AUTO_TEST_CASE(repeated_nuclide_is_read_twice_issue13)
{
  searchInWorkingDirectory();
  std::string const dir = "radiogen_twice/";
  writeSpectrumFile(dir, "Dup.root", {{"Betas", {1.}}});

  // L403 loops over every entry of the list.
  auto const spectra = evgen::readSpectra({"Dup", "Dup"}, dir);

  std::vector<std::string> const expected{"Dup", "Dup"};
  BOOST_TEST(spectra.spectrumname == expected, tt::per_element());
  BOOST_TEST(spectra.betaspectrum.size() == 2u);
}

BOOST_AUTO_TEST_CASE(missing_file_throws_and_leaves_add_directory_off_issue13)
{
  searchInWorkingDirectory();
  TH1::AddDirectory(true);

  // L728-730 throws before L820 restores the setting.
  BOOST_CHECK_EXCEPTION(
    evgen::readSpectra({"39Ar"}, "radiogen_absent/"),
    cet::exception,
    radioGenError(
      "Input spectrum file radiogen_absent/Argon_39.root not found in FW_SEARCH_PATH!"));
  BOOST_TEST(!TH1::AddDirectoryStatus());
  TH1::AddDirectory(true);
}

//=============================================================================
// addVolume

BOOST_AUTO_TEST_CASE(add_volume_needs_the_exact_name)
{
  TestGeometry geo;
  geo.world()->AddNode(geo.box("volTank", 10., 20., 5.), 1);
  geo.close();
  evgen::RadioGenCfg cfg{};

  // L488: exact comparison of the volume name.
  BOOST_TEST(evgen::addVolume("volTan", geo.manager(), cfg) == 0u);
  BOOST_TEST(cfg.x0.empty());
  BOOST_TEST(cfg.z1.empty());
}

BOOST_AUTO_TEST_CASE(add_volume_gives_world_corners_of_each_placement_in_node_order)
{
  TestGeometry geo;
  auto* tank = geo.box("volTank", 10., 20., 5.);
  geo.world()->AddNode(tank, 1, new TGeoTranslation(200., 50., -30.));
  geo.world()->AddNode(tank, 2, new TGeoTranslation(-200., -50., 30.));
  geo.close();
  auto cfg = oneEntry("59Ni"); // an existing box, 0 to 64

  auto const n = evgen::addVolume("volTank", geo.manager(), cfg);

  // L496-531: one box per placement, daughters in the order they were added; integer
  // translations and no rotation, so the corners are exact. Appended after existing boxes.
  BOOST_TEST(n == 2u);
  std::vector<double> const x0{0., 190., -210.};
  std::vector<double> const y0{0., 30., -70.};
  std::vector<double> const z0{0., -35., 25.};
  std::vector<double> const x1{64., 210., -190.};
  std::vector<double> const y1{64., 70., -30.};
  std::vector<double> const z1{64., -25., 35.};
  BOOST_TEST(cfg.x0 == x0, tt::per_element());
  BOOST_TEST(cfg.y0 == y0, tt::per_element());
  BOOST_TEST(cfg.z0 == z0, tt::per_element());
  BOOST_TEST(cfg.x1 == x1, tt::per_element());
  BOOST_TEST(cfg.y1 == y1, tt::per_element());
  BOOST_TEST(cfg.z1 == z1, tt::per_element());
  // Only the coordinates grow.
  BOOST_TEST(cfg.nuclide.size() == 1u);
  BOOST_TEST(cfg.material.size() == 1u);
  BOOST_TEST(cfg.bq.size() == 1u);
  BOOST_TEST(cfg.t0.size() == 1u);
  BOOST_TEST(cfg.t1.size() == 1u);
}

BOOST_AUTO_TEST_CASE(add_volume_walks_depth_first_and_composes_placements)
{
  TestGeometry geo;
  auto* target = geo.box("volTarget", 5., 5., 5.);
  auto* holder = geo.box("volHolder", 50., 50., 50.);
  holder->AddNode(target, 1, new TGeoTranslation(10., 20., 30.));
  geo.world()->AddNode(holder, 1, new TGeoTranslation(200., 100., 100.));
  geo.world()->AddNode(target, 1, new TGeoTranslation(-200., -100., -100.));
  geo.close();
  evgen::RadioGenCfg cfg{};

  // L492-494: the node inside the first daughter comes before the second daughter.
  BOOST_TEST(evgen::addVolume("volTarget", geo.manager(), cfg) == 2u);

  std::vector<double> const x0{205., -205.};
  std::vector<double> const y0{115., -105.};
  std::vector<double> const z0{125., -105.};
  std::vector<double> const x1{215., -195.};
  std::vector<double> const y1{125., -95.};
  std::vector<double> const z1{135., -95.};
  BOOST_TEST(cfg.x0 == x0, tt::per_element());
  BOOST_TEST(cfg.y0 == y0, tt::per_element());
  BOOST_TEST(cfg.z0 == z0, tt::per_element());
  BOOST_TEST(cfg.x1 == x1, tt::per_element());
  BOOST_TEST(cfg.y1 == y1, tt::per_element());
  BOOST_TEST(cfg.z1 == z1, tt::per_element());
}

BOOST_AUTO_TEST_CASE(add_volume_sorts_corners_of_a_rotated_box_with_offset_origin)
{
  // TGeoCombiTrans keeps a pointer to the rotation, so the rotation must outlive `geo`.
  TGeoRotation rotation;
  rotation.RotateY(180.); // x -> -x, z -> -z
  TestGeometry geo;
  double origin[3] = {5., 0., 7.};
  auto* shape = new TGeoBBox("offsetShape", 1., 2., 3., origin);
  auto* volume = new TGeoVolume("volOffset", shape, geo.argon());
  geo.world()->AddNode(volume, 1, new TGeoCombiTrans(100., 50., 0., &rotation));
  geo.close();
  evgen::RadioGenCfg cfg{};

  BOOST_TEST(evgen::addVolume("volOffset", geo.manager(), cfg) == 1u);

  // L508-529: local corners (4,-2,4) and (6,2,10) become (96,48,-4) and (94,52,-10).
  BOOST_REQUIRE_EQUAL(cfg.x0.size(), 1u);
  BOOST_TEST(cfg.x0[0] == 94., tt::tolerance(1e-12));
  BOOST_TEST(cfg.y0[0] == 48., tt::tolerance(1e-12));
  BOOST_TEST(cfg.z0[0] == -10., tt::tolerance(1e-12));
  BOOST_TEST(cfg.x1[0] == 96., tt::tolerance(1e-12));
  BOOST_TEST(cfg.y1[0] == 52., tt::tolerance(1e-12));
  BOOST_TEST(cfg.z1[0] == -4., tt::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(add_volume_uses_only_two_corners_of_a_tilted_box_issue7)
{
  TGeoRotation rotation; // declared first: it must outlive `geo`
  rotation.RotateZ(45.);
  TestGeometry geo;
  geo.world()->AddNode(
    geo.box("volTilted", 10., 10., 10.), 1, new TGeoCombiTrans(100., 200., 300., &rotation));
  geo.close();
  evgen::RadioGenCfg cfg{};

  BOOST_TEST(evgen::addVolume("volTilted", geo.manager(), cfg) == 1u);

  // L517-529: the two opposite corners both land at x = 100. The true bounding box would
  // be 100 +- 10*sqrt(2) in x; today the x width is 0.
  double const half = 10. * std::sqrt(2.);
  BOOST_REQUIRE_EQUAL(cfg.x0.size(), 1u);
  BOOST_TEST(cfg.x0[0] == 100., tt::tolerance(1e-12));
  BOOST_TEST(cfg.x1[0] == 100., tt::tolerance(1e-12));
  BOOST_TEST(cfg.y0[0] == 200. - half, tt::tolerance(1e-12));
  BOOST_TEST(cfg.y1[0] == 200. + half, tt::tolerance(1e-12));
  BOOST_TEST(cfg.z0[0] == 290., tt::tolerance(1e-12));
  BOOST_TEST(cfg.z1[0] == 310., tt::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(add_volume_takes_the_bounding_box_of_a_tube_issue7)
{
  TestGeometry geo;
  auto* tube = geo.manager().MakeTube("volTube", geo.argon(), 0., 5., 20.);
  geo.world()->AddNode(tube, 1, new TGeoTranslation(100., 200., 300.));
  geo.close();
  evgen::RadioGenCfg cfg{};

  // L502-506: TGeoTube derives from TGeoBBox, so nothing is thrown.
  BOOST_TEST(evgen::addVolume("volTube", geo.manager(), cfg) == 1u);

  BOOST_REQUIRE_EQUAL(cfg.x0.size(), 1u);
  BOOST_TEST(cfg.x0[0] == 95.);
  BOOST_TEST(cfg.y0[0] == 195.);
  BOOST_TEST(cfg.z0[0] == 280.);
  BOOST_TEST(cfg.x1[0] == 105.);
  BOOST_TEST(cfg.y1[0] == 205.);
  BOOST_TEST(cfg.z1[0] == 320.);
}

BOOST_AUTO_TEST_CASE(add_volume_of_a_scaled_placement_throws)
{
  TestGeometry geo;
  geo.world()->AddNode(geo.box("volMirror", 10., 10., 10.), 1, new TGeoScale(1., 1., -1.));
  geo.close();
  evgen::RadioGenCfg cfg{};

  // L515: larcorealg cannot turn a matrix with a scale into a Transform3D.
  BOOST_CHECK_THROW(evgen::addVolume("volMirror", geo.manager(), cfg), std::runtime_error);
}

//=============================================================================
// defaultTimeWindow

BOOST_AUTO_TEST_CASE(default_time_window_surrounds_the_trigger_tick)
{
  // TPC clock 2 MHz (0.5 us); simulation time 0 is electronics time 1600 us (g4 reference
  // -1600 us); trigger at 1600.25 us. The other clocks differ and must not be used.
  detinfo::ElecClock const tpc{0., 1600., 2.};
  detinfo::ElecClock const other{0., 1600., 150.};
  detinfo::DetectorClocksData const clocks{
    -1600., -1600., 1600.25, 1600., tpc, other, other, other};
  FixedProperties const properties{};
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};

  auto const [start, end] = evgen::defaultTimeWindow(clocks, detProp);

  // L1060: tick 3200.5 truncated to 3200. L1061-1065: 2000 ticks (ReadOutWindowSize) before
  // and 3000 (NumberTimeSamples) after: ticks 1200 and 6200 = 600 and 3100 us,
  // which are -1000 and +1500 us of simulation time.
  BOOST_TEST(start == -1.0e6, tt::tolerance(1e-12));
  BOOST_TEST(end == 1.5e6, tt::tolerance(1e-12));
}
